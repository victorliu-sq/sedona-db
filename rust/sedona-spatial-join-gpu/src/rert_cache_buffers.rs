// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! ReRT-Mux: the data buffers that the caches of the build side know geometries by, kept alive in one place.
//!
//! The box cache (rert_cache_index.rs) and the index cache (rert_cache_index_gpu.rs) find a geometry again by the
//! address of its WKB bytes, so the bytes must stay where they are while a cache knows them: if their buffer were
//! freed, other data could get the address.  Each cache used to hold its own reference to the buffer and to drop
//! what it knew by it once nobody else held the buffer.  With both caches on, each saw the other's reference, so
//! neither ever let go: a build side that is made anew in every query (the result of a filter, copied into a
//! buffer of its own) left its boxes on the host and its index and refiner on the device for good, about 20 MB of
//! device memory per query of SpatialBench Q2 and Q6, until the device was full.
//!
//! Now this file holds the one reference, per allocation (two buffers can be slices of one allocation), and the
//! caches hold addresses only.  An allocation that nothing but this file holds is gone for the queries: no array
//! can come to it again.  `drop_gone` then takes what the two caches know by it out of them, lets the buffer go,
//! and returns the built sides that went, as the scheduler knows them.  With RERT_SCHEDULER the scheduler calls
//! it, before it admits a join and when a join ends, and strikes those built sides from its records
//! (RertScheduler::sweep_caches); without it the caches call it where they used to look for such buffers.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use arrow::buffer::Buffer;
use parking_lot::Mutex;

use crate::rert_scheduler::RertBuildKey;

/// address of the start of an allocation -> a buffer of it
static KEPT: LazyLock<Mutex<HashMap<usize, Buffer>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// Keeps the allocation of `buffer` alive until `drop_gone` finds that nobody else holds it.  Returns what a
/// cache is to remember the allocation by.  Call it before the cache itself is locked.
pub(crate) fn keep(buffer: &Buffer) -> usize {
    let allocation = buffer.data_ptr().as_ptr() as usize;
    KEPT.lock().entry(allocation).or_insert_with(|| buffer.clone());
    allocation
}

/// Drops, from both caches, what they know by allocations that only this file still holds, and those
/// allocations.  Returns the build sides and CUDA contexts (RertJoinTicket::placed) of the index cache's entries
/// that went.  Must not be called with a cache locked.
pub(crate) fn drop_gone() -> Vec<(RertBuildKey, usize)> {
    let dropped = {
        let mut kept = KEPT.lock();
        let gone: HashSet<usize> = kept
            .iter()
            .filter(|(_, buffer)| buffer.strong_count() == 1)
            .map(|(allocation, _)| *allocation)
            .collect();
        if gone.is_empty() {
            return Vec::new();
        }
        crate::rert_cache_index::forget(&gone);
        crate::rert_cache_batches::forget(&gone);
        let dropped = crate::rert_cache_index_gpu::forget(&gone);
        kept.retain(|allocation, _| !gone.contains(allocation));
        dropped
    };
    // the indexes and the refiners are released here, each in its own CUDA context, with nothing locked
    dropped.placed()
}

/// `drop_gone` for a cache that finds no scheduler to do it.
pub(crate) fn drop_gone_without_scheduler() {
    if crate::rert_scheduler::RertScheduler::global().is_none() {
        drop_gone();
    }
}
