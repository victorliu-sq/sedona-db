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

//! ReRT-Mux, the scheduler's reclaim: the caches give way to the joins.
//!
//! What the caches keep on the device counts against the memory budget (budget.rs).  If it were never given back,
//! a join that does not fit would wait in `admit` although the memory it waits for holds data nobody is using.
//! So a join that would wait for memory first has cached data dropped, one piece at a time, until it fits.  Only
//! when nothing is left to drop does it wait.
//!
//! * A piece is one entry of the index cache (rert_cache_index_gpu.rs: the index and the refiner of a build side
//!   in one CUDA context) or one entry of the probe geometry cache (libgpuspatial
//!   refine/rert_probe_geometries_cache.hpp).
//! * The piece that was used least recently goes first.  The two caches stamp their entries with one clock
//!   (sedona_libgpuspatial::rert_cache_clock), so "least recently" holds across them.
//! * A piece that a running join holds is not dropped, and neither is the index of the join that asks, nor an
//!   index that a running join was told is there (placement.rs, `promised`): that join may not have taken it out
//!   of the cache yet, and if it were gone the join would build it again in memory nobody reserved for it.
//! * Nothing is dropped for a join that would not fit even with the caches empty: it waits for other joins.
//! * No size of a piece is needed: the device memory is counted as it is returned, so after every piece the budget
//!   says whether the join fits now.

use super::{RertBuildKey, RertJoinRequest, State};

/// Whether the reclaim leaves the index of build side `key` in `context` alone.
fn spared(state: &State, request: &RertJoinRequest, key: &RertBuildKey, context: usize) -> bool {
    *key == request.build_key || state.placement.promised(key, context)
}

/// Drops cached data until a join of `estimate` bytes fits or nothing is left to drop.  Returns the pieces
/// dropped.  The caller holds the scheduler's state, so no join is admitted meanwhile.
pub(super) fn make_room(state: &mut State, request: &RertJoinRequest, estimate: u64) -> u32 {
    if !state.budget.fits_without_caches(estimate) {
        return 0;
    }
    let mut dropped = 0;
    loop {
        let running = state.placement.running_joins();
        if state.budget.fits(estimate, running) {
            break;
        }
        let index =
            crate::rert_cache_index_gpu::oldest_idle(|key, context| spared(state, request, key, context));
        let probe = sedona_libgpuspatial::rert_probe_cache_oldest();
        let index_first = match (index, probe) {
            (Some(index), Some(probe)) => index < probe,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => break,
        };
        if index_first {
            let dropped = crate::rert_cache_index_gpu::drop_oldest_idle(|key, context| {
                spared(state, request, key, context)
            });
            match dropped {
                Some(Some((key, context))) => state.placement.evicted(&key, context),
                Some(None) => {}
                // a join took it since we looked (the cache is not locked in between): look again
                None => continue,
            }
        } else if !sedona_libgpuspatial::rert_probe_cache_drop_oldest() {
            continue;
        }
        dropped += 1;
    }
    dropped
}
