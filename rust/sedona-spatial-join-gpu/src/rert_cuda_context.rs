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

//! ReRT-Mux: RERT_CUDA_CONTEXTS=<K> in the environment gives the process K CUDA contexts instead of one
//! (libgpuspatial rt/rert_cuda_contexts.hpp).  Here a spatial join is given the context its GPU work runs in.
//!
//! Without RERT_CUDA_CONTEXT_HEAVY_MB the joins take the K contexts in turn, so K joins that run at the same time
//! are in K different contexts and do not wait for each other inside the CUDA driver.
//!
//! RERT_CUDA_CONTEXT_HEAVY_MB=<M> makes two classes.  A join whose build side holds M megabytes of geometry (WKB)
//! or more is heavy and runs in a big context: contexts 0 .. B-1, B being RERT_CUDA_CONTEXT_BIG_COUNT (1 unless
//! set), which the heavy joins take in turn (RERT_CUDA_CONTEXT_BIG_PERCENT gives the big contexts together that
//! share of the device memory, memory_manager.cc); every other join is light and the light joins take contexts
//! B .. K-1 in turn.  The heavy joins need the memory and are few; the light joins are many, need little and
//! gain from running side by side.
//! RERT_CUDA_CONTEXT_LOG=1: one line on stderr per join (build rows, megabytes, context).
//! With one context this always answers 0.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::LazyLock;

use arrow_array::{Array, BinaryViewArray};
use sedona_spatial_join::evaluated_batch::EvaluatedBatch;

static NEXT: AtomicUsize = AtomicUsize::new(0);
static NEXT_HEAVY: AtomicUsize = AtomicUsize::new(0);

static BIG_COUNT: LazyLock<usize> = LazyLock::new(|| {
    std::env::var("RERT_CUDA_CONTEXT_BIG_COUNT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1)
});

static HEAVY_BYTES: LazyLock<Option<f64>> = LazyLock::new(|| {
    std::env::var("RERT_CUDA_CONTEXT_HEAVY_MB")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .map(|mb| mb * 1024.0 * 1024.0)
});

static LOG: LazyLock<bool> = LazyLock::new(|| std::env::var_os("RERT_CUDA_CONTEXT_LOG").is_some());

/// The CUDA context of the join whose build side is `build`.
pub(crate) fn pick(build: &[EvaluatedBatch]) -> usize {
    let contexts = sedona_libgpuspatial::rert_cuda_contexts();
    if contexts <= 1 {
        return 0;
    }
    let turn = NEXT.fetch_add(1, Ordering::Relaxed);
    let Some(heavy_bytes) = *HEAVY_BYTES else {
        return turn % contexts;
    };
    let mut rows = 0usize;
    let mut bytes = 0usize;
    for batch in build {
        let array = batch.geom_array.geometry_array();
        rows += array.len();
        bytes += match array.as_any().downcast_ref::<BinaryViewArray>() {
            Some(views) => views.total_buffer_bytes_used(),
            None => array.get_buffer_memory_size(),
        };
    }
    let big = (*BIG_COUNT).min(contexts - 1);
    let context = if bytes as f64 >= heavy_bytes {
        NEXT_HEAVY.fetch_add(1, Ordering::Relaxed) % big
    } else {
        big + turn % (contexts - big)
    };
    if *LOG {
        eprintln!(
            "rert_cuda_context: build side {rows} rows, {:.2} MB -> context {context}",
            bytes as f64 / 1024.0 / 1024.0
        );
    }
    context
}
