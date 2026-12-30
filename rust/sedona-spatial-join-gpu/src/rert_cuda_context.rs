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
//! (libgpuspatial rt/rert_cuda_contexts.hpp).  Here a spatial join is given the context its GPU work runs in:
//! the joins take the contexts in turn, so K joins that run at the same time are in K different contexts and
//! do not wait for each other inside the CUDA driver.  With one context this always answers 0.

use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT: AtomicUsize = AtomicUsize::new(0);

/// The CUDA context of the join being planned now.
pub(crate) fn pick() -> usize {
    let contexts = sedona_libgpuspatial::rert_cuda_contexts();
    if contexts <= 1 {
        return 0;
    }
    NEXT.fetch_add(1, Ordering::Relaxed) % contexts
}
