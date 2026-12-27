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

use datafusion_common::{config::ConfigExtension, extensions_options};

extensions_options! {
    /// Configuration options for GPU-accelerated spatial joins.
    pub struct GpuOptions {
        /// Enable GPU-accelerated spatial joins (requires CUDA and GPU feature flag)
        pub enable: bool, default = false

        /// Concatenate all build-side geometries into one buffer for GPU processing
        pub concat_build: bool, default = true

        /// GPU device ID to use (0 = first GPU, 1 = second, etc.)
        pub device_id: usize, default = 0

        /// Fall back to CPU if GPU initialization or execution fails
        pub fallback_to_cpu: bool, default = true

        /// Use CUDA memory pool for GPU memory management
        pub use_memory_pool: bool, default = true

        /// Percentage of total GPU memory for initializing CUDA memory pool (0-100)
        pub memory_pool_init_percentage: usize, default = 50

        /// Overlap parsing and refinement by pipelining multiple batches; 1 means no pipelining
        pub pipeline_batches: usize, default = 1

        /// Compress BVH to reduce memory usage (may reduce performance)
        pub compress_bvh: bool, default = false

        /// ReRT-Mux: do not copy the build side into compact buffers before it is evaluated (rert_cache_index.rs)
        pub rert_cache_index_skip_copy: bool, default = false

        /// ReRT-Mux: reuse the bounding boxes computed by an earlier query (rert_cache_index.rs)
        pub rert_cache_index_reuse_bb: bool, default = false

        /// ReRT-Mux: reuse the geometries on the GPU and the BVH built by an earlier query (rert_cache_index_gpu.rs)
        pub rert_cache_index_reuse_index: bool, default = false

        /// ReRT-Mux: build the BVH that the refinement traces once, over all the build side's polygons, instead of
        /// once per refinement call over the polygons of its candidates (libgpuspatial relate/rert_refine_bvh.hpp)
        pub rert_cache_index_reuse_refine_bvh: bool, default = false

        /// ReRT-Mux: when a probe batch holds only 2D points, do not decode them on the CPU: their WKB goes to
        /// the GPU as it is and the device reads the coordinates (rert_gpu_decode_point_wkb.rs)
        pub rert_gpu_decode_point_wkb: bool, default = false

        /// ReRT-Mux: ST_GeomFromWKB validates an array of 2D points by their five-byte headers, without parsing
        /// each point (sedona-functions st_geomfromwkb.rs). One value per process, set when a GPU join is planned
        pub rert_point_wkb_header_check: bool, default = false

        /// ReRT-Mux: with gpu.rert_gpu_decode_point_wkb, ST_GeomFromWKB does not validate an array of 21-byte
        /// values at all: the device checks their headers when it decodes them, and the join reports a value
        /// that is not a point's WKB. An array that never reaches the probe side of a GPU join goes unvalidated.
        /// One value per process, set when a GPU join is planned
        pub rert_point_wkb_check_on_gpu: bool, default = false
    }
}

impl ConfigExtension for GpuOptions {
    const PREFIX: &'static str = "gpu";
}
