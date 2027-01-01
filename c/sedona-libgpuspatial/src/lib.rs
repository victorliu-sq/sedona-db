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

use arrow_schema::DataType;

mod error;
#[cfg(gpu_available)]
mod libgpuspatial;
mod libgpuspatial_glue_bindgen;
mod options;
mod predicate;

pub use error::GpuSpatialError;
pub use options::GpuSpatialOptions;
pub use predicate::GpuSpatialRelationPredicate;
pub use sys::{
    rert_cache_clock, rert_cuda_contexts, rert_device_memory, rert_join_begin, rert_join_end,
    rert_join_enter, rert_probe_cache_drop_oldest, rert_probe_cache_oldest,
    rert_set_cuda_context, rert_set_kept_memory, rert_set_reuse_refine_bvh, GpuSpatialIndex,
    GpuSpatialRefiner,
};

#[cfg(gpu_available)]
mod sys {
    use super::libgpuspatial;
    use super::*;
    use libgpuspatial::GpuSpatialRuntimeWrapper;
    use std::sync::{Arc, Mutex};

    pub type Result<T> = std::result::Result<T, GpuSpatialError>;

    static GLOBAL_GPUSPATIAL_RUNTIME: Mutex<Option<Arc<GpuSpatialRuntimeWrapper>>> =
        Mutex::new(None);
    /// ReRT-Mux: whether refiners created from now on keep the refinement BVH of their build side
    /// between calls (gpu.rert_cache_index_reuse_refine_bvh; libgpuspatial relate/rert_refine_bvh.hpp)
    pub fn rert_set_reuse_refine_bvh(enable: bool) {
        unsafe { crate::libgpuspatial_glue_bindgen::GpuSpatialRertSetReuseRefineBvh(enable) }
    }

    /// ReRT-Mux: the number of CUDA contexts of the process (RERT_CUDA_CONTEXTS; libgpuspatial
    /// rt/rert_cuda_contexts.hpp)
    pub fn rert_cuda_contexts() -> usize {
        unsafe { crate::libgpuspatial_glue_bindgen::GpuSpatialRertCudaContexts() as usize }
    }

    /// ReRT-Mux: the CUDA context of the indexes and refiners this thread creates from now on
    pub fn rert_set_cuda_context(slot: usize) {
        unsafe { crate::libgpuspatial_glue_bindgen::GpuSpatialRertSetCudaContext(slot as i32) }
    }

    /// ReRT-Mux: RERT_DEVICE_ELASTIC (libgpuspatial mem/rert_elastic_memory.hpp): the free device memory when
    /// the library started (0: not started, or not elastic), the bytes taken from the device now, and those of
    /// them that joins which have begun and not ended hold
    pub fn rert_device_memory() -> (u64, u64, u64) {
        let (mut free, mut in_use, mut running) = (0u64, 0u64, 0u64);
        unsafe {
            crate::libgpuspatial_glue_bindgen::GpuSpatialRertMemory(
                &mut free,
                &mut in_use,
                &mut running,
            )
        };
        (free, in_use, running)
    }

    /// ReRT-Mux: a join begins; `join` is a number of the caller's
    pub fn rert_join_begin(join: u64) {
        unsafe { crate::libgpuspatial_glue_bindgen::GpuSpatialRertJoinBegin(join) }
    }

    /// ReRT-Mux: a join ends: the most device bytes it held at one time, those it still holds, and those of
    /// them that are in the pool of working memory (RERT_DEVICE_POOL; they should be none)
    pub fn rert_join_end(join: u64) -> (u64, u64, u64) {
        let (mut peak, mut held, mut held_in_pool) = (0u64, 0u64, 0u64);
        unsafe {
            crate::libgpuspatial_glue_bindgen::GpuSpatialRertJoinEnd(
                join,
                &mut peak,
                &mut held,
                &mut held_in_pool,
            )
        };
        (peak, held, held_in_pool)
    }

    /// ReRT-Mux: RERT_DEVICE_POOL, whether a cache will keep the index and the refiner this thread creates next
    pub fn rert_set_kept_memory(kept: bool) {
        unsafe { crate::libgpuspatial_glue_bindgen::GpuSpatialRertSetKeptMemory(kept) }
    }

    /// ReRT-Mux: this thread works for `join` from now on (0: for none)
    pub fn rert_join_enter(join: u64) {
        unsafe { crate::libgpuspatial_glue_bindgen::GpuSpatialRertJoinEnter(join) }
    }

    /// ReRT-Mux: RERT_SCHEDULER reclaim, the next tick of the clock of "last used" of the cached device data
    pub fn rert_cache_clock() -> u64 {
        unsafe { crate::libgpuspatial_glue_bindgen::GpuSpatialRertCacheClock() }
    }

    /// ReRT-Mux: RERT_SCHEDULER reclaim, when the least recently used cached probe geometries that no refinement
    /// holds were last used (a tick of [rert_cache_clock]); None: there are none
    pub fn rert_probe_cache_oldest() -> Option<u64> {
        let tick = unsafe { crate::libgpuspatial_glue_bindgen::GpuSpatialRertProbeCacheOldest() };
        (tick != u64::MAX).then_some(tick)
    }

    /// ReRT-Mux: RERT_SCHEDULER reclaim, drops those and returns their device memory; false: there are none
    pub fn rert_probe_cache_drop_oldest() -> bool {
        unsafe { crate::libgpuspatial_glue_bindgen::GpuSpatialRertProbeCacheDropOldest() != 0 }
    }

    /// Handles initialization of the GPU runtime.
    pub struct SpatialContext {
        runtime: Arc<GpuSpatialRuntimeWrapper>,
    }

    impl SpatialContext {
        pub fn try_new(options: &GpuSpatialOptions) -> Result<Self> {
            // Lock the mutex globally
            let mut guard = GLOBAL_GPUSPATIAL_RUNTIME
                .lock()
                .map_err(|_| GpuSpatialError::Init("Global mutex poisoned".into()))?;

            // Check if it already exists
            if let Some(existing_runtime) = guard.as_ref() {
                if existing_runtime.device_id != options.device_id {
                    return Err(GpuSpatialError::Init(format!(
                        "Runtime conflict: Initialized on Device {}, requested Device {}.",
                        existing_runtime.device_id, options.device_id
                    )));
                }
                // Return the existing one
                return Ok(Self {
                    runtime: existing_runtime.clone(),
                });
            }

            let out_path = std::path::PathBuf::from(env!("OUT_DIR"));
            let ptx_root = out_path.join("share/gpuspatial/shaders");
            let ptx_root_str = ptx_root
                .to_str()
                .ok_or_else(|| GpuSpatialError::Init("Invalid PTX path".to_string()))?;

            let wrapper = libgpuspatial::GpuSpatialRuntimeWrapper::try_new(
                options.device_id,
                ptx_root_str,
                options.cuda_use_memory_pool,
                options.cuda_memory_pool_init_percent,
            )?;

            let arc_wrapper = Arc::new(wrapper);

            *guard = Some(arc_wrapper.clone());

            Ok(Self {
                runtime: arc_wrapper,
            })
        }
    }

    /// A GPU-accelerated spatial index for 2D rectangles in FP32.
    /// Once built, the index is immutable and can be safely shared across threads for read-only probe operations.
    pub struct GpuSpatialIndex {
        inner: libgpuspatial::FloatIndex2D,
    }

    impl GpuSpatialIndex {
        /// Creates a new GPU spatial index with the specified options.
        /// This initializes the GPU runtime if it hasn't been initialized yet.
        pub fn try_new(options: &GpuSpatialOptions) -> Result<Self> {
            let ctx = SpatialContext::try_new(options)?;
            let inner = libgpuspatial::FloatIndex2D::try_new(ctx.runtime, options.concurrency)?;
            Ok(Self { inner })
        }

        /// Clears any previously inserted data from the builder, allowing it to be reused for building a new index.
        pub fn clear(&mut self) {
            self.inner.clear()
        }

        /// Inserts a batch of bounding boxes into the index.
        /// Each rectangle is represented as a `Rect<f32>` with minimum and maximum x and y coordinates.
        /// This method accumulates these rectangles until `finish_building` is called to finalize the index.
        /// The method can be called multiple times to insert data in batches before finalizing. The values
        /// in rects are ordered (xmin, ymin, xmax, ymax).
        pub fn push_build(&mut self, rects: &[[f32; 4]]) -> Result<()> {
            // Re-interpreting rects as a flat f32 array (xmin, ymin, xmax, ymax)
            let raw_ptr = rects.as_ptr() as *const f32;
            self.inner.push_build(raw_ptr, rects.len() as u32)
        }

        /// Finalizes the building process and returns an immutable spatial index that can be probed.
        pub fn finish_building(&mut self) -> Result<()> {
            self.inner.finish_building()
        }

        /// Probes the spatial index with a batch of rectangles and returns pairs of matching indices from the build and probe sets.
        ///  The values in rects are ordered (xmin, ymin, xmax, ymax).
        pub fn probe(&self, rects: &[[f32; 4]]) -> Result<(Vec<u32>, Vec<u32>)> {
            let raw_ptr = rects.as_ptr() as *const f32;
            self.inner.probe(raw_ptr, rects.len() as u32)
        }

        /// ReRT-Mux: probes with points given as their WKB, decoded on the GPU. Each run is a slice of
        /// consecutive 21-byte point WKBs. `Ok(None)`, with nothing probed, if some WKB is not a
        /// little-endian 2D point.
        pub fn rert_probe_point_wkb(&self, runs: &[&[u8]]) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
            let pointers: Vec<*const u8> = runs.iter().map(|run| run.as_ptr()).collect();
            let points: Vec<u32> = runs.iter().map(|run| (run.len() / 21) as u32).collect();
            self.inner.rert_probe_point_wkb(&pointers, &points)
        }

        /// ReRT-Mux: probes with points given as the Arrow binary views of their WKB, read by the host in
        /// one pass into page-locked memory (RERT_POINTS_ONE_PASS). `buffers` are the data buffers of the
        /// views' array. `Ok(None)`, with nothing probed, if some value is not a little-endian 2D point.
        pub fn rert_probe_point_views(
            &self,
            views: &[u128],
            buffers: &[&[u8]],
        ) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
            let pointers: Vec<*const u8> = buffers.iter().map(|buffer| buffer.as_ptr()).collect();
            let lengths: Vec<u64> = buffers.iter().map(|buffer| buffer.len() as u64).collect();
            self.inner.rert_probe_point_views(views, &pointers, &lengths)
        }
    }

    /// A GPU-accelerated spatial refiner that can perform various spatial relation tests (e.g., Intersects, Contains) between two sets of geometries.
    pub struct GpuSpatialRefiner {
        inner: libgpuspatial::Refiner,
    }

    impl GpuSpatialRefiner {
        /// Creates a new GPU spatial refiner with the specified options.
        /// This initializes the GPU runtime if it hasn't been initialized yet.
        pub fn try_new(options: &GpuSpatialOptions) -> Result<Self> {
            let ctx = SpatialContext::try_new(options)?;
            let inner = libgpuspatial::Refiner::try_new(
                ctx.runtime,
                options.concurrency,
                options.compress_bvh,
                options.pipeline_batches,
            )?;
            Ok(Self { inner })
        }

        /// Initializes the schema for the refiner based on the data types of the build geometries.
        pub fn init_build_schema(&mut self, build: &DataType) -> Result<()> {
            self.inner.init_build_schema(build)
        }

        /// Clears any previously inserted data from the refiner, allowing it to be reused for building a new set of geometries.
        pub fn clear(&mut self) {
            self.inner.clear()
        }

        /// Inserts a batch of geometries into the refiner for the build side.
        /// The geometries are provided as an Arrow array reference, and the refiner will process them according to the initialized schema.
        /// This method accumulates these geometries until `finish_building` is called to finalize the refiner.
        pub fn push_build(&mut self, array: &arrow_array::ArrayRef) -> Result<()> {
            self.inner.push_build(array)
        }

        /// Finalizes the building process and prepares the refiner for refinement operations.
        /// After this call, the refiner is ready to perform spatial relation tests against probe geometries.
        pub fn finish_building(&mut self) -> Result<()> {
            self.inner.finish_building()
        }

        /// Refines the candidate pairs of geometries based on the specified spatial relation predicate.
        /// The probe geometries are provided as an Arrow array reference,
        /// and the method updates the provided vectors of build and probe indices to
        /// include only those pairs that satisfy the spatial relation predicate.
        pub fn refine(
            &self,
            probe: &arrow_array::ArrayRef,
            pred: GpuSpatialRelationPredicate,
            build_indices: &mut Vec<u32>,
            probe_indices: &mut Vec<u32>,
        ) -> Result<()> {
            self.inner.refine(probe, pred, build_indices, probe_indices)
        }
    }
}

#[cfg(not(gpu_available))]
mod sys {
    use super::*;
    pub type Result<T> = std::result::Result<T, crate::error::GpuSpatialError>;

    /// ReRT-Mux: nothing to set without the GPU library
    pub fn rert_set_reuse_refine_bvh(_enable: bool) {}

    /// ReRT-Mux: one context without the GPU library
    pub fn rert_cuda_contexts() -> usize {
        1
    }

    /// ReRT-Mux: nothing to set without the GPU library
    pub fn rert_set_cuda_context(_slot: usize) {}

    /// ReRT-Mux: no device memory without the GPU library
    pub fn rert_device_memory() -> (u64, u64, u64) {
        (0, 0, 0)
    }
    pub fn rert_join_begin(_join: u64) {}
    pub fn rert_join_end(_join: u64) -> (u64, u64, u64) {
        (0, 0, 0)
    }
    pub fn rert_set_kept_memory(_kept: bool) {}
    pub fn rert_join_enter(_join: u64) {}
    pub fn rert_cache_clock() -> u64 {
        0
    }
    pub fn rert_probe_cache_oldest() -> Option<u64> {
        None
    }
    pub fn rert_probe_cache_drop_oldest() -> bool {
        false
    }

    pub struct GpuSpatialIndex;
    pub struct GpuSpatialRefiner;

    impl GpuSpatialIndex {
        pub fn try_new(_opts: &GpuSpatialOptions) -> Result<Self> {
            Err(GpuSpatialError::GpuNotAvailable)
        }
        pub fn clear(&mut self) {}
        pub fn push_build(&mut self, _r: &[[f32; 4]]) -> Result<()> {
            Err(GpuSpatialError::GpuNotAvailable)
        }
        pub fn finish_building(&mut self) -> Result<GpuSpatialIndex> {
            Err(GpuSpatialError::GpuNotAvailable)
        }
        pub fn probe(&self, _r: &[[f32; 4]]) -> Result<(Vec<u32>, Vec<u32>)> {
            Err(GpuSpatialError::GpuNotAvailable)
        }
        pub fn rert_probe_point_wkb(&self, _runs: &[&[u8]]) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
            Err(GpuSpatialError::GpuNotAvailable)
        }
        pub fn rert_probe_point_views(
            &self,
            _views: &[u128],
            _buffers: &[&[u8]],
        ) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
            Err(GpuSpatialError::GpuNotAvailable)
        }
    }

    impl GpuSpatialRefiner {
        pub fn try_new(_opts: &GpuSpatialOptions) -> Result<Self> {
            Err(GpuSpatialError::GpuNotAvailable)
        }
        pub fn init_build_schema(&mut self, _b: &DataType) -> Result<()> {
            Err(GpuSpatialError::GpuNotAvailable)
        }

        pub fn clear(&mut self) {}
        pub fn push_build(&mut self, _arr: &arrow_array::ArrayRef) -> Result<()> {
            Err(GpuSpatialError::GpuNotAvailable)
        }
        pub fn finish_building(&mut self) -> Result<()> {
            Err(GpuSpatialError::GpuNotAvailable)
        }
        pub fn refine(
            &self,
            _p: &arrow_array::ArrayRef,
            _pr: GpuSpatialRelationPredicate,
            _build_indices: &mut Vec<u32>,
            _probe_indices: &mut Vec<u32>,
        ) -> Result<()> {
            Err(GpuSpatialError::GpuNotAvailable)
        }
    }
}

#[cfg(gpu_available)]
#[cfg(test)]
mod tests {
    use super::*;
    use geo::{BoundingRect, Point, Polygon};
    use sedona_schema::datatypes::WKB_GEOMETRY;
    use sedona_testing::create::create_array_storage;
    use wkt::TryFromWkt;

    #[test]
    fn test_spatial_index() {
        let options = GpuSpatialOptions {
            concurrency: 1,
            device_id: 0,
            compress_bvh: false,
            pipeline_batches: 1,
            cuda_use_memory_pool: true,
            cuda_memory_pool_init_percent: 10,
        };

        // 1. Create Builder
        let mut index = GpuSpatialIndex::try_new(&options).expect("Failed to create builder");

        let polygon_values = &[
            Some("POLYGON ((30 10, 40 40, 20 40, 10 20, 30 10))"),
            Some("POLYGON ((35 10, 45 45, 15 40, 10 20, 35 10), (20 30, 35 35, 30 20, 20 30))"),
        ];
        let rects: Vec<_> = polygon_values
            .iter()
            .map(|w| {
                let rect = Polygon::try_from_wkt_str(w.unwrap())
                    .unwrap()
                    .bounding_rect()
                    .unwrap();
                let min = rect.min();
                let max = rect.max();
                (min.x, min.y, max.x, max.y)
            })
            .collect();

        // 2. Insert Data
        index.push_build(&rects).expect("Failed to insert");

        // 3. Finish (Consumes Builder -> Returns Index)
        index.finish_building().expect("Failed to finish building");

        // 4. Probe (Index is immutable and safe)
        let point_values = &[Some("POINT (30 20)")];
        let points: Vec<_> = point_values
            .iter()
            .map(|w| {
                let rect = Point::try_from_wkt_str(w.unwrap()).unwrap().bounding_rect();
                let min = rect.min();
                let max = rect.max();
                (min.x, min.y, max.x, max.y)
            })
            .collect();

        let (build_idx, probe_idx) = index.probe(&points).unwrap();

        assert!(!build_idx.is_empty());
        assert_eq!(build_idx.len(), probe_idx.len());
    }

    #[test]
    fn test_spatial_refiner() {
        let options = GpuSpatialOptions {
            concurrency: 1,
            device_id: 0,
            compress_bvh: false,
            pipeline_batches: 1,
            cuda_use_memory_pool: true,
            cuda_memory_pool_init_percent: 10,
        };

        // 1. Create Refiner Builder
        let mut refiner =
            GpuSpatialRefiner::try_new(&options).expect("Failed to create refiner builder");

        let polygon_values = &[Some("POLYGON ((30 10, 40 40, 20 40, 10 20, 30 10))")];
        let polygons = create_array_storage(polygon_values, &WKB_GEOMETRY);

        let point_values = &[Some("POINT (30 20)")];
        let points = create_array_storage(point_values, &WKB_GEOMETRY);

        // 2. Build Refiner
        refiner.init_build_schema(polygons.data_type()).unwrap();

        refiner.push_build(&polygons).unwrap();

        // 3. Finish (Consumes Builder -> Returns Refiner)
        refiner.finish_building().expect("Failed to finish refiner");

        // 4. Use Refiner
        let mut build_idx = vec![0];
        let mut probe_idx = vec![0];

        refiner
            .refine(
                &points,
                GpuSpatialRelationPredicate::Intersects,
                &mut build_idx,
                &mut probe_idx,
            )
            .unwrap();
    }
}
