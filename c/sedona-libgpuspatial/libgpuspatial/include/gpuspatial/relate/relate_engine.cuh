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
#pragma once
#include "gpuspatial/loader/device_geometries.hpp"
#include "gpuspatial/relate/predicate.hpp"
#include "gpuspatial/index/rert_sm_bvh.hpp"  // ReRT-Mux
#include "gpuspatial/relate/rert_refine_bvh.hpp"
#include "gpuspatial/rt/rt_engine.hpp"

#include "rmm/cuda_stream_view.hpp"

#include <thrust/pair.h>

#include <cstdlib>  // ReRT-Mux

namespace gpuspatial {

// ReRT-Mux: how many consecutive segments of a ring one box of the refinement tree covers: 16, or
// RERT_REFINE_SEGS_PER_BOX=<n> (32 as the library comes).  A pair tests every segment of each box its ray
// reaches, so fewer segments a box are fewer tests a pair and more boxes in the tree.  The tree is that of the
// RT cores and of the SMs alike.
inline int RertRefineSegsPerBox() {
  static const int segs = [] {
    const char* value = std::getenv("RERT_REFINE_SEGS_PER_BOX");
    const int n = value == nullptr ? 0 : std::atoi(value);
    return n > 0 ? n : 16;
  }();
  return segs;
}

template <typename POINT_T, typename INDEX_T>
class RelateEngine {
  using scalar_t = typename POINT_T::scalar_t;

 public:
  struct Config {
    bool bvh_fast_build = false;
    bool bvh_compact = true;
    float memory_quota = 0.8;
    int segs_per_aabb = RertRefineSegsPerBox();  // ReRT-Mux: RERT_REFINE_SEGS_PER_BOX, 16; 32 as the library comes
  };

  RelateEngine() = default;

  RelateEngine(const DeviceGeometries<POINT_T, INDEX_T>* geoms1);

  RelateEngine(const DeviceGeometries<POINT_T, INDEX_T>* geoms1,
               const RTEngine* rt_engine);

  void set_config(const Config& config) { config_ = config; }

  // ReRT-Mux: where this engine may keep the refinement BVH of geoms1 (rert_refine_bvh.hpp); nullptr: off
  void set_rert_refine_bvh(RertRefineBvh<INDEX_T>* shared) { rert_refine_bvh_ = shared; }

  void Evaluate(const rmm::cuda_stream_view& stream,
                const DeviceGeometries<POINT_T, INDEX_T>& geoms2, Predicate predicate,
                rmm::device_uvector<INDEX_T>& ids1, rmm::device_uvector<INDEX_T>& ids2);

  template <typename GEOM2_ARRAY_VIEW_T>
  void Evaluate(const rmm::cuda_stream_view& stream,
                const GEOM2_ARRAY_VIEW_T& geom_array2, Predicate predicate,
                rmm::device_uvector<INDEX_T>& ids1, rmm::device_uvector<INDEX_T>& ids2);

  // This is a generic version that can accept any two geometry array views
  template <typename GEOM1_ARRAY_VIEW_T, typename GEOM2_ARRAY_VIEW_T>
  void Evaluate(const rmm::cuda_stream_view& stream,
                const GEOM1_ARRAY_VIEW_T& geom_array1,
                const GEOM2_ARRAY_VIEW_T& geom_array2, Predicate predicate,
                rmm::device_uvector<INDEX_T>& ids1, rmm::device_uvector<INDEX_T>& ids2);

  // These are the specific overloads for RT-accelerated PIP queries
  void Evaluate(const rmm::cuda_stream_view& stream,
                const PointArrayView<POINT_T, INDEX_T>& geom_array1,
                const PolygonArrayView<POINT_T, INDEX_T>& geom_array2,
                Predicate predicate, rmm::device_uvector<INDEX_T>& ids1,
                rmm::device_uvector<INDEX_T>& ids2);

  void Evaluate(const rmm::cuda_stream_view& stream,
                const MultiPointArrayView<POINT_T, INDEX_T>& geom_array1,
                const PolygonArrayView<POINT_T, INDEX_T>& geom_array2,
                Predicate predicate, rmm::device_uvector<INDEX_T>& ids1,
                rmm::device_uvector<INDEX_T>& ids2);

  void Evaluate(const rmm::cuda_stream_view& stream,
                const PolygonArrayView<POINT_T, INDEX_T>& geom_array1,
                const PointArrayView<POINT_T, INDEX_T>& geom_array2, Predicate predicate,
                rmm::device_uvector<INDEX_T>& ids1, rmm::device_uvector<INDEX_T>& ids2);

  void Evaluate(const rmm::cuda_stream_view& stream,
                const PolygonArrayView<POINT_T, INDEX_T>& geom_array1,
                const MultiPointArrayView<POINT_T, INDEX_T>& geom_array2,
                Predicate predicate, rmm::device_uvector<INDEX_T>& ids1,
                rmm::device_uvector<INDEX_T>& ids2);

  void Evaluate(const rmm::cuda_stream_view& stream,
                const PointArrayView<POINT_T, INDEX_T>& geom_array1,
                const MultiPolygonArrayView<POINT_T, INDEX_T>& geom_array2,
                Predicate predicate, rmm::device_uvector<INDEX_T>& ids1,
                rmm::device_uvector<INDEX_T>& ids2);

  void Evaluate(const rmm::cuda_stream_view& stream,
                const MultiPointArrayView<POINT_T, INDEX_T>& geom_array1,
                const MultiPolygonArrayView<POINT_T, INDEX_T>& geom_array2,
                Predicate predicate, rmm::device_uvector<INDEX_T>& ids1,
                rmm::device_uvector<INDEX_T>& ids2);

  void Evaluate(const rmm::cuda_stream_view& stream,
                const MultiPolygonArrayView<POINT_T, INDEX_T>& geom_array1,
                const PointArrayView<POINT_T, INDEX_T>& geom_array2, Predicate predicate,
                rmm::device_uvector<INDEX_T>& ids1, rmm::device_uvector<INDEX_T>& ids2);

  void Evaluate(const rmm::cuda_stream_view& stream,
                const MultiPolygonArrayView<POINT_T, INDEX_T>& geom_array1,
                const MultiPointArrayView<POINT_T, INDEX_T>& geom_array2,
                Predicate predicate, rmm::device_uvector<INDEX_T>& ids1,
                rmm::device_uvector<INDEX_T>& ids2);

  void Evaluate(const rmm::cuda_stream_view& stream,
                const PolygonArrayView<POINT_T, INDEX_T>& geom_array1,
                const PolygonArrayView<POINT_T, INDEX_T>& geom_array2,
                Predicate predicate, rmm::device_uvector<INDEX_T>& ids1,
                rmm::device_uvector<INDEX_T>& ids2);

  void Evaluate(const rmm::cuda_stream_view& stream,
                const PolygonArrayView<POINT_T, INDEX_T>& geom_array1,
                const MultiPolygonArrayView<POINT_T, INDEX_T>& geom_array2,
                Predicate predicate, rmm::device_uvector<INDEX_T>& ids1,
                rmm::device_uvector<INDEX_T>& ids2);

  void Evaluate(const rmm::cuda_stream_view& stream,
                const MultiPolygonArrayView<POINT_T, INDEX_T>& geom_array1,
                const PolygonArrayView<POINT_T, INDEX_T>& geom_array2,
                Predicate predicate, rmm::device_uvector<INDEX_T>& ids1,
                rmm::device_uvector<INDEX_T>& ids2);

  void Evaluate(const rmm::cuda_stream_view& stream,
                const MultiPolygonArrayView<POINT_T, INDEX_T>& geom_array1,
                const MultiPolygonArrayView<POINT_T, INDEX_T>& geom_array2,
                Predicate predicate, rmm::device_uvector<INDEX_T>& ids1,
                rmm::device_uvector<INDEX_T>& ids2);

  template <typename GEOM2_ARRAY_VIEW_T>
  void Evaluate(const rmm::cuda_stream_view& stream,
                const GeometryCollectionArrayView<POINT_T, INDEX_T>& geom_array1,
                const GEOM2_ARRAY_VIEW_T& geom_array2, Predicate predicate,
                rmm::device_uvector<INDEX_T>& ids1, rmm::device_uvector<INDEX_T>& ids2);

  template <typename GEOM1_ARRAY_VIEW_T>
  void Evaluate(const rmm::cuda_stream_view& stream,
                const GEOM1_ARRAY_VIEW_T& geom_array1,
                const GeometryCollectionArrayView<POINT_T, INDEX_T>& geom_array2,
                Predicate predicate, rmm::device_uvector<INDEX_T>& ids1,
                rmm::device_uvector<INDEX_T>& ids2);

  void Evaluate(const rmm::cuda_stream_view& stream,
                const GeometryCollectionArrayView<POINT_T, INDEX_T>& geom_array1,
                const GeometryCollectionArrayView<POINT_T, INDEX_T>& geom_array2,
                Predicate predicate, rmm::device_uvector<INDEX_T>& ids1,
                rmm::device_uvector<INDEX_T>& ids2);

  template <bool GC_IS_FIRST, typename OTHER_ARRAY_VIEW_T>
  void EvaluateGeometryCollection(
      const rmm::cuda_stream_view& stream,
      const GeometryCollectionArrayView<POINT_T, INDEX_T>& gc_array,
      const OTHER_ARRAY_VIEW_T& other_array, Predicate predicate,
      rmm::device_uvector<INDEX_T>& gc_ids, rmm::device_uvector<INDEX_T>& other_ids);

  void EvaluateImpl(const rmm::cuda_stream_view& stream,
                    const PointArrayView<POINT_T, INDEX_T>& point_array,
                    const MultiPointArrayView<POINT_T, INDEX_T>& multi_point_array,
                    const PolygonArrayView<POINT_T, INDEX_T>& poly_array,
                    Predicate predicate, rmm::device_uvector<INDEX_T>& point_ids,
                    rmm::device_uvector<INDEX_T>& poly_ids, bool inverse = false);

  void EvaluateImpl(const rmm::cuda_stream_view& stream,
                    const PointArrayView<POINT_T, INDEX_T>& point_array,
                    const MultiPointArrayView<POINT_T, INDEX_T>& multi_point_array,
                    const MultiPolygonArrayView<POINT_T, INDEX_T>& multi_poly_array,
                    Predicate predicate, rmm::device_uvector<INDEX_T>& ids1,
                    rmm::device_uvector<INDEX_T>& ids2, bool inverse);

  void EvaluateImpl(const rmm::cuda_stream_view& stream,
                    const PolygonArrayView<POINT_T, INDEX_T>& probe_poly_array,
                    const MultiPolygonArrayView<POINT_T, INDEX_T>& probe_multi_poly_array,
                    const PolygonArrayView<POINT_T, INDEX_T>& bvh_poly_array,
                    rmm::device_uvector<INDEX_T>& probe_ids,
                    rmm::device_uvector<INDEX_T>& bvh_ids, rmm::device_uvector<int>& IMs,
                    bool transpose);

  void EvaluateImpl(const rmm::cuda_stream_view& stream,
                    const PolygonArrayView<POINT_T, INDEX_T>& probe_poly_array,
                    const MultiPolygonArrayView<POINT_T, INDEX_T>& probe_multi_poly_array,
                    const MultiPolygonArrayView<POINT_T, INDEX_T>& bvh_multi_poly_array,
                    rmm::device_uvector<INDEX_T>& probe_ids,
                    rmm::device_uvector<INDEX_T>& bvh_ids, rmm::device_uvector<int>& IMs,
                    bool transpose);

  size_t EstimateBVHSize(const rmm::cuda_stream_view& stream,
                         const PolygonArrayView<POINT_T, INDEX_T>& polys,
                         ArrayView<INDEX_T> poly_ids, int segs_per_aabb);

  size_t EstimateBVHSize(const rmm::cuda_stream_view& stream,
                         const MultiPolygonArrayView<POINT_T, INDEX_T>& multi_polys,
                         ArrayView<INDEX_T> multi_poly_ids, int segs_per_aabb);

  /**
   * Build BVH for a subset of polygons
   * @param stream
   * @param polygons
   * @param polygon_ids
   * @param buffer
   */
  OptixTraversableHandle BuildBVH(
      const rmm::cuda_stream_view& stream,
      const PolygonArrayView<POINT_T, INDEX_T>& polygons, ArrayView<INDEX_T> polygon_ids,
      int segs_per_aabb, rmm::device_buffer& buffer,
      rmm::device_uvector<INDEX_T>& aabb_poly_ids,
      rmm::device_uvector<INDEX_T>& aabb_ring_ids,
      rmm::device_uvector<thrust::pair<INDEX_T, INDEX_T>>& aabb_vertex_offsets);

  OptixTraversableHandle BuildBVH(
      const rmm::cuda_stream_view& stream,
      const MultiPolygonArrayView<POINT_T, INDEX_T>& multi_polys,
      ArrayView<INDEX_T> multi_poly_ids, int segs_per_aabb, rmm::device_buffer& buffer,
      rmm::device_uvector<INDEX_T>& aabb_multi_poly_ids,
      rmm::device_uvector<INDEX_T>& aabb_part_ids,
      rmm::device_uvector<INDEX_T>& aabb_ring_ids,
      rmm::device_uvector<thrust::pair<INDEX_T, INDEX_T>>& aabb_vertex_offsets,
      rmm::device_uvector<INDEX_T>& part_begins);

 private:
  // ReRT-Mux: defined in src/relate/rert_refine_bvh.cuh
  RertRefineBvh<INDEX_T>* RertSharedRefineBVH(
      const rmm::cuda_stream_view& stream,
      const MultiPolygonArrayView<POINT_T, INDEX_T>& multi_polys);

  Config config_;
  const DeviceGeometries<POINT_T, INDEX_T>* geoms1_ = nullptr;
  const RTEngine* rt_engine_ = nullptr;
  RertRefineBvh<INDEX_T>* rert_refine_bvh_ = nullptr;  // ReRT-Mux
  // ReRT-Mux: RERT_SM_TRAVERSAL.  Set around a BuildBVH call: the boxes also go into this BVH for the SMs
  // (index/rert_sm_bvh.hpp), and with rert_sm_only_ the OptiX BVH is not built (BuildBVH returns 1).
  rert::SmIndex* rert_sm_target_ = nullptr;
  bool rert_sm_only_ = false;
};
}  // namespace gpuspatial
