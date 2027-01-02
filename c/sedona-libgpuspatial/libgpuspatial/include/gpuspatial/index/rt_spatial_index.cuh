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

#include "gpuspatial/index/rt_spatial_index.hpp"
#include "gpuspatial/index/spatial_index.hpp"
#include "gpuspatial/rt/rt_engine.hpp"
#include "gpuspatial/utils/queue.hpp"

#include "gpuspatial/rt/rert_core_dispatch.hpp"       // ReRT-Mux
#include "gpuspatial/rt/rert_shared_device_data.hpp"  // ReRT-Mux
#include "rmm/cuda_stream_pool.hpp"
#include "rmm/cuda_stream_view.hpp"
#include "rmm/device_uvector.hpp"
namespace gpuspatial {
namespace rert {
struct SmIndex;  // ReRT-Mux: RERT_SM_TRAVERSAL (index/rert_sm_index.cuh)
}

/** * @brief A spatial index implementation using NVIDIA OptiX ray tracing engine.
 *
 * This class provides spatial indexing capabilities for geometric data using
 * the OptiX ray tracing engine. It supports building the index from either
 * points or bounding boxes and allows for efficient spatial queries.
 *
 * @tparam SCALAR_T The scalar type used for coordinates (e.g., float, double).
 * @tparam N_DIM The number of dimensions (e.g., 2 for 2D, 3 for 3D).
 */
template <typename SCALAR_T, int N_DIM>
class RTSpatialIndex : public SpatialIndex<SCALAR_T, N_DIM> {
  using point_t = typename SpatialIndex<SCALAR_T, N_DIM>::point_t;
  using box_t = typename SpatialIndex<SCALAR_T, N_DIM>::box_t;
  using scalar_t = typename point_t::scalar_t;
  static constexpr int n_dim = point_t::n_dim;

  using index_t = uint32_t;  // type of the index to represent geometries
  struct SpatialIndexContext {
    rmm::cuda_stream_view stream;
    std::string shader_id;
    rmm::device_buffer bvh_buffer{0, rmm::cuda_stream_default};
    OptixTraversableHandle handle;
    std::vector<char> h_launch_params_buffer;
    rmm::device_buffer launch_params_buffer{0, rmm::cuda_stream_default};
    std::unique_ptr<rmm::device_scalar<uint32_t>> counter;
    // output
    Queue<index_t> build_indices;
    rmm::device_uvector<index_t> probe_indices{0, rmm::cuda_stream_default};
    bool rert_sm = false;  // ReRT-Mux: RERT_SM_TRAVERSAL, this probe's filter runs on the SMs
    // ReRT-Mux: RERT_SM_TRAVERSAL, an index over points probed with boxes: the BVH over the probe boxes
    std::shared_ptr<rert::SmIndex> rert_probe_sm;
    // ReRT-Mux: RERT_BOXES_WALK_POINT_INDEX, the probe boxes walk the index's tree instead (no rert_probe_sm)
    bool rert_boxes_walk = false;
#ifdef GPUSPATIAL_PROFILING
    // counters
    double alloc_ms = 0.0;
    double prepare_ms = 0.0;
    double rt_ms = 0.0;
    double copy_res_ms = 0.0;
#endif
  };

 public:
  RTSpatialIndex() = default;

  RTSpatialIndex(const RTSpatialIndexConfig& config);

  void Clear() override;

  void PushBuild(const box_t* rects, uint32_t n_rects) override;

  void FinishBuilding() override;

  void Probe(const box_t* rects, uint32_t n_rects, std::vector<uint32_t>* build_indices,
             std::vector<uint32_t>* probe_indices) override;

  // ReRT-Mux
  bool RertProbePointWkb(const uint8_t* const* runs, const uint32_t* run_points,
                         uint32_t n_runs, std::vector<uint32_t>* build_indices,
                         std::vector<uint32_t>* probe_indices) override;
  // ReRT-Mux: RERT_POINTS_ONE_PASS
  bool RertProbePointViews(const uint8_t* views, uint32_t n_views,
                           const uint8_t* const* buffers, const uint64_t* buffer_bytes,
                           uint32_t n_buffers, std::vector<uint32_t>* build_indices,
                           std::vector<uint32_t>* probe_indices) override;

 private:
  RTSpatialIndexConfig config_;
  std::unique_ptr<rmm::cuda_stream_pool> stream_pool_;
  // ReRT-Mux: RERT_SHARED_DEVICE_DATA (rt/rert_shared_device_data.hpp): the engine and a stream of the CUDA context
  // the call runs in; off: this object's own
  RTEngine* rert_engine() const {
    return config_.rert_engines.empty()
               ? config_.rt_engine.get()
               : config_.rert_engines[rert::CudaContexts::ThreadSlot()].get();
  }
  auto rert_stream() const {
    if (config_.rert_engines.empty()) return stream_pool_->get_stream();
    return rert::SharedStream();
  }
  bool indexing_points_;
  // The rectangles being indexed or the MBRs of grouped points
  rmm::device_uvector<box_t> rects_{0, rmm::cuda_stream_default};
  // Data structures for indexing points
  rmm::device_uvector<index_t> point_ranges_{0, rmm::cuda_stream_default};
  rmm::device_uvector<index_t> reordered_point_indices_{0, rmm::cuda_stream_default};
  rmm::device_uvector<point_t> points_{0, rmm::cuda_stream_default};
  rmm::device_buffer bvh_buffer_{0, rmm::cuda_stream_default};
  OptixTraversableHandle handle_;
  // ReRT-Mux: RERT_SM_TRAVERSAL, a second BVH over rects_ for the SMs; null: off, or the index is over points
  std::shared_ptr<rert::SmIndex> rert_sm_;
  uint64_t rert_join_ = rert::CoreDispatch::NewJoin();  // ReRT-Mux: this index's join, for RERT_SM_TRAVERSAL_LOG
#ifdef GPUSPATIAL_PROFILING
  double push_build_ms_ = 0.0f;
  double finish_building_ms_ = 0.0f;
#endif
  void allocateResultBuffer(SpatialIndexContext& ctx, uint32_t capacity) const;

  void handleBuildPoint(SpatialIndexContext& ctx, ArrayView<point_t> points,
                        bool counting) const;

  void handleBuildPoint(SpatialIndexContext& ctx, ArrayView<box_t> rects,
                        bool counting) const;

  void handleBuildBox(SpatialIndexContext& ctx, ArrayView<point_t> points,
                      bool counting) const;

  void handleBuildBox(SpatialIndexContext& ctx, ArrayView<box_t> rects,
                      bool counting) const;

  void prepareLaunchParamsBoxQuery(SpatialIndexContext& ctx, ArrayView<box_t> probe_rects,
                                   bool forward, bool counting) const;

  void filter(SpatialIndexContext& ctx, uint32_t dim_x) const;

  size_t numGeometries() const {
    return indexing_points_ ? points_.size() : rects_.size();
  }
};
}  // namespace gpuspatial
