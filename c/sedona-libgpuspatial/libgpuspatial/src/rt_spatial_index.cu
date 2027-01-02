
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
#include "gpuspatial/index/rt_spatial_index.cuh"
#include "gpuspatial/index/rert_point_wkb.cuh"  // ReRT-Mux
#include "gpuspatial/index/rert_point_staging.hpp"  // ReRT-Mux
#define CUBQL_GPU_BUILDER_IMPLEMENTATION 1     // ReRT-Mux: RERT_SM_TRAVERSAL
#include "gpuspatial/index/rert_sm_index.cuh"  // ReRT-Mux
#include "gpuspatial/mem/rert_memory_ledger.hpp"  // ReRT-Mux
#include "gpuspatial/rt/rert_launch_gate.hpp"  // ReRT-Mux
#include "gpuspatial/rt/rert_optix_contexts.hpp"  // ReRT-Mux
#include "gpuspatial/utils/markers.hpp"
#include "gpuspatial/rt/launch_parameters.cuh"
#include "gpuspatial/utils/launcher.hpp"
#include "gpuspatial/utils/logger.hpp"
#include "gpuspatial/utils/morton_code.hpp"
#include "gpuspatial/utils/stopwatch.hpp"

#include "rt/shaders/shader_id.hpp"

#include "rmm/exec_policy.hpp"

#include <optional>
#include <thrust/logical.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/unique.h>
#include <cuda/std/iterator>

#define OPTIX_MAX_RAYS (1lu << 30)

namespace gpuspatial {
namespace detail {

template <typename POINT_T>
static rmm::device_uvector<OptixAabb> ComputeAABBs(rmm::cuda_stream_view stream,
                                                   const ArrayView<Box<POINT_T>>& mbrs) {
  rmm::device_uvector<OptixAabb> aabbs(mbrs.size(), stream);

  thrust::transform(rmm::exec_policy_nosync(stream), mbrs.begin(), mbrs.end(),
                    aabbs.begin(), [] __device__(const Box<POINT_T>& mbr) -> OptixAabb {
                      // handle empty boxes
                      if (mbr.get_min().empty() || mbr.get_max().empty()) {
                        // empty box
                        OptixAabb empty_aabb;
                        empty_aabb.minX = empty_aabb.minY = empty_aabb.minZ = 0.0f;
                        empty_aabb.maxX = empty_aabb.maxY = empty_aabb.maxZ = -1.0f;
                        return empty_aabb;
                      }
                      return mbr.ToOptixAabb();
                    });
  return std::move(aabbs);
}

template <typename POINT_T, typename INDEX_T>
rmm::device_uvector<OptixAabb> ComputeAABBs(
    rmm::cuda_stream_view stream, rmm::device_uvector<POINT_T>& points,
    rmm::device_uvector<INDEX_T>& prefix_sum,
    rmm::device_uvector<INDEX_T>& reordered_indices, int group_size,
    rmm::device_uvector<Box<POINT_T>>& mbrs) {
  using scalar_t = typename POINT_T::scalar_t;
  using box_t = Box<POINT_T>;
  constexpr int n_dim = POINT_T::n_dim;
  static_assert(n_dim == 2 || n_dim == 3, "Only 2D and 3D points are supported");
  POINT_T min_world_corner, max_world_corner;

  min_world_corner.set_max();
  max_world_corner.set_min();

  for (int dim = 0; dim < n_dim; dim++) {
    auto min_val = thrust::transform_reduce(
        rmm::exec_policy_nosync(stream), points.begin(), points.end(),
        [=] __device__(const POINT_T& p) -> scalar_t { return p.get_coordinate(dim); },
        std::numeric_limits<scalar_t>::max(), thrust::minimum<scalar_t>());
    auto max_val = thrust::transform_reduce(
        rmm::exec_policy_nosync(stream), points.begin(), points.end(),
        [=] __device__(const POINT_T& p) -> scalar_t { return p.get_coordinate(dim); },
        std::numeric_limits<scalar_t>::lowest(), thrust::maximum<scalar_t>());
    min_world_corner.set_coordinate(dim, min_val);
    max_world_corner.set_coordinate(dim, max_val);
  }

  auto np = points.size();
  rmm::device_uvector<uint32_t> morton_codes(np, stream);
  // compute morton codes and reorder indices
  thrust::transform(rmm::exec_policy_nosync(stream), points.begin(), points.end(),
                    morton_codes.begin(), [=] __device__(const POINT_T& p) -> uint32_t {
                      POINT_T norm_p;

                      for (int dim = 0; dim < n_dim; dim++) {
                        auto min_val = min_world_corner.get_coordinate(dim);
                        auto max_val = max_world_corner.get_coordinate(dim);
                        auto extent = min_val == max_val ? 1 : max_val - min_val;
                        auto norm_val = (p.get_coordinate(dim) - min_val) / extent;
                        norm_p.set_coordinate(dim, norm_val);
                      }
                      return detail::morton_code(norm_p.get_vec());
                    });
  reordered_indices.resize(np, stream);
  thrust::sequence(rmm::exec_policy_nosync(stream), reordered_indices.begin(),
                   reordered_indices.end());
  thrust::sort_by_key(rmm::exec_policy_nosync(stream), morton_codes.begin(),
                      morton_codes.end(), reordered_indices.begin());
  auto n_aabbs = (np + group_size - 1) / group_size;
  mbrs.resize(n_aabbs, stream);
  rmm::device_uvector<OptixAabb> aabbs(n_aabbs, stream);
  rmm::device_uvector<INDEX_T> np_per_aabb(n_aabbs, stream);

  auto* p_reordered_indices = reordered_indices.data();
  auto* p_aabbs = aabbs.data();
  auto* p_np_per_aabb = np_per_aabb.data();
  ArrayView<POINT_T> v_points(points);
  ArrayView<box_t> v_mbrs(mbrs);
  // each warp takes an AABB and processes points_per_aabb points
  LaunchKernel(stream, [=] __device__() mutable {
    using WarpReduce = cub::WarpReduce<scalar_t>;
    // One temp storage slot per active warp
    __shared__ typename WarpReduce::TempStorage temp_storage[MAX_BLOCK_SIZE / 32];
    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;
    // Calculate global ID of the warp to stride through AABBs
    const int global_warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int total_warps = (gridDim.x * blockDim.x) / 32;

    // Grid-Stride Loop: Each warp processes one AABB (one group of points)
    for (uint32_t aabb_id = global_warp_id; aabb_id < n_aabbs; aabb_id += total_warps) {
      INDEX_T idx_begin = aabb_id * group_size;
      INDEX_T idx_end = thrust::min((INDEX_T)np, (INDEX_T)(idx_begin + group_size));
      int count = idx_end - idx_begin;

      // 1. Initialize Thread-Local Accumulators (Registers)
      // Initialize to limits so empty/out-of-bounds threads don't affect reduction
      scalar_t thread_min[n_dim];
      scalar_t thread_max[n_dim];

#pragma unroll
      for (int d = 0; d < n_dim; d++) {
        thread_min[d] = std::numeric_limits<scalar_t>::max();
        thread_max[d] = std::numeric_limits<scalar_t>::lowest();
      }

      // 2. Loop over the points in the group (Stride by 32)
      // Every thread processes roughly group_size/32 points
      for (int i = lane_id; i < count; i += 32) {
        // Load index (Coalesced access to indices)
        INDEX_T point_idx = p_reordered_indices[idx_begin + i];

        // Load Point (Indirect access - unavoidable due to reordering)
        const POINT_T& p = v_points[point_idx];

// Accumulate min/max locally in registers
#pragma unroll
        for (int d = 0; d < n_dim; d++) {
          scalar_t val = p.get_coordinate(d);
          thread_min[d] = thrust::min(thread_min[d], val);
          thread_max[d] = thrust::max(thread_max[d], val);
        }
      }

      // 3. Warp Reduction (Perform once per dimension per AABB)
      POINT_T final_min, final_max;
#pragma unroll
      for (int d = 0; d < n_dim; d++) {
        // CUB WarpReduce handles the cross-lane communication
        scalar_t agg_min =
            WarpReduce(temp_storage[warp_id]).Reduce(thread_min[d], thrust::minimum<>());
        scalar_t agg_max =
            WarpReduce(temp_storage[warp_id]).Reduce(thread_max[d], thrust::maximum<>());

        // Only lane 0 holds the valid reduction result
        if (lane_id == 0) {
          final_min.set_coordinate(d, agg_min);
          final_max.set_coordinate(d, agg_max);
        }
      }

      // 4. Store Results to Global Memory
      if (lane_id == 0) {
        p_np_per_aabb[aabb_id] = count;

        if (count > 0) {
          box_t ext_mbr(final_min, final_max);
          v_mbrs[aabb_id] = ext_mbr;
          p_aabbs[aabb_id] = ext_mbr.ToOptixAabb();
        } else {
          // Handle empty AABB case
          OptixAabb empty_aabb;
          empty_aabb.minX = empty_aabb.minY = empty_aabb.minZ = 0.0f;
          empty_aabb.maxX = empty_aabb.maxY = empty_aabb.maxZ = -1.0f;
          v_mbrs[aabb_id] = box_t();
          p_aabbs[aabb_id] = empty_aabb;
        }
      }
    }
  });
  prefix_sum.resize(n_aabbs + 1, stream);
  prefix_sum.set_element_to_zero_async(0, stream);
  thrust::inclusive_scan(rmm::exec_policy_nosync(stream), np_per_aabb.begin(),
                         np_per_aabb.end(), prefix_sum.begin() + 1);
#ifndef NDEBUG
  auto* p_prefix_sum = prefix_sum.data();

  thrust::for_each(rmm::exec_policy_nosync(stream), thrust::counting_iterator<size_t>(0),
                   thrust::counting_iterator<size_t>(aabbs.size()),
                   [=] __device__(size_t aabb_idx) {
                     auto begin = p_prefix_sum[aabb_idx];
                     auto end = p_prefix_sum[aabb_idx + 1];
                     const auto& aabb = p_aabbs[aabb_idx];

                     for (auto i = begin; i < end; i++) {
                       auto point_idx = p_reordered_indices[i];
                       const auto& p = v_points[point_idx];
                       for (int dim = 0; dim < n_dim; dim++) {
                         auto coord = p.get_coordinate(dim);
                         assert(coord >= (&aabb.minX)[dim] && coord <= (&aabb.maxX)[dim]);
                         assert(v_mbrs[aabb_idx].covers(p));
                       }
                     }
                   });
#endif
  return std::move(aabbs);
}

template <typename POINT_T, typename INDEX_T>
void RefineExactPoints(rmm::cuda_stream_view stream, ArrayView<POINT_T> build_points,
                       ArrayView<POINT_T> probe_points, ArrayView<INDEX_T> prefix_sum,
                       ArrayView<INDEX_T> reordered_indices, ArrayView<INDEX_T> rect_ids,
                       ArrayView<INDEX_T> point_ids, Queue<INDEX_T>& build_indices,
                       ArrayView<INDEX_T> probe_indices) {
  auto d_queue = build_indices.DeviceObject();

  LaunchKernel(stream, [=] __device__() mutable {
    auto lane_id = threadIdx.x % 32;
    auto global_warp_id = TID_1D / 32;
    auto n_warps = TOTAL_THREADS_1D / 32;

    for (uint32_t i = global_warp_id; i < rect_ids.size(); i += n_warps) {
      auto rect_id = rect_ids[i];
      auto point_id = point_ids[i];
      auto build_point_begin = prefix_sum[rect_id];
      auto build_point_end = prefix_sum[rect_id + 1];

      for (uint32_t j = lane_id + build_point_begin; j < build_point_end;
           j += WARP_SIZE) {
        auto build_point_id = reordered_indices[j];
        const auto& build_point = build_points[build_point_id];
        const auto& probe_point = probe_points[point_id];
        if (build_point == probe_point) {
          auto tail = d_queue.Append(build_point_id);
          probe_indices[tail] = point_id;
        }
      }
    }
  });
}
}  // namespace detail

template <typename SCALAR_T, int N_DIM>
RTSpatialIndex<SCALAR_T, N_DIM>::RTSpatialIndex(const RTSpatialIndexConfig& config)
    : config_(config),
      stream_pool_(std::make_unique<rmm::cuda_stream_pool>(config_.concurrency)),
      indexing_points_(false),
      handle_(0) {}

template <typename SCALAR_T, int N_DIM>
void RTSpatialIndex<SCALAR_T, N_DIM>::Clear() {
  GPUSPATIAL_LOG_INFO("RTSpatialIndex %p (Free %zu MB), Clear", this,
                      rmm::available_device_memory().first / 1024 / 1024);
  // ReRT-Mux: a stream of the index's or refiner's own, not CUDA's default stream.  Work on the default stream
  // waits for the work of every other stream of the process, and theirs waits for it: with several queries in
  // the process each such call stopped all of them.
  auto stream = rert_stream();
#ifdef GPUSPATIAL_PROFILING
  push_build_ms_ = 0.0;
  finish_building_ms_ = 0.0;
#endif
  bvh_buffer_.resize(0, stream);
  bvh_buffer_.shrink_to_fit(stream);
  rects_.resize(0, stream);
  rects_.shrink_to_fit(stream);
  rert_sm_.reset();  // ReRT-Mux: RERT_SM_TRAVERSAL
  points_.resize(0, stream);
  points_.shrink_to_fit(stream);
  stream.sync();
}

template <typename SCALAR_T, int N_DIM>
void RTSpatialIndex<SCALAR_T, N_DIM>::PushBuild(const box_t* rects, uint32_t n_rects) {
  rert::LaunchGate::OrdinaryScope rert_gate;  // ReRT-Mux: RERT_LAUNCH_GATE
  GPUSPATIAL_LOG_INFO("RTSpatialIndex %p (Free %zu MB), PushBuild, Rectangles %zu", this,
                      rmm::available_device_memory().first / 1024 / 1024, n_rects);
  if (n_rects == 0) return;
  // ReRT-Mux: stage marker for the end-to-end time breakdown (NVTX range, a no-op without GPUSPATIAL_MARKERS or GPUSPATIAL_PROFILING)
  Instrument::Range rert_range("rert:build_index");
  RertMemoryLedgerScope rert_ledger("index.push_build", n_rects);  // ReRT-Mux: a = build boxes
  rert::CoreDispatch::Section rert_section("index.push_build", rert_join_, n_rects);  // ReRT-Mux
  auto stream = rert_stream();  // ReRT-Mux: not the default stream, see Clear
  auto prev_size = rects_.size();

#ifdef GPUSPATIAL_PROFILING
  Stopwatch sw(true);
#endif
  rects_.resize(rects_.size() + n_rects, stream);
  CUDA_CHECK(cudaMemcpyAsync(rects_.data() + prev_size, rects, sizeof(box_t) * n_rects,
                             cudaMemcpyHostToDevice, stream.get()));
  stream.sync();  // ReRT-Mux: the next call may be on another stream
#ifdef GPUSPATIAL_PROFILING
  stream.sync();
  push_build_ms_ += sw.stop();
#endif
}

template <typename SCALAR_T, int N_DIM>
void RTSpatialIndex<SCALAR_T, N_DIM>::FinishBuilding() {
  rert::LaunchGate::OrdinaryScope rert_gate;  // ReRT-Mux: RERT_LAUNCH_GATE
  // ReRT-Mux: stage marker for the end-to-end time breakdown (NVTX range, a no-op without GPUSPATIAL_MARKERS or GPUSPATIAL_PROFILING)
  Instrument::Range rert_range("rert:build_index");
  RertMemoryLedgerScope rert_ledger("index.finish_building");  // ReRT-Mux
  rert::CoreDispatch::Section rert_section("index.finish_building", rert_join_);  // ReRT-Mux
  auto stream = rert_stream();  // ReRT-Mux: not the default stream, see Clear
#ifdef GPUSPATIAL_PROFILING
  Stopwatch sw(true);
#endif
  indexing_points_ =
      thrust::all_of(rmm::exec_policy_nosync(stream), rects_.begin(), rects_.end(),
                     [] __device__(const box_t& box) -> bool {
                       bool is_point = true;
                       for (int dim = 0; dim < n_dim; dim++) {
                         is_point &= box.get_min(dim) == box.get_max(dim);
                       }
                       return is_point;
                     });

  rmm::device_uvector<OptixAabb> aabbs{0, stream};
  if (indexing_points_) {
    points_.resize(rects_.size(), stream);
    thrust::transform(
        rmm::exec_policy_nosync(stream), rects_.begin(), rects_.end(), points_.begin(),
        [] __device__(const box_t& box) -> point_t { return box.get_min(); });
    aabbs = std::move(detail::ComputeAABBs(stream, points_, point_ranges_,
                                           reordered_point_indices_,
                                           config_.n_points_per_aabb, rects_));
  } else {
    aabbs = std::move(detail::ComputeAABBs(stream, ArrayView<box_t>(rects_)));
  }

  {
    rert::CoreDispatch::Phase rert_phase("filter_build", aabbs.size(), false);  // ReRT-Mux
    rert::OptixHomeScope rert_home;  // ReRT-Mux: RERT_OPTIX_CONTEXTS, every context copies this BVH
    handle_ = rert_engine()->BuildAccelCustom(stream.get(), ArrayView<OptixAabb>(aabbs),
                                                  bvh_buffer_, config_.prefer_fast_build,
                                                  config_.compact);
    rert_engine()->RertForgetHandle(handle_);
  }
  stream.sync();
  // ReRT-Mux: RERT_SM_TRAVERSAL, the same boxes as a BVH for the SMs (of an index over points: the boxes of
  // its groups of points, which ComputeAABBs left in rects_)
  if (rert::CoreDispatch::Get().enabled(rert::CoreDispatch::kFilter) && rects_.size() > 0) {
    rert::CoreDispatch::Phase rert_phase("filter_build", rects_.size(), true);
    rert_sm_ = std::make_shared<rert::SmIndex>();
    rert::SmBuild(*rert_sm_, stream, ArrayView<box_t>(rects_));
  }
  GPUSPATIAL_LOG_INFO(
      "RTSpatialIndex %p (Free %zu MB), FinishBuilding Index on %s, Total geoms: %zu",
      this, rmm::available_device_memory().first / 1024 / 1024,
      indexing_points_ ? "Points" : "Rectangles", numGeometries());
#ifdef GPUSPATIAL_PROFILING
  finish_building_ms_ = sw.stop();
  GPUSPATIAL_LOG_INFO(
      "RTSpatialIndex %p (Free %zu MB), Profiling Results. PushBuild: %.2lf ms, FinishBuilding: %.2f ms",
      this, rmm::available_device_memory().first / 1024 / 1024, push_build_ms_,
      finish_building_ms_);
#endif
}

// ReRT-Mux: the query points RertProbePointWkb decoded on the device, for the Probe it
// calls on the same thread (a rmm::device_uvector<point_t>*); null in every other Probe
static thread_local void* rert_probe_points = nullptr;

template <typename SCALAR_T, int N_DIM>
bool RTSpatialIndex<SCALAR_T, N_DIM>::RertProbePointWkb(
    const uint8_t* const* runs, const uint32_t* run_points, uint32_t n_runs,
    std::vector<uint32_t>* build_indices, std::vector<uint32_t>* probe_indices) {
  rert::LaunchGate::OrdinaryScope rert_gate;  // ReRT-Mux: RERT_LAUNCH_GATE
  auto stream = rert_stream();
  rmm::device_uvector<point_t> points{0, stream};
  {
    Instrument::Range rert_range("rert:decode_point_wkb");
    RertMemoryLedgerScope rert_ledger("index.decode_point_wkb", n_runs);
    rert::CoreDispatch::Section rert_section("index.decode_point_wkb", rert_join_, n_runs);
    if (!RertDecodePointWkb<SCALAR_T, N_DIM>(stream, runs, run_points, n_runs, points)) {
      return false;
    }
  }
  struct Handoff {
    explicit Handoff(void* p) { rert_probe_points = p; }
    ~Handoff() { rert_probe_points = nullptr; }
  } handoff(&points);
  Probe(nullptr, points.size(), build_indices, probe_indices);
  return true;
}

// ReRT-Mux: RERT_POINTS_ONE_PASS (index/rert_point_staging.hpp)
template <typename SCALAR_T, int N_DIM>
bool RTSpatialIndex<SCALAR_T, N_DIM>::RertProbePointViews(
    const uint8_t* views, uint32_t n_views, const uint8_t* const* buffers,
    const uint64_t* buffer_bytes, uint32_t n_buffers,
    std::vector<uint32_t>* build_indices, std::vector<uint32_t>* probe_indices) {
  if constexpr (N_DIM != 2) {
    return false;
  } else {
    static_assert(sizeof(point_t) == 2 * sizeof(SCALAR_T), "a point is its two coordinates");
    rert::LaunchGate::OrdinaryScope rert_gate;  // RERT_LAUNCH_GATE
    rmm::cuda_stream_view stream = rert_stream();
    rmm::device_uvector<point_t> points{0, stream};
    {
      Instrument::Range rert_range("rert:decode_point_wkb");
      RertMemoryLedgerScope rert_ledger("index.decode_point_wkb", 1);
      rert::CoreDispatch::Section rert_section("index.decode_point_wkb", rert_join_, 1);
      rert::PointStaging::Lease staging(size_t{n_views} * sizeof(point_t));
      if (!rert::GatherPointViews<SCALAR_T>(views, n_views, buffers, buffer_bytes, n_buffers,
                                            static_cast<SCALAR_T*>(staging.data()))) {
        return false;
      }
      points.resize(n_views, stream);
      CUDA_CHECK(cudaMemcpyAsync(points.data(), staging.data(), size_t{n_views} * sizeof(point_t),
                                 cudaMemcpyHostToDevice, stream.value()));
      // the points are on the device before the block goes back and before Probe, which may use another stream
      stream.synchronize();
    }
    struct Handoff {
      explicit Handoff(void* p) { rert_probe_points = p; }
      ~Handoff() { rert_probe_points = nullptr; }
    } handoff(&points);
    Probe(nullptr, points.size(), build_indices, probe_indices);
    return true;
  }
}

template <typename SCALAR_T, int N_DIM>
void RTSpatialIndex<SCALAR_T, N_DIM>::Probe(const box_t* rects, uint32_t n_rects,
                                            std::vector<uint32_t>* build_indices,
                                            std::vector<uint32_t>* probe_indices) {
  // Formulating point and box queries into ray tracing queries:
  // Reference: "Geng L, Lee R, Zhang X. LibRTS: A Spatial Indexing Library by Ray
  // Tracing. InProceedings of the 30th ACM SIGPLAN Annual Symposium on Principles and
  // Practice of Parallel Programming 2025"
  if (n_rects == 0) return;
  rert::LaunchGate::OrdinaryScope rert_gate;  // ReRT-Mux: RERT_LAUNCH_GATE
  // ReRT-Mux: stage marker for the end-to-end time breakdown (NVTX range, a no-op without GPUSPATIAL_MARKERS or GPUSPATIAL_PROFILING)
  Instrument::Range rert_range("rert:filter");
  RertMemoryLedgerScope rert_ledger("index.probe", n_rects);  // ReRT-Mux: a = probe boxes
  rert::CoreDispatch::Section rert_section("index.probe", rert_join_, n_rects);  // ReRT-Mux
#ifdef GPUSPATIAL_PROFILING
  Stopwatch sw(true);
#endif
  SpatialIndexContext ctx;
  auto stream = rert_stream();
  // ReRT-Mux: RERT_SM_GROUPS, a probe whose filter runs on the SMs issues everything on a stream of its group
  rert::SmGroups::Call rert_call(n_rects, rert_sm_ != nullptr &&
                                              rert::CoreDispatch::Get().enabled(rert::CoreDispatch::kFilter));
  if (rert_call.on()) stream = decltype(stream)(rert_call.stream());
  // Bug fix (upstream-bugfix-probe-on-default-stream): the context's stream was never set, so the launch, its
  // parameters, the result queue and the point refinement of every probe were issued on CUDA's default stream,
  // which waits for every other stream of the process and makes them wait.
  ctx.stream = stream;
  // ReRT-Mux: query points already on the device (RertProbePointWkb): no rectangles
  auto* rert_points = static_cast<rmm::device_uvector<point_t>*>(rert_probe_points);
  rmm::device_uvector<box_t> d_rects(rert_points != nullptr ? 0 : n_rects, stream);
  rmm::device_uvector<point_t> d_points{0, stream};

  CUDA_CHECK(cudaMemcpyAsync(d_rects.data(), rects, sizeof(box_t) * d_rects.size(),
                             cudaMemcpyHostToDevice, stream.get()));

  bool probe_points =
      thrust::all_of(rmm::exec_policy_nosync(stream), d_rects.begin(), d_rects.end(),
                     [] __device__(const box_t& box) -> bool {
                       bool is_point = true;
                       for (int dim = 0; dim < n_dim; dim++) {
                         is_point &= box.get_min(dim) == box.get_max(dim);
                       }
                       return is_point;
                     });

  // ReRT-Mux: RERT_SM_TRAVERSAL, the RT cores or the SMs for this filter
  std::optional<rert::CoreDispatch::Ticket> rert_ticket;
  if (rert::CoreDispatch::Get().enabled()) {
    rert_ticket.emplace(rert_points != nullptr ? rert_points->size() : n_rects,
                        rert::CoreDispatch::kFilter, rert_sm_ != nullptr);
    ctx.rert_sm = rert_ticket->sm();
  }
  if (probe_points) {
    d_points.resize(d_rects.size(), stream);
    thrust::transform(
        rmm::exec_policy_nosync(stream), d_rects.begin(), d_rects.end(), d_points.begin(),
        [] __device__(const box_t& box) -> point_t { return box.get_min(); });
    d_rects.resize(0, stream);
    d_rects.shrink_to_fit(stream);
    if (rert_points != nullptr) {  // ReRT-Mux
      d_points = std::move(*rert_points);
    }
  } else if (ctx.rert_sm && indexing_points_ && rert_sm_ != nullptr &&
             n_rects <= rert::kSmPointIndexMostBoxes && rert::SmBoxesWalkPointIndex()) {
    // ReRT-Mux: RERT_BOXES_WALK_POINT_INDEX, the probe boxes walk the index's own tree (index/rert_sm_index.cuh)
    ctx.rert_boxes_walk = true;
  } else if (ctx.rert_sm && indexing_points_) {
    // ReRT-Mux: RERT_SM_TRAVERSAL, the indexed points are cast at the probe boxes: a BVH for the SMs over them
    rert::CoreDispatch::Phase rert_phase("filter_build", n_rects, true);
    ctx.rert_probe_sm = std::make_shared<rert::SmIndex>();
    rert::SmBuild(*ctx.rert_probe_sm, stream, ArrayView<box_t>(d_rects));
  } else if (!ctx.rert_sm) {  // ReRT-Mux: RERT_SM_TRAVERSAL, the SMs need no BVH over the probe boxes
    // Build a BVH over the MBRs of the stream geometries
    rmm::device_uvector<OptixAabb> aabbs(n_rects, stream);
    thrust::transform(
        rmm::exec_policy_nosync(stream), d_rects.begin(), d_rects.end(), aabbs.begin(),
        [] __device__(const box_t& mbr) -> OptixAabb { return mbr.ToOptixAabb(); });
    rert::CoreDispatch::Phase rert_phase("filter_build", n_rects, false);  // ReRT-Mux
    ctx.handle = rert_engine()->BuildAccelCustom(
        stream.get(), ArrayView<OptixAabb>(aabbs), ctx.bvh_buffer,
        config_.prefer_fast_build, config_.compact);
  }
#ifdef GPUSPATIAL_PROFILING
  ctx.stream.synchronize();
  ctx.prepare_ms = sw.stop();
#endif
  ctx.counter = std::make_unique<rmm::device_scalar<uint32_t>>(stream);
  ctx.counter->set_value_to_zero_async(stream);

  bool swap_ids = false;

  auto query = [&](bool counting) {
    if (indexing_points_) {
      if (probe_points) {
        handleBuildPoint(ctx, ArrayView<point_t>(d_points), counting);
      } else {
        handleBuildPoint(ctx, ArrayView<box_t>(d_rects), counting);
        swap_ids = true;
      }
    } else {
      if (probe_points) {
        handleBuildBox(ctx, ArrayView<point_t>(d_points), counting);
      } else {
        handleBuildBox(ctx, ArrayView<box_t>(d_rects), counting);
      }
    }
  };

  // ReRT-Mux: RERT_SM_TRAVERSAL_LOG, the two passes as two phases
  const size_t rert_rays = rert_points != nullptr ? d_points.size() : n_rects;
  std::optional<rert::CoreDispatch::Phase> rert_phase;
  rert_phase.emplace("filter_walk", rert_rays, ctx.rert_sm);
  // first pass: counting
  query(true /* counting */);

  auto cap = ctx.counter->value(stream);
  rert_phase.reset();  // ReRT-Mux
  // ReRT-Mux: RERT_BOXES_WALK_POINT_INDEX, a probe box covers too much of the index for one device thread: the
  // indexed points are cast at the probe boxes after all
  if (ctx.rert_boxes_walk && (cap & rert::kSmPointIndexOver) != 0) {
    ctx.rert_boxes_walk = false;
    {
      rert::CoreDispatch::Phase rert_build("filter_build", n_rects, true);
      ctx.rert_probe_sm = std::make_shared<rert::SmIndex>();
      rert::SmBuild(*ctx.rert_probe_sm, stream, ArrayView<box_t>(d_rects));
    }
    ctx.counter->set_value_to_zero_async(stream);
    rert_phase.emplace("filter_walk", rert_rays, ctx.rert_sm);
    query(true /* counting */);
    cap = ctx.counter->value(stream);
    rert_phase.reset();
  }
  if (cap == 0) {
    return;
  }
  allocateResultBuffer(ctx, cap);
  rert_phase.emplace("filter_walk", rert_rays, ctx.rert_sm);  // ReRT-Mux
  // second pass: retrieve results
  query(false /* counting */);

  auto result_size = ctx.build_indices.size(stream);
  rert_phase.reset();  // ReRT-Mux
  ArrayView<index_t> v_build_indices(ctx.build_indices.data(), result_size);
  ArrayView<index_t> v_probe_indices(ctx.probe_indices.data(), result_size);

  if (swap_ids) {
    // IMPORTANT: In this case, the BVH is built on probe side and points are
    // cast on the build side, so the result pairs are (probe_id, build_id) instead of
    // (build_id, probe_id). We need to swap the output buffers to correct this.
    std::swap(v_build_indices, v_probe_indices);
  }

#ifdef GPUSPATIAL_PROFILING
  sw.start();
#endif
  build_indices->resize(result_size);
  CUDA_CHECK(cudaMemcpyAsync(build_indices->data(), v_build_indices.data(),
                             sizeof(index_t) * result_size, cudaMemcpyDeviceToHost,
                             stream.get()));

  probe_indices->resize(result_size);
  CUDA_CHECK(cudaMemcpyAsync(probe_indices->data(), v_probe_indices.data(),
                             sizeof(index_t) * result_size, cudaMemcpyDeviceToHost,
                             stream.get()));
  stream.sync();

  GPUSPATIAL_LOG_INFO(
      "RTSpatialIndex %p (Free %zu MB), Probe %s, Size: %zu, Results: %zu", this,
      rmm::available_device_memory().first / 1024 / 1024,
      probe_points ? "Points" : "Rectangles",
      probe_points ? d_points.size() : d_rects.size(), build_indices->size());

#ifdef GPUSPATIAL_PROFILING
  sw.stop();
  ctx.copy_res_ms = sw.ms();
  GPUSPATIAL_LOG_INFO(
      "RTSpatialIndex %p (Free %zu MB), Profiling Results. Alloc: %.2lf ms, Prepare: %.2lf ms, RT: %.2f ms, Copy res: %.2lf ms",
      this, rmm::available_device_memory().first / 1024 / 1024, ctx.alloc_ms,
      ctx.prepare_ms, ctx.rt_ms, ctx.copy_res_ms);
#endif
}

template <typename SCALAR_T, int N_DIM>
void RTSpatialIndex<SCALAR_T, N_DIM>::handleBuildPoint(SpatialIndexContext& ctx,
                                                       ArrayView<point_t> points,
                                                       bool counting) const {
  using launch_params_t = detail::LaunchParamsPointQuery<point_t>;

  ctx.shader_id = GetPointQueryShaderId<point_t>();
  ctx.launch_params_buffer.resize(sizeof(launch_params_t), ctx.stream);
  ctx.h_launch_params_buffer.resize(sizeof(launch_params_t));
  auto& launch_params =
      *reinterpret_cast<launch_params_t*>(ctx.h_launch_params_buffer.data());

  launch_params.rects = ArrayView<box_t>(rects_);
  launch_params.points = points;
  if (!ctx.rert_sm)  // ReRT-Mux: RERT_SM_TRAVERSAL, the SMs need no handle
  launch_params.handle =
      rert_engine()->RertHandleInSlot(handle_, bvh_buffer_);  // ReRT-Mux: RERT_OPTIX_CONTEXTS

  uint32_t dim_x = std::min(OPTIX_MAX_RAYS, points.size());

  if (counting) {
    launch_params.count = ctx.counter->data();

    CUDA_CHECK(cudaMemcpyAsync(ctx.launch_params_buffer.data(), &launch_params,
                               sizeof(launch_params_t), cudaMemcpyHostToDevice,
                               ctx.stream));

    if (ctx.rert_sm) {  // ReRT-Mux: RERT_SM_TRAVERSAL, the groups whose box covers a probe point
      rert::SmPointQuery(*rert_sm_, ctx.stream, ArrayView<box_t>(rects_), points,
                         ctx.counter->data(), QueueView<index_t>(), ArrayView<index_t>());
    } else
    filter(ctx, dim_x);
  } else {
    auto cap = ctx.build_indices.capacity();
    Queue<index_t> rect_ids;
    rmm::device_uvector<index_t> point_ids(cap, ctx.stream);

    rect_ids.Init(ctx.stream, cap);

    launch_params.count = nullptr;
    launch_params.rect_ids = rect_ids.DeviceObject();
    launch_params.point_ids = ArrayView<index_t>(point_ids);

    CUDA_CHECK(cudaMemcpyAsync(ctx.launch_params_buffer.data(), &launch_params,
                               sizeof(launch_params_t), cudaMemcpyHostToDevice,
                               ctx.stream));

    if (ctx.rert_sm) {  // ReRT-Mux: RERT_SM_TRAVERSAL
      rert::SmPointQuery(*rert_sm_, ctx.stream, ArrayView<box_t>(rects_), points, nullptr,
                         rect_ids.DeviceObject(), ArrayView<index_t>(point_ids));
    } else
    filter(ctx, dim_x);

    detail::RefineExactPoints<point_t, index_t>(
        ctx.stream, ArrayView<point_t>(points_), points,
        ArrayView<index_t>(point_ranges_), ArrayView<index_t>(reordered_point_indices_),
        ArrayView<index_t>(rect_ids.data(), rect_ids.size(ctx.stream)),
        ArrayView<index_t>(point_ids), ctx.build_indices,
        ArrayView<index_t>(ctx.probe_indices));
  }
}

template <typename SCALAR_T, int N_DIM>
void RTSpatialIndex<SCALAR_T, N_DIM>::handleBuildPoint(SpatialIndexContext& ctx,
                                                       ArrayView<box_t> rects,
                                                       bool counting) const {
  if (ctx.rert_sm && ctx.rert_boxes_walk) {  // ReRT-Mux: RERT_BOXES_WALK_POINT_INDEX
    rert::SmPointIndexBoxQuery(
        *rert_sm_, ctx.stream, ArrayView<box_t>(rects_), ArrayView<index_t>(point_ranges_),
        ArrayView<index_t>(reordered_point_indices_), ArrayView<point_t>(points_), rects,
        counting ? ctx.counter->data() : nullptr,
        counting ? QueueView<index_t>() : ctx.build_indices.DeviceObject(),
        counting ? ArrayView<index_t>()
                 : ArrayView<index_t>(ctx.probe_indices.data(), ctx.probe_indices.size()));
    return;
  }
  if (ctx.rert_sm) {  // ReRT-Mux: RERT_SM_TRAVERSAL, the probe boxes that cover an indexed point
    rert::SmPointQuery(
        *ctx.rert_probe_sm, ctx.stream, rects, ArrayView<point_t>(points_),
        counting ? ctx.counter->data() : nullptr,
        counting ? QueueView<index_t>() : ctx.build_indices.DeviceObject(),
        counting ? ArrayView<index_t>()
                 : ArrayView<index_t>(ctx.probe_indices.data(), ctx.probe_indices.size()));
    return;
  }
  using launch_params_t = detail::LaunchParamsPointQuery<point_t>;

  ctx.shader_id = GetPointQueryShaderId<point_t>();
  ctx.launch_params_buffer.resize(sizeof(launch_params_t), ctx.stream);
  ctx.h_launch_params_buffer.resize(sizeof(launch_params_t));
  auto& launch_params =
      *reinterpret_cast<launch_params_t*>(ctx.h_launch_params_buffer.data());

  launch_params.rects = rects;
  launch_params.points = ArrayView<point_t>(points_);
  launch_params.handle = ctx.handle;
  if (counting) {
    launch_params.count = ctx.counter->data();
  } else {
    launch_params.count = nullptr;
    launch_params.rect_ids = ctx.build_indices.DeviceObject();
    launch_params.point_ids = ArrayView<index_t>(ctx.probe_indices);
  }

  CUDA_CHECK(cudaMemcpyAsync(ctx.launch_params_buffer.data(), &launch_params,
                             sizeof(launch_params_t), cudaMemcpyHostToDevice,
                             ctx.stream));

  uint32_t dim_x = std::min(OPTIX_MAX_RAYS, points_.size());

  filter(ctx, dim_x);
}

template <typename SCALAR_T, int N_DIM>
void RTSpatialIndex<SCALAR_T, N_DIM>::handleBuildBox(SpatialIndexContext& ctx,
                                                     ArrayView<point_t> points,
                                                     bool counting) const {
  if (ctx.rert_sm) {  // ReRT-Mux: RERT_SM_TRAVERSAL
    rert::SmPointQuery(
        *rert_sm_, ctx.stream, ArrayView<box_t>(rects_), points,
        counting ? ctx.counter->data() : nullptr,
        counting ? QueueView<index_t>() : ctx.build_indices.DeviceObject(),
        counting ? ArrayView<index_t>()
                 : ArrayView<index_t>(ctx.probe_indices.data(), ctx.probe_indices.size()));
    return;
  }
  using launch_params_t = detail::LaunchParamsPointQuery<point_t>;

  ctx.shader_id = GetPointQueryShaderId<point_t>();
  ctx.launch_params_buffer.resize(sizeof(launch_params_t), ctx.stream);
  ctx.h_launch_params_buffer.resize(sizeof(launch_params_t));
  auto& launch_params =
      *reinterpret_cast<launch_params_t*>(ctx.h_launch_params_buffer.data());

  launch_params.rects = ArrayView<box_t>(rects_);
  launch_params.points = points;
  launch_params.handle =
      rert_engine()->RertHandleInSlot(handle_, bvh_buffer_);  // ReRT-Mux: RERT_OPTIX_CONTEXTS
  if (counting) {
    launch_params.count = ctx.counter->data();
  } else {
    launch_params.count = nullptr;
    launch_params.rect_ids = ctx.build_indices.DeviceObject();
    launch_params.point_ids =
        ArrayView<index_t>(ctx.probe_indices.data(), ctx.probe_indices.size());
  }

  CUDA_CHECK(cudaMemcpyAsync(ctx.launch_params_buffer.data(), &launch_params,
                             sizeof(launch_params_t), cudaMemcpyHostToDevice,
                             ctx.stream));

  uint32_t dim_x = std::min(OPTIX_MAX_RAYS, points.size());

  filter(ctx, dim_x);
}

template <typename SCALAR_T, int N_DIM>
void RTSpatialIndex<SCALAR_T, N_DIM>::handleBuildBox(SpatialIndexContext& ctx,
                                                     ArrayView<box_t> rects,
                                                     bool counting) const {
  if (ctx.rert_sm) {  // ReRT-Mux: RERT_SM_TRAVERSAL
    rert::SmBoxQuery(
        *rert_sm_, ctx.stream, ArrayView<box_t>(rects_), rects,
        counting ? ctx.counter->data() : nullptr,
        counting ? QueueView<index_t>() : ctx.build_indices.DeviceObject(),
        counting ? ArrayView<index_t>()
                 : ArrayView<index_t>(ctx.probe_indices.data(), ctx.probe_indices.size()));
    return;
  }
  // forward cast: cast rays from stream geometries with the BVH of build geometries
  {
    auto dim_x = std::min(OPTIX_MAX_RAYS, rects.size());

    prepareLaunchParamsBoxQuery(ctx, rects, true /* forward */, counting);
    filter(ctx, dim_x);
  }
  // backward cast: cast rays from the build geometries with the BVH of stream geometries
  {
    auto dim_x = std::min(OPTIX_MAX_RAYS, rects_.size());

    prepareLaunchParamsBoxQuery(ctx, rects, false /* forward */, counting);
    filter(ctx, dim_x);
  }
}

template <typename SCALAR_T, int N_DIM>
void RTSpatialIndex<SCALAR_T, N_DIM>::allocateResultBuffer(SpatialIndexContext& ctx,
                                                           uint32_t capacity) const {
#ifdef GPUSPATIAL_PROFILING
  Stopwatch sw(true);
#endif
  GPUSPATIAL_LOG_INFO(
      "RTSpatialIndex %p (Free %zu MB), Allocate result buffer, memory consumption %zu MB, capacity %u",
      this, rmm::available_device_memory().first / 1024 / 1024,
      (uint64_t)capacity * 2 * sizeof(index_t) / 1024 / 1024, capacity);

  ctx.build_indices.Init(ctx.stream, capacity);
  ctx.probe_indices.resize(capacity, ctx.stream);
#ifdef GPUSPATIAL_PROFILING
  ctx.stream.synchronize();
  ctx.alloc_ms += sw.stop();
#endif
}

template <typename SCALAR_T, int N_DIM>
void RTSpatialIndex<SCALAR_T, N_DIM>::prepareLaunchParamsBoxQuery(
    SpatialIndexContext& ctx, ArrayView<box_t> probe_rects, bool forward,
    bool counting) const {
  using launch_params_t = detail::LaunchParamsBoxQuery<point_t>;
  ctx.launch_params_buffer.resize(sizeof(launch_params_t), ctx.stream);
  ctx.h_launch_params_buffer.resize(sizeof(launch_params_t));
  auto& launch_params =
      *reinterpret_cast<launch_params_t*>(ctx.h_launch_params_buffer.data());

  launch_params.rects1 = ArrayView<box_t>(rects_);
  launch_params.rects2 = probe_rects;

  if (forward) {
    launch_params.handle =
      rert_engine()->RertHandleInSlot(handle_, bvh_buffer_);  // ReRT-Mux: RERT_OPTIX_CONTEXTS
    ctx.shader_id = GetBoxQueryForwardShaderId<point_t>();
  } else {
    launch_params.handle = ctx.handle;
    ctx.shader_id = GetBoxQueryBackwardShaderId<point_t>();
  }

  if (counting) {
    launch_params.count = ctx.counter->data();
  } else {
    launch_params.count = nullptr;
    launch_params.rect1_ids = ctx.build_indices.DeviceObject();
    launch_params.rect2_ids = ArrayView<index_t>(ctx.probe_indices);
  }

  CUDA_CHECK(cudaMemcpyAsync(ctx.launch_params_buffer.data(), &launch_params,
                             sizeof(launch_params_t), cudaMemcpyHostToDevice,
                             ctx.stream));
}

template <typename SCALAR_T, int N_DIM>
void RTSpatialIndex<SCALAR_T, N_DIM>::filter(SpatialIndexContext& ctx,
                                             uint32_t dim_x) const {
#ifdef GPUSPATIAL_PROFILING
  Stopwatch sw(true);
#endif
  if (dim_x > 0) {
    rert_engine()->Render(ctx.stream, ctx.shader_id, dim3{dim_x, 1, 1},
                              ArrayView<char>((char*)ctx.launch_params_buffer.data(),
                                              ctx.launch_params_buffer.size()));
  }
#ifdef GPUSPATIAL_PROFILING
  ctx.stream.synchronize();
  ctx.rt_ms += sw.stop();
#endif
}

template <typename SCALAR_T, int N_DIM>
std::unique_ptr<SpatialIndex<SCALAR_T, N_DIM>> CreateRTSpatialIndex(
    const RTSpatialIndexConfig& config) {
  auto index = std::make_unique<RTSpatialIndex<SCALAR_T, N_DIM>>(config);
  GPUSPATIAL_LOG_INFO(
      "Create RTSpatialIndex %p, fast_build = %d, compact = %d, concurrency = %d",
      index.get(), config.prefer_fast_build, config.compact, config.concurrency);
  return std::move(index);
}

template std::unique_ptr<SpatialIndex<float, 2>> CreateRTSpatialIndex(
    const RTSpatialIndexConfig& config);
template std::unique_ptr<SpatialIndex<float, 3>> CreateRTSpatialIndex(
    const RTSpatialIndexConfig& config);
template std::unique_ptr<SpatialIndex<double, 2>> CreateRTSpatialIndex(
    const RTSpatialIndexConfig& config);
template std::unique_ptr<SpatialIndex<double, 3>> CreateRTSpatialIndex(
    const RTSpatialIndexConfig& config);
}  // namespace gpuspatial
