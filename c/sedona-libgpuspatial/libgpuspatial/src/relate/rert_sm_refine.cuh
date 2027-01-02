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
// ReRT-Mux: RERT_SM_TRAVERSAL (rt/rert_core_dispatch.hpp), the refinement on the SMs.
//
// The four refinement launches of relate_rt.cu as ordinary CUDA kernels.  Each walks a cuBQL binary BVH over
// the boxes the OptiX BVH of that launch is built over (relate_bvh.cu hands them to rert::SmBuildBoxes) and
// writes the same intersection matrices:
//   point x polygon             rt/shaders/polygon_point_query.cu
//   point x multi-polygon       rt/shaders/multipolygon_point_query.cu
//   polygon x polygon           rt/shaders/polygon_polygon_query.cu
//   polygon x multi-polygon     rt/shaders/multipolygon_polygon_query.cu
// A kernel is the launch's ray generation program with every optixTrace replaced by a walk, and the walk's
// callback is the launch's intersection program.  The shaders cast two kinds of ray:
//   a point-in-polygon ray: from the point along +x, of fixed length, counting the edges it crosses.  It is
//     axis-aligned, so the walk is a box query with the flat box the ray sweeps (rert::SmForEachLeaf).
//   a segment ray: an edge of the probe polygon, from one end to the other, collecting where the other
//     polygon's edges meet it.  The walk is a ray query of fixed length (rert::SmForEachPrim), as the LSI
//     program of RT-Benchmarks does it.
// Neither ray is ever shortened: every box a ray enters reaches the callback once, and the callback does the
// exact test in double precision.  The code shared with the shaders (rt/shaders/polygon_polygon_relate_common.cuh)
// is used as it is; only what reads and writes a ray's payload is written again here.
//
// Included by relate_rt.cu.
#ifndef SHADER_POINT_DOUBLE_2D
#define SHADER_POINT_DOUBLE_2D  // ShaderPointType, as the shaders are compiled for RelateEngine<Point<double, 2>>
#endif
#include "gpuspatial/geom/ray_crossing_counter.hpp"
#include "gpuspatial/index/rert_sm_bvh.hpp"
#include "gpuspatial/index/rert_sm_query.cuh"
#include "gpuspatial/relate/intersection_matrix.hpp"
#include "gpuspatial/relate/relate.hpp"
#include "gpuspatial/rt/launch_parameters.cuh"
#include "gpuspatial/rt/rert_core_dispatch.hpp"
#include "gpuspatial/rt/rert_sm_groups.hpp"
#include "gpuspatial/rt/rert_sm_group_allocator.hpp"
#include "gpuspatial/utils/helpers.cuh"
#include "rt/shaders/polygon_polygon_relate_common.cuh"

#include "rmm/cuda_stream_view.hpp"
#include "rmm/exec_policy.hpp"

#include <thrust/binary_search.h>
#include <thrust/distance.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

#include <cuda.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <type_traits>
#include <vector>

namespace gpuspatial {
namespace detail {

// One refinement launch, or the kernel that replaces it: where it runs (rert::CoreDispatch), holding its slot
// until the device has finished it.  With RERT_SM_TRAVERSAL off it does nothing.
class RertSmRefineScope {
 public:
  RertSmRefineScope(const rmm::cuda_stream_view& stream, size_t pairs)
      : stream_(stream), pairs_(pairs), ticket_(pairs, rert::CoreDispatch::kRefine) {}
  ~RertSmRefineScope() {
    // the launch and the kernel are asynchronous: wait, then the ticket (destroyed next) gives the slot back
    if (rert::CoreDispatch::Get().enabled()) cudaStreamSynchronize(stream_.value());
  }
  RertSmRefineScope(const RertSmRefineScope&) = delete;
  RertSmRefineScope& operator=(const RertSmRefineScope&) = delete;
  bool sm() const { return ticket_.sm(); }
  // RERT_SM_TRAVERSAL_LOG: the launch or the kernel is issued between these two, as the phase refine_walk.
  // Neither waits for the device: the log must not change what the program does.
  void WalkBegins() {
    if (!rert::CoreDispatch::Get().logged()) return;
    walk_.emplace("refine_walk", pairs_, sm());
  }
  void WalkEnds() { walk_.reset(); }

 private:
  rmm::cuda_stream_view stream_;
  size_t pairs_;
  rert::CoreDispatch::Ticket ticket_;
  std::optional<rert::CoreDispatch::Phase> walk_;
};

// f(i) for every i < n: one thread per i, in blocks of kRertSmBlock threads (128 is what the kernels of
// RT-Benchmarks use; thrust::for_each would launch blocks of 256 threads with two i a thread, one after the
// other).
constexpr unsigned kRertSmBlock = 128;

template <typename F>
__global__ void RertSmForEachKernel(uint32_t n, F f) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) f(i);
}

// RERT_SM_GROUP_CAP (rt/rert_sm_group_allocator.hpp): f(i) for every i in [first, last), a part of a walk
template <typename F>
__global__ void RertSmForEachRangeKernel(uint32_t first, uint32_t last, F f) {
  const uint32_t i = first + blockIdx.x * blockDim.x + threadIdx.x;
  if (i < last) f(i);
}

template <typename F>
void RertSmForEach(const rmm::cuda_stream_view& stream, uint32_t n, F f) {
  if (n == 0) return;
  // RERT_SM_GROUP_CAP: the walk the calling thread is in has groups of SMs; a part of it on each
  if (rert::SmGroupWalk* walk = rert::SmGroupWalk::Current(); walk != nullptr && walk->on()) {
    walk->Launch(n, [&](cudaStream_t part, uint32_t first, uint32_t last) {
      RertSmForEachRangeKernel<<<(last - first + kRertSmBlock - 1) / kRertSmBlock, kRertSmBlock, 0, part>>>(
          first, last, f);
      CUDA_CHECK(cudaGetLastError());
    });
    return;
  }
  RertSmForEachKernel<<<(n + kRertSmBlock - 1) / kRertSmBlock, kRertSmBlock, 0, stream.value()>>>(n, f);
  CUDA_CHECK(cudaGetLastError());
}

// A trial.  RERT_SM_REFINE_PULL=<blocks per SM> (0 or unset: off): the point x multi-polygon walk does not give
// every pair a thread of its own.  It starts only as many blocks as that many per SM, and a thread takes the next
// pair that nobody has taken (a counter on the device) until none is left.  With a thread per pair, a warp's
// threads whose pairs are done wait for the warp's costliest pair, and a block's place on its SM is held until
// its costliest pair is done; here a thread that is done goes on with another pair.  The number also sets how
// many threads walk at once: an SM of an L4 holds 5 blocks of this kernel (86 registers a thread), so 5 and more
// is all it holds, and 1 to 4 is fewer.
inline unsigned RertSmRefinePull() {
  static const unsigned blocks_per_sm = [] {
    const char* value = std::getenv("RERT_SM_REFINE_PULL");
    return value == nullptr ? 0u : static_cast<unsigned>(std::max(0, std::atoi(value)));
  }();
  return blocks_per_sm;
}

template <typename F>
__global__ void RertSmPullKernel(uint32_t n, uint32_t* next, F f) {
  while (true) {
    const uint32_t i = atomicAdd(next, 1u);
    if (i >= n) return;
    f(i);
  }
}

// f(i) for every i < n, by threads that take the next i.  Waits for the device before it returns (the counter
// must outlive the kernel); the caller's RertSmRefineScope waits for the walk anyway.
template <typename F>
void RertSmForEachPulled(const rmm::cuda_stream_view& stream, uint32_t n, unsigned blocks_per_sm, F f) {
  if (n == 0) return;
  int device = 0, sms = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  const uint32_t blocks = std::min<uint32_t>((n + kRertSmBlock - 1) / kRertSmBlock,
                                             static_cast<uint32_t>(sms) * blocks_per_sm);
  rmm::device_uvector<uint32_t> next(1, stream);
  CUDA_CHECK(cudaMemsetAsync(next.data(), 0, sizeof(uint32_t), stream.value()));
  RertSmPullKernel<<<blocks, kRertSmBlock, 0, stream.value()>>>(n, next.data(), f);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamSynchronize(stream.value()));
}

// How many threads share a pair in the polygon x polygon and polygon x multi-polygon kernels.  The shaders'
// launch gives every pair shader_threads (THREADS_PER_PAIR, 32), of which a polygon of a few edges uses a few.
// On the SMs the unused threads still have to be started, and with many pairs the kernel is far more threads
// than the SMs hold at once (Q9 on an L4: 20,080 pairs, 642,560 threads, 89,088 at once; 4.7 ms, against
// 1.1 ms with 4 threads a pair).  So a pair gets the shaders' number of threads only as long as the SMs hold
// all the kernel's threads at once, and fewer, down to one, with more pairs.
// The SMs are those of the calling thread's context, asked at every launch: a context made from a green
// context has a part of the device's SMs, and a thread may change its context between launches.
// group_sms > 0: the kernel goes on a stream of a group of that many SMs (RERT_SM_GROUPS), whatever the thread's
// context is.
inline uint32_t RertSmThreadsPerPair(size_t pairs, uint32_t shader_threads, uint32_t group_sms = 0) {
  if (pairs == 0) return shader_threads;
  int device = 0, sms = 0, threads_per_sm = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaDeviceGetAttribute(&threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, device));
  CUcontext context = nullptr;
  CUdevResource resource{};
  if (group_sms > 0) {
    sms = static_cast<int>(group_sms);
  } else if (cuCtxGetCurrent(&context) == CUDA_SUCCESS && context != nullptr &&
      cuCtxGetDevResource(context, &resource, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS &&
      resource.sm.smCount > 0) {
    sms = static_cast<int>(resource.sm.smCount);
  } else {
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  }
  const size_t at_once = static_cast<size_t>(sms) * static_cast<size_t>(threads_per_sm);
  return static_cast<uint32_t>(std::min<size_t>(shader_threads, std::max<size_t>(1, at_once / pairs)));
}

// The point-in-polygon ray of the shaders, from (x, y) on plane z along +x for tmax, as the box it sweeps.  The
// far end is rounded up, so the box holds the whole ray.
// Not inlined on purpose.  Inlined, nvcc (CUDA 13.5) may compute the box's single-precision bounds again from
// the point's double coordinates at every step of the walk, which was measurably slower on an L4.
__device__ __noinline__ cuBQL::box3f RertSmRayBox(float x, float y, float z, float tmax) {
  cuBQL::box3f box;
  box.lower = cuBQL::vec3f(x, y, z);
  box.upper = cuBQL::vec3f(
      next_float_from_double(static_cast<double>(x) + static_cast<double>(tmax), 1, 1), y, z);
  return box;
}

#include "relate/rert_sm_refine_counts.cuh"  // RERT_SM_REFINE_COUNTS, a diagnosis
#include "relate/rert_sm_refine_one_walk.cuh"  // RERT_SM_REFINE_ONE_WALK, a trial

// point x polygon
template <typename POINT_T, typename INDEX_T>
void RertSmRefine(const rmm::cuda_stream_view& stream, const rert::SmIndex& index,
                  const LaunchParamsPolygonPointQuery<POINT_T, INDEX_T>& params) {
  const auto view = rert::SmViewOf(index);
  rert::SmGroups::Lease lease(stream, params.query_size);  // RERT_SM_GROUPS: a stream of the walk's group
  // RERT_SM_GROUP_CAP: the walk's groups of SMs
  rert::SmGroupWalk walk(stream, params.query_size, rert::SmGroupWalk::kRefine);
  RertSmForEach(
      lease.stream(), static_cast<uint32_t>(params.query_size),
      [=] __device__(uint32_t i) {
        const auto& polygons = params.polygons;
        auto point_idx = params.query_point_ids[i];
        auto polygon_idx = params.query_polygon_ids[i];

        auto handle_point = [&](const POINT_T& p, int& IM) -> bool {
          const auto& polygon = polygons[polygon_idx];
          if (p.empty()) {
            if (!polygon.empty()) {
              IM |= IntersectionMatrix::EXTER_INTER_2D | IntersectionMatrix::EXTER_BOUND_1D;
            }
            return false;
          }
          const auto& mbr = polygon.get_mbr();
          auto width = mbr.get_max().x() - mbr.get_min().x();
          // ensure the floating number is greater than the double
          float tmax = next_float_from_double(width, 1, 2);
          bool matched = false;
          if (polygon.empty()) {
            IM |= IntersectionMatrix::INTER_EXTER_0D;
            return matched;
          }
          IM |= IntersectionMatrix::EXTER_INTER_2D | IntersectionMatrix::EXTER_BOUND_1D;
          // each polygon takes a z-plane
          const cuBQL::box3f ray =
              RertSmRayBox(static_cast<float>(p.x()), static_cast<float>(p.y()),
                           static_cast<float>(polygon_idx), tmax);
          auto locate_in_ring = [&](uint32_t ring_idx) -> PointLocation {
            RayCrossingCounter locator;
            locator.Init();
            auto ring = polygon.get_ring(ring_idx);
            auto leaf = [&](const uint32_t* boxes, size_t n) -> int {
              for (size_t k = 0; k < n; k++) {
                const uint32_t aabb_id = boxes[k];
                // the box is not of the pair's polygon and ring
                if (params.aabb_poly_ids[aabb_id] != polygon_idx ||
                    params.aabb_ring_ids[aabb_id] != ring_idx) {
                  continue;
                }
                const auto& vertex_offsets = params.aabb_vertex_offsets[aabb_id];
                for (auto v = vertex_offsets.first; v < vertex_offsets.second; ++v) {
                  locator.countSegment(p, ring.get_point(v), ring.get_point(v + 1));
                }
              }
              return CUBQL_CONTINUE_TRAVERSAL;
            };
            rert::SmForEachLeaf(view, ray, leaf);
            return locator.location();
          };

          // test exterior
          auto location = locate_in_ring(0);
          PointLocation final_location = location;
          if (location == PointLocation::kInside) {
            // test interior
            for (uint32_t ring = 1; ring < polygon.num_rings(); ring++) {
              location = locate_in_ring(ring);
              if (location == PointLocation::kBoundary) {
                final_location = PointLocation::kBoundary;
                break;
              } else if (location == PointLocation::kInside) {
                final_location = PointLocation::kOutside;
                break;
              }
            }
          }
          if (final_location == PointLocation::kInside) {
            matched = true;
            IM |= IntersectionMatrix::INTER_INTER_0D;
          } else if (final_location == PointLocation::kBoundary) {
            matched = true;
            IM |= IntersectionMatrix::INTER_BOUND_0D;
          }
          if (!matched) IM |= IntersectionMatrix::INTER_EXTER_0D;
          return matched;
        };

        int IM = IntersectionMatrix::EXTER_EXTER_2D;
        if (!params.points.empty()) {
          handle_point(params.points[point_idx], IM);
        } else if (!params.multi_points.empty()) {
          auto mp = params.multi_points[point_idx];
          for (uint32_t j = 0; j < mp.num_points(); j++) {
            handle_point(mp.get_point(j), IM);
          }
        }
        if (!RERT_PASS_DISABLED(params)) const_cast<int&>(params.IMs[i]) = IM;
      });
}

// point x multi-polygon
template <typename POINT_T, typename INDEX_T>
void RertSmRefine(const rmm::cuda_stream_view& stream, const rert::SmIndex& index,
                  const LaunchParamsPointMultiPolygonQuery<POINT_T, INDEX_T>& params) {
  if (const char* counts = RertSmRefineCountsPath()) RertSmRefineCounts(stream, index, params, counts);
  const auto view = rert::SmViewOf(index);
  rert::SmGroups::Lease lease(stream, params.query_size);  // RERT_SM_GROUPS: a stream of the walk's group
  // RERT_SM_GROUP_CAP: the walk's groups of SMs
  rert::SmGroupWalk walk(stream, params.query_size, rert::SmGroupWalk::kRefine);
  if (RertSmRefineOneWalk()) {  // RERT_SM_REFINE_ONE_WALK, on unless 0
    RertSmRefineOneWalkLaunch(lease.stream(), view, params);
    return;
  }
  auto pair =
      [=] __device__(uint32_t i) {
        const auto& multi_polygons = params.multi_polygons;
        auto point_idx = params.query_point_ids[i];
        auto multi_polygon_idx = params.query_multi_polygon_ids[i];

        auto it = thrust::lower_bound(thrust::seq, params.uniq_multi_polygon_ids.begin(),
                                      params.uniq_multi_polygon_ids.end(), multi_polygon_idx);
        uint32_t reordered_multi_polygon_idx =
            thrust::distance(params.uniq_multi_polygon_ids.begin(), it);

        auto handle_point = [&](const POINT_T& p, int& IM) -> bool {
          const auto& multi_polygon = multi_polygons[multi_polygon_idx];
          if (p.empty()) {
            if (!multi_polygon.empty()) {
              IM |= IntersectionMatrix::EXTER_INTER_2D | IntersectionMatrix::EXTER_BOUND_1D;
            }
            return false;
          }
          const auto& mbr = multi_polygon.get_mbr();
          auto width = mbr.get_max().x() - mbr.get_min().x();
          // ensure the floating number is greater than the double
          float tmax = next_float_from_double(width, 1, 2);
          bool matched = false;
          if (multi_polygon.empty()) {
            IM |= IntersectionMatrix::INTER_EXTER_0D;
          }

          for (uint32_t part = 0; part < multi_polygon.num_polygons(); part++) {
            auto polygon = multi_polygon.get_polygon(part);
            if (polygon.empty()) continue;
            IM |= IntersectionMatrix::EXTER_INTER_2D | IntersectionMatrix::EXTER_BOUND_1D;
            // each polygon takes a z-plane
            const cuBQL::box3f ray = RertSmRayBox(
                static_cast<float>(p.x()), static_cast<float>(p.y()),
                static_cast<float>(params.uniq_part_begins[reordered_multi_polygon_idx] + part),
                tmax);
            auto locate_in_ring = [&](uint32_t ring_idx) -> PointLocation {
              RayCrossingCounter locator;
              locator.Init();
              auto ring = polygon.get_ring(ring_idx);
              auto leaf = [&](const uint32_t* boxes, size_t n) -> int {
                for (size_t k = 0; k < n; k++) {
                  const uint32_t aabb_id = boxes[k];
                  // the box is not of the pair's multi-polygon, polygon and ring
                  if (params.aabb_multi_poly_ids[aabb_id] != multi_polygon_idx ||
                      params.aabb_part_ids[aabb_id] != part ||
                      params.aabb_ring_ids[aabb_id] != ring_idx) {
                    continue;
                  }
                  const auto& vertex_offsets = params.aabb_vertex_offsets[aabb_id];
                  for (auto v = vertex_offsets.first; v < vertex_offsets.second; ++v) {
                    locator.countSegment(p, ring.get_point(v), ring.get_point(v + 1));
                  }
                }
                return CUBQL_CONTINUE_TRAVERSAL;
              };
              rert::SmForEachLeaf(view, ray, leaf);
              return locator.location();
            };

            // test exterior
            auto location = locate_in_ring(0);
            PointLocation final_location = location;
            if (location == PointLocation::kInside) {
              // test interior
              for (uint32_t ring = 1; ring < polygon.num_rings(); ring++) {
                location = locate_in_ring(ring);
                if (location == PointLocation::kBoundary) {
                  final_location = PointLocation::kBoundary;
                  break;
                } else if (location == PointLocation::kInside) {
                  final_location = PointLocation::kOutside;
                  break;
                }
              }
            }
            if (final_location == PointLocation::kInside) {
              matched = true;
              IM |= IntersectionMatrix::INTER_INTER_0D;
            } else if (final_location == PointLocation::kBoundary) {
              matched = true;
              IM |= IntersectionMatrix::INTER_BOUND_0D;
            }
            // IM cannot be changed, so break once matched
            if (matched) break;
          }
          if (!matched) IM |= IntersectionMatrix::INTER_EXTER_0D;
          return matched;
        };

        int IM = IntersectionMatrix::EXTER_EXTER_2D;
        if (!params.points.empty()) {
          handle_point(params.points[point_idx], IM);
        } else if (!params.multi_points.empty()) {
          auto mp = params.multi_points[point_idx];
          for (uint32_t j = 0; j < mp.num_points(); j++) {
            handle_point(mp.get_point(j), IM);
          }
        }
        if (!RERT_PASS_DISABLED(params)) const_cast<int&>(params.IMs[i]) = IM;
      };
  if (const unsigned pull = RertSmRefinePull()) {  // a trial: RERT_SM_REFINE_PULL
    RertSmForEachPulled(lease.stream(), static_cast<uint32_t>(params.query_size), pull, pair);
  } else {
    RertSmForEach(lease.stream(), static_cast<uint32_t>(params.query_size), pair);
  }
}

// polygon x polygon: num_threads threads share a pair, as the launch's second dimension does (how many:
// RertSmThreadsPerPair)
template <typename POINT_T, typename INDEX_T>
void RertSmRefine(const rmm::cuda_stream_view& stream, const rert::SmIndex& index,
                  const LaunchParamsPolygonPolygonQuery<POINT_T, INDEX_T>& params,
                  uint32_t num_threads) {
  static_assert(std::is_same_v<POINT_T, ShaderPointType>, "the shaders' point type");
  using point_t = POINT_T;
  const auto view = rert::SmViewOf(index);
  rert::SmGroups::Lease lease(stream, params.query_size);  // RERT_SM_GROUPS: a stream of the walk's group
  // the caller chose num_threads for the SMs of its context; the group may hold fewer threads at once
  if (lease.sms() > 0) num_threads = RertSmThreadsPerPair(params.query_size, num_threads, lease.sms());
  // RERT_SM_GROUP_CAP: the walk's groups of SMs, asked for as four threads a pair; the threads of a pair in one part
  rert::SmGroupWalk walk(stream, params.query_size * 4, rert::SmGroupWalk::kRefinePairs);
  if (walk.on()) {
    num_threads = RertSmThreadsPerPair(params.query_size, num_threads, walk.sms());
    walk.set_align(num_threads);
  }
  RertSmForEach(
      lease.stream(), static_cast<uint32_t>(params.query_size * num_threads),
      [=] __device__(uint32_t launch_idx) {
        uint32_t pair_idx = launch_idx / num_threads;
        uint32_t thread_idx = launch_idx % num_threads;

        if (HandleEmptyGeometries(params, pair_idx, thread_idx)) {
          return;
        }

        auto probe_idx = params.query_probe_ids[pair_idx];
        auto bvh_poly_idx = params.query_bvh_ids[pair_idx];
        const auto& bvh_poly = params.bvh_polygons[bvh_poly_idx];

        const auto& probe_mbr = !params.probe_polygons.empty()
                                    ? params.probe_polygons[probe_idx].get_mbr()
                                    : params.probe_multi_polygons[probe_idx].get_mbr();
        const auto& bvh_mbr = bvh_poly.get_mbr();

        if (HandleDisjointMBRs(params, pair_idx, thread_idx, probe_mbr, bvh_mbr)) {
          return;
        }

        float bvh_min_x = next_float_from_double(bvh_mbr.get_min().x(), -1, 2);
        float bvh_max_x = next_float_from_double(bvh_mbr.get_max().x(), 1, 2);
        float bvh_min_y = next_float_from_double(bvh_mbr.get_min().y(), -1, 2);
        float bvh_max_y = next_float_from_double(bvh_mbr.get_max().y(), 1, 2);
        const float plane = static_cast<float>(bvh_poly_idx);

        auto locate_point = [&](const point_t& p) -> PointLocation {
          float px_f = static_cast<float>(p.x());
          float py_f = static_cast<float>(p.y());
          if (px_f < bvh_min_x || px_f > bvh_max_x || py_f < bvh_min_y || py_f > bvh_max_y) {
            return PointLocation::kOutside;
          }
          float tmax = next_float_from_double(
              static_cast<double>(bvh_max_x) - static_cast<double>(px_f), 1, 4);
          const cuBQL::box3f ray = RertSmRayBox(px_f, py_f, plane, tmax);

          auto locate_in_ring = [&](uint32_t ring_idx) -> PointLocation {
            RayCrossingCounter locator;
            locator.Init();
            auto ring = bvh_poly.get_ring(ring_idx);
            auto leaf = [&](const uint32_t* boxes, size_t n) -> int {
              for (size_t k = 0; k < n; k++) {
                const uint32_t aabb_id = boxes[k];
                if (params.aabb_poly_ids[aabb_id] != bvh_poly_idx ||
                    params.aabb_ring_ids[aabb_id] != ring_idx) {
                  continue;
                }
                const auto& vertex_offsets = params.aabb_vertex_offsets[aabb_id];
                for (auto v = vertex_offsets.first; v < vertex_offsets.second; ++v) {
                  locator.countSegment(p, ring.get_point(v), ring.get_point(v + 1));
                }
              }
              return CUBQL_CONTINUE_TRAVERSAL;
            };
            rert::SmForEachLeaf(view, ray, leaf);
            return locator.location();
          };

          auto loc = locate_in_ring(0);
          if (loc != PointLocation::kInside) {
            return loc;
          }
          for (uint32_t ring = 1; ring < bvh_poly.num_rings(); ++ring) {
            auto hole_loc = locate_in_ring(ring);
            if (hole_loc == PointLocation::kBoundary) {
              return PointLocation::kBoundary;
            } else if (hole_loc == PointLocation::kInside) {
              return PointLocation::kOutside;
            }
          }
          return PointLocation::kInside;
        };

        const auto& probe_verts = !params.probe_polygons.empty()
                                      ? params.probe_polygons.get_vertices()
                                      : params.probe_multi_polygons.get_vertices();
        int local_im = 0;

        auto evaluate_segment = [&](const point_t& v1, const point_t& v2,
                                    uint32_t abs_v_idx) {
          EvaluateSegmentAndAccumulate(
              v1, v2, abs_v_idx, bvh_min_x, bvh_max_x, bvh_min_y, bvh_max_y, params,
              pair_idx, local_im,
              [&](const float3& dir, float tmin, float tmax, uint32_t v_idx, double t_cur,
                  uint32_t& bb_flags, double& t_next, double& t_collinear_end) {
                const rert::SmRay ray =
                    rert::SmRayOf(static_cast<float>(v1.x()), static_cast<float>(v1.y()), plane, dir.x,
                                  dir.y, dir.z, tmin, tmax);
                const auto& pv1 = probe_verts[v_idx];
                const auto& pv2 = probe_verts[v_idx + 1];
                uint32_t flags = bb_flags & SEG_FLAGS_MASK;
                auto prim = [&](uint32_t aabb_id) -> int {
                  if (params.aabb_poly_ids[aabb_id] != bvh_poly_idx) {
                    return CUBQL_CONTINUE_TRAVERSAL;
                  }
                  auto ring = bvh_poly.get_ring(params.aabb_ring_ids[aabb_id]);
                  const auto& vertex_offsets = params.aabb_vertex_offsets[aabb_id];
                  for (auto v = vertex_offsets.first; v < vertex_offsets.second; ++v) {
                    AnalyzeSegmentIntersection(pv1, pv2, ring.get_point(v),
                                               ring.get_point(v + 1), t_cur, flags, t_next,
                                               t_collinear_end);
                  }
                  return CUBQL_CONTINUE_TRAVERSAL;
                };
                rert::SmForEachPrim(view, ray, prim);
                bb_flags = flags & SEG_FLAGS_MASK;
              },
              locate_point);
        };

        ProcessProbeSegments(params, probe_idx, pair_idx, thread_idx, num_threads,
                             evaluate_segment);

        if (local_im != 0) {
          RertAtomicOr(params, const_cast<int*>(&params.IMs[pair_idx]),
                       params.transpose ? IntersectionMatrix::Transpose(local_im) : local_im);
        }

        FinalizePolygonRelate(params, pair_idx, probe_idx, num_threads, locate_point);
      });
}

// polygon x multi-polygon
template <typename POINT_T, typename INDEX_T>
void RertSmRefine(const rmm::cuda_stream_view& stream, const rert::SmIndex& index,
                  const LaunchParamsMultiPolygonPolygonQuery<POINT_T, INDEX_T>& params,
                  uint32_t num_threads) {
  static_assert(std::is_same_v<POINT_T, ShaderPointType>, "the shaders' point type");
  using point_t = POINT_T;
  const auto view = rert::SmViewOf(index);
  rert::SmGroups::Lease lease(stream, params.query_size);  // RERT_SM_GROUPS: a stream of the walk's group
  // the caller chose num_threads for the SMs of its context; the group may hold fewer threads at once
  if (lease.sms() > 0) num_threads = RertSmThreadsPerPair(params.query_size, num_threads, lease.sms());
  // RERT_SM_GROUP_CAP: the walk's groups of SMs, asked for as four threads a pair; the threads of a pair in one part
  rert::SmGroupWalk walk(stream, params.query_size * 4, rert::SmGroupWalk::kRefinePairs);
  if (walk.on()) {
    num_threads = RertSmThreadsPerPair(params.query_size, num_threads, walk.sms());
    walk.set_align(num_threads);
  }
  RertSmForEach(
      lease.stream(), static_cast<uint32_t>(params.query_size * num_threads),
      [=] __device__(uint32_t launch_idx) {
        uint32_t pair_idx = launch_idx / num_threads;
        uint32_t thread_idx = launch_idx % num_threads;

        if (HandleEmptyGeometries(params, pair_idx, thread_idx)) {
          return;
        }

        auto probe_idx = params.query_probe_ids[pair_idx];
        auto bvh_mp_idx = params.query_bvh_ids[pair_idx];
        const auto& bvh_mp = params.bvh_multi_polygons[bvh_mp_idx];

        const auto& probe_mbr = !params.probe_polygons.empty()
                                    ? params.probe_polygons[probe_idx].get_mbr()
                                    : params.probe_multi_polygons[probe_idx].get_mbr();
        const auto& bvh_mbr = bvh_mp.get_mbr();

        if (HandleDisjointMBRs(params, pair_idx, thread_idx, probe_mbr, bvh_mbr)) {
          return;
        }

        auto it = thrust::lower_bound(thrust::seq, params.uniq_bvh_ids.begin(),
                                      params.uniq_bvh_ids.end(), bvh_mp_idx);
        uint32_t reordered_mp_idx = thrust::distance(params.uniq_bvh_ids.begin(), it);
        uint32_t part_z_begin = params.uniq_part_begins[reordered_mp_idx];

        float bvh_min_x = next_float_from_double(bvh_mbr.get_min().x(), -1, 2);
        float bvh_max_x = next_float_from_double(bvh_mbr.get_max().x(), 1, 2);
        float bvh_min_y = next_float_from_double(bvh_mbr.get_min().y(), -1, 2);
        float bvh_max_y = next_float_from_double(bvh_mbr.get_max().y(), 1, 2);

        auto locate_point = [&](const point_t& p) -> PointLocation {
          float px_f = static_cast<float>(p.x());
          float py_f = static_cast<float>(p.y());
          if (px_f < bvh_min_x || px_f > bvh_max_x || py_f < bvh_min_y || py_f > bvh_max_y) {
            return PointLocation::kOutside;
          }
          float tmax = next_float_from_double(
              static_cast<double>(bvh_max_x) - static_cast<double>(px_f), 1, 4);

          bool on_any_boundary = false;
          for (uint32_t part = 0; part < bvh_mp.num_polygons(); ++part) {
            auto poly = bvh_mp.get_polygon(part);
            if (poly.empty()) continue;
            const auto& part_mbr = poly.get_mbr();
            float part_min_x = next_float_from_double(part_mbr.get_min().x(), -1, 2);
            float part_max_x = next_float_from_double(part_mbr.get_max().x(), 1, 2);
            float part_min_y = next_float_from_double(part_mbr.get_min().y(), -1, 2);
            float part_max_y = next_float_from_double(part_mbr.get_max().y(), 1, 2);
            if (px_f < part_min_x || px_f > part_max_x || py_f < part_min_y ||
                py_f > part_max_y) {
              continue;
            }
            const cuBQL::box3f ray =
                RertSmRayBox(px_f, py_f, static_cast<float>(part_z_begin + part), tmax);

            auto locate_in_ring = [&](uint32_t ring_idx) -> PointLocation {
              RayCrossingCounter locator;
              locator.Init();
              auto ring = poly.get_ring(ring_idx);
              auto leaf = [&](const uint32_t* boxes, size_t n) -> int {
                for (size_t k = 0; k < n; k++) {
                  const uint32_t aabb_id = boxes[k];
                  if (params.aabb_multi_poly_ids[aabb_id] != bvh_mp_idx ||
                      params.aabb_part_ids[aabb_id] != part ||
                      params.aabb_ring_ids[aabb_id] != ring_idx) {
                    continue;
                  }
                  const auto& vertex_offsets = params.aabb_vertex_offsets[aabb_id];
                  for (auto v = vertex_offsets.first; v < vertex_offsets.second; ++v) {
                    locator.countSegment(p, ring.get_point(v), ring.get_point(v + 1));
                  }
                }
                return CUBQL_CONTINUE_TRAVERSAL;
              };
              rert::SmForEachLeaf(view, ray, leaf);
              return locator.location();
            };

            auto loc = locate_in_ring(0);
            if (loc == PointLocation::kBoundary) {
              on_any_boundary = true;
              continue;
            }
            if (loc == PointLocation::kInside) {
              PointLocation part_loc = PointLocation::kInside;
              for (uint32_t ring = 1; ring < poly.num_rings(); ++ring) {
                auto hole_loc = locate_in_ring(ring);
                if (hole_loc == PointLocation::kBoundary) {
                  part_loc = PointLocation::kBoundary;
                  break;
                } else if (hole_loc == PointLocation::kInside) {
                  part_loc = PointLocation::kOutside;
                  break;
                }
              }
              if (part_loc == PointLocation::kInside) {
                return PointLocation::kInside;
              } else if (part_loc == PointLocation::kBoundary) {
                on_any_boundary = true;
              }
            }
          }
          return on_any_boundary ? PointLocation::kBoundary : PointLocation::kOutside;
        };

        const auto& probe_verts = !params.probe_polygons.empty()
                                      ? params.probe_polygons.get_vertices()
                                      : params.probe_multi_polygons.get_vertices();
        int local_im = 0;

        auto evaluate_segment = [&](const point_t& v1, const point_t& v2,
                                    uint32_t abs_v_idx) {
          float seg_min_x = fminf(static_cast<float>(v1.x()), static_cast<float>(v2.x()));
          float seg_max_x = fmaxf(static_cast<float>(v1.x()), static_cast<float>(v2.x()));
          float seg_min_y = fminf(static_cast<float>(v1.y()), static_cast<float>(v2.y()));
          float seg_max_y = fmaxf(static_cast<float>(v1.y()), static_cast<float>(v2.y()));
          EvaluateSegmentAndAccumulate(
              v1, v2, abs_v_idx, bvh_min_x, bvh_max_x, bvh_min_y, bvh_max_y, params,
              pair_idx, local_im,
              [&](const float3& dir, float tmin, float tmax, uint32_t v_idx, double t_cur,
                  uint32_t& bb_flags, double& t_next, double& t_collinear_end) {
                const auto& pv1 = probe_verts[v_idx];
                const auto& pv2 = probe_verts[v_idx + 1];
                uint32_t flags = bb_flags & SEG_FLAGS_MASK;
                // one ray per polygon of the multi-polygon whose box the segment's box meets
                for (uint32_t part = 0; part < bvh_mp.num_polygons(); ++part) {
                  auto poly = bvh_mp.get_polygon(part);
                  if (poly.empty()) continue;
                  const auto& part_mbr = poly.get_mbr();
                  float part_min_x = next_float_from_double(part_mbr.get_min().x(), -1, 2);
                  float part_max_x = next_float_from_double(part_mbr.get_max().x(), 1, 2);
                  float part_min_y = next_float_from_double(part_mbr.get_min().y(), -1, 2);
                  float part_max_y = next_float_from_double(part_mbr.get_max().y(), 1, 2);
                  if (seg_max_x < part_min_x || seg_min_x > part_max_x ||
                      seg_max_y < part_min_y || seg_min_y > part_max_y) {
                    continue;
                  }
                  const rert::SmRay ray = rert::SmRayOf(
                      static_cast<float>(v1.x()), static_cast<float>(v1.y()),
                      static_cast<float>(part_z_begin + part), dir.x, dir.y, dir.z, tmin, tmax);
                  auto prim = [&](uint32_t aabb_id) -> int {
                    if (params.aabb_multi_poly_ids[aabb_id] != bvh_mp_idx ||
                        params.aabb_part_ids[aabb_id] != part) {
                      return CUBQL_CONTINUE_TRAVERSAL;
                    }
                    auto ring = poly.get_ring(params.aabb_ring_ids[aabb_id]);
                    const auto& vertex_offsets = params.aabb_vertex_offsets[aabb_id];
                    for (auto v = vertex_offsets.first; v < vertex_offsets.second; ++v) {
                      AnalyzeSegmentIntersection(pv1, pv2, ring.get_point(v),
                                                 ring.get_point(v + 1), t_cur, flags,
                                                 t_next, t_collinear_end);
                    }
                    return CUBQL_CONTINUE_TRAVERSAL;
                  };
                  rert::SmForEachPrim(view, ray, prim);
                }
                bb_flags = flags & SEG_FLAGS_MASK;
              },
              locate_point);
        };

        ProcessProbeSegments(params, probe_idx, pair_idx, thread_idx, num_threads,
                             evaluate_segment);

        if (local_im != 0) {
          RertAtomicOr(params, const_cast<int*>(&params.IMs[pair_idx]),
                       params.transpose ? IntersectionMatrix::Transpose(local_im) : local_im);
        }

        FinalizePolygonRelate(params, pair_idx, probe_idx, num_threads, locate_point);
      });
}

}  // namespace detail
}  // namespace gpuspatial
