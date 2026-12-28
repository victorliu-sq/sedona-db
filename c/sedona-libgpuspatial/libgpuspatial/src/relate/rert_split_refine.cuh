// ReRT-Mux: split refinement of point-in-multi-polygon pairs.  Off unless the environment has RERT_SPLIT_REFINE=1
// (2: also print the time of each step, with a wait after each).
//
// The library's launch traverses and, in its intersection program, tests the segments of every box a ray enters.
// Split, the work is three steps:
//   1. collect: the launch generates rays and traverses only; the intersection program records (pair, box)
//      (rt/shaders/rert_split_refine_shader.cuh);
//   2. count: a CUDA kernel tests the segments of every recorded box and adds the crossings to the pair's ring;
//   3. resolve: a CUDA kernel per pair turns the rings' crossings into the intersection matrix, with the logic of
//      the library's ray generation program.
// RERT_SPLIT_REFINE_COUNT_THREADS=t runs step 2 with t threads in all (blocks of 256, each thread takes every
// t-th recorded box) instead of as many as the GPU holds, so that the kernel leaves room on every SM for other
// work; unset or 0: thrust::for_each, which fills the GPU.
// Returns false, having done nothing, when it is off or does not apply (multi-points); the caller then launches
// as the library does.
#pragma once
#include "gpuspatial/geom/ray_crossing_counter.hpp"
#include "gpuspatial/relate/relate.hpp"
#include "gpuspatial/rt/launch_parameters.cuh"
#include "gpuspatial/rt/rt_engine.hpp"
#include "gpuspatial/utils/array_view.hpp"
#include "gpuspatial/utils/exception.hpp"

#include "rmm/cuda_stream_view.hpp"
#include "rmm/device_buffer.hpp"
#include "rmm/device_uvector.hpp"
#include "rmm/exec_policy.hpp"

#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_scan.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace gpuspatial {
namespace detail {

inline int RertSplitRefineCountThreads() {
  static int threads = [] {
    const char* v = std::getenv("RERT_SPLIT_REFINE_COUNT_THREADS");
    return v == nullptr ? 0 : std::atoi(v);
  }();
  return threads;
}

// f(i) for i in [0, n), every thread of the grid taking every (grid size)-th i
template <typename F>
__global__ void RertStridedKernel(uint32_t n, F f) {
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    f(i);
  }
}

inline int RertSplitRefineMode() {
  static int mode = [] {
    const char* v = std::getenv("RERT_SPLIT_REFINE");
    return v == nullptr ? 0 : std::atoi(v);
  }();
  return mode;
}

template <typename POINT_T, typename INDEX_T>
bool RertSplitRefine(const rmm::cuda_stream_view& stream, const RTEngine& rt_engine,
                     const std::string& shader_id,
                     LaunchParamsPointMultiPolygonQuery<POINT_T, INDEX_T> params,
                     rmm::device_buffer& params_buffer) {
  using params_t = LaunchParamsPointMultiPolygonQuery<POINT_T, INDEX_T>;
  const int mode = RertSplitRefineMode();
  if (mode == 0 || params.points.empty() || params.query_size == 0) return false;
  const size_t n = params.query_size;
  auto now = [&]() {
    if (mode >= 2) CUDA_CHECK(cudaStreamSynchronize(stream.value()));
    return std::chrono::steady_clock::now();
  };
  auto ms = [](auto a, auto b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  auto t0 = now();

  // 1. collect.  The count of the first launch is exact, so a buffer that was too small is made to fit once.
  rmm::device_uvector<unsigned int> count(1, stream);
  rmm::device_uvector<unsigned long long> candidates(std::max<size_t>(n * 4, 1 << 20), stream);
  unsigned int n_candidates = 0;
  for (int attempt = 0; attempt < 2; attempt++) {
    thrust::fill(rmm::exec_policy_nosync(stream), count.begin(), count.end(), 0u);
    params.rert.pass = RERT_PASS_COLLECT_VALUE;
    params.rert.candidate_count = count.data();
    params.rert.candidate_capacity = candidates.size();
    params.rert.candidates = candidates.data();
    CUDA_CHECK(cudaMemcpyAsync(params_buffer.data(), &params, sizeof(params_t),
                               cudaMemcpyHostToDevice, stream.value()));
    rt_engine.Render(stream.value(), shader_id, dim3{static_cast<unsigned int>(n), 1, 1},
                     ArrayView<char>((char*)params_buffer.data(), params_buffer.size()));
    // wait first, then read: a read-back issued before the launch ends holds up the other threads' calls
    CUDA_CHECK(cudaStreamSynchronize(stream.value()));
    CUDA_CHECK(cudaMemcpyAsync(&n_candidates, count.data(), sizeof(n_candidates),
                               cudaMemcpyDeviceToHost, stream.value()));
    CUDA_CHECK(cudaStreamSynchronize(stream.value()));
    if (n_candidates <= candidates.size()) break;
    candidates.resize(n_candidates, stream);
  }
  auto t1 = now();

  // 2. count.  One slot per pair and ring of the pair's multi-polygon: bit 0 the crossings' parity, bit 1 the
  // point lies on a segment.
  auto multi_polygons = params.multi_polygons;
  auto* query_mp = params.query_multi_polygon_ids;
  auto* query_point = params.query_point_ids;
  auto points = params.points;
  rmm::device_uvector<uint32_t> slot_begins(n + 1, stream);
  thrust::transform_exclusive_scan(
      rmm::exec_policy_nosync(stream), thrust::make_counting_iterator<size_t>(0),
      thrust::make_counting_iterator<size_t>(n + 1), slot_begins.begin(),
      [=] __device__(size_t i) -> uint32_t {
        if (i >= n) return 0;
        auto geoms = multi_polygons.get_prefix_sum_geoms();
        auto parts = multi_polygons.get_prefix_sum_parts();
        auto mp = query_mp[i];
        return parts[geoms[mp + 1]] - parts[geoms[mp]];
      },
      uint32_t(0), thrust::plus<uint32_t>());
  uint32_t n_slots = 0;
  CUDA_CHECK(cudaStreamSynchronize(stream.value()));
  CUDA_CHECK(cudaMemcpyAsync(&n_slots, slot_begins.data() + n, sizeof(n_slots),
                             cudaMemcpyDeviceToHost, stream.value()));
  CUDA_CHECK(cudaStreamSynchronize(stream.value()));
  rmm::device_uvector<uint32_t> slots(n_slots, stream);
  thrust::fill(rmm::exec_policy_nosync(stream), slots.begin(), slots.end(), 0u);
  auto* d_slot_begins = slot_begins.data();
  auto* d_slots = slots.data();
  auto* d_candidates = candidates.data();
  auto aabb_part_ids = params.aabb_part_ids;
  auto aabb_ring_ids = params.aabb_ring_ids;
  auto aabb_vertex_offsets = params.aabb_vertex_offsets;
  auto count_fn = [=] __device__(uint32_t c) {
        auto candidate = d_candidates[c];
        uint32_t i = candidate >> 32;
        uint32_t aabb_id = candidate & 0xFFFFFFFFu;
        auto mp = query_mp[i];
        auto part = aabb_part_ids[aabb_id];
        auto ring_idx = aabb_ring_ids[aabb_id];
        const auto& p = points[query_point[i]];
        const auto& ring = multi_polygons[mp].get_polygon(part).get_ring(ring_idx);
        RayCrossingCounter locator;
        locator.Init();
        const auto& vertex_offsets = aabb_vertex_offsets[aabb_id];
        for (auto v = vertex_offsets.first; v < vertex_offsets.second; ++v) {
          locator.countSegment(p, ring.get_point(v), ring.get_point(v + 1));
        }
        auto geoms = multi_polygons.get_prefix_sum_geoms();
        auto parts = multi_polygons.get_prefix_sum_parts();
        uint32_t slot =
            d_slot_begins[i] + (parts[geoms[mp] + part] - parts[geoms[mp]]) + ring_idx;
        // once the point lies on a segment the counter stops counting, and the location is the boundary
        // whatever the count: so the parity may be added in any order
        if (locator.get_point_on_segment()) atomicOr(d_slots + slot, 2u);
        if (locator.get_crossing_count() & 1u) atomicXor(d_slots + slot, 1u);
      };
  if (RertSplitRefineCountThreads() > 0) {
    unsigned int blocks = (RertSplitRefineCountThreads() + 255) / 256;
    if (n_candidates > 0) {
      RertStridedKernel<<<blocks, 256, 0, stream.value()>>>(n_candidates, count_fn);
      CUDA_CHECK(cudaGetLastError());
    }
  } else {
    thrust::for_each(rmm::exec_policy_nosync(stream),
                     thrust::make_counting_iterator<uint32_t>(0),
                     thrust::make_counting_iterator<uint32_t>(n_candidates), count_fn);
  }
  auto t2 = now();

  // 3. resolve: the library's ray generation program, reading a ring's slot where it traces a ray.
  auto* d_ims = params.IMs.data();
  thrust::for_each(
      rmm::exec_policy_nosync(stream), thrust::make_counting_iterator<uint32_t>(0),
      thrust::make_counting_iterator<uint32_t>(n), [=] __device__(uint32_t i) {
        int IM = IntersectionMatrix::EXTER_EXTER_2D;
        auto mp = query_mp[i];
        const auto& p = points[query_point[i]];
        const auto& multi_polygon = multi_polygons[mp];
        auto location_of = [&](uint32_t slot) {
          uint32_t s = d_slots[slot];
          if (s & 2u) return PointLocation::kBoundary;
          return (s & 1u) ? PointLocation::kInside : PointLocation::kOutside;
        };
        if (p.empty()) {
          if (!multi_polygon.empty()) {
            IM |= IntersectionMatrix::EXTER_INTER_2D | IntersectionMatrix::EXTER_BOUND_1D;
          }
          d_ims[i] = IM;
          return;
        }
        if (multi_polygon.empty()) {
          IM |= IntersectionMatrix::INTER_EXTER_0D;
        }
        bool matched = false;
        uint32_t slot = d_slot_begins[i];
        for (uint32_t part = 0; part < multi_polygon.num_polygons(); part++) {
          auto polygon = multi_polygon.get_polygon(part);
          uint32_t part_slot = slot;
          slot += polygon.num_rings();
          if (polygon.empty()) continue;
          IM |= IntersectionMatrix::EXTER_INTER_2D | IntersectionMatrix::EXTER_BOUND_1D;
          auto location = location_of(part_slot);
          PointLocation final_location = location;
          if (location == PointLocation::kInside) {
            for (uint32_t ring = 1; ring < polygon.num_rings(); ring++) {
              location = location_of(part_slot + ring);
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
          if (matched) break;
        }
        if (!matched) IM |= IntersectionMatrix::INTER_EXTER_0D;
        d_ims[i] = IM;
      });
  auto t3 = now();
  if (mode >= 2) {
    std::fprintf(stderr,
                 "rert_split_refine: pairs %zu, candidates %u, slots %u, collect %.2f ms, "
                 "count %.2f ms, resolve %.2f ms\n",
                 n, n_candidates, n_slots, ms(t0, t1), ms(t1, t2), ms(t2, t3));
  }
  return true;
}

}  // namespace detail
}  // namespace gpuspatial
