// ReRT-Mux: split refinement of point-in-multi-polygon pairs.  Off unless the environment has RERT_SPLIT_REFINE=1
// (2: also print the time of each step, with a wait after each).
//
// The library's launch traverses and, in its intersection program, tests the segments of every box a ray enters.
// Split, the work is three steps:
//   1. collect: the launch generates rays and traverses only; the intersection program records (pair, box)
//      (rt/shaders/rert_split_refine_shader.cuh);
//   2. count: a CUDA kernel tests the segments of every recorded box; the boxes of one ring are then sorted
//      together and folded into one entry per (pair, ring) that a ray entered;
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
#include "gpuspatial/relate/rert_split_refine_rays.hpp"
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
#include <thrust/reduce.h>
#include <thrust/sort.h>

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
  auto t00 = now();
  // RERT_SPLIT_REFINE_RAYS=1: the bounding box of every polygon's exterior ring, where its z-plane is
  rmm::device_uvector<double> part_boxes(0, stream);
  params.rert.rays = RertSplitRefineRays();
  if (RertSplitRefineRays() == 1) {
    const size_t n_uniq = params.uniq_multi_polygon_ids.size();
    INDEX_T n_parts = 0;
    CUDA_CHECK(cudaMemcpyAsync(&n_parts, params.uniq_part_begins.data() + n_uniq, sizeof(INDEX_T),
                               cudaMemcpyDeviceToHost, stream.value()));
    CUDA_CHECK(cudaStreamSynchronize(stream.value()));
    part_boxes.resize(4 * static_cast<size_t>(n_parts), stream);
    auto* d_boxes = part_boxes.data();
    auto uniq_ids = params.uniq_multi_polygon_ids;
    auto part_begins = params.uniq_part_begins;
    auto mps = params.multi_polygons;
    thrust::for_each(rmm::exec_policy_nosync(stream), thrust::make_counting_iterator<uint32_t>(0),
                     thrust::make_counting_iterator<uint32_t>(n_uniq), [=] __device__(uint32_t u) {
                       const auto& mp = mps[uniq_ids[u]];
                       for (uint32_t part = 0; part < mp.num_polygons(); part++) {
                         double* box = d_boxes + 4ull * (part_begins[u] + part);
                         box[0] = box[1] = 1e300;
                         box[2] = box[3] = -1e300;
                         const auto& polygon = mp.get_polygon(part);
                         if (polygon.num_rings() == 0) continue;
                         const auto& ring = polygon.get_ring(0);
                         for (size_t v = 0; v < ring.num_points(); v++) {
                           const auto& q = ring.get_point(v);
                           box[0] = fmin(box[0], (double)q.x());
                           box[1] = fmin(box[1], (double)q.y());
                           box[2] = fmax(box[2], (double)q.x());
                           box[3] = fmax(box[3], (double)q.y());
                         }
                       }
                     });
    params.rert.part_boxes = part_boxes.data();
  }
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

  // 2. count.  For every recorded box: the crossings of its segments, as (key, value) with
  //   key   = pair << 32 | ring (counted from the multi-polygon's first ring)
  //   value = polygon << 2 | point on a segment << 1 | parity of the crossings
  // Then the boxes of one ring are brought together (sort) and folded into one entry.  Rings that no ray entered
  // have no entry: the point is outside them.
  auto multi_polygons = params.multi_polygons;
  auto* query_mp = params.query_multi_polygon_ids;
  auto* query_point = params.query_point_ids;
  auto points = params.points;
  rmm::device_uvector<unsigned long long> keys(n_candidates, stream);
  rmm::device_uvector<uint32_t> values(n_candidates, stream);
  auto* d_keys = keys.data();
  auto* d_values = values.data();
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
    uint32_t ring_of_mp = (parts[geoms[mp] + part] - parts[geoms[mp]]) + ring_idx;
    d_keys[c] = (static_cast<unsigned long long>(i) << 32) | ring_of_mp;
    // once the point lies on a segment the counter stops counting, and the location is the boundary whatever
    // the count: so the boxes of a ring may be folded in any order
    d_values[c] = (static_cast<uint32_t>(part) << 2) |
                  (locator.get_point_on_segment() ? 2u : 0u) |
                  (locator.get_crossing_count() & 1u);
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
  thrust::sort_by_key(rmm::exec_policy_nosync(stream), keys.begin(), keys.end(),
                      values.begin());
  rmm::device_uvector<unsigned long long> ring_keys(n_candidates, stream);
  rmm::device_uvector<uint32_t> ring_values(n_candidates, stream);
  auto ring_end = thrust::reduce_by_key(
      rmm::exec_policy_nosync(stream), keys.begin(), keys.end(), values.begin(),
      ring_keys.begin(), ring_values.begin(), thrust::equal_to<unsigned long long>(),
      [] __device__(uint32_t a, uint32_t b) -> uint32_t {
        return (a & ~3u) | ((a ^ b) & 1u) | ((a | b) & 2u);
      });
  // the size of the folded list (thrust waits for the kernels above before it returns the iterators)
  const uint32_t n_rings = ring_end.first - ring_keys.begin();
  auto t2 = now();

  // 3. resolve: the library's ray generation program, reading a ring's entry where it traces a ray.  A polygon
  // whose exterior ring has no entry does not hold the point, so only the pair's entries are walked.
  auto* d_ims = params.IMs.data();
  auto* d_ring_keys = ring_keys.data();
  auto* d_ring_values = ring_values.data();
  thrust::for_each(
      rmm::exec_policy_nosync(stream), thrust::make_counting_iterator<uint32_t>(0),
      thrust::make_counting_iterator<uint32_t>(n), [=] __device__(uint32_t i) {
        int IM = IntersectionMatrix::EXTER_EXTER_2D;
        auto mp = query_mp[i];
        const auto& p = points[query_point[i]];
        const auto& multi_polygon = multi_polygons[mp];
        bool mp_empty = multi_polygon.empty();
        if (p.empty()) {
          if (!mp_empty) {
            IM |= IntersectionMatrix::EXTER_INTER_2D | IntersectionMatrix::EXTER_BOUND_1D;
          }
          d_ims[i] = IM;
          return;
        }
        if (mp_empty) {
          IM |= IntersectionMatrix::INTER_EXTER_0D;
        } else {
          IM |= IntersectionMatrix::EXTER_INTER_2D | IntersectionMatrix::EXTER_BOUND_1D;
        }
        // the pair's entries: [lo, n_rings) from the first key of pair i on
        unsigned long long first_key = static_cast<unsigned long long>(i) << 32;
        uint32_t lo = 0, hi = n_rings;
        while (lo < hi) {
          uint32_t mid = lo + (hi - lo) / 2;
          if (d_ring_keys[mid] < first_key) {
            lo = mid + 1;
          } else {
            hi = mid;
          }
        }
        auto geoms = multi_polygons.get_prefix_sum_geoms();
        auto parts = multi_polygons.get_prefix_sum_parts();
        auto location_of = [](uint32_t v) {
          if (v & 2u) return PointLocation::kBoundary;
          return (v & 1u) ? PointLocation::kInside : PointLocation::kOutside;
        };
        bool matched = false;
        uint32_t e = lo;
        while (e < n_rings && (d_ring_keys[e] >> 32) == i && !matched) {
          uint32_t part = d_ring_values[e] >> 2;
          uint32_t exterior = parts[geoms[mp] + part] - parts[geoms[mp]];
          // the entries of this polygon: [e, part_end)
          uint32_t part_end = e;
          while (part_end < n_rings && (d_ring_keys[part_end] >> 32) == i &&
                 (d_ring_values[part_end] >> 2) == part) {
            part_end++;
          }
          PointLocation final_location = PointLocation::kOutside;
          if ((d_ring_keys[e] & 0xFFFFFFFFu) == exterior) {
            final_location = location_of(d_ring_values[e]);
            if (final_location == PointLocation::kInside) {
              for (uint32_t h = e + 1; h < part_end; h++) {  // the holes, in ring order
                auto location = location_of(d_ring_values[h]);
                if (location == PointLocation::kBoundary) {
                  final_location = PointLocation::kBoundary;
                  break;
                } else if (location == PointLocation::kInside) {
                  final_location = PointLocation::kOutside;
                  break;
                }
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
          e = part_end;
        }
        if (!matched) IM |= IntersectionMatrix::INTER_EXTER_0D;
        d_ims[i] = IM;
      });
  auto t3 = now();
  if (mode >= 2) {
    std::fprintf(stderr,
                 "rert_split_refine: pairs %zu, candidates %u, rings %u, boxes %.2f ms, collect %.2f ms, "
                 "count %.2f ms, resolve %.2f ms\n",
                 n, n_candidates, n_rings, ms(t00, t0), ms(t0, t1), ms(t1, t2), ms(t2, t3));
  }
  return true;
}

}  // namespace detail
}  // namespace gpuspatial
