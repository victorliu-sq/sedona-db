// ReRT-Mux: split refinement, the launch half (see relate/rert_split_refine.cuh).
//
// In pass RERT_PASS_COLLECT the point-in-multi-polygon launch only generates rays and traverses: one ray per
// polygon of the pair's multi-polygon, and the intersection program records every (pair, box) the ray enters
// instead of testing the box's segments.  A CUDA kernel tests the segments of the recorded boxes afterwards.
#pragma once
#include "gpuspatial/rt/launch_parameters.cuh"
#include "gpuspatial/utils/floating_point.hpp"

#include <optix_device.h>
#include <thrust/binary_search.h>
#include <thrust/distance.h>
#include <thrust/execution_policy.h>

namespace gpuspatial {
namespace detail {

// Intersection program: record the box when it belongs to the pair's multi-polygon and to the ray's polygon.
template <typename PARAMS_T>
__device__ __forceinline__ void RertSplitRefineIntersection(const PARAMS_T& params) {
  auto aabb_id = optixGetPrimitiveIndex();
  auto query_idx = optixGetPayload_0();
  // payload 3: the ray's polygon, or 0xFFFFFFFF for a ray of all polygons (RERT_SPLIT_REFINE_RAYS=2)
  if (params.aabb_multi_poly_ids[aabb_id] != params.query_multi_polygon_ids[query_idx] ||
      (optixGetPayload_3() != 0xFFFFFFFFu &&
       params.aabb_part_ids[aabb_id] != optixGetPayload_3())) {
    return;
  }
  uint32_t at = atomicAdd(params.rert.candidate_count, 1u);
  if (at < params.rert.candidate_capacity) {
    params.rert.candidates[at] =
        (static_cast<unsigned long long>(query_idx) << 32) | aabb_id;
  }
}

// Ray generation program: the rays of the original program's exterior test, for every polygon of the
// multi-polygon (the original stops at the first polygon that holds the point; here nothing is known yet).
template <typename PARAMS_T>
__device__ __forceinline__ void RertSplitRefineRaygen(const PARAMS_T& params) {
  const auto& multi_polygons = params.multi_polygons;
  for (uint32_t i = RERT_LAUNCH_X(params); i < RERT_LAUNCH_END(params, params.query_size);  // ReRT-Mux: RERT_LAUNCH_SCHEDULER
       i += optixGetLaunchDimensions().x) {
    const auto& p = params.points[params.query_point_ids[i]];
    auto multi_polygon_idx = params.query_multi_polygon_ids[i];
    const auto& multi_polygon = multi_polygons[multi_polygon_idx];
    if (p.empty()) continue;
    if (params.rert.rays == 0 && multi_polygon.empty()) continue;
    auto it = thrust::lower_bound(thrust::seq, params.uniq_multi_polygon_ids.begin(),
                                  params.uniq_multi_polygon_ids.end(), multi_polygon_idx);
    uint32_t reordered = thrust::distance(params.uniq_multi_polygon_ids.begin(), it);
    float3 origin;
    origin.x = p.x();
    origin.y = p.y();
    float3 dir = {1, 0, 0};
    const auto& mbr = multi_polygon.get_mbr();
    auto width = mbr.get_max().x() - mbr.get_min().x();
    float tmin = 0;
    float tmax = next_float_from_double(width, 1, 2);
    if (params.rert.rays == 2) {  // one ray for all polygons: their boxes are on one z-plane
      origin.z = params.uniq_part_begins[reordered];
      uint32_t p0 = i, p1 = reordered, p2 = 0, p3 = 0xFFFFFFFFu, p4 = 0, p5 = 0, p6 = 0, p7 = 0;
      optixTrace(params.handle, origin, dir, tmin, tmax, 0, OptixVisibilityMask(255),
                 OPTIX_RAY_FLAG_NONE, 0, 1, 0, p0, p1, p2, p3, p4, p5, p6, p7);
      continue;
    }
    for (uint32_t part = 0; part < multi_polygon.num_polygons(); part++) {
      if (params.rert.rays == 1) {  // only the polygons whose bounding box holds the point
        const double* box = params.rert.part_boxes + 4ull * (params.uniq_part_begins[reordered] + part);
        if (p.x() < box[0] || p.y() < box[1] || p.x() > box[2] || p.y() > box[3]) continue;
      } else if (multi_polygon.get_polygon(part).empty()) {
        continue;
      }
      origin.z = params.uniq_part_begins[reordered] + part;
      uint32_t p0 = i, p1 = reordered, p2 = 0, p3 = part, p4 = 0, p5 = 0, p6 = 0, p7 = 0;
      optixTrace(params.handle, origin, dir, tmin, tmax, 0, OptixVisibilityMask(255),
                 OPTIX_RAY_FLAG_NONE, 0, 1, 0, p0, p1, p2, p3, p4, p5, p6, p7);
    }
  }
}

}  // namespace detail
}  // namespace gpuspatial
