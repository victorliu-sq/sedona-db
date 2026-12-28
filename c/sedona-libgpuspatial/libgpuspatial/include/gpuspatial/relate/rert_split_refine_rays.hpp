// ReRT-Mux: how the collect launch of the split refinement (relate/rert_split_refine.cuh) generates its rays.
//   RERT_SPLIT_REFINE_RAYS=0 (default): one ray per polygon of the pair's multi-polygon;
//   RERT_SPLIT_REFINE_RAYS=1: as 0, but only for the polygons whose bounding box holds the point;
//   RERT_SPLIT_REFINE_RAYS=2: one ray per pair; the boxes of all polygons of a multi-polygon are then built on
//                             one z-plane (relate_bvh.cu), so set it only together with RERT_SPLIT_REFINE.
#pragma once
#include <cstdlib>

namespace gpuspatial {
namespace detail {
inline int RertSplitRefineRays() {
  static int rays = [] {
    const char* v = std::getenv("RERT_SPLIT_REFINE_RAYS");
    return v == nullptr ? 0 : std::atoi(v);
  }();
  return rays;
}
}  // namespace detail
}  // namespace gpuspatial
