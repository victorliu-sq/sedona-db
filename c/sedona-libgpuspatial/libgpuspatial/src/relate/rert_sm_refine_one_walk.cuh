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
// ReRT-Mux: the point x multi-polygon walk on the SMs (relate/rert_sm_refine.cuh) walks the tree once per pair,
// not once per part of the multi-polygon.  On unless RERT_SM_REFINE_ONE_WALK=0, which walks once per part as the
// library's shader does.
//
// The kernel of rert_sm_refine.cuh, like the shader it replaces, takes the parts of the pair's multi-polygon one
// after the other and walks the tree for each (and once more for every hole it has to look at), with a box on
// that part's z-plane.  A multi-polygon of SpatialBench's zones has 115 parts on average and up to 1,404, and a
// point is near very few of them: measured with RERT_SM_REFINE_COUNTS on Q10 and Q11, a pair takes 110 walks of
// 10 steps each and then tests 40 segments.
//
// Here a pair walks once, with a box over the z-planes of all the parts (they are consecutive planes,
// uniq_part_begins), and keeps the boxes of its multi-polygon that the walk reaches.  Then it takes the parts
// that have such a box in ascending order, and for each the outer ring and then the holes that have one in
// ascending order, testing the segments of those boxes: the same segments, the same tests and the same order of
// decisions as the kernel of rert_sm_refine.cuh, which for a part or a ring without a box counts no crossing and
// goes on.  The intersection matrix is the same bit for bit.
//
// A pair keeps at most kRertSmOneWalkBoxes boxes.  A pair whose walk reaches more is done the old way, part by
// part, and so is a multi-polygon of a single part (its one walk is the old way already).
//
// Included by relate/rert_sm_refine.cuh, inside namespace gpuspatial::detail.

// Unset or 1: on; 0: off.  More values only take a part of the work away to time the rest (a diagnosis; the
// answers are then wrong): 2: the segments of the boxes are not tested; 3: the tree is not walked; 4: a pair
// only reads its two ids; 5: and finds its multi-polygon among the unique ones; 6: and reads its point.
inline int RertSmRefineOneWalkMode() {
  static const int mode = [] {
    const char* value = std::getenv("RERT_SM_REFINE_ONE_WALK");
    return value == nullptr ? 1 : std::atoi(value);
  }();
  return mode;
}
inline bool RertSmRefineOneWalk() { return RertSmRefineOneWalkMode() > 0; }

constexpr uint32_t kRertSmOneWalkBoxes = 64;

template <typename POINT_T, typename INDEX_T>
void RertSmRefineOneWalkLaunch(const rmm::cuda_stream_view& stream, const rert::SmView view,
                               const LaunchParamsPointMultiPolygonQuery<POINT_T, INDEX_T>& params) {
  const int mode = RertSmRefineOneWalkMode();
  auto pair = [=] __device__(uint32_t i) {
    const auto& multi_polygons = params.multi_polygons;
    auto point_idx = params.query_point_ids[i];
    auto multi_polygon_idx = params.query_multi_polygon_ids[i];
    if (mode == 4) {
      const_cast<int&>(params.IMs[i]) = static_cast<int>(point_idx ^ multi_polygon_idx);
      return;
    }

    auto it = thrust::lower_bound(thrust::seq, params.uniq_multi_polygon_ids.begin(),
                                  params.uniq_multi_polygon_ids.end(), multi_polygon_idx);
    uint32_t reordered_multi_polygon_idx = thrust::distance(params.uniq_multi_polygon_ids.begin(), it);
    if (mode == 5 || mode == 6) {
      int out = static_cast<int>(reordered_multi_polygon_idx);
      if (mode == 6 && !params.points.empty()) {
        const auto& p = params.points[point_idx];
        out += static_cast<int>(p.x() + p.y());
      }
      const_cast<int&>(params.IMs[i]) = out;
      return;
    }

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
      const bool any_polygon = !multi_polygon.empty();
      if (!any_polygon) {
        IM |= IntersectionMatrix::INTER_EXTER_0D;
      }
      const uint32_t parts = multi_polygon.num_polygons();
      const uint32_t plane0 = params.uniq_part_begins[reordered_multi_polygon_idx];

      // one walk over the planes of all the parts: the boxes of the multi-polygon it reaches
      uint32_t kept[kRertSmOneWalkBoxes];
      uint32_t n_kept = 0;
      bool one_walk = parts > 1;
      if (one_walk) {
        cuBQL::box3f all = RertSmRayBox(static_cast<float>(p.x()), static_cast<float>(p.y()),
                                        static_cast<float>(plane0), tmax);
        all.upper.z = static_cast<float>(plane0 + parts - 1);
        auto keep = [&](const uint32_t* boxes, size_t n) -> int {
          for (size_t k = 0; k < n; k++) {
            const uint32_t aabb_id = boxes[k];
            if (params.aabb_multi_poly_ids[aabb_id] != multi_polygon_idx) continue;
            if (n_kept == kRertSmOneWalkBoxes) {
              one_walk = false;  // more than a pair keeps: this pair part by part
              return CUBQL_TERMINATE_TRAVERSAL;
            }
            kept[n_kept++] = aabb_id;
          }
          return CUBQL_CONTINUE_TRAVERSAL;
        };
        if (mode != 3) rert::SmForEachLeaf(view, all, keep);
      }

      if (one_walk) {
        // every part visited sets these two, and the old way visits at least one part that is not empty
        // whenever there is one
        if (any_polygon) {
          IM |= IntersectionMatrix::EXTER_INTER_2D | IntersectionMatrix::EXTER_BOUND_1D;
        }
        const uint32_t kNone = 0xffffffffu;
        auto locate_in_ring = [&](const auto& polygon, uint32_t part, uint32_t ring_idx) -> PointLocation {
          RayCrossingCounter locator;
          locator.Init();
          auto ring = polygon.get_ring(ring_idx);
          for (uint32_t k = 0; k < n_kept; k++) {
            const uint32_t aabb_id = kept[k];
            if (params.aabb_part_ids[aabb_id] != part || params.aabb_ring_ids[aabb_id] != ring_idx) {
              continue;
            }
            if (mode == 2) continue;
            const auto& vertex_offsets = params.aabb_vertex_offsets[aabb_id];
            for (auto v = vertex_offsets.first; v < vertex_offsets.second; ++v) {
              locator.countSegment(p, ring.get_point(v), ring.get_point(v + 1));
            }
          }
          return locator.location();
        };
        // the parts that have a box, in ascending order; a part without one is outside and is passed over
        uint32_t from_part = 0;
        while (true) {
          uint32_t part = kNone;
          for (uint32_t k = 0; k < n_kept; k++) {
            const uint32_t id = params.aabb_part_ids[kept[k]];
            if (id >= from_part && id < part) part = id;
          }
          if (part == kNone) break;
          auto polygon = multi_polygon.get_polygon(part);
          // test exterior
          auto location = locate_in_ring(polygon, part, 0);
          PointLocation final_location = location;
          if (location == PointLocation::kInside) {
            // test interior: the holes that have a box, in ascending order; a hole without one is outside
            uint32_t from_ring = 1;
            while (true) {
              uint32_t ring = kNone;
              for (uint32_t k = 0; k < n_kept; k++) {
                if (params.aabb_part_ids[kept[k]] != part) continue;
                const uint32_t id = params.aabb_ring_ids[kept[k]];
                if (id >= from_ring && id < ring) ring = id;
              }
              if (ring == kNone) break;
              location = locate_in_ring(polygon, part, ring);
              if (location == PointLocation::kBoundary) {
                final_location = PointLocation::kBoundary;
                break;
              } else if (location == PointLocation::kInside) {
                final_location = PointLocation::kOutside;
                break;
              }
              from_ring = ring + 1;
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
          from_part = part + 1;
        }
      } else {
        // part by part, as the kernel of rert_sm_refine.cuh
        for (uint32_t part = 0; part < parts; part++) {
          auto polygon = multi_polygon.get_polygon(part);
          if (polygon.empty()) continue;
          IM |= IntersectionMatrix::EXTER_INTER_2D | IntersectionMatrix::EXTER_BOUND_1D;
          // each polygon takes a z-plane
          const cuBQL::box3f ray = RertSmRayBox(static_cast<float>(p.x()), static_cast<float>(p.y()),
                                                static_cast<float>(plane0 + part), tmax);
          auto locate_in_ring = [&](uint32_t ring_idx) -> PointLocation {
            RayCrossingCounter locator;
            locator.Init();
            auto ring = polygon.get_ring(ring_idx);
            auto leaf = [&](const uint32_t* boxes, size_t n) -> int {
              for (size_t k = 0; k < n; k++) {
                const uint32_t aabb_id = boxes[k];
                // the box is not of the pair's multi-polygon, polygon and ring
                if (params.aabb_multi_poly_ids[aabb_id] != multi_polygon_idx ||
                    params.aabb_part_ids[aabb_id] != part || params.aabb_ring_ids[aabb_id] != ring_idx) {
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
    RertSmForEachPulled(stream, static_cast<uint32_t>(params.query_size), pull, pair);
  } else {
    RertSmForEach(stream, static_cast<uint32_t>(params.query_size), pair);
  }
}
