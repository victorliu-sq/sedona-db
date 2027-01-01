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
// ReRT-Mux: RERT_SM_REFINE_COUNTS=<file>, a diagnosis of the point x multi-polygon walk on the SMs
// (relate/rert_sm_refine.cuh): what every pair of a walk costs, and how unevenly.
//
// Before the walk of a call, a second kernel does the same work for every pair and counts instead of writing the
// intersection matrix: the multi-polygon's parts, the walks started (one per part and ring tried), the steps of
// those walks (a step reads one pair of sibling nodes), the boxes the leaves reached held, those of the pair's
// own part and ring, and the segments tested.  The counts are brought to the host and one line per call is
// appended to the file.  It makes the call wait for the device and runs the work twice, so a run with it is not
// a measurement of time.
//
// Included by relate/rert_sm_refine.cuh, inside namespace gpuspatial::detail.

inline const char* RertSmRefineCountsPath() {
  static const char* path = std::getenv("RERT_SM_REFINE_COUNTS");
  return (path != nullptr && path[0] != 0) ? path : nullptr;
}

// rert::SmForEachLeaf, counting the steps of the walk
template <typename LEAF>
__device__ __forceinline__ void RertSmCountedForEachLeaf(const rert::SmView& view,
                                                         const cuBQL::box3f& queryBox, LEAF& leaf,
                                                         uint32_t& steps) {
  if (view.n_boxes == 0) return;
  if (view.n_boxes == 1) {
    const uint32_t only = 0;
    leaf(&only, size_t(1));
    return;
  }
  using node_t = typename cuBQL::BinaryBVH<float, 3>::Node;
  using admin_t = typename node_t::Admin;
  const node_t* nodes = view.bvh.nodes;
  admin_t stack[65];
  uint32_t top = 0;
  admin_t node = nodes[0].admin;
  while (true) {
    bool atLeaf = true;
    while (node.count == 0) {
      steps++;
      const node_t* pair = nodes + node.offset;
      const node_t n0 = pair[0];
      const node_t n1 = pair[1];
      const bool o0 = !(cuBQL::any_less_than(queryBox.upper, n0.bounds.lower) |
                        cuBQL::any_less_than(n0.bounds.upper, queryBox.lower));
      const bool o1 = !(cuBQL::any_less_than(queryBox.upper, n1.bounds.lower) |
                        cuBQL::any_less_than(n1.bounds.upper, queryBox.lower));
      if (!(o0 | o1)) {
        atLeaf = false;
        break;
      }
      stack[top] = n1.admin;
      top += (uint32_t)(o0 & o1);
      node.offsetAndCountBits = o0 ? n0.admin.offsetAndCountBits : n1.admin.offsetAndCountBits;
    }
    if (atLeaf) leaf(view.bvh.primIDs + node.offset, (size_t)node.count);
    if (top == 0) return;
    node = stack[--top];
  }
}

template <typename POINT_T, typename INDEX_T>
void RertSmRefineCounts(const rmm::cuda_stream_view& stream, const rert::SmIndex& index,
                        const LaunchParamsPointMultiPolygonQuery<POINT_T, INDEX_T>& params,
                        const char* path) {
  const size_t n = params.query_size;
  if (n == 0) return;
  const auto view = rert::SmViewOf(index);
  enum { kParts, kWalks, kSteps, kBoxes, kOwnBoxes, kSegments, kOneSteps, kOneBoxes, kKinds };
  rmm::device_uvector<uint32_t> counts(n * kKinds, stream);
  uint32_t* out = counts.data();
  RertSmForEach(
      stream, static_cast<uint32_t>(n),
      [=] __device__(uint32_t i) {
        auto point_idx = params.query_point_ids[i];
        auto multi_polygon_idx = params.query_multi_polygon_ids[i];
        auto it = thrust::lower_bound(thrust::seq, params.uniq_multi_polygon_ids.begin(),
                                      params.uniq_multi_polygon_ids.end(), multi_polygon_idx);
        uint32_t reordered_multi_polygon_idx =
            thrust::distance(params.uniq_multi_polygon_ids.begin(), it);
        const auto& multi_polygon = params.multi_polygons[multi_polygon_idx];
        uint32_t walks = 0, steps = 0, boxes = 0, own_boxes = 0, segments = 0;
        uint32_t one_steps = 0, one_boxes = 0;

        auto handle_point = [&](const POINT_T& p) {
          if (p.empty()) return;
          const auto& mbr = multi_polygon.get_mbr();
          auto width = mbr.get_max().x() - mbr.get_min().x();
          float tmax = next_float_from_double(width, 1, 2);
          {
            // what RERT_SM_REFINE_ONE_WALK would do: one walk with a box over the planes of all the parts
            const uint32_t plane0 = params.uniq_part_begins[reordered_multi_polygon_idx];
            cuBQL::box3f all = RertSmRayBox(static_cast<float>(p.x()), static_cast<float>(p.y()),
                                            static_cast<float>(plane0), tmax);
            all.upper.z = static_cast<float>(plane0 + multi_polygon.num_polygons() - 1);
            auto collect = [&](const uint32_t* leaf_boxes, size_t count) -> int {
              for (size_t k = 0; k < count; k++) {
                one_boxes += params.aabb_multi_poly_ids[leaf_boxes[k]] == multi_polygon_idx;
              }
              return CUBQL_CONTINUE_TRAVERSAL;
            };
            RertSmCountedForEachLeaf(view, all, collect, one_steps);
          }
          for (uint32_t part = 0; part < multi_polygon.num_polygons(); part++) {
            auto polygon = multi_polygon.get_polygon(part);
            if (polygon.empty()) continue;
            const cuBQL::box3f ray = RertSmRayBox(
                static_cast<float>(p.x()), static_cast<float>(p.y()),
                static_cast<float>(params.uniq_part_begins[reordered_multi_polygon_idx] + part),
                tmax);
            auto locate_in_ring = [&](uint32_t ring_idx) -> PointLocation {
              RayCrossingCounter locator;
              locator.Init();
              auto ring = polygon.get_ring(ring_idx);
              auto leaf = [&](const uint32_t* leaf_boxes, size_t count) -> int {
                for (size_t k = 0; k < count; k++) {
                  const uint32_t aabb_id = leaf_boxes[k];
                  boxes++;
                  if (params.aabb_multi_poly_ids[aabb_id] != multi_polygon_idx ||
                      params.aabb_part_ids[aabb_id] != part ||
                      params.aabb_ring_ids[aabb_id] != ring_idx) {
                    continue;
                  }
                  own_boxes++;
                  const auto& vertex_offsets = params.aabb_vertex_offsets[aabb_id];
                  for (auto v = vertex_offsets.first; v < vertex_offsets.second; ++v) {
                    segments++;
                    locator.countSegment(p, ring.get_point(v), ring.get_point(v + 1));
                  }
                }
                return CUBQL_CONTINUE_TRAVERSAL;
              };
              walks++;
              RertSmCountedForEachLeaf(view, ray, leaf, steps);
              return locator.location();
            };
            auto location = locate_in_ring(0);
            PointLocation final_location = location;
            if (location == PointLocation::kInside) {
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
            if (final_location == PointLocation::kInside ||
                final_location == PointLocation::kBoundary) {
              break;
            }
          }
        };
        if (!params.points.empty()) {
          handle_point(params.points[point_idx]);
        } else if (!params.multi_points.empty()) {
          auto mp = params.multi_points[point_idx];
          for (uint32_t j = 0; j < mp.num_points(); j++) handle_point(mp.get_point(j));
        }
        out[i * kKinds + kParts] = multi_polygon.num_polygons();
        out[i * kKinds + kWalks] = walks;
        out[i * kKinds + kSteps] = steps;
        out[i * kKinds + kBoxes] = boxes;
        out[i * kKinds + kOwnBoxes] = own_boxes;
        out[i * kKinds + kSegments] = segments;
        out[i * kKinds + kOneSteps] = one_steps;
        out[i * kKinds + kOneBoxes] = one_boxes;
      });
  std::vector<uint32_t> host(n * kKinds);
  std::vector<INDEX_T> ids(n);
  CUDA_CHECK(cudaMemcpyAsync(host.data(), counts.data(), host.size() * sizeof(uint32_t),
                             cudaMemcpyDeviceToHost, stream.value()));
  CUDA_CHECK(cudaMemcpyAsync(ids.data(), params.query_multi_polygon_ids, n * sizeof(INDEX_T),
                             cudaMemcpyDeviceToHost, stream.value()));
  CUDA_CHECK(cudaStreamSynchronize(stream.value()));

  // a pair's cost: the steps of its walks plus the segments it tested (both read memory the walk does not
  // share with its neighbours)
  auto cost = [&](size_t i) {
    return uint64_t(host[i * kKinds + kSteps]) + host[i * kKinds + kSegments];
  };
  uint64_t total[kKinds] = {0}, most[kKinds] = {0};
  uint64_t cost_total = 0, cost_max = 0, several_parts = 0, distinct = 0, over16 = 0, over64 = 0;
  std::vector<uint64_t> costs(n);
  for (size_t i = 0; i < n; i++) {
    for (int k = 0; k < kKinds; k++) {
      total[k] += host[i * kKinds + k];
      most[k] = std::max<uint64_t>(most[k], host[i * kKinds + k]);
    }
    costs[i] = cost(i);
    cost_total += costs[i];
    cost_max = std::max(cost_max, costs[i]);
    several_parts += host[i * kKinds + kParts] > 1;
    distinct += i == 0 || ids[i] != ids[i - 1];
    over16 += host[i * kKinds + kOneBoxes] > 16;
    over64 += host[i * kKinds + kOneBoxes] > 64;
  }
  // how much of the threads' time is work, if a group of threads is held until its slowest pair is done:
  // the pairs' cost over (threads of a group x the largest cost in the group), for a warp and for a block
  auto held = [&](size_t group) {
    uint64_t sum = 0;
    for (size_t begin = 0; begin < n; begin += group) {
      uint64_t largest = 0;
      for (size_t i = begin; i < std::min(n, begin + group); i++) largest = std::max(largest, costs[i]);
      sum += largest * group;
    }
    return sum;
  };
  const uint64_t held_warp = held(32), held_block = held(kRertSmBlock);
  std::vector<uint64_t> sorted(costs);
  std::sort(sorted.begin(), sorted.end());
  auto top_share = [&](double fraction) {
    uint64_t sum = 0;
    const size_t from = n - std::max<size_t>(1, size_t(n * fraction));
    for (size_t i = from; i < n; i++) sum += sorted[i];
    return cost_total == 0 ? 0.0 : 100.0 * sum / cost_total;
  };
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  FILE* file = std::fopen(path, "a");
  if (file == nullptr) return;
  std::fprintf(file,
               "pairs %zu, multi-polygons %llu, boxes in the tree %u | per pair: parts %.2f (most %llu, "
               "several in %.1f%% of the pairs), walks %.2f (most %llu), steps %.1f (most %llu), boxes in "
               "leaves %.1f, of them its own %.1f, segments %.1f (most %llu) | steps per walk %.1f | cost "
               "(steps + segments) per pair: mean %.1f, median %llu, 90%% %llu, 99%% %llu, most %llu; the "
               "costliest 1%% of the pairs are %.1f%% of the cost, the costliest 10%% are %.1f%% | work while "
               "held: warp %.1f%%, block %.1f%% | with one walk per pair: steps %.1f (most %llu), boxes of the "
               "multi-polygon reached %.2f (most %llu; more than 16 in %.3f%% of the pairs, more than 64 in "
               "%.3f%%)\n",
               n, (unsigned long long)distinct, view.n_boxes, double(total[kParts]) / n,
               (unsigned long long)most[kParts], 100.0 * several_parts / n, double(total[kWalks]) / n,
               (unsigned long long)most[kWalks], double(total[kSteps]) / n,
               (unsigned long long)most[kSteps], double(total[kBoxes]) / n, double(total[kOwnBoxes]) / n,
               double(total[kSegments]) / n, (unsigned long long)most[kSegments],
               total[kWalks] == 0 ? 0.0 : double(total[kSteps]) / total[kWalks], double(cost_total) / n,
               (unsigned long long)sorted[n / 2], (unsigned long long)sorted[size_t(n * 0.9)],
               (unsigned long long)sorted[size_t(n * 0.99)], (unsigned long long)cost_max, top_share(0.01),
               top_share(0.1), held_warp == 0 ? 0.0 : 100.0 * cost_total / held_warp,
               held_block == 0 ? 0.0 : 100.0 * cost_total / held_block, double(total[kOneSteps]) / n,
               (unsigned long long)most[kOneSteps], double(total[kOneBoxes]) / n,
               (unsigned long long)most[kOneBoxes], 100.0 * over16 / n, 100.0 * over64 / n);
  std::fclose(file);
}
