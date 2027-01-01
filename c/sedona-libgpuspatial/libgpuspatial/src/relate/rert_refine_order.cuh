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
// ReRT-Mux: the order of the pairs of a point x multi-polygon refinement, RERT_SM_REFINE_ORDER=0|1|2 (unset: 1).
//
// The library sorts the pairs by multi-polygon (relate_rt.cu), and within a multi-polygon they stay in the order
// the filter found them, which says nothing about where the points are.  The threads of a warp then walk to
// different leaves of the tree and read different segments.
//
// Here the pairs of a multi-polygon are also ordered by where the point is in the multi-polygon's box, so that
// the threads of a warp read the same nodes and the same segments:
//   1  by the point's cell on a Z-order curve (a 65536 x 65536 grid over the box of the multi-polygon)
//   2  by the point's row and then its column in that grid
//   0  as the library comes
// Only the order of the pairs changes; every pair is evaluated as before.  The pairs are sorted before the
// refinement goes to the RT cores or to the SMs, so the order is that of both.
//
// Included by relate/relate_rt.cu.
#include "gpuspatial/geom/multi_polygon.hpp"
#include "gpuspatial/geom/point.hpp"

#include "rmm/cuda_stream_view.hpp"
#include "rmm/device_uvector.hpp"
#include "rmm/exec_policy.hpp"

#include <thrust/sort.h>
#include <thrust/transform.h>

#include <cstdint>
#include <cstdlib>

namespace gpuspatial {
namespace detail {

inline int RertSmRefineOrder() {
  static const int order = [] {
    const char* value = std::getenv("RERT_SM_REFINE_ORDER");
    return value == nullptr ? 1 : std::atoi(value);
  }();
  return order;
}

// Sorts the pairs by multi-polygon and, within one, by where the point is.  false: the switch is off or the probe
// side is not points, and the caller sorts as the library does.
template <typename POINT_T, typename INDEX_T>
bool RertSmRefineOrderPairs(const rmm::cuda_stream_view& stream,
                            const PointArrayView<POINT_T, INDEX_T>& points,
                            const MultiPolygonArrayView<POINT_T, INDEX_T>& multi_polygons,
                            rmm::device_uvector<INDEX_T>& point_ids,
                            rmm::device_uvector<INDEX_T>& multi_poly_ids) {
  const int order = RertSmRefineOrder();
  if (order <= 0 || points.empty()) return false;
  rmm::device_uvector<uint64_t> keys(point_ids.size(), stream);
  auto mbrs = multi_polygons.get_mbrs();
  thrust::transform(
      rmm::exec_policy_nosync(stream), point_ids.begin(), point_ids.end(), multi_poly_ids.begin(),
      keys.begin(), [=] __device__(INDEX_T point_id, INDEX_T multi_poly_id) -> uint64_t {
        const auto& p = points[point_id];
        const auto& mbr = mbrs[multi_poly_id];
        auto cell = [](double v, double lo, double hi) -> uint32_t {
          const double t = (v - lo) / (hi - lo) * 65536.0;
          if (!(t > 0.0)) return 0u;  // left of the box, an empty point or a box without width
          return t >= 65535.0 ? 65535u : static_cast<uint32_t>(t);
        };
        const uint32_t cx = cell(p.x(), mbr.get_min().x(), mbr.get_max().x());
        const uint32_t cy = cell(p.y(), mbr.get_min().y(), mbr.get_max().y());
        uint32_t low;
        if (order == 2) {
          low = (cy << 16) | cx;
        } else {
          auto spread = [](uint32_t v) -> uint32_t {  // the 16 bits of v on the even bits
            v = (v | (v << 8)) & 0x00ff00ffu;
            v = (v | (v << 4)) & 0x0f0f0f0fu;
            v = (v | (v << 2)) & 0x33333333u;
            v = (v | (v << 1)) & 0x55555555u;
            return v;
          };
          low = (spread(cy) << 1) | spread(cx);
        }
        return (static_cast<uint64_t>(multi_poly_id) << 32) | low;
      });
  thrust::sort_by_key(rmm::exec_policy_nosync(stream), keys.begin(), keys.end(), point_ids.begin());
  thrust::transform(rmm::exec_policy_nosync(stream), keys.begin(), keys.end(), multi_poly_ids.begin(),
                    [] __device__(uint64_t key) -> INDEX_T { return static_cast<INDEX_T>(key >> 32); });
  return true;
}

}  // namespace detail
}  // namespace gpuspatial
