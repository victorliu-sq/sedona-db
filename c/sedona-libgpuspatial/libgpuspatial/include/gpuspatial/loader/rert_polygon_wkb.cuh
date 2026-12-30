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

// ReRT-Mux: decode the WKB of polygons and multi-polygons on the device.
//
// ParallelWkbLoader::Parse reads every geometry on the CPU (GeoArrow's WKB reader, then one push_back per vertex
// and one box update per vertex) and copies the result to the device.  With RERT_GPU_DECODE_POLYGON_WKB=1 in the
// environment, a batch whose geometries are all polygons or multi-polygons is sent to the device as its WKB bytes
// and read there:
//
//   1. one device thread per geometry walks the geometry's headers (it hops from ring to ring, it does not touch the
//      vertices) and counts its polygons, rings and vertices;
//   2. prefix sums give every geometry its place in the output;
//   3. the same walk writes the number of rings of every polygon, the number of vertices of every ring, and where
//      in the bytes every ring's vertices start;
//   4. one device thread per vertex copies the vertex (the work is split by vertices, not by geometries, so one
//      geometry with a million vertices is no heavier than a million small ones);
//   5. one device thread per geometry computes the geometry's box.
//
// The output is what the CPU path appends to DeviceParsedGeometries, value for value: the same counts, the same
// vertices (the eight bytes of a coordinate are the double), and a box that is expanded by the vertices cast to
// float in the same order.  Anything this does not read (a null, big-endian WKB, Z or M, an SRID, another geometry
// type, bytes that end early) makes it return false with nothing appended, and the caller takes the CPU path.

#include "gpuspatial/geom/box.hpp"
#include "gpuspatial/geom/point.hpp"
#include "gpuspatial/utils/cuda_utils.hpp"
#include "gpuspatial/utils/exception.hpp"

#include "nanoarrow/nanoarrow.hpp"

#include "rmm/cuda_stream_view.hpp"
#include "rmm/device_uvector.hpp"
#include "rmm/exec_policy.hpp"

#include <thrust/binary_search.h>
#include <thrust/count.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace gpuspatial {

inline bool RertGpuDecodePolygonWkbSwitch() {
  static const bool enabled = [] {
    const char* v = std::getenv("RERT_GPU_DECODE_POLYGON_WKB");
    return v != nullptr && v[0] == '1';
  }();
  return enabled;
}

namespace rert_polygon_wkb {

// A batch whose WKB lies in more runs of consecutive bytes than this is first copied into one run on the host.
constexpr size_t kMostRuns = 64;
constexpr uint32_t kBad = 0xFFFFFFFFu;

DEV_HOST_INLINE uint32_t ReadU32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

DEV_HOST_INLINE double ReadF64(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 7; i >= 0; i--) {
    v = (v << 8) | p[i];
  }
  double d;
  memcpy(&d, &v, sizeof(d));
  return d;
}

// Walks the headers of one little-endian XY polygon or multi-polygon of `size` bytes at `p`.  Calls
// on_part(part, rings) for every polygon and on_ring(ring, vertices, offset of its first vertex in p) for every
// ring, in order.  Returns false if the bytes are not such a geometry (allow_multi false: not a polygon).
template <typename ON_PART, typename ON_RING>
DEV_HOST_INLINE bool Walk(const uint8_t* p, uint64_t size, bool allow_multi, uint32_t& parts,
                          uint32_t& rings, uint64_t& points, ON_PART on_part,
                          ON_RING on_ring) {
  parts = 0;
  rings = 0;
  points = 0;
  if (size < 9 || p[0] != 1) return false;
  uint32_t type = ReadU32(p + 1);
  uint32_t n_parts;
  uint64_t off;
  bool multi = type == 6;
  if (type == 3) {
    n_parts = 1;
    off = 0;  // the polygon's own header is read below
  } else if (multi && allow_multi) {
    n_parts = ReadU32(p + 5);
    off = 9;
  } else {
    return false;
  }
  for (uint32_t part = 0; part < n_parts; part++) {
    if (off + 9 > size || p[off] != 1 || ReadU32(p + off + 1) != 3) return false;
    uint32_t n_rings = ReadU32(p + off + 5);
    off += 9;
    on_part(part, n_rings);
    for (uint32_t r = 0; r < n_rings; r++) {
      if (off + 4 > size) return false;
      uint64_t n_points = ReadU32(p + off);
      off += 4;
      if (off + 16 * n_points > size) return false;
      on_ring(rings, static_cast<uint32_t>(n_points), off);
      off += 16 * n_points;
      rings++;
      points += n_points;
    }
    parts++;
  }
  return true;
}

}  // namespace rert_polygon_wkb

/**
 * Decode the rows [begin, end) of array_view, polygons (multi false) or polygons and multi-polygons (multi true),
 * on the device, and append them to the vectors of a DeviceParsedGeometries.
 *
 * @param multi the loader's geometry type is MultiPolygon: a polygon is one part; false: it is Polygon, and
 * num_parts is not written
 * @return false, with nothing appended, if a row is not read by this decoder
 */
template <typename POINT_T, typename INDEX_T, typename MBR_T, typename OFFSET_IT>
bool RertDecodePolygonWkb(rmm::cuda_stream_view stream, const ArrowArrayView* array_view,
                          OFFSET_IT begin, OFFSET_IT end, bool multi,
                          rmm::device_uvector<INDEX_T>& num_parts,
                          rmm::device_uvector<INDEX_T>& num_rings,
                          rmm::device_uvector<INDEX_T>& num_points,
                          rmm::device_uvector<POINT_T>& vertices,
                          rmm::device_uvector<MBR_T>& mbrs) {
  using namespace rert_polygon_wkb;
  if constexpr (POINT_T::n_dim != 2 || sizeof(POINT_T) != 16) {
    return false;
  } else {
    size_t n = std::distance(begin, end);
    if (n == 0 || n >= kBad || array_view->null_count != 0) return false;

    // where the WKB of every row is on the host, and where it will be on the device
    std::vector<uint64_t> h_row_offset(n + 1);
    std::vector<std::pair<const uint8_t*, uint64_t>> runs;
    uint64_t total_bytes = 0;
    for (size_t i = 0; i < n; i++) {
      auto item = ArrowArrayViewGetBytesUnsafe(array_view, *(begin + i));
      const uint8_t* data = item.data.as_uint8;
      uint64_t size = item.size_bytes;
      h_row_offset[i] = total_bytes;
      total_bytes += size;
      if (!runs.empty() && runs.back().first + runs.back().second == data) {
        runs.back().second += size;
      } else {
        runs.emplace_back(data, size);
      }
    }
    h_row_offset[n] = total_bytes;
    if (total_bytes == 0) return false;

    rmm::device_uvector<uint8_t> bytes(total_bytes, stream);
    std::vector<uint8_t> gathered;
    if (runs.size() > kMostRuns) {
      gathered.resize(total_bytes);
      uint64_t at = 0;
      for (auto& run : runs) {
        memcpy(gathered.data() + at, run.first, run.second);
        at += run.second;
      }
      CUDA_CHECK(cudaMemcpyAsync(bytes.data(), gathered.data(), total_bytes,
                                 cudaMemcpyHostToDevice, stream.value()));
    } else {
      uint64_t at = 0;
      for (auto& run : runs) {
        CUDA_CHECK(cudaMemcpyAsync(bytes.data() + at, run.first, run.second,
                                   cudaMemcpyHostToDevice, stream.value()));
        at += run.second;
      }
    }
    rmm::device_uvector<uint64_t> row_offset(n + 1, stream);
    CUDA_CHECK(cudaMemcpyAsync(row_offset.data(), h_row_offset.data(),
                               sizeof(uint64_t) * (n + 1), cudaMemcpyHostToDevice,
                               stream.value()));

    const uint8_t* p_bytes = bytes.data();
    const uint64_t* p_row_offset = row_offset.data();
    auto policy = rmm::exec_policy_nosync(stream);
    auto rows = thrust::make_counting_iterator<uint32_t>(0);

    // 1. count the polygons, rings and vertices of every geometry
    rmm::device_uvector<uint32_t> geom_parts(n, stream);
    rmm::device_uvector<uint32_t> geom_rings(n, stream);
    rmm::device_uvector<uint32_t> geom_points(n, stream);
    {
      uint32_t* p_parts = geom_parts.data();
      uint32_t* p_rings = geom_rings.data();
      uint32_t* p_points = geom_points.data();
      thrust::for_each(policy, rows, rows + n, [=] __device__(uint32_t g) {
        uint32_t parts, rings;
        uint64_t points;
        bool ok = Walk(
            p_bytes + p_row_offset[g], p_row_offset[g + 1] - p_row_offset[g], multi, parts,
            rings, points, [](uint32_t, uint32_t) {}, [](uint32_t, uint32_t, uint64_t) {});
        if (!ok || points >= kBad) {
          parts = kBad;
          rings = 0;
          points = 0;
        }
        p_parts[g] = parts;
        p_rings[g] = rings;
        p_points[g] = static_cast<uint32_t>(points);
      });
    }
    if (thrust::count(policy, geom_parts.begin(), geom_parts.end(), kBad) != 0) {
      stream.synchronize();  // the copies above read host vectors of this call
      return false;
    }
    uint64_t total_parts = thrust::reduce(policy, geom_parts.begin(), geom_parts.end(),
                                          uint64_t{0}, thrust::plus<uint64_t>());
    uint64_t total_rings = thrust::reduce(policy, geom_rings.begin(), geom_rings.end(),
                                          uint64_t{0}, thrust::plus<uint64_t>());
    uint64_t total_points = thrust::reduce(policy, geom_points.begin(), geom_points.end(),
                                           uint64_t{0}, thrust::plus<uint64_t>());
    if (total_parts >= kBad || total_rings >= kBad || total_points >= kBad) {
      stream.synchronize();
      return false;
    }

    // 2. the place of every geometry in the output
    rmm::device_uvector<uint32_t> part_base(n, stream);
    rmm::device_uvector<uint32_t> ring_base(n, stream);
    rmm::device_uvector<uint32_t> point_base(n, stream);
    thrust::exclusive_scan(policy, geom_parts.begin(), geom_parts.end(), part_base.begin());
    thrust::exclusive_scan(policy, geom_rings.begin(), geom_rings.end(), ring_base.begin());
    thrust::exclusive_scan(policy, geom_points.begin(), geom_points.end(),
                           point_base.begin());

    size_t prev_parts = num_parts.size();
    size_t prev_rings = num_rings.size();
    size_t prev_ring_points = num_points.size();
    size_t prev_vertices = vertices.size();
    size_t prev_mbrs = mbrs.size();
    if (multi) num_parts.resize(prev_parts + n, stream);
    num_rings.resize(prev_rings + total_parts, stream);
    num_points.resize(prev_ring_points + total_rings, stream);
    vertices.resize(prev_vertices + total_points, stream);
    mbrs.resize(prev_mbrs + n, stream);

    // 3. the rings of every polygon, the vertices of every ring, and where every ring's vertices start
    rmm::device_uvector<uint64_t> ring_src(total_rings, stream);
    {
      INDEX_T* p_num_parts = multi ? num_parts.data() + prev_parts : nullptr;
      INDEX_T* p_num_rings = num_rings.data() + prev_rings;
      INDEX_T* p_num_points = num_points.data() + prev_ring_points;
      uint64_t* p_ring_src = ring_src.data();
      const uint32_t* p_parts = geom_parts.data();
      const uint32_t* p_part_base = part_base.data();
      const uint32_t* p_ring_base = ring_base.data();
      thrust::for_each(policy, rows, rows + n, [=] __device__(uint32_t g) {
        uint32_t parts, rings;
        uint64_t points;
        if (p_num_parts != nullptr) p_num_parts[g] = p_parts[g];
        uint64_t row = p_row_offset[g];
        uint32_t part0 = p_part_base[g];
        uint32_t ring0 = p_ring_base[g];
        Walk(
            p_bytes + row, p_row_offset[g + 1] - row, multi, parts, rings, points,
            [=](uint32_t part, uint32_t n_rings) { p_num_rings[part0 + part] = n_rings; },
            [=](uint32_t ring, uint32_t n_points, uint64_t off) {
              p_num_points[ring0 + ring] = n_points;
              p_ring_src[ring0 + ring] = row + off;
            });
      });
    }

    // 4. the vertices, one device thread each
    rmm::device_uvector<uint32_t> ring_start(total_rings, stream);
    thrust::exclusive_scan(policy, num_points.begin() + prev_ring_points, num_points.end(),
                           ring_start.begin());
    {
      const uint32_t* p_ring_start = ring_start.data();
      const uint64_t* p_ring_src = ring_src.data();
      POINT_T* p_vertices = vertices.data() + prev_vertices;
      uint32_t n_rings = static_cast<uint32_t>(total_rings);
      thrust::for_each(policy, rows, rows + total_points, [=] __device__(uint32_t i) {
        // the last ring that starts at or before vertex i (rings without vertices share a start with the next)
        uint32_t lo = 0, hi = n_rings;
        while (hi - lo > 1) {
          uint32_t mid = lo + (hi - lo) / 2;
          if (p_ring_start[mid] <= i) {
            lo = mid;
          } else {
            hi = mid;
          }
        }
        const uint8_t* src = p_bytes + p_ring_src[lo] + 16ull * (i - p_ring_start[lo]);
        POINT_T point;
        point.set_coordinate(0, ReadF64(src));
        point.set_coordinate(1, ReadF64(src + 8));
        p_vertices[i] = point;
      });
    }

    // 5. the box of every geometry
    {
      const POINT_T* p_vertices = vertices.data() + prev_vertices;
      const uint32_t* p_points = geom_points.data();
      const uint32_t* p_point_base = point_base.data();
      MBR_T* p_mbrs = mbrs.data() + prev_mbrs;
      thrust::for_each(policy, rows, rows + n, [=] __device__(uint32_t g) {
        MBR_T mbr;
        mbr.set_empty();
        const POINT_T* v = p_vertices + p_point_base[g];
        for (uint32_t i = 0; i < p_points[g]; i++) {
          mbr.Expand(v[i].as_float());
        }
        p_mbrs[g] = mbr;
      });
    }
    stream.synchronize();  // the copies above read host vectors of this call
    return true;
  }
}

}  // namespace gpuspatial
