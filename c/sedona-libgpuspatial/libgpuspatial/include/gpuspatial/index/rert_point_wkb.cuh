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

// ReRT-Mux: the WKB of 2D points decoded on the GPU (gpu.rert_gpu_decode_point_wkb).
//
// A little-endian 2D point is always the same 21 bytes: one byte for the byte order
// (1), four for the geometry type (1), eight for x, eight for y. An array of such
// points needs no parsing, only two reads at fixed offsets per point, so the host
// hands over the bytes as they are and the device makes the query points from them.
// Arrays that hold anything else are refused (the function returns false) and the
// caller takes the ordinary way: bounding boxes computed on the host.

#include "gpuspatial/geom/point.hpp"
#include "gpuspatial/utils/cuda_utils.hpp"
#include "gpuspatial/utils/exception.hpp"

#include "rmm/cuda_stream_view.hpp"
#include "rmm/device_uvector.hpp"
#include "rmm/exec_policy.hpp"

#include <thrust/iterator/counting_iterator.h>
#include <thrust/logical.h>
#include <thrust/transform.h>

#include <cstdint>
#include <cstring>

namespace gpuspatial {

constexpr uint32_t kRertPointWkbBytes = 21;

namespace detail {
DEV_HOST_INLINE double RertReadF64LE(const uint8_t* p) {
  uint64_t bits = 0;
  for (int i = 7; i >= 0; i--) {
    bits = (bits << 8) | p[i];
  }
  double v;
  memcpy(&v, &bits, sizeof(v));
  return v;
}
}  // namespace detail

/**
 * Decode point WKBs on the device.
 *
 * @param runs the host addresses of runs of consecutive 21-byte WKBs
 * @param run_points the number of points in each run
 * @param n_runs the number of runs
 * @param points out: one point per WKB, in the order of the runs; a coordinate is
 * rounded to the nearest SCALAR_T, as the host does for a point's bounding box
 * @return false, with `points` unspecified, if some WKB is not a little-endian 2D point
 */
template <typename SCALAR_T, int N_DIM>
bool RertDecodePointWkb(rmm::cuda_stream_view stream, const uint8_t* const* runs,
                        const uint32_t* run_points, uint32_t n_runs,
                        rmm::device_uvector<Point<SCALAR_T, N_DIM>>& points) {
  using point_t = Point<SCALAR_T, N_DIM>;
  if constexpr (N_DIM != 2) {
    return false;
  } else {
    size_t n_points = 0;
    for (uint32_t i = 0; i < n_runs; i++) {
      n_points += run_points[i];
    }
    rmm::device_uvector<uint8_t> bytes(n_points * kRertPointWkbBytes, stream);
    size_t at = 0;
    for (uint32_t i = 0; i < n_runs; i++) {
      size_t len = static_cast<size_t>(run_points[i]) * kRertPointWkbBytes;
      CUDA_CHECK(cudaMemcpyAsync(bytes.data() + at, runs[i], len, cudaMemcpyHostToDevice,
                                 stream.value()));
      at += len;
    }
    const uint8_t* d_bytes = bytes.data();
    auto first = thrust::make_counting_iterator<size_t>(0);
    bool all_points = thrust::all_of(
        rmm::exec_policy_nosync(stream), first, first + n_points,
        [=] __device__(size_t i) -> bool {
          const uint8_t* p = d_bytes + i * kRertPointWkbBytes;
          return p[0] == 1 && p[1] == 1 && p[2] == 0 && p[3] == 0 && p[4] == 0;
        });
    if (!all_points) {
      return false;
    }
    points.resize(n_points, stream);
    thrust::transform(rmm::exec_policy_nosync(stream), first, first + n_points,
                      points.begin(), [=] __device__(size_t i) -> point_t {
                        const uint8_t* p = d_bytes + i * kRertPointWkbBytes;
                        return point_t(static_cast<SCALAR_T>(detail::RertReadF64LE(p + 5)),
                                       static_cast<SCALAR_T>(detail::RertReadF64LE(p + 13)));
                      });
    stream.synchronize();
    return true;
  }
}

}  // namespace gpuspatial
