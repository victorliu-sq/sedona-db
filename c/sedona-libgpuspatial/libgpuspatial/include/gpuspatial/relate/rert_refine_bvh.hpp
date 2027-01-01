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
#include "gpuspatial/mem/memory_manager.hpp"
#pragma once

// ReRT-Mux: the refinement BVH of the build side, built once and reused (gpu.rert_cache_index_reuse_refine_bvh).
//
// As the library comes, every refinement call builds a BVH over the edges of the (multi-)polygons that appear in
// its candidate pairs, uses it for one launch and drops it.  With the switch on, a refiner builds one BVH over
// the edges of all the build side's multi-polygons at its first refinement call and every later call traces
// that one.  The shader needs no change: each polygon part already sits on a z-plane of its own and a ray is
// only cast on the plane of the part it tests, so the edges of the other polygons in the tree are never hit.
//
// Covers point x multi-polygon refinement with the multi-polygons on the build side.  Everything else takes the
// original path, and so does a build side whose BVH would not fit (see RelateEngine::RertSharedRefineBVH).

#include "gpuspatial/index/rert_sm_bvh.hpp"
#include "gpuspatial/mem/rert_elastic_memory.hpp"
#include "gpuspatial/rt/rt_engine.hpp"

#include "rmm/cuda_stream_view.hpp"
#include "rmm/device_buffer.hpp"
#include "rmm/device_uvector.hpp"

#include <thrust/pair.h>

#include <atomic>
#include <cstdlib>
#include <mutex>

namespace gpuspatial {

// The switch.  Process-wide: SedonaDB sets it from gpu.rert_cache_index_reuse_refine_bvh right before it creates
// a refiner (GpuSpatialRertSetReuseRefineBvh), and a refiner reads it once, when it is created.
inline std::atomic<bool>& RertReuseRefineBvhSwitch() {
  static std::atomic<bool> enabled{false};
  return enabled;
}

// RERT_CACHE_INDEX_LOG in the environment: one line on stderr when the shared BVH is built or cannot be.
inline bool RertCacheIndexLog() {
  static const bool enabled = std::getenv("RERT_CACHE_INDEX_LOG") != nullptr;
  return enabled;
}

template <typename INDEX_T>
struct RertRefineBvh {
  enum class State { kEmpty, kReady, kUnavailable };

  // Refinement calls of several partitions arrive at once: the first one builds, the others wait for it.
  std::mutex mutex;
  State state = State::kEmpty;
  // RERT_DEVICE_POOL: a cache will keep the refiner, and this BVH with it (mem/rert_elastic_memory.hpp, KeptMemory)
  bool kept = false;
  OptixTraversableHandle handle = 0;
  rmm::device_buffer bvh_buffer{0, rmm::cuda_stream_default};
  // 0 .. number of multi-polygons - 1 (the shader looks a multi-polygon's position up in it)
  rmm::device_uvector<INDEX_T> uniq_ids{0, rmm::cuda_stream_default};
  rmm::device_uvector<INDEX_T> uniq_part_begins{0, rmm::cuda_stream_default};
  rmm::device_uvector<INDEX_T> aabb_multi_poly_ids{0, rmm::cuda_stream_default};
  rmm::device_uvector<INDEX_T> aabb_part_ids{0, rmm::cuda_stream_default};
  rmm::device_uvector<INDEX_T> aabb_ring_ids{0, rmm::cuda_stream_default};
  rmm::device_uvector<thrust::pair<INDEX_T, INDEX_T>> aabb_vertex_offsets{
      0, rmm::cuda_stream_default};
  // RERT_SM_TRAVERSAL: the same boxes as a BVH for the SMs; built with the other one when refinements can go
  // to the SMs, empty otherwise
  rert::SmIndex sm;

  // The build side changed: drop the BVH.
  void Reset() {
    std::lock_guard<std::mutex> lock(mutex);
    auto stream = rmm::cuda_stream_default;
    state = State::kEmpty;
    handle = 0;
    bvh_buffer = rmm::device_buffer(0, stream);
    uniq_ids = rmm::device_uvector<INDEX_T>(0, stream);
    uniq_part_begins = rmm::device_uvector<INDEX_T>(0, stream);
    aabb_multi_poly_ids = rmm::device_uvector<INDEX_T>(0, stream);
    aabb_part_ids = rmm::device_uvector<INDEX_T>(0, stream);
    aabb_ring_ids = rmm::device_uvector<INDEX_T>(0, stream);
    aabb_vertex_offsets = rmm::device_uvector<thrust::pair<INDEX_T, INDEX_T>>(0, stream);
    sm.Clear(stream);
  }
};

}  // namespace gpuspatial
