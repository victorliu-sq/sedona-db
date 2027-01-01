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

// ReRT-Mux: RelateEngine::RertSharedRefineBVH, see gpuspatial/relate/rert_refine_bvh.hpp.
// Included by relate_rt.cu, which instantiates RelateEngine.

#include "gpuspatial/mem/memory_manager.hpp"
#include "gpuspatial/relate/relate_engine.cuh"
#include "gpuspatial/relate/rert_refine_bvh.hpp"
#include "gpuspatial/rt/rert_core_dispatch.hpp"
#include "gpuspatial/rt/rert_optix_contexts.hpp"
#include "gpuspatial/utils/array_view.hpp"

#include "rmm/exec_policy.hpp"

#include <thrust/sequence.h>

#include <chrono>
#include <cstdio>

namespace gpuspatial {

// The BVH over the edges of all the build side's multi-polygons, built at the first call; nullptr when this
// refinement has to build its own (the switch is off, the multi-polygons are not the build side, or the BVH
// would take more than half of the free device memory).
template <typename POINT_T, typename INDEX_T>
RertRefineBvh<INDEX_T>* RelateEngine<POINT_T, INDEX_T>::RertSharedRefineBVH(
    const rmm::cuda_stream_view& stream,
    const MultiPolygonArrayView<POINT_T, INDEX_T>& multi_polys) {
  using state_t = typename RertRefineBvh<INDEX_T>::State;
  auto* shared = rert_refine_bvh_;
  if (shared == nullptr || geoms1_ == nullptr ||
      geoms1_->get_geometry_type() != GeometryType::kMultiPolygon ||
      geoms1_->num_features() != multi_polys.size() || multi_polys.size() == 0) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(shared->mutex);
  if (shared->state == state_t::kReady) {
    return shared;
  }
  if (shared->state == state_t::kUnavailable) {
    return nullptr;
  }
  auto t0 = std::chrono::steady_clock::now();
  rmm::device_uvector<INDEX_T> ids(multi_polys.size(), stream);
  thrust::sequence(rmm::exec_policy_nosync(stream), ids.begin(), ids.end());

  auto bvh_bytes =
      EstimateBVHSize(stream, multi_polys, ArrayView<INDEX_T>(ids), config_.segs_per_aabb);
  auto free_bytes = MemoryManager::instance().get_available_device_memory();
  if (bvh_bytes == 0 || bvh_bytes > free_bytes / 2) {
    shared->state = state_t::kUnavailable;
    if (RertCacheIndexLog()) {
      fprintf(stderr, "rert_refine_bvh unavailable: estimated %zu MB, free %zu MB\n",
              bvh_bytes >> 20, free_bytes >> 20);
    }
    return nullptr;
  }
  rert::OptixHomeScope rert_home;  // RERT_OPTIX_CONTEXTS: every context copies this BVH
  rert::KeptMemory rert_kept(shared->kept);  // RERT_DEVICE_POOL: the BVH stays as long as its refiner
  // RERT_SM_TRAVERSAL: the same boxes as a BVH for the SMs, next to the OptiX one
  rert_sm_target_ =
      rert::CoreDispatch::Get().enabled(rert::CoreDispatch::kRefine) ? &shared->sm : nullptr;
  rert_sm_only_ = false;
  shared->handle = BuildBVH(stream, multi_polys, ArrayView<INDEX_T>(ids),
                            config_.segs_per_aabb, shared->bvh_buffer,
                            shared->aabb_multi_poly_ids, shared->aabb_part_ids,
                            shared->aabb_ring_ids, shared->aabb_vertex_offsets,
                            shared->uniq_part_begins);
  rert_sm_target_ = nullptr;
  shared->uniq_ids = std::move(ids);
  if (shared->handle != 0) rt_engine_->RertForgetHandle(shared->handle);
  // the other partitions trace it from streams of their own
  stream.synchronize();
  shared->state = shared->handle != 0 ? state_t::kReady : state_t::kUnavailable;
  if (RertCacheIndexLog()) {
    std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - t0;
    fprintf(stderr,
            "rert_refine_bvh build: %zu multi-polygons, %zu boxes, estimated %zu MB, BVH %zu MB, %.1f ms\n",
            static_cast<size_t>(multi_polys.size()), shared->aabb_multi_poly_ids.size(),
            bvh_bytes >> 20, shared->bvh_buffer.size() >> 20, ms.count());
  }
  return shared->state == state_t::kReady ? shared : nullptr;
}

}  // namespace gpuspatial
