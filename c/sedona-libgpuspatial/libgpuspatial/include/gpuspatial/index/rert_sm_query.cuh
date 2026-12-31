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
// ReRT-Mux: RERT_SM_TRAVERSAL, walking an SmIndex (index/rert_sm_bvh.hpp) from a CUDA kernel.
//
// The two walks the coarse filter and the refinement need are cuBQL's (the revision
// cmake/thirdparty/get_cubql.cmake names):
//   SmForEachLeaf  every leaf whose box overlaps a query box (cuBQL::fixedBoxQuery::forEachLeaf)
//   SmForEachPrim  every box of a leaf that a ray of fixed length enters (cuBQL::fixedRayQuery::forEachPrim
//                  for a prepared ray)
// A walk only says that the query reaches a leaf's box, so the callback has to do the exact test itself.  A
// tree over no box is skipped and a tree over one box is not walked (cuBQL's walk does not test a root that is
// a leaf): the callback gets that box.
#include "gpuspatial/index/rert_sm_bvh.hpp"

#include <cuBQL/bvh.h>
#include <cuBQL/traversal/fixedBoxQuery.h>
#include <cuBQL/traversal/rayQueries.h>

namespace gpuspatial {
namespace rert {

struct SmView {
  cuBQL::BinaryBVH<float, 3> bvh;
  uint32_t n_boxes;
};

inline SmView SmViewOf(const SmIndex& index) {
  SmView view;
  view.bvh.nodes =
      static_cast<cuBQL::BinaryBVH<float, 3>::node_t*>(const_cast<void*>(index.nodes.data()));
  view.bvh.numNodes = index.n_nodes;
  view.bvh.primIDs = const_cast<uint32_t*>(index.prim_ids.data());
  view.bvh.numPrims = static_cast<uint32_t>(index.prim_ids.size());
  view.n_boxes = index.n_boxes;
  return view;
}

// leaf(const uint32_t* box_ids, size_t n) -> int (CUBQL_CONTINUE_TRAVERSAL)
template <typename LEAF>
__device__ __forceinline__ void SmForEachLeaf(const SmView& view, const cuBQL::box3f& query, LEAF& leaf) {
  if (view.n_boxes == 0) return;
  if (view.n_boxes == 1) {
    const uint32_t only = 0;
    leaf(&only, size_t(1));
    return;
  }
  cuBQL::fixedBoxQuery::forEachLeaf(leaf, view.bvh, query);
}

// A ray of fixed length as SmForEachPrim tests it against a box.  SmRayOf is cuBQL's prepareRay, which is not
// inlined on purpose, as RertSmRayBox (relate/rert_sm_refine.cuh): inlined, nvcc (CUDA 13.5) computes the
// origin's single-precision coordinates again from the vertex's double coordinates at every step of the walk.
using SmRay = cuBQL::fixedRayQuery::PreparedRay<float>;

__device__ __forceinline__ SmRay SmRayOf(float ox, float oy, float oz, float dx, float dy, float dz, float tmin,
                                         float tmax) {
  return cuBQL::fixedRayQuery::prepareRay<float>(ox, oy, oz, dx, dy, dz, tmin, tmax);
}

// prim(uint32_t box_id) -> int (CUBQL_CONTINUE_TRAVERSAL)
template <typename PRIM>
__device__ __forceinline__ void SmForEachPrim(const SmView& view, const SmRay& ray, PRIM& prim) {
  if (view.n_boxes == 0) return;
  if (view.n_boxes == 1) {
    prim(uint32_t(0));
    return;
  }
  cuBQL::fixedRayQuery::forEachPrim(prim, view.bvh, ray);
}

}  // namespace rert
}  // namespace gpuspatial
