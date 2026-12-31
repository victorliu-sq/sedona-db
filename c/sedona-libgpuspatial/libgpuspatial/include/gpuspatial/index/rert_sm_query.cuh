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
// The two walks the coarse filter and the refinement need, with cuBQL's traversals (the revision
// cmake/thirdparty/get_cubql.cmake names):
//   SmForEachLeaf  every leaf whose box overlaps a query box (cuBQL::fixedBoxQuery::forEachLeaf)
//   SmForEachPrim  every box of a leaf that a ray of fixed length enters (cuBQL::fixedRayQuery::forEachPrim)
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
  cuBQL::WideBVH<float, 3, 4> wide;  // the tree, when width == 4
  int width;
  uint32_t n_boxes;
};

inline SmView SmViewOf(const SmIndex& index) {
  SmView view;
  view.width = index.width;
  view.wide.nodes =
      static_cast<cuBQL::WideBVH<float, 3, 4>::node_t*>(const_cast<void*>(index.nodes.data()));
  view.wide.numNodes = index.n_nodes;
  view.wide.primIDs = const_cast<uint32_t*>(index.prim_ids.data());
  view.wide.numPrims = static_cast<uint32_t>(index.prim_ids.size());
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
  if (view.width == 4) {
    cuBQL::fixedBoxQuery::forEachLeaf(leaf, view.wide, query);
    return;
  }
  cuBQL::fixedBoxQuery::forEachLeaf(leaf, view.bvh, query);
}

// prim(uint32_t box_id) -> int (CUBQL_CONTINUE_TRAVERSAL)
template <typename PRIM>
__device__ __forceinline__ void SmForEachPrim(const SmView& view, const cuBQL::ray_t<float>& ray, PRIM& prim) {
  if (view.n_boxes == 0) return;
  if (view.n_boxes == 1) {
    prim(uint32_t(0));
    return;
  }
  if (view.width == 4) {
    cuBQL::fixedRayQuery::forEachPrim(prim, view.wide, ray);
    return;
  }
  cuBQL::fixedRayQuery::forEachPrim(prim, view.bvh, ray);
}

}  // namespace rert
}  // namespace gpuspatial
