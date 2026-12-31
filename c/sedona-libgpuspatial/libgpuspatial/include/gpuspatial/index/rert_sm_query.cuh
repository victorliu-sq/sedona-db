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
//   SmForEachLeaf  every leaf whose box overlaps a query box (the walk of cuBQL::fixedBoxQuery::forEachLeaf,
//                  written out below)
//   SmForEachPrim  every box of a leaf that a ray of fixed length enters (the walk of
//                  cuBQL::fixedRayQuery::forEachPrim, written out below)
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
  // The walk of cuBQL::fixedBoxQuery::forEachLeaf: the same nodes in the same order with the same stack.  It is
  // written out because nvcc (CUDA 13.5) compiles cuBQL's loop to 62 instructions a step, with the left child
  // read in three parts between branches (its box test stops early), an address computed for each child, and a
  // branch for the push and for the choice of the next node.  Here a step computes one address for the pair of
  // children, reads both whole, and has a single branch (neither child overlaps): 39 instructions.
  using node_t = cuBQL::BinaryBVH<float, 3>::node_t;
  const node_t* nodes = view.bvh.nodes;
  node_t::Admin stack[65];  // 64 as in cuBQL's walk, and one slot that a step may write without keeping it
  uint32_t top = 0;
  node_t::Admin node = nodes[0].admin;
  while (true) {
    bool at_leaf = true;
    while (node.count == 0) {
      const node_t* pair = nodes + node.offset;  // the two children lie next to each other
      const node_t n0 = pair[0];
      const node_t n1 = pair[1];
      const bool o0 = !(cuBQL::any_less_than(query.upper, n0.bounds.lower) |
                        cuBQL::any_less_than(n0.bounds.upper, query.lower));
      const bool o1 = !(cuBQL::any_less_than(query.upper, n1.bounds.lower) |
                        cuBQL::any_less_than(n1.bounds.upper, query.lower));
      if (!(o0 | o1)) {
        at_leaf = false;
        break;
      }
      stack[top] = n1.admin;  // kept only when both children are to be walked
      top += static_cast<uint32_t>(o0 & o1);
      node.offsetAndCountBits = o0 ? n0.admin.offsetAndCountBits : n1.admin.offsetAndCountBits;
    }
    if (at_leaf) {
      if (leaf(view.bvh.primIDs + node.offset, size_t(node.count)) == CUBQL_TERMINATE_TRAVERSAL) return;
    }
    if (top == 0) return;
    node = stack[--top];
  }
}

// A ray of fixed length as SmForEachPrim tests it against a box: the test of cuBQL::rayIntersectsBox, with the
// reciprocal of the direction taken once for the walk.
struct SmRay {
  cuBQL::vec3f origin;
  cuBQL::vec3f rcp_dir;
  float tmin;
  float tmax;
};

// A zero component of the direction counts as 1e-20, as in cuBQL's walk.
// Not inlined on purpose, as RertSmRayBox (relate/rert_sm_refine.cuh): inlined, nvcc (CUDA 13.5) computes the
// origin's single-precision coordinates again from the vertex's double coordinates at every step of the walk.
inline __device__ __noinline__ SmRay SmRayOf(float ox, float oy, float oz, float dx, float dy, float dz,
                                            float tmin, float tmax) {
  if (dx == 0.f) dx = float(1e-20);
  if (dy == 0.f) dy = float(1e-20);
  if (dz == 0.f) dz = float(1e-20);
  SmRay ray;
  ray.origin = cuBQL::vec3f(ox, oy, oz);
  ray.rcp_dir = cuBQL::rcp(cuBQL::vec3f(dx, dy, dz));
  ray.tmin = tmin;
  ray.tmax = tmax;
  return ray;
}

__device__ __forceinline__ bool SmRayEntersBox(const SmRay& ray, const cuBQL::box3f& box) {
  using namespace cuBQL;
  const vec3f lo = (box.lower - ray.origin) * ray.rcp_dir;
  const vec3f hi = (box.upper - ray.origin) * ray.rcp_dir;
  const float tin = max(ray.tmin, reduce_max(min(lo, hi)));
  const float tout = min(ray.tmax, reduce_min(max(lo, hi)));
  return tin <= tout;
}

// prim(uint32_t box_id) -> int (CUBQL_CONTINUE_TRAVERSAL)
template <typename PRIM>
__device__ __forceinline__ void SmForEachPrim(const SmView& view, const SmRay& ray, PRIM& prim) {
  if (view.n_boxes == 0) return;
  if (view.n_boxes == 1) {
    prim(uint32_t(0));
    return;
  }
  // The walk of cuBQL::fixedRayQuery::forEachPrim, written out as the one of SmForEachLeaf and for the same
  // reason: the same nodes in the same order with the same stack and the same box test.
  using node_t = cuBQL::BinaryBVH<float, 3>::node_t;
  const node_t* nodes = view.bvh.nodes;
  node_t::Admin stack[65];  // 64 as in cuBQL's walk, and one slot that a step may write without keeping it
  uint32_t top = 0;
  node_t::Admin node = nodes[0].admin;
  while (true) {
    bool at_leaf = true;
    while (node.count == 0) {
      const node_t* pair = nodes + node.offset;  // the two children lie next to each other
      const node_t n0 = pair[0];
      const node_t n1 = pair[1];
      const bool o0 = SmRayEntersBox(ray, n0.bounds);
      const bool o1 = SmRayEntersBox(ray, n1.bounds);
      if (!(o0 | o1)) {
        at_leaf = false;
        break;
      }
      stack[top] = n1.admin;  // kept only when both children are to be walked
      top += static_cast<uint32_t>(o0 & o1);
      node.offsetAndCountBits = o0 ? n0.admin.offsetAndCountBits : n1.admin.offsetAndCountBits;
    }
    if (at_leaf) {
      const uint32_t* box_ids = view.bvh.primIDs + node.offset;
      const uint32_t n = static_cast<uint32_t>(node.count);
      for (uint32_t k = 0; k < n; ++k) {
        if (prim(box_ids[k]) == CUBQL_TERMINATE_TRAVERSAL) return;
      }
    }
    if (top == 0) return;
    node = stack[--top];
  }
}

}  // namespace rert
}  // namespace gpuspatial
