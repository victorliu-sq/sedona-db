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
// ReRT-Mux: RERT_SM_TRAVERSAL, building the cuBQL tree of an SmIndex with fewer waits for the CPU and fewer
// kernels.
//
// SmBuildTree is cuBQL's spatial median builder (cuBQL/builder/cuda/sm_builder.h, gpuBuilder_impl::build, at the
// revision cmake/thirdparty/get_cubql.cmake names).  The tree is the same as cuBQL's (same splits; the nodes'
// numbers depend on the order of atomic operations in both).  What differs is how the passes of the split
// phase (one a level of the tree) are run.  cuBQL runs two kernels a pass and downloads the number of nodes
// after every pass, to size the next pass and to see whether it is done: a tree of 24 levels is 50 kernels and
// 25 waits for the CPU, and up to tens of thousands of boxes that costs more than the passes' work.  Here:
//   - over at most kSmBuildOneBlock boxes the split phase is one kernel of one block (SmBuildSplitSmall:
//     cuBQL's initState, initPrims and passes with __syncthreads between them);
//   - over more it is one kernel of several blocks that wait for one another between the passes
//     (SmBuildSplitGrid, a cooperative launch);
//   - where a cooperative launch is not possible, it is cuBQL's two kernels a pass, reading the number of
//     nodes on the device: the CPU asks after about log2(boxes) + 2 passes and then after every 4.  A pass
//     after the last one changes nothing.  (SmBuildSelectSplits and SmBuildUpdatePrims are cuBQL's
//     selectSplits and updatePrims_shm with that one difference.)
// On an L4 (CUDA 13.5) one build takes 0.37 -> 0.09 ms over 331 boxes, 0.73 -> 0.22 ms over 9,000 and
// 1.74 -> 1.03 ms over 188,000 (two kernels a pass: 0.44 and 1.34 ms).
//
// Three more changes, each behind a switch of its own that is off unless set (rt/rert_core_dispatch.hpp), for
// trees over more than kSmBuildOneBlock boxes.  The tree stays the same.
//   RERT_SM_BUILD_IN_PLACE=1       the nodes and the list of boxes are written where the caller keeps them
//                                  (SmBuildOptions::nodes_at, prims_at), not into arrays of cuBQL's that the
//                                  caller then copies.
//   RERT_SM_BUILD_SMALL_NODES=<n>  the split phase stops at nodes of at most n boxes (n <= kSmBuildSmallNodes);
//                                  after the boxes are sorted by node, one thread a node splits it to the end
//                                  by the same rule (SmBuildSplitSmallNodes).  This saves the last passes over
//                                  all the boxes.  Only with one box a leaf, cuBQL's default.
//   RERT_SM_BUILD_CENTERS=1        a box's centre is computed once and a pass reads it (12 bytes) in place of
//                                  the box (24 bytes).
// Measured on an L4 inside SedonaDB, one tree built at a time (SpatialBench sf1, the refinement trees of Q10:
// 1,925,389 boxes a tree, and of Q11: 622,481), ms a tree: none 19.5 and 5.8; in place 18.4 and 5.5; small
// nodes of 32 17.3 and 5.2; centers 16.2 and 5.0; all three 13.4 and 4.2 (OptiX: 7.3 and 2.4).  Every variant
// leaves every box in a leaf of the same depth.  The kernel of the small nodes keeps a node's boxes in arrays
// of the thread: about 40 MiB more of the device for a CUDA context when the limit was 64 boxes, hence 32.
// Include from one .cu file only (through index/rert_sm_index.cuh).
#include <cuBQL/bvh.h>
#include <cuBQL/builder/cuda.h>

#include <cooperative_groups.h>

#include <functional>

namespace gpuspatial {
namespace rert {

// How SmBuildTree builds (see the top of this file); the default is none of the three.
struct SmBuildOptions {
  bool centers = false;
  uint32_t small_nodes = 0;
  // Where the tree goes: each is called once with the number of entries (nodes; boxes) and returns device
  // memory for them.  Unset: arrays of cuBQL's, which the caller frees with cuBQL::cuda::free.
  std::function<void*(size_t)> nodes_at;
  std::function<void*(size_t)> prims_at;
};

namespace detail {

struct SmBuildState {
  uint32_t numNodes;  // nodes so far
  uint32_t begin[2];  // nodes when a pass began: pass p reads begin[p & 1] and leaves begin[(p + 1) & 1]
};

// The split phase of a tree over at most this many boxes is one block's work (SmBuildSplitSmall).  Measured on
// an L4: one block is the faster way over 331 boxes and the slower one over 3,000.
constexpr uint32_t kSmBuildOneBlock = 1024;
// SmBuildSplitGrid: threads a block, and at most this many blocks (fewer than an L4 has SMs; more did not
// build faster).
constexpr uint32_t kSmBuildGridThreads = 256;
constexpr uint32_t kSmBuildGridBlocks = 48;
// SmBuildSplitSmallNodes: the most boxes of a node that one thread splits (what a thread keeps of them).
constexpr uint32_t kSmBuildSmallNodes = 32;

using SmTempNode = cuBQL::gpuBuilder_impl::TempNode<float, 3>;
using SmNodeState = cuBQL::gpuBuilder_impl::NodeState;
using SmPrimState = cuBQL::gpuBuilder_impl::PrimState;

__device__ __forceinline__ float SmCoordinate(cuBQL::vec3f v, int dim) { return v[dim]; }

__global__ void SmBuildInit(SmBuildState* state, SmNodeState* nodeStates, SmTempNode* nodes) {
  state->numNodes = 2;
  state->begin[0] = 2;
  state->begin[1] = 0;
  nodeStates[0] = cuBQL::gpuBuilder_impl::OPEN_BRANCH;
  nodes[0].openBranch.count = 0;
  nodes[0].openBranch.centBounds.set_empty();
  nodeStates[1] = cuBQL::gpuBuilder_impl::DONE_NODE;
  nodes[1].doneNode.offset = 0;
  nodes[1].doneNode.count = 0;
}

__global__ void SmBuildSelectSplits(SmBuildState* buildState, SmNodeState* nodeStates, SmTempNode* nodes,
                                    cuBQL::BuildConfig buildConfig, int pass) {
  using namespace cuBQL::gpuBuilder_impl;
  enum { D = 3 };
  const uint32_t numNodes = buildState->begin[pass & 1];
  if (blockIdx.x * blockDim.x >= numNodes) return;
  __shared__ int l_newNodeOfs;
  if (threadIdx.x == 0) l_newNodeOfs = 0;
  __syncthreads();

  int* t_nodeOffsetToWrite = 0;
  int t_localOffsetToAdd = 0;

  while (true) {
    const int nodeID = threadIdx.x + blockIdx.x * blockDim.x;
    if (nodeID >= numNodes) break;

    NodeState& nodeState = nodeStates[nodeID];
    if (nodeState == DONE_NODE)
      // this node was already closed before
      break;

    if (nodeState == OPEN_NODE) {
      // this node was open in the last pass, can close it.
      nodeState = DONE_NODE;
      int offset = nodes[nodeID].openNode.offset;
      auto& done = nodes[nodeID].doneNode;
      done.count = 0;
      done.offset = offset;
      break;
    }

    auto in = nodes[nodeID].openBranch;
    if (in.count <= buildConfig.makeLeafThreshold) {
      auto& done = nodes[nodeID].doneNode;
      done.count = in.count;
      // set this to max-value, so the prims can later do atomicMin with their position in the leaf list
      done.offset = (uint32_t)-1;
      nodeState = DONE_NODE;
    } else {
      float widestWidth = 0.f;
      int widestDim = -1;
      float widestLo, widestHi, widestCtr;
#pragma unroll
      for (int d = 0; d < D; d++) {
        float lo = in.centBounds.get_lower(d);
        float hi = in.centBounds.get_upper(d);
        float width = hi - lo;
        if (width <= widestWidth) continue;
        float ctr = 0.5f * (hi + lo);
        widestWidth = width;
        widestDim = d;
        widestLo = lo;
        widestHi = hi;
        widestCtr = ctr;
      }

      auto& open = nodes[nodeID].openNode;
      if (widestDim >= 0) {
        open.pos = widestCtr;
      }
      open.dim = (widestDim < 0 || widestCtr == widestLo || widestCtr == widestHi) ? -1 : widestDim;
      t_nodeOffsetToWrite = (int*)&open.offset;
      t_localOffsetToAdd = atomicAdd(&l_newNodeOfs, 2);
      nodeState = OPEN_NODE;
    }
    break;
  }
  __syncthreads();
  if (threadIdx.x == 0 && l_newNodeOfs > 0) l_newNodeOfs = atomicAdd(&buildState->numNodes, l_newNodeOfs);
  __syncthreads();
  if (t_nodeOffsetToWrite) {
    int openOffset = *t_nodeOffsetToWrite = l_newNodeOfs + t_localOffsetToAdd;
#pragma unroll
    for (int side = 0; side < 2; side++) {
      const int childID = openOffset + side;
      auto& child = nodes[childID].openBranch;
      child.centBounds.set_empty();
      child.count = 0;
      nodeStates[childID] = OPEN_BRANCH;
    }
  }
}

__global__ void SmBuildUpdatePrims(SmBuildState* buildState, SmNodeState* nodeStates, SmTempNode* nodes,
                                   SmPrimState* primStates, const cuBQL::box3f* primBoxes, int numPrims,
                                   int pass) {
  using namespace cuBQL::gpuBuilder_impl;
  using box_t = cuBQL::box3f;
  enum { numShm = 512, numPasses = 8 };
  const int nodeBegin = buildState->begin[pass & 1];
  // for the next pass; no node is added while this kernel runs
  if (blockIdx.x == 0 && threadIdx.x == 0) buildState->begin[(pass + 1) & 1] = buildState->numNodes;
  __shared__ AtomicBox<box_t> l_boxes[numShm];
  __shared__ int l_count[numShm];
  for (int i = threadIdx.x; i < numShm; i += blockDim.x) {
    l_boxes[i].set_empty();
    l_count[i] = 0;
  }

  __syncthreads();
  for (int pass = 0; pass < numPasses; pass++) {
    while (true) {
      const int primID = threadIdx.x + pass * blockDim.x + numPasses * blockIdx.x * blockDim.x;
      if (primID >= numPrims) break;

      const auto me = primStates[primID];
      if (me.done) break;

      const auto ns = nodeStates[me.nodeID];
      if (ns == DONE_NODE) {
        // node became a leaf, we're done.
        primStates[primID].done = true;
        break;
      }

      const auto split = nodes[me.nodeID].openNode;
      const box_t primBox = primBoxes[me.primID];
      int side = 0;
      if (split.dim == -1) {
        side = (atomicAdd(&nodes[me.nodeID].openNode.tieBreaker, 1) & 1);
      } else {
        const float center = 0.5f * (primBox.get_lower(split.dim) + primBox.get_upper(split.dim));
        side = (center >= split.pos);
      }
      int newNodeID = split.offset + side;
      auto& myBranch = nodes[newNodeID].openBranch;
      if (newNodeID - nodeBegin < numShm) {
        atomic_grow(l_boxes[newNodeID - nodeBegin], primBox.center());
        atomicAdd(&l_count[newNodeID - nodeBegin], 1);
      } else {
        atomic_grow(myBranch.centBounds, primBox.center());
        atomicAdd(&myBranch.count, 1);
      }
      primStates[primID].nodeID = newNodeID;
      break;
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < numShm; i += blockDim.x) {
    if (l_count[i] > 0) {
      atomicAdd(&nodes[nodeBegin + i].openBranch.count, l_count[i]);
      atomic_grow(nodes[nodeBegin + i].openBranch.centBounds, l_boxes[i]);
    }
  }
}

// The split phase in one block.  A pass looks only at the nodes the last two passes made: the older ones are
// done.
__global__ void SmBuildSplitSmall(SmBuildState* state, SmNodeState* nodeStates, SmTempNode* nodes,
                                  SmPrimState* primStates, const cuBQL::box3f* primBoxes, int numPrims,
                                  cuBQL::BuildConfig buildConfig) {
  using namespace cuBQL::gpuBuilder_impl;
  using box_t = cuBQL::box3f;
  enum { D = 3 };
  __shared__ int s_numNodes;
  const int tid = threadIdx.x, nt = blockDim.x;
  if (tid == 0) {  // cuBQL's initState
    s_numNodes = 2;
    nodeStates[0] = OPEN_BRANCH;
    nodes[0].openBranch.count = 0;
    nodes[0].openBranch.centBounds.set_empty();
    nodeStates[1] = DONE_NODE;
    nodes[1].doneNode.offset = 0;
    nodes[1].doneNode.count = 0;
  }
  __syncthreads();
  for (int primID = tid; primID < numPrims; primID += nt) {  // cuBQL's initPrims
    auto& me = primStates[primID];
    me.primID = primID;
    const box_t box = primBoxes[primID];
    if (box.get_lower(0) <= box.get_upper(0)) {
      me.nodeID = 0;
      me.done = false;
      atomicAdd(&nodes[0].openBranch.count, 1);
      atomic_grow(nodes[0].openBranch.centBounds, box.center());
    } else {
      me.nodeID = (uint32_t)-1;
      me.done = true;
    }
  }
  __syncthreads();
  int older = 0;  // nodes when the pass before the last began
  int begin = 0;
  while (true) {
    const int last = begin;
    begin = s_numNodes;
    __syncthreads();
    for (int nodeID = older + tid; nodeID < begin; nodeID += nt) {  // cuBQL's selectSplits
      NodeState& nodeState = nodeStates[nodeID];
      if (nodeState == DONE_NODE) continue;
      if (nodeState == OPEN_NODE) {
        // this node was open in the last pass, can close it.
        nodeState = DONE_NODE;
        int offset = nodes[nodeID].openNode.offset;
        auto& done = nodes[nodeID].doneNode;
        done.count = 0;
        done.offset = offset;
        continue;
      }
      auto in = nodes[nodeID].openBranch;
      if (in.count <= buildConfig.makeLeafThreshold) {
        auto& done = nodes[nodeID].doneNode;
        done.count = in.count;
        // set this to max-value, so the prims can later do atomicMin with their position in the leaf list
        done.offset = (uint32_t)-1;
        nodeState = DONE_NODE;
      } else {
        float widestWidth = 0.f;
        int widestDim = -1;
        float widestLo, widestHi, widestCtr;
#pragma unroll
        for (int d = 0; d < D; d++) {
          float lo = in.centBounds.get_lower(d);
          float hi = in.centBounds.get_upper(d);
          float width = hi - lo;
          if (width <= widestWidth) continue;
          float ctr = 0.5f * (hi + lo);
          widestWidth = width;
          widestDim = d;
          widestLo = lo;
          widestHi = hi;
          widestCtr = ctr;
        }
        auto open = nodes[nodeID].openNode;
        if (widestDim >= 0) {
          open.pos = widestCtr;
        }
        open.dim = (widestDim < 0 || widestCtr == widestLo || widestCtr == widestHi) ? -1 : widestDim;
        open.offset = atomicAdd(&s_numNodes, 2);
#pragma unroll
        for (int side = 0; side < 2; side++) {
          const int childID = open.offset + side;
          SmTempNode child;
          child.openBranch.centBounds.set_empty();
          child.openBranch.count = 0;
          nodeStates[childID] = OPEN_BRANCH;
          nodes[childID] = child;
        }
        nodeState = OPEN_NODE;
        nodes[nodeID].openNode = open;
      }
    }
    __syncthreads();
    for (int primID = tid; primID < numPrims; primID += nt) {  // cuBQL's updatePrims
      const auto me = primStates[primID];
      if (me.done) continue;
      const auto ns = nodeStates[me.nodeID];
      if (ns == DONE_NODE) {
        // node became a leaf, we're done.
        primStates[primID].done = true;
        continue;
      }
      auto& split = nodes[me.nodeID].openNode;
      const box_t primBox = primBoxes[me.primID];
      int side = 0;
      if (split.dim == -1) {
        side = (atomicAdd(&split.tieBreaker, 1) & 1);
      } else {
        const float center = 0.5f * (primBox.get_lower(split.dim) + primBox.get_upper(split.dim));
        side = (center >= split.pos);
      }
      int newNodeID = split.offset + side;
      auto& myBranch = nodes[newNodeID].openBranch;
      atomicAdd(&myBranch.count, 1);
      atomic_grow(myBranch.centBounds, primBox.center());
      primStates[primID].nodeID = newNodeID;
    }
    __syncthreads();
    if (s_numNodes == begin) break;  // the pass made no node: every node is done
    older = last;
  }
  if (tid == 0) state->numNodes = s_numNodes;
}

// The split phase in one kernel of several blocks.  As SmBuildSplitSmall, with grid.sync() for __syncthreads,
// the number of nodes in the build state, and a block's sums for the first nodes of a pass kept in shared
// memory first, as cuBQL's updatePrims_shm does.
// With centers (RERT_SM_BUILD_CENTERS), the boxes' centres are written there first and the passes read them.
__global__ void SmBuildSplitGrid(SmBuildState* state, SmNodeState* nodeStates, SmTempNode* nodes,
                                 SmPrimState* primStates, const cuBQL::box3f* primBoxes, int numPrims,
                                 cuBQL::BuildConfig buildConfig, cuBQL::vec3f* centers) {
  using namespace cuBQL::gpuBuilder_impl;
  using box_t = cuBQL::box3f;
  enum { D = 3, numShm = 512 };
  cooperative_groups::grid_group grid = cooperative_groups::this_grid();
  __shared__ AtomicBox<box_t> l_boxes[numShm];
  __shared__ int l_count[numShm];
  const int tid = blockIdx.x * blockDim.x + threadIdx.x, nt = gridDim.x * blockDim.x;
  if (tid == 0) {  // cuBQL's initState
    state->numNodes = 2;
    nodeStates[0] = OPEN_BRANCH;
    nodes[0].openBranch.count = 0;
    nodes[0].openBranch.centBounds.set_empty();
    nodeStates[1] = DONE_NODE;
    nodes[1].doneNode.offset = 0;
    nodes[1].doneNode.count = 0;
  }
  if (threadIdx.x == 0) {
    l_boxes[0].set_empty();
    l_count[0] = 0;
  }
  grid.sync();
  for (int primID = tid; primID < numPrims; primID += nt) {  // cuBQL's initPrims
    auto& me = primStates[primID];
    me.primID = primID;
    const box_t box = primBoxes[primID];
    if (centers != nullptr) centers[primID] = box.center();
    if (box.get_lower(0) <= box.get_upper(0)) {
      me.nodeID = 0;
      me.done = false;
      atomicAdd(&l_count[0], 1);
      atomic_grow(l_boxes[0], box.center());
    } else {
      me.nodeID = (uint32_t)-1;
      me.done = true;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && l_count[0] > 0) {
    atomicAdd(&nodes[0].openBranch.count, l_count[0]);
    atomic_grow(nodes[0].openBranch.centBounds, l_boxes[0]);
  }
  grid.sync();
  int older = 0;  // nodes when the pass before the last began
  int begin = 0;
  while (true) {
    const int last = begin;
    begin = state->numNodes;
    grid.sync();
    for (int nodeID = older + tid; nodeID < begin; nodeID += nt) {  // cuBQL's selectSplits
      NodeState& nodeState = nodeStates[nodeID];
      if (nodeState == DONE_NODE) continue;
      if (nodeState == OPEN_NODE) {
        // this node was open in the last pass, can close it.
        nodeState = DONE_NODE;
        int offset = nodes[nodeID].openNode.offset;
        auto& done = nodes[nodeID].doneNode;
        done.count = 0;
        done.offset = offset;
        continue;
      }
      auto in = nodes[nodeID].openBranch;
      if (in.count <= buildConfig.makeLeafThreshold) {
        auto& done = nodes[nodeID].doneNode;
        done.count = in.count;
        // set this to max-value, so the prims can later do atomicMin with their position in the leaf list
        done.offset = (uint32_t)-1;
        nodeState = DONE_NODE;
      } else {
        float widestWidth = 0.f;
        int widestDim = -1;
        float widestLo, widestHi, widestCtr;
#pragma unroll
        for (int d = 0; d < D; d++) {
          float lo = in.centBounds.get_lower(d);
          float hi = in.centBounds.get_upper(d);
          float width = hi - lo;
          if (width <= widestWidth) continue;
          float ctr = 0.5f * (hi + lo);
          widestWidth = width;
          widestDim = d;
          widestLo = lo;
          widestHi = hi;
          widestCtr = ctr;
        }
        auto open = nodes[nodeID].openNode;
        if (widestDim >= 0) {
          open.pos = widestCtr;
        }
        open.dim = (widestDim < 0 || widestCtr == widestLo || widestCtr == widestHi) ? -1 : widestDim;
        open.offset = atomicAdd(&state->numNodes, 2);
#pragma unroll
        for (int side = 0; side < 2; side++) {
          const int childID = open.offset + side;
          SmTempNode child;
          child.openBranch.centBounds.set_empty();
          child.openBranch.count = 0;
          nodeStates[childID] = OPEN_BRANCH;
          nodes[childID] = child;
        }
        nodeState = OPEN_NODE;
        nodes[nodeID].openNode = open;
      }
    }
    for (int i = threadIdx.x; i < numShm; i += blockDim.x) {
      l_boxes[i].set_empty();
      l_count[i] = 0;
    }
    grid.sync();
    for (int primID = tid; primID < numPrims; primID += nt) {  // cuBQL's updatePrims_shm
      const auto me = primStates[primID];
      if (me.done) continue;
      const auto ns = nodeStates[me.nodeID];
      if (ns == DONE_NODE) {
        // node became a leaf, we're done.
        primStates[primID].done = true;
        continue;
      }
      const auto split = nodes[me.nodeID].openNode;
      const cuBQL::vec3f primCenter = centers != nullptr ? centers[me.primID] : primBoxes[me.primID].center();
      int side = 0;
      if (split.dim == -1) {
        side = (atomicAdd(&nodes[me.nodeID].openNode.tieBreaker, 1) & 1);
      } else {
        side = (SmCoordinate(primCenter, split.dim) >= split.pos);
      }
      int newNodeID = split.offset + side;
      auto& myBranch = nodes[newNodeID].openBranch;
      if (newNodeID - begin < numShm) {
        atomic_grow(l_boxes[newNodeID - begin], primCenter);
        atomicAdd(&l_count[newNodeID - begin], 1);
      } else {
        atomic_grow(myBranch.centBounds, primCenter);
        atomicAdd(&myBranch.count, 1);
      }
      primStates[primID].nodeID = newNodeID;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < numShm; i += blockDim.x) {
      if (l_count[i] > 0) {
        atomicAdd(&nodes[begin + i].openBranch.count, l_count[i]);
        atomic_grow(nodes[begin + i].openBranch.centBounds, l_boxes[i]);
      }
    }
    grid.sync();
    if (state->numNodes == begin) break;  // the pass made no node: every node is done
    older = last;
  }
}

// RERT_SM_BUILD_SMALL_NODES: one thread a node that the split phase left as a leaf of more than one box (at
// most kSmBuildSmallNodes), after the boxes are sorted by node and the leaves know where their boxes are in
// that list.  The thread splits the node to leaves of one box by the rule of the passes: the middle of the
// centres' bounds along their widest side, lower centres to the first child; where that does not part them,
// half to each child (what the passes' tie breaker comes to).  A split of k boxes always gives each child a
// box, so the node takes 2k - 2 new nodes, which the thread reserves at once.  Its boxes are put back into the
// list in the order of its leaves.
__global__ void SmBuildSplitSmallNodes(SmBuildState* state, SmTempNode* nodes, int numNodes, uint32_t* primIDs,
                                       const cuBQL::box3f* primBoxes, const cuBQL::vec3f* centers) {
  const int nodeID = blockIdx.x * blockDim.x + threadIdx.x;
  if (nodeID >= numNodes || nodeID == 1) return;
  const auto leaf = nodes[nodeID].doneNode;
  const int k = static_cast<int>(leaf.count);
  if (k < 2 || k > static_cast<int>(kSmBuildSmallNodes)) return;
  uint32_t ids[kSmBuildSmallNodes];
  cuBQL::vec3f at[kSmBuildSmallNodes];
  for (int i = 0; i < k; i++) {
    ids[i] = primIDs[leaf.offset + i];
    at[i] = centers != nullptr ? centers[ids[i]] : primBoxes[ids[i]].center();
  }
  uint32_t next = atomicAdd(&state->numNodes, static_cast<uint32_t>(2 * (k - 1)));
  struct Range {
    uint16_t begin, end;
    uint32_t node;
  };
  Range stack[kSmBuildSmallNodes];
  int top = 0;
  stack[top++] = Range{0, static_cast<uint16_t>(k), static_cast<uint32_t>(nodeID)};
  while (top > 0) {
    const Range r = stack[--top];
    const int count = r.end - r.begin;
    if (count == 1) {
      nodes[r.node].doneNode.offset = leaf.offset + r.begin;
      nodes[r.node].doneNode.count = 1;
      continue;
    }
    cuBQL::vec3f lower = at[r.begin], upper = at[r.begin];
    for (int i = r.begin + 1; i < r.end; i++) {
      lower = min(lower, at[i]);
      upper = max(upper, at[i]);
    }
    float widestWidth = 0.f, widestLo = 0.f, widestHi = 0.f, widestCtr = 0.f;
    int widestDim = -1;
    for (int d = 0; d < 3; d++) {
      const float lo = SmCoordinate(lower, d), hi = SmCoordinate(upper, d);
      const float width = hi - lo;
      if (width <= widestWidth) continue;
      widestWidth = width;
      widestDim = d;
      widestLo = lo;
      widestHi = hi;
      widestCtr = 0.5f * (hi + lo);
    }
    int middle = r.begin + (count + 1) / 2;  // the tie breaker: every other box to the first child
    if (widestDim >= 0 && widestCtr != widestLo && widestCtr != widestHi) {
      int i = r.begin, j = r.end - 1;
      while (true) {
        while (i <= j && SmCoordinate(at[i], widestDim) < widestCtr) i++;
        while (i <= j && SmCoordinate(at[j], widestDim) >= widestCtr) j--;
        if (i >= j) break;
        const uint32_t id = ids[i];
        ids[i] = ids[j];
        ids[j] = id;
        const cuBQL::vec3f v = at[i];
        at[i] = at[j];
        at[j] = v;
      }
      if (i > r.begin && i < r.end) middle = i;
    }
    const uint32_t child = next;
    next += 2;
    nodes[r.node].doneNode.offset = child;
    nodes[r.node].doneNode.count = 0;
    stack[top++] = Range{static_cast<uint16_t>(middle), r.end, child + 1};
    stack[top++] = Range{r.begin, static_cast<uint16_t>(middle), child};
  }
  for (int i = 0; i < k; i++) primIDs[leaf.offset + i] = ids[i];
}

// Launches SmBuildSplitGrid; false where the device or the context cannot run that many blocks at once.
inline bool SmBuildSplitGridLaunch(SmBuildState* state, SmNodeState* nodeStates, SmTempNode* nodes,
                                   SmPrimState* primStates, const cuBQL::box3f* boxes, int numPrims,
                                   cuBQL::BuildConfig config, cuBQL::vec3f* centers, cudaStream_t s) {
  uint32_t blocks = cuBQL::divRoundUp(static_cast<uint32_t>(numPrims), kSmBuildGridThreads);
  if (blocks > kSmBuildGridBlocks) blocks = kSmBuildGridBlocks;
  void* args[] = {&state, &nodeStates, &nodes, &primStates, &boxes, &numPrims, &config, &centers};
  const cudaError_t rc = cudaLaunchCooperativeKernel(reinterpret_cast<void*>(SmBuildSplitGrid), dim3(blocks),
                                                     dim3(kSmBuildGridThreads), args, 0, s);
  if (rc == cudaSuccess) return true;
  cudaGetLastError();  // taken: the caller builds the other way
  return false;
}

}  // namespace detail

// What cuBQL::gpuBuilder(bvh, boxes, n, config, stream) builds for the spatial median method; the caller frees
// bvh with cuBQL::cuda::free.
inline void SmBuildTree(cuBQL::BinaryBVH<float, 3>& bvh, const cuBQL::box3f* boxes, uint32_t n,
                        cuBQL::BuildConfig config, cudaStream_t s, const SmBuildOptions& options = {}) {
  namespace impl = cuBQL::gpuBuilder_impl;
  using impl::_ALLOC;
  using impl::_FREE;
  if (n == 0) return;
  if (config.makeLeafThreshold == 0) config.makeLeafThreshold = 1;  // as cuBQL::gpuBuilder
  auto& mem = cuBQL::defaultGpuMemResource();
  const int numPrims = static_cast<int>(n);

  detail::SmTempNode* tempNodes = 0;
  detail::SmNodeState* nodeStates = 0;
  detail::SmPrimState* primStates = 0;
  detail::SmBuildState* buildState = 0;
  _ALLOC(tempNodes, 2 * numPrims, s, mem);
  _ALLOC(nodeStates, 2 * numPrims, s, mem);
  _ALLOC(primStates, numPrims, s, mem);
  _ALLOC(buildState, 1, s, mem);

  // the three options, for a tree whose split phase is the cooperative kernel
  const bool grid_path = n > detail::kSmBuildOneBlock;
  cuBQL::vec3f* centers = 0;
  if (grid_path && options.centers) _ALLOC(centers, numPrims, s, mem);
  uint32_t small_nodes = 0;
  if (grid_path && config.makeLeafThreshold == 1 && options.small_nodes > 1) {
    small_nodes = options.small_nodes < detail::kSmBuildSmallNodes ? options.small_nodes : detail::kSmBuildSmallNodes;
  }
  cuBQL::BuildConfig split_config = config;
  if (small_nodes > 0) split_config.makeLeafThreshold = static_cast<int>(small_nodes);

  detail::SmBuildState h;
  if (n <= detail::kSmBuildOneBlock) {
    detail::SmBuildSplitSmall<<<1, 1024, 0, s>>>(buildState, nodeStates, tempNodes, primStates, boxes, numPrims,
                                                 config);
    CUBQL_CUDA_CALL(MemcpyAsync(&h, buildState, sizeof(h), cudaMemcpyDeviceToHost, s));
    CUBQL_CUDA_CALL(StreamSynchronize(s));
  } else if (detail::SmBuildSplitGridLaunch(buildState, nodeStates, tempNodes, primStates, boxes, numPrims,
                                            split_config, centers, s)) {
    CUBQL_CUDA_CALL(MemcpyAsync(&h, buildState, sizeof(h), cudaMemcpyDeviceToHost, s));
    CUBQL_CUDA_CALL(StreamSynchronize(s));
  } else {
    small_nodes = 0;  // the passes below split to the end
    if (centers != 0) {
      _FREE(centers, s, mem);
      centers = 0;
    }
    detail::SmBuildInit<<<1, 1, 0, s>>>(buildState, nodeStates, tempNodes);
    impl::initPrims<<<cuBQL::divRoundUp(numPrims, 128), 128, 0, s>>>(tempNodes, primStates, boxes, n);

    // A pass at most triples the nodes, and there are never more than two a box.
    const uint32_t cap = 2u * n;
    uint32_t bound = 2;
    int passes = 2;
    while ((1u << (passes - 2)) < n && passes < 34) passes++;  // about log2(boxes) + 2
    int pass = 0;
    while (true) {
      for (int i = 0; i < passes; i++, pass++) {
        detail::SmBuildSelectSplits<<<cuBQL::divRoundUp(bound, 1024u), 1024, 0, s>>>(buildState, nodeStates,
                                                                                      tempNodes, config, pass);
        detail::SmBuildUpdatePrims<<<cuBQL::divRoundUp(numPrims, 512), 512, 0, s>>>(
            buildState, nodeStates, tempNodes, primStates, boxes, numPrims, pass);
        bound = bound > cap / 3 ? cap : bound * 3;
      }
      CUBQL_CUDA_CALL(MemcpyAsync(&h, buildState, sizeof(h), cudaMemcpyDeviceToHost, s));
      CUBQL_CUDA_CALL(StreamSynchronize(s));
      if (h.begin[0] == h.begin[1]) break;  // the last pass made no node
      bound = h.numNodes;
      passes = 4;
    }
  }
  int numNodes = static_cast<int>(h.numNodes);

  // from here on as cuBQL: sort {box, node}, write the boxes' list and the leaves' offsets, write the nodes
  uint8_t* d_temp_storage = NULL;
  size_t temp_storage_bytes = 0;
  detail::SmPrimState* sortedPrimStates = 0;
  _ALLOC(sortedPrimStates, numPrims, s, mem);
  cub::DeviceRadixSort::SortKeys((void*&)d_temp_storage, temp_storage_bytes, (uint64_t*)primStates,
                                 (uint64_t*)sortedPrimStates, numPrims, 32, 64, s);
  _ALLOC(d_temp_storage, temp_storage_bytes, s, mem);
  cub::DeviceRadixSort::SortKeys((void*&)d_temp_storage, temp_storage_bytes, (uint64_t*)primStates,
                                 (uint64_t*)sortedPrimStates, numPrims, 32, 64, s);
  _FREE(d_temp_storage, s, mem);

  bvh.numPrims = n;
  if (options.prims_at) {
    bvh.primIDs = static_cast<uint32_t*>(options.prims_at(n));
  } else {
    _ALLOC(bvh.primIDs, numPrims, s, mem);
  }
  impl::writePrimsAndLeafOffsets<<<cuBQL::divRoundUp(numPrims, 1024), 1024, 0, s>>>(tempNodes, bvh.primIDs,
                                                                                   sortedPrimStates, numPrims);
  if (small_nodes > 0) {
    detail::SmBuildSplitSmallNodes<<<cuBQL::divRoundUp(numNodes, 128), 128, 0, s>>>(buildState, tempNodes, numNodes,
                                                                                   bvh.primIDs, boxes, centers);
    CUBQL_CUDA_CALL(MemcpyAsync(&h, buildState, sizeof(h), cudaMemcpyDeviceToHost, s));
    CUBQL_CUDA_CALL(StreamSynchronize(s));
    numNodes = static_cast<int>(h.numNodes);
  }
  bvh.numNodes = static_cast<uint32_t>(numNodes);
  if (options.nodes_at) {
    bvh.nodes = static_cast<cuBQL::BinaryBVH<float, 3>::node_t*>(options.nodes_at(bvh.numNodes));
  } else {
    _ALLOC(bvh.nodes, numNodes, s, mem);
  }
  impl::writeNodes<<<cuBQL::divRoundUp(numNodes, 1024), 1024, 0, s>>>(bvh.nodes, tempNodes, numNodes);
  if (centers != 0) _FREE(centers, s, mem);
  _FREE(sortedPrimStates, s, mem);
  _FREE(tempNodes, s, mem);
  _FREE(nodeStates, s, mem);
  _FREE(primStates, s, mem);
  _FREE(buildState, s, mem);
  cuBQL::cuda::refit(bvh, boxes, s, mem);
}

}  // namespace rert
}  // namespace gpuspatial
