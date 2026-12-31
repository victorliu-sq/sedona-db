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
// Include from one .cu file only (through index/rert_sm_index.cuh).
#include <cuBQL/bvh.h>
#include <cuBQL/builder/cuda.h>

#include <cooperative_groups.h>

namespace gpuspatial {
namespace rert {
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

using SmTempNode = cuBQL::gpuBuilder_impl::TempNode<float, 3>;
using SmNodeState = cuBQL::gpuBuilder_impl::NodeState;
using SmPrimState = cuBQL::gpuBuilder_impl::PrimState;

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
__global__ void SmBuildSplitGrid(SmBuildState* state, SmNodeState* nodeStates, SmTempNode* nodes,
                                 SmPrimState* primStates, const cuBQL::box3f* primBoxes, int numPrims,
                                 cuBQL::BuildConfig buildConfig) {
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
      if (newNodeID - begin < numShm) {
        atomic_grow(l_boxes[newNodeID - begin], primBox.center());
        atomicAdd(&l_count[newNodeID - begin], 1);
      } else {
        atomic_grow(myBranch.centBounds, primBox.center());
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

// Launches SmBuildSplitGrid; false where the device or the context cannot run that many blocks at once.
inline bool SmBuildSplitGridLaunch(SmBuildState* state, SmNodeState* nodeStates, SmTempNode* nodes,
                                   SmPrimState* primStates, const cuBQL::box3f* boxes, int numPrims,
                                   cuBQL::BuildConfig config, cudaStream_t s) {
  uint32_t blocks = cuBQL::divRoundUp(static_cast<uint32_t>(numPrims), kSmBuildGridThreads);
  if (blocks > kSmBuildGridBlocks) blocks = kSmBuildGridBlocks;
  void* args[] = {&state, &nodeStates, &nodes, &primStates, &boxes, &numPrims, &config};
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
                        cuBQL::BuildConfig config, cudaStream_t s) {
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

  detail::SmBuildState h;
  if (n <= detail::kSmBuildOneBlock) {
    detail::SmBuildSplitSmall<<<1, 1024, 0, s>>>(buildState, nodeStates, tempNodes, primStates, boxes, numPrims,
                                                 config);
    CUBQL_CUDA_CALL(MemcpyAsync(&h, buildState, sizeof(h), cudaMemcpyDeviceToHost, s));
    CUBQL_CUDA_CALL(StreamSynchronize(s));
  } else if (detail::SmBuildSplitGridLaunch(buildState, nodeStates, tempNodes, primStates, boxes, numPrims,
                                            config, s)) {
    CUBQL_CUDA_CALL(MemcpyAsync(&h, buildState, sizeof(h), cudaMemcpyDeviceToHost, s));
    CUBQL_CUDA_CALL(StreamSynchronize(s));
  } else {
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
  const int numNodes = static_cast<int>(h.numNodes);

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
  _ALLOC(bvh.primIDs, numPrims, s, mem);
  impl::writePrimsAndLeafOffsets<<<cuBQL::divRoundUp(numPrims, 1024), 1024, 0, s>>>(tempNodes, bvh.primIDs,
                                                                                   sortedPrimStates, numPrims);
  bvh.numNodes = static_cast<uint32_t>(numNodes);
  _ALLOC(bvh.nodes, numNodes, s, mem);
  impl::writeNodes<<<cuBQL::divRoundUp(numNodes, 1024), 1024, 0, s>>>(bvh.nodes, tempNodes, numNodes);
  _FREE(sortedPrimStates, s, mem);
  _FREE(tempNodes, s, mem);
  _FREE(nodeStates, s, mem);
  _FREE(primStates, s, mem);
  _FREE(buildState, s, mem);
  cuBQL::cuda::refit(bvh, boxes, s, mem);
}

}  // namespace rert
}  // namespace gpuspatial
