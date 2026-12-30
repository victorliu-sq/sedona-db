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
// ReRT-Mux: RERT_SM_TRAVERSAL (rt/rert_core_dispatch.hpp), the spatial index's coarse filter on the SMs.
//
// A second BVH over the index's boxes, built on the device with cuBQL (a binary BVH, github.com/ingowald/cuBQL),
// and two ordinary CUDA kernels that walk it and write the same result pairs, into the same queue, as the OptiX
// shaders rt/shaders/point_query.cu and box_query_forward.cu + box_query_backward.cu:
//   SmPointQuery  for every probe point, the boxes that cover it
//   SmBoxQuery    for every probe box, the boxes that intersect it (what the forward and the backward launch
//                 find together; no BVH over the probe boxes is needed)
// The nodes are copied into RMM buffers of the index, so they live and are freed like its other device data.
// Include from one .cu file only, after defining CUBQL_GPU_BUILDER_IMPLEMENTATION.
#include "gpuspatial/rt/rert_core_dispatch.hpp"
#include "gpuspatial/utils/array_view.hpp"
#include "gpuspatial/utils/queue_view.hpp"

#include "rmm/cuda_stream_view.hpp"
#include "rmm/device_buffer.hpp"
#include "rmm/device_uvector.hpp"
#include "rmm/exec_policy.hpp"

#include <cuBQL/bvh.h>
#include <cuBQL/builder/cuda.h>
#include <cuBQL/traversal/fixedBoxQuery.h>

#include <type_traits>

#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>

namespace gpuspatial {
namespace rert {

struct SmIndex {
  rmm::device_buffer nodes{0, rmm::cuda_stream_default};
  rmm::device_uvector<uint32_t> prim_ids{0, rmm::cuda_stream_default};
  uint32_t n_nodes = 0;
  bool built() const { return n_nodes > 0; }
  void Clear(rmm::cuda_stream_view stream) {
    nodes.resize(0, stream);
    nodes.shrink_to_fit(stream);
    prim_ids.resize(0, stream);
    prim_ids.shrink_to_fit(stream);
    n_nodes = 0;
  }
  cuBQL::BinaryBVH<float, 3> View() const {
    cuBQL::BinaryBVH<float, 3> bvh;
    bvh.nodes = static_cast<cuBQL::BinaryBVH<float, 3>::node_t*>(const_cast<void*>(nodes.data()));
    bvh.numNodes = n_nodes;
    bvh.primIDs = const_cast<uint32_t*>(prim_ids.data());
    bvh.numPrims = static_cast<uint32_t>(prim_ids.size());
    return bvh;
  }
};

namespace detail {
// A box of the index as a cuBQL box (z = 0 in two dimensions); an invalid box is given inverted bounds, which
// the builder leaves out.
template <typename BOX_T>
__host__ __device__ inline cuBQL::box3f SmBox(const BOX_T& b) {
  cuBQL::box3f r;
  if (!b.valid()) {
    r.lower = cuBQL::vec3f(1.f, 1.f, 1.f);
    r.upper = cuBQL::vec3f(-1.f, -1.f, -1.f);
    return r;
  }
  r.lower = cuBQL::vec3f(0.f, 0.f, 0.f);
  r.upper = cuBQL::vec3f(0.f, 0.f, 0.f);
  constexpr int n_dim = std::decay_t<decltype(b.get_max())>::n_dim;  // the box's point type
  for (int dim = 0; dim < n_dim; dim++) {
    r.lower[dim] = static_cast<float>(b.get_min(dim));
    r.upper[dim] = static_cast<float>(b.get_max(dim));
  }
  return r;
}
}  // namespace detail

template <typename BOX_T>
void SmBuild(SmIndex& index, rmm::cuda_stream_view stream, ArrayView<BOX_T> rects) {
  index.Clear(stream);
  if (rects.size() == 0) return;
  rmm::device_uvector<cuBQL::box3f> boxes(rects.size(), stream);
  thrust::transform(rmm::exec_policy_nosync(stream), rects.begin(), rects.end(), boxes.begin(),
                    [] __device__(const BOX_T& b) -> cuBQL::box3f { return detail::SmBox(b); });
  cuBQL::BuildConfig config(CoreDispatch::Get().leaf());
  if (CoreDispatch::Get().sah()) config.enableSAH();
  cuBQL::BinaryBVH<float, 3> bvh;
  cuBQL::gpuBuilder(bvh, boxes.data(), static_cast<uint32_t>(boxes.size()), config, stream.value());
  index.nodes.resize(sizeof(cuBQL::BinaryBVH<float, 3>::node_t) * bvh.numNodes, stream);
  index.prim_ids.resize(bvh.numPrims, stream);
  cudaMemcpyAsync(index.nodes.data(), bvh.nodes, index.nodes.size(), cudaMemcpyDeviceToDevice,
                  stream.value());
  cudaMemcpyAsync(index.prim_ids.data(), bvh.primIDs, sizeof(uint32_t) * bvh.numPrims,
                  cudaMemcpyDeviceToDevice, stream.value());
  index.n_nodes = bvh.numNodes;
  stream.synchronize();
  cuBQL::cuda::free(bvh, stream.value());
}

// count != nullptr: only count the pairs.  Else append (box, point) to rect_ids / point_ids.
template <typename POINT_T, typename BOX_T>
void SmPointQuery(const SmIndex& index, rmm::cuda_stream_view stream, ArrayView<BOX_T> rects,
                  ArrayView<POINT_T> points, uint32_t* count, QueueView<uint32_t> rect_ids,
                  ArrayView<uint32_t> point_ids) {
  const auto bvh = index.View();
  thrust::for_each(
      rmm::exec_policy_nosync(stream), thrust::counting_iterator<uint32_t>(0),
      thrust::counting_iterator<uint32_t>(static_cast<uint32_t>(points.size())),
      [=] __device__(uint32_t i) mutable {
        const POINT_T p = points[i];
        if (p.empty()) return;
        cuBQL::box3f q;
        q.lower = cuBQL::vec3f(0.f, 0.f, 0.f);
        for (int dim = 0; dim < POINT_T::n_dim; dim++) {
          q.lower[dim] = static_cast<float>(p.get_coordinate(dim));
        }
        q.upper = q.lower;
        uint32_t found = 0;
        auto leaf = [&](const uint32_t* prims, size_t n) -> int {
          for (size_t k = 0; k < n; k++) {
            const uint32_t rect_id = prims[k];
            if (rects[rect_id].covers(p)) {
              if (count != nullptr) {
                found++;
              } else {
                auto tail = rect_ids.Append(rect_id);
                point_ids[tail] = i;
              }
            }
          }
          return CUBQL_CONTINUE_TRAVERSAL;
        };
        cuBQL::fixedBoxQuery::forEachLeaf(leaf, bvh, q);
        if (found > 0) atomicAdd(count, found);
      });
}

// rects1: the index's boxes, rects2: the probe boxes.  Appends (rect1, rect2) like the two box-query shaders.
template <typename BOX_T>
void SmBoxQuery(const SmIndex& index, rmm::cuda_stream_view stream, ArrayView<BOX_T> rects1,
                ArrayView<BOX_T> rects2, uint32_t* count, QueueView<uint32_t> rect1_ids,
                ArrayView<uint32_t> rect2_ids) {
  const auto bvh = index.View();
  thrust::for_each(
      rmm::exec_policy_nosync(stream), thrust::counting_iterator<uint32_t>(0),
      thrust::counting_iterator<uint32_t>(static_cast<uint32_t>(rects2.size())),
      [=] __device__(uint32_t i) mutable {
        const BOX_T rect2 = rects2[i];
        if (!rect2.valid()) return;
        const cuBQL::box3f q = detail::SmBox(rect2);
        uint32_t found = 0;
        auto leaf = [&](const uint32_t* prims, size_t n) -> int {
          for (size_t k = 0; k < n; k++) {
            const uint32_t rect1_id = prims[k];
            if (rects1[rect1_id].intersects(rect2)) {
              if (count != nullptr) {
                found++;
              } else {
                auto tail = rect1_ids.Append(rect1_id);
                rect2_ids[tail] = i;
              }
            }
          }
          return CUBQL_CONTINUE_TRAVERSAL;
        };
        cuBQL::fixedBoxQuery::forEachLeaf(leaf, bvh, q);
        if (found > 0) atomicAdd(count, found);
      });
}

}  // namespace rert
}  // namespace gpuspatial
