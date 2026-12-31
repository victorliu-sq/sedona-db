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
// ReRT-Mux: RERT_SM_TRAVERSAL (rt/rert_core_dispatch.hpp), a BVH for the SMs.
//
// The nodes of a cuBQL binary BVH (github.com/ingowald/cuBQL) in RMM buffers, so that they live and are freed
// like the other device data of whoever owns the SmIndex.  No cuBQL type appears here: index/rert_sm_query.cuh
// turns an SmIndex into something a CUDA kernel can walk.
#include "rmm/cuda_stream_view.hpp"
#include "rmm/device_buffer.hpp"
#include "rmm/device_uvector.hpp"

#include <cstddef>
#include <cstdint>

namespace gpuspatial {
namespace rert {

struct SmIndex {
  rmm::device_buffer nodes{0, rmm::cuda_stream_default};
  rmm::device_uvector<uint32_t> prim_ids{0, rmm::cuda_stream_default};
  uint32_t n_nodes = 0;
  // the children of a node: 2, cuBQL's BinaryBVH; 4, its WideBVH (RERT_SM_TRAVERSAL_BUILD=wide4)
  int width = 2;
  // how many boxes it was built over; 0 and 1 have no nodes (see SmForEachLeaf)
  uint32_t n_boxes = 0;
  void Clear(rmm::cuda_stream_view stream) {
    nodes.resize(0, stream);
    nodes.shrink_to_fit(stream);
    prim_ids.resize(0, stream);
    prim_ids.shrink_to_fit(stream);
    n_nodes = 0;
    n_boxes = 0;
  }
};

// Builds `index` over n boxes on the device, each six floats: min x, y, z, then max x, y, z (the layout of an
// OptixAabb and of a cuBQL box3f).  A box with inverted bounds is left out of the tree.  Defined in
// index/rert_sm_index.cuh, that is in rt_spatial_index.cu, the one file that compiles cuBQL's builder.
//
// thicken: for trees that rays walk (SmForEachPrim).  cuBQL's ray test loses a box that has no extent along an
// axis the ray does not move along: it replaces the zero direction by 1e-20, and (bound - origin) / 1e-20 is 0
// on both sides when the ray lies in the box's plane, so only t = 0 is left.  The refinement's boxes are all like
// that along z (a polygon's boxes lie on the plane z = its id).  With thicken, a copy of the boxes is built in
// which a box without extent along an axis gets one: 0.25 to both sides on z (the planes are whole numbers, so
// the boxes of two planes stay apart), 1e-10 on x and y.  Wider boxes only add candidates; the exact tests of
// the callbacks decide.
void SmBuildBoxes(SmIndex& index, rmm::cuda_stream_view stream, const float* boxes, size_t n,
                  bool thicken = false);

}  // namespace rert
}  // namespace gpuspatial
