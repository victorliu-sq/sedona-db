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
// A second BVH over the index's boxes, built on the device with cuBQL (a binary BVH, index/rert_sm_bvh.hpp),
// and two ordinary CUDA kernels that walk it and write the same result pairs, into the same queue, as the OptiX
// shaders rt/shaders/point_query.cu and box_query_forward.cu + box_query_backward.cu:
//   SmPointQuery  for every probe point, the boxes that cover it
//   SmBoxQuery    for every probe box, the boxes that intersect it (what the forward and the backward launch
//                 find together; no BVH over the probe boxes is needed)
// An index over points keeps boxes of groups of points, and its BVH is over those boxes.  Probe points:
// SmPointQuery finds the groups whose box covers a probe point (the index then compares the points of those
// groups, as after the launch).  Probe boxes: as in the launch, the roles are swapped, a BVH is built over the
// probe boxes of each probe, and SmPointQuery finds for every indexed point the probe boxes that cover it (one
// thread per indexed point; one thread per probe box would have to go through all the points a large box covers).
// The nodes are in RMM buffers of the index, so they live and are freed like its other device data.
// The builder is cuBQL's sizeAdaptiveBuilder (the revision cmake/thirdparty/get_cubql.cmake names): its Morton
// code builder for 200,000 boxes or more, its spatial median builder for fewer.  The builder's temporary memory
// comes from the library's memory resource like every other device buffer here (detail::SmBuilderMemory), not
// from cuBQL's default, which takes it from the device beside the library's pool and keeps it.
// Include from one .cu file only, after defining CUBQL_GPU_BUILDER_IMPLEMENTATION.
#include "gpuspatial/index/rert_sm_bvh.hpp"
#include "gpuspatial/index/rert_sm_query.cuh"
#include "gpuspatial/rt/rert_core_dispatch.hpp"
#include "gpuspatial/rt/rert_sm_groups.hpp"
#include "gpuspatial/rt/rert_sm_group_allocator.hpp"
#include "gpuspatial/utils/array_view.hpp"
#include "gpuspatial/utils/queue_view.hpp"

#include "rmm/cuda_stream_view.hpp"
#include "rmm/device_buffer.hpp"
#include "rmm/device_uvector.hpp"
#include "rmm/exec_policy.hpp"

#include <cuBQL/bvh.h>
#include <cuBQL/builder/cuda.h>

#include <cmath>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <type_traits>
#include <unordered_map>

#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>

namespace gpuspatial {
namespace rert {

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

// The memory cuBQL's builder asks for while it builds, as RMM device buffers on the build's stream: from the
// library's memory resource (its pool), and back to it when the builder frees it.  cuBQL's default resource is
// cudaMallocAsync with a pool of CUDA's own that never gives memory back to the device, so with several queries
// building at once the two pools together ask for more than the device has.
struct SmBuilderMemory final : cuBQL::GpuMemoryResource {
  void malloc(void** ptr, size_t size, cudaStream_t s) override {
    auto buffer = std::make_unique<rmm::device_buffer>(size, rmm::cuda_stream_view(s));
    *ptr = buffer->data();
    if (*ptr == nullptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    buffers_[*ptr] = std::move(buffer);
  }
  void free(void* ptr, cudaStream_t) override {
    std::unique_ptr<rmm::device_buffer> buffer;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = buffers_.find(ptr);
      if (it == buffers_.end()) return;
      buffer = std::move(it->second);
      buffers_.erase(it);
    }
  }
  static SmBuilderMemory& Get() {
    static SmBuilderMemory memory;
    return memory;
  }

 private:
  std::mutex mutex_;
  std::unordered_map<void*, std::unique_ptr<rmm::device_buffer>> buffers_;
};
}  // namespace detail

// See index/rert_sm_bvh.hpp.  Not inline: this header goes into one .cu file only.
void SmBuildBoxes(SmIndex& index, rmm::cuda_stream_view stream, const float* boxes, size_t n,
                  bool thicken) {
  static_assert(sizeof(cuBQL::box3f) == 6 * sizeof(float), "a cuBQL box3f is six floats");
  index.Clear(stream);
  index.n_boxes = static_cast<uint32_t>(n);
  if (n < 2) return;  // nothing to walk, see index/rert_sm_query.cuh
  SmGroups::Lease lease(stream, n);  // RERT_SM_GROUPS: the build goes on a stream of its group of SMs
  stream = lease.stream();
  rmm::device_uvector<cuBQL::box3f> thick(thicken ? n : 0, stream);
  if (thicken) {
    const auto* in = reinterpret_cast<const cuBQL::box3f*>(boxes);
    thrust::transform(rmm::exec_policy_nosync(stream), in, in + n, thick.begin(),
                      [] __device__(cuBQL::box3f b) -> cuBQL::box3f {
                        for (int dim = 0; dim < 3; dim++) {
                          if (b.lower[dim] != b.upper[dim]) continue;
                          const float v = b.lower[dim];
                          const float by = dim == 2 ? 0.25f : 1e-10f;
                          float lo = v - by, hi = v + by;
                          // too small for a float of this size: the next float on either side
                          if (lo == v) lo = nextafterf(v, -INFINITY);
                          if (hi == v) hi = nextafterf(v, INFINITY);
                          b.lower[dim] = lo;
                          b.upper[dim] = hi;
                        }
                        return b;
                      });
    boxes = reinterpret_cast<const float*>(thick.data());
  }
  // one box a leaf (cuBQL's default); the tree goes straight into the index's own buffers, so there is nothing
  // to copy or free
  cuBQL::BinaryBVH<float, 3> bvh;
  cuBQL::cuda::BvhStorage storage;
  storage.nodes = [&](size_t nodes) -> void* {
    index.nodes.resize(sizeof(cuBQL::BinaryBVH<float, 3>::node_t) * nodes, stream);
    return index.nodes.data();
  };
  storage.primIDs = [&](size_t prims) -> void* {
    index.prim_ids.resize(prims, stream);
    return index.prim_ids.data();
  };
  cuBQL::cuda::sizeAdaptiveBuilder(bvh, reinterpret_cast<const cuBQL::box3f*>(boxes), static_cast<uint32_t>(n),
                                   cuBQL::BuildConfig(), stream.value(), detail::SmBuilderMemory::Get(),
                                   storage);
  index.n_nodes = bvh.numNodes;
  stream.synchronize();
}

template <typename BOX_T>
void SmBuild(SmIndex& index, rmm::cuda_stream_view stream, ArrayView<BOX_T> rects) {
  rmm::device_uvector<cuBQL::box3f> boxes(rects.size(), stream);
  thrust::transform(rmm::exec_policy_nosync(stream), rects.begin(), rects.end(), boxes.begin(),
                    [] __device__(const BOX_T& b) -> cuBQL::box3f { return detail::SmBox(b); });
  SmBuildBoxes(index, stream, reinterpret_cast<const float*>(boxes.data()), boxes.size());
}

// count != nullptr: only count the pairs.  Else append (box, point) to rect_ids / point_ids.
template <typename POINT_T, typename BOX_T>
void SmPointQuery(const SmIndex& index, rmm::cuda_stream_view stream, ArrayView<BOX_T> rects,
                  ArrayView<POINT_T> points, uint32_t* count, QueueView<uint32_t> rect_ids,
                  ArrayView<uint32_t> point_ids) {
  SmGroups::Lease lease(stream, points.size());  // RERT_SM_GROUPS: the walk goes on a stream of its group
  stream = lease.stream();
  const auto view = SmViewOf(index);
  SmGroupWalk walk(stream, points.size());  // RERT_SM_GROUP_CAP: the walk's groups of SMs
  auto one =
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
        SmForEachLeaf(view, q, leaf);
        if (found > 0) atomicAdd(count, found);
      };
  if (walk.on()) {  // a part of the walk on each group
    walk.Launch(static_cast<uint32_t>(points.size()), [&](cudaStream_t part, uint32_t first, uint32_t last) {
      thrust::for_each(rmm::exec_policy_nosync(rmm::cuda_stream_view(part)),
                       thrust::counting_iterator<uint32_t>(first), thrust::counting_iterator<uint32_t>(last), one);
    });
    return;
  }
  thrust::for_each(rmm::exec_policy_nosync(stream), thrust::counting_iterator<uint32_t>(0),
                   thrust::counting_iterator<uint32_t>(static_cast<uint32_t>(points.size())), one);
}

// rects1: the index's boxes, rects2: the probe boxes.  Appends (rect1, rect2) like the two box-query shaders.
template <typename BOX_T>
void SmBoxQuery(const SmIndex& index, rmm::cuda_stream_view stream, ArrayView<BOX_T> rects1,
                ArrayView<BOX_T> rects2, uint32_t* count, QueueView<uint32_t> rect1_ids,
                ArrayView<uint32_t> rect2_ids) {
  SmGroups::Lease lease(stream, rects2.size());  // RERT_SM_GROUPS: the walk goes on a stream of its group
  stream = lease.stream();
  const auto view = SmViewOf(index);
  SmGroupWalk walk(stream, rects2.size());  // RERT_SM_GROUP_CAP: the walk's groups of SMs
  auto one =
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
        SmForEachLeaf(view, q, leaf);
        if (found > 0) atomicAdd(count, found);
      };
  if (walk.on()) {  // a part of the walk on each group
    walk.Launch(static_cast<uint32_t>(rects2.size()), [&](cudaStream_t part, uint32_t first, uint32_t last) {
      thrust::for_each(rmm::exec_policy_nosync(rmm::cuda_stream_view(part)),
                       thrust::counting_iterator<uint32_t>(first), thrust::counting_iterator<uint32_t>(last), one);
    });
    return;
  }
  thrust::for_each(rmm::exec_policy_nosync(stream), thrust::counting_iterator<uint32_t>(0),
                   thrust::counting_iterator<uint32_t>(static_cast<uint32_t>(rects2.size())), one);
}

// RERT_BOXES_WALK_POINT_INDEX=1, a trial: probe boxes on an index over points walk the index's own tree.
//
// An index over points keeps its points in groups (of n_points_per_aabb, neighbours on a Morton curve) and a tree
// over the boxes of the groups.  A probe with points walks that tree.  A probe with boxes does not: a tree is
// built over the probe boxes and every indexed point is cast at it, so one probe box on an index of 6,000,000
// points is a walk of 6,000,000 rays, twice (count, then write), whatever the box covers.  Alone that is quick,
// but beside other queries it is a large walk that waits for its turn with theirs (RERT_SM_GROUP_CAP), and its
// work does not shrink with the answer.
//
// Here each probe box walks the index's tree and tests the points of the groups whose box it meets: the work
// follows what the box covers.  One device thread does all of one box, so a box that covers much of the index
// would take long: when counting, a box that meets more than kSmPointIndexMostGroups groups sets the top bit of
// *count and stops, and the caller casts the points as before (at most kSmPointIndexMostBoxes boxes come here, so
// the pairs counted stay below that bit).  An index over points has no empty point (its boxes were tested
// min == max), so every point is inside its group's box.
//
// count != nullptr: only count the pairs.  Else append (probe box, point) to box_ids / point_ids, as
// SmPointQuery does for the tree over the probe boxes.
constexpr uint32_t kSmPointIndexMostBoxes = 4096;
constexpr uint32_t kSmPointIndexMostGroups = 16384;
constexpr uint32_t kSmPointIndexOver = 0x80000000u;

inline bool SmBoxesWalkPointIndex() {
  static const bool on = [] {
    const char* v = std::getenv("RERT_BOXES_WALK_POINT_INDEX");
    return v != nullptr && std::atoi(v) > 0;
  }();
  return on;
}

template <typename POINT_T, typename BOX_T>
void SmPointIndexBoxQuery(const SmIndex& index, rmm::cuda_stream_view stream, ArrayView<BOX_T> groups,
                          ArrayView<uint32_t> ranges, ArrayView<uint32_t> order, ArrayView<POINT_T> points,
                          ArrayView<BOX_T> rects, uint32_t* count, QueueView<uint32_t> box_ids,
                          ArrayView<uint32_t> point_ids) {
  SmGroups::Lease lease(stream, rects.size());  // RERT_SM_GROUPS: the walk goes on a stream of its group
  stream = lease.stream();
  const auto view = SmViewOf(index);
  SmGroupWalk walk(stream, rects.size());  // RERT_SM_GROUP_CAP: the walk's groups of SMs
  auto one =
      [=] __device__(uint32_t i) mutable {
        const BOX_T rect = rects[i];
        if (!rect.valid()) return;
        const cuBQL::box3f q = detail::SmBox(rect);
        uint32_t found = 0;
        uint32_t met = 0;
        bool over = false;
        auto leaf = [&](const uint32_t* prims, size_t n) -> int {
          for (size_t k = 0; k < n; k++) {
            const uint32_t group = prims[k];
            if (!groups[group].intersects(rect)) continue;
            if (count != nullptr && ++met > kSmPointIndexMostGroups) {
              over = true;
              return CUBQL_TERMINATE_TRAVERSAL;
            }
            for (uint32_t at = ranges[group]; at < ranges[group + 1]; at++) {
              const uint32_t point_id = order[at];
              if (!rect.covers(points[point_id])) continue;
              if (count != nullptr) {
                found++;
              } else {
                auto tail = box_ids.Append(i);
                point_ids[tail] = point_id;
              }
            }
          }
          return CUBQL_CONTINUE_TRAVERSAL;
        };
        SmForEachLeaf(view, q, leaf);
        if (count == nullptr) return;
        if (over) {
          atomicOr(count, kSmPointIndexOver);
        } else if (found > 0) {
          atomicAdd(count, found);
        }
      };
  if (walk.on()) {  // a part of the walk on each group
    walk.Launch(static_cast<uint32_t>(rects.size()), [&](cudaStream_t part, uint32_t first, uint32_t last) {
      thrust::for_each(rmm::exec_policy_nosync(rmm::cuda_stream_view(part)),
                       thrust::counting_iterator<uint32_t>(first), thrust::counting_iterator<uint32_t>(last), one);
    });
    return;
  }
  thrust::for_each(rmm::exec_policy_nosync(stream), thrust::counting_iterator<uint32_t>(0),
                   thrust::counting_iterator<uint32_t>(static_cast<uint32_t>(rects.size())), one);
}

}  // namespace rert
}  // namespace gpuspatial
