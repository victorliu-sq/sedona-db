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
// ReRT-Mux: RERT_SHARED_DEVICE_DATA=1 with RERT_CUDA_CONTEXTS.  What an index or a refiner holds on the device (the
// geometries, their boxes, the BVHs) is kept once and used from every CUDA context of the process, instead of
// once per context.
//
// A CUDA context is then only where a call runs: its OptiX pipelines (the RTEngine of the context) and its CUDA
// streams.  Without this switch an index belongs to the context it was created in and every call on it switches
// to that context; with it a call runs in the context the calling thread chose (GpuSpatialRertSetCudaContext) and
// takes that context's engine and streams, whatever context the index was built in.
//
// This rests on what was measured on this driver, not on a documented guarantee: device memory that one context
// of a process allocated can be read by kernels and OptiX launches of the other contexts of the same process
// (measure/raybooster/optix-launch-concurrency, SHARED_BVH=1: the same hits, the same speed).  Only data that
// is no longer written is shared this way; the buffers a call works in are its own context's.

#include <array>
#include <atomic>
#include <cstdlib>
#include <mutex>

#include <cuda_runtime.h>

#include "gpuspatial/rt/rert_cuda_contexts.hpp"
#include "rmm/cuda_stream_pool.hpp"
#include "rmm/cuda_stream_view.hpp"

namespace gpuspatial {
namespace rert {

inline bool SharedDeviceData() {
  static const bool on = [] {
    const char* v = std::getenv("RERT_SHARED_DEVICE_DATA");
    return v != nullptr && std::atoi(v) > 0 && CudaContextCount() > 1;
  }();
  return on;
}

// A stream of the context that is current on the calling thread.  Every context has one pool of streams for all
// indexes and refiners; the pools are never destroyed.  `stack_bytes` > 0: the context's kernel stack size, set
// when its pool is made (the refiner sets it in its constructor, which now runs in one context only).
inline rmm::cuda_stream_view SharedStream(size_t stack_bytes = 0) {
  static std::mutex mutex;
  static std::array<rmm::cuda_stream_pool*, 64> pools{};
  static std::array<bool, 64> stack_set{};
  const int slot = CudaContexts::ThreadSlot();
  std::lock_guard<std::mutex> lock(mutex);
  if (pools[slot] == nullptr) pools[slot] = new rmm::cuda_stream_pool(32);
  if (stack_bytes > 0 && !stack_set[slot]) {
    cudaDeviceSetLimit(cudaLimitStackSize, stack_bytes);
    stack_set[slot] = true;
  }
  return pools[slot]->get_stream();
}

}  // namespace rert
}  // namespace gpuspatial
