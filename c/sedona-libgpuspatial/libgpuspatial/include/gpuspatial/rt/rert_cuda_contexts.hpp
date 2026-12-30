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
// ReRT-Mux: RERT_CUDA_CONTEXTS=<K>, K CUDA contexts in the process instead of one, and a query's GPU work in one
// of them.
//
// A process normally has one CUDA context on a device, and the CUDA driver serializes much of what the threads of
// one context ask of it (launches, BVH builds, copies, waits): the GPU work of all the concurrent queries of the
// process meets at the driver's locks of that one context.  Separate processes do not meet there, because each has
// a context of its own.  With K > 1 this library creates K - 1 more contexts beside the device's primary one, and
// gives each context what belongs to a context: its device memory (memory_manager.cc), its OptiX device context,
// modules and pipelines (one RTEngine each, gpuspatial_c.cc), and whatever is built in it.  An index or a refiner
// is created in one context (the one named with GpuSpatialRertSetCudaContext on the creating thread) and every
// call on it runs in that context, on whichever thread the call is made: the entry points in gpuspatial_c.cc make
// the object's context current before they do anything.  What a query built in one context cannot be used from
// another, so the caller keeps one copy per context of what it reuses between queries (rert_cache_index_gpu.rs).
//
// The GPU runs the contexts of ONE process in turns (time slices) unless the NVIDIA MPS control daemon runs: use
// this switch with MPS, which lets the contexts run on the GPU at the same time.
// Unset, 0 or 1: the primary context only, as the library comes.
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpuspatial {
namespace rert {

inline int CudaContextCount() {
  static const int k = [] {
    const char* v = std::getenv("RERT_CUDA_CONTEXTS");
    int n = v != nullptr ? std::atoi(v) : 1;
    return n < 1 ? 1 : n > 64 ? 64 : n;
  }();
  return k;
}

class CudaContexts {
 public:
  // One per process, never destroyed.
  static CudaContexts& instance() {
    static auto* contexts = new CudaContexts();
    return *contexts;
  }

  // Creates contexts 1 .. K-1; context 0 is the device's primary context, which the caller has made current
  // (cudaSetDevice).  Leaves context 0 current.  Nothing to do when K is 1 or on a second call.
  void Init(int device_id) {
    if (CudaContextCount() <= 1 || !contexts_.empty()) return;
    Check(cudaDeviceSynchronize() == cudaSuccess, "cudaDeviceSynchronize");  // the primary context exists now
    CUcontext primary = nullptr;
    Check(cuCtxGetCurrent(&primary) == CUDA_SUCCESS && primary != nullptr, "cuCtxGetCurrent");
    contexts_.push_back(primary);
    CUdevice device;
    Check(cuDeviceGet(&device, device_id) == CUDA_SUCCESS, "cuDeviceGet");
    for (int slot = 1; slot < CudaContextCount(); slot++) {
      CUcontext context = nullptr;
#if CUDA_VERSION >= 13000
      Check(cuCtxCreate(&context, nullptr, 0, device) == CUDA_SUCCESS, "cuCtxCreate");
#else
      Check(cuCtxCreate(&context, 0, device) == CUDA_SUCCESS, "cuCtxCreate");
#endif
      contexts_.push_back(context);
    }
    Use(0);
  }

  // Makes context `slot` current on the calling thread, where it stays until the next Use.
  void Use(int slot) {
    if (contexts_.empty()) return;
    Check(cuCtxSetCurrent(contexts_[slot]) == CUDA_SUCCESS, "cuCtxSetCurrent");
    ThreadSlot() = slot;
  }

  // The context of the last Use on this thread: where its device memory comes from and goes back to.
  static int& ThreadSlot() {
    thread_local int slot = 0;
    return slot;
  }

  // The context of the indexes and refiners this thread creates next (GpuSpatialRertSetCudaContext).
  static int& NextSlot() {
    thread_local int slot = 0;
    return slot;
  }

 private:
  static void Check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("RERT_CUDA_CONTEXTS: ") + what + " failed");
  }
  std::vector<CUcontext> contexts_;
};

}  // namespace rert
}  // namespace gpuspatial
