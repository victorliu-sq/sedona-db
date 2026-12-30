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
// ReRT-Mux: RERT_OPTIX_CONTEXTS=<K>, a pool of K OptiX device contexts instead of one.
//
// OptiX serializes the host side of every optixLaunch and optixAccelBuild of one device context with one lock,
// so the launches and the BVH builds of all the queries of a process run one at a time.  With K > 1 the engine
// (rt_engine.cpp) holds K contexts, each with its own modules, pipelines and shader binding tables, and every
// thread works in one of them, the same one for its lifetime (threads are dealt to the contexts in turn).
// A BVH belongs to the context it was built in:
//   - a BVH that a call builds for itself and drops (the probe side of a join, a refinement call's own BVH) is
//     built and traced by the same thread, hence in the same context;
//   - a BVH that every query traces (the index of the build side, the shared refinement BVH) is built in context
//     0 (OptixHomeScope) and copied into another context the first time a thread of that context traces it
//     (RTEngine::RertHandleInSlot, with optixAccelRelocate: a copy of the buffer, not a second build).
// Unset, 0 or 1: one context, as the library comes.
#include <atomic>
#include <cstdlib>

namespace gpuspatial {
namespace rert {

inline int OptixContexts() {
  static const int k = [] {
    const char* v = std::getenv("RERT_OPTIX_CONTEXTS");
    const int n = v != nullptr ? std::atoi(v) : 1;
    return n < 1 ? 1 : n;
  }();
  return k;
}

struct OptixSlot {
  static int& home_depth() {
    thread_local int depth = 0;
    return depth;
  }
  // The context of the calling thread: 0 .. K-1; 0 inside an OptixHomeScope.
  static int Current() {
    if (OptixContexts() <= 1 || home_depth() > 0) return 0;
    static std::atomic<unsigned> next{0};
    thread_local const int slot = static_cast<int>(next++ % static_cast<unsigned>(OptixContexts()));
    return slot;
  }
};

// For its lifetime the calling thread works in context 0 (to build a BVH that all contexts will copy).
class OptixHomeScope {
 public:
  OptixHomeScope() { OptixSlot::home_depth()++; }
  ~OptixHomeScope() { OptixSlot::home_depth()--; }
  OptixHomeScope(const OptixHomeScope&) = delete;
  OptixHomeScope& operator=(const OptixHomeScope&) = delete;
};

}  // namespace rert
}  // namespace gpuspatial
