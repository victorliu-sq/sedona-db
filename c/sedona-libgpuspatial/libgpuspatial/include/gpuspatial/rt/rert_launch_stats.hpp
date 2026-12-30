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
// ReRT-Mux: RERT_LAUNCH_STATS=1 with RERT_CUDA_CONTEXT_STATS=<dir>, a measurement.  Would it pay to merge the OptiX
// launches of several joins into one?  Written when the process ends:
//   <dir>/launches.csv   one line per optixLaunch: ms since the library started, the join the thread works for
//                        (the scheduler's number, 0: none), the CUDA context, the shader, the launch width (the
//                        number of rays), the milliseconds the optixLaunch call lasted on the calling thread
//   <dir>/calls.csv      one line per call into the library that does GPU work for a join: ms since the start,
//                        join, context, what (probe: the filter of one batch; refine: the refinement of one batch;
//                        build), a number that depends on what, the milliseconds it lasted.  Also in this file:
//                          refine.load, refine.evaluate, refine.copy_result: the three steps of a refine, one after
//                            the other; eval.sort, eval.bvh, eval.launch, eval.filter, eval.compact: the steps of
//                            refine.evaluate for points against multi-polygons.  To time a step, the thread waits at
//                            the step's end for its own CUDA stream; that wait is the only thing this switch changes.
//                          device_take, device_return: one block taken from the device with cudaMalloc or returned
//                            with cudaFree (RERT_DEVICE_ELASTIC); the number is the block's size in MB
// The launches of a join, their widths and the share of a probe's time that its optixLaunch calls take say how
// much there is to merge.

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

#include "gpuspatial/mem/rert_elastic_memory.hpp"
#include "gpuspatial/rt/rert_cuda_contexts.hpp"

namespace gpuspatial {
namespace rert {

class LaunchStats {
  using clock = std::chrono::steady_clock;

 public:
  static LaunchStats& instance() {
    static LaunchStats* s = new LaunchStats();
    return *s;
  }
  bool enabled() const { return enabled_; }

  // Times one optixLaunch call or one call into the library
  class Scope {
   public:
    Scope(const char* what, uint32_t width, bool launch)
        : what_(what), width_(width), launch_(launch), start_(clock::now()) {}
    ~Scope() {
      auto& stats = instance();
      if (!stats.enabled_) return;
      const auto end = clock::now();
      Record r{std::chrono::duration<double, std::milli>(start_ - stats.start_).count(), ElasticMemory::ThreadJoin(),
               CudaContexts::ThreadSlot(), what_, width_,
               std::chrono::duration<double, std::milli>(end - start_).count()};
      std::lock_guard<std::mutex> lock(stats.mutex_);
      (launch_ ? stats.launches_ : stats.calls_).push_back(std::move(r));
    }

   private:
    std::string what_;
    uint32_t width_;
    bool launch_;
    clock::time_point start_;
  };

  // Times one step of a call: from here until the work the step put on `stream` is done
  class Step {
   public:
    Step(const char* what, cudaStream_t stream) : stream_(stream), scope_(what, 0, false) {}
    ~Step() {
      if (instance().enabled_) cudaStreamSynchronize(stream_);
    }

   private:
    cudaStream_t stream_;
    Scope scope_;  // destroyed, and so recorded, after the wait above
  };

 private:
  struct Record {
    double at_ms;
    uint64_t join;
    int context;
    std::string what;
    uint32_t width;
    double ms;
  };
  LaunchStats() {
    const char* on = std::getenv("RERT_LAUNCH_STATS");
    const char* dir = std::getenv("RERT_CUDA_CONTEXT_STATS");
    enabled_ = on != nullptr && on[0] == '1' && dir != nullptr;
    if (!enabled_) return;
    dir_ = dir;
    start_ = clock::now();
    std::atexit([] { instance().Write(); });
  }
  void Write() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (FILE* f = std::fopen((dir_ + "/launches.csv").c_str(), "w")) {
      std::fprintf(f, "ms,join,context,shader,width,call_ms\n");
      for (auto& r : launches_) {
        std::fprintf(f, "%.3f,%llu,%d,%s,%u,%.4f\n", r.at_ms, (unsigned long long)r.join, r.context, r.what.c_str(), r.width, r.ms);
      }
      std::fclose(f);
    }
    if (FILE* f = std::fopen((dir_ + "/calls.csv").c_str(), "w")) {
      std::fprintf(f, "ms,join,context,what,number,call_ms\n");
      for (auto& r : calls_) {
        std::fprintf(f, "%.3f,%llu,%d,%s,%u,%.4f\n", r.at_ms, (unsigned long long)r.join, r.context, r.what.c_str(), r.width, r.ms);
      }
      std::fclose(f);
    }
  }
  bool enabled_ = false;
  std::string dir_;
  clock::time_point start_;
  std::mutex mutex_;
  std::vector<Record> launches_, calls_;
};

}  // namespace rert
}  // namespace gpuspatial
