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
// ReRT-Mux: RERT_SM_TRAVERSAL, which hardware a coarse filter of the spatial index runs on.
//
// A GPU with RT cores has two kinds of hardware that can answer "which boxes hold this point / meet this box":
// the RT cores (an OptiX launch over the index's BVH) and the SMs (an ordinary CUDA kernel that walks a second
// BVH of the same boxes, index/rert_sm_index.cuh).  Launches of several queries do not add up on the RT cores,
// while a launch and an ordinary kernel run side by side at full speed.
//
//   RERT_SM_TRAVERSAL unset or 0   RT cores only (the original path; no second BVH is built)
//   RERT_SM_TRAVERSAL=sm           SMs only, to check that both give the same answers
//   RERT_SM_TRAVERSAL=mixed        the rule below
//
// The rule (mixed): a filter of fewer than RERT_SM_TRAVERSAL_MIN_RAYS rays (default 100000) goes to the RT cores
// and is not counted, small launches overlap anyway.  A larger one goes to the RT cores while fewer than
// RERT_SM_TRAVERSAL_RT_SLOTS (default 1) such filters are there, else to the SMs while fewer than
// RERT_SM_TRAVERSAL_SM_SLOTS (default 1) are there, else to the RT cores.  The rule sees only the size of a
// filter and what is running, not which query it belongs to.
//
// RERT_SM_TRAVERSAL_LEAF=<n> (default 0: cuBQL's own default, 1): the builder stops splitting at n boxes.
// RERT_SM_TRAVERSAL_BUILD=sah: cuBQL's SAH builder instead of the spatial median one.
// RERT_SM_TRAVERSAL_STATS=1: at exit, how many filters and rays went where.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace gpuspatial {
namespace rert {

class CoreDispatch {
 public:
  static CoreDispatch& Get() {
    static CoreDispatch dispatch;
    return dispatch;
  }
  bool enabled() const { return mode_ != 0; }
  int leaf() const { return leaf_; }
  bool sah() const { return sah_; }

  // One coarse filter of `rays` rays: where it runs, for the lifetime of the ticket.
  class Ticket {
   public:
    explicit Ticket(size_t rays) : rays_(rays) {
      auto& d = Get();
      if (d.mode_ == 0) return;
      if (d.mode_ == 1) {
        sm_ = true;
      } else if (rays >= d.min_rays_) {
        std::lock_guard<std::mutex> lock(d.mutex_);
        counted_ = true;
        if (d.rt_in_ < d.rt_slots_) {
          d.rt_in_++;
        } else if (d.sm_in_ < d.sm_slots_) {
          d.sm_in_++;
          sm_ = true;
        } else {
          d.rt_in_++;
        }
      }
      (sm_ ? d.sm_filters_ : counted_ ? d.rt_filters_ : d.small_filters_)++;
      (sm_ ? d.sm_rays_ : counted_ ? d.rt_rays_ : d.small_rays_) += rays;
    }
    ~Ticket() {
      if (!counted_) return;
      auto& d = Get();
      std::lock_guard<std::mutex> lock(d.mutex_);
      (sm_ ? d.sm_in_ : d.rt_in_)--;
    }
    Ticket(const Ticket&) = delete;
    Ticket& operator=(const Ticket&) = delete;
    bool sm() const { return sm_; }

   private:
    size_t rays_;
    bool sm_ = false;
    bool counted_ = false;
  };

 private:
  static long env(const char* name, long otherwise) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' ? std::atol(v) : otherwise;
  }
  CoreDispatch() {
    const char* m = std::getenv("RERT_SM_TRAVERSAL");
    if (m != nullptr && std::strcmp(m, "sm") == 0) mode_ = 1;
    if (m != nullptr && std::strcmp(m, "mixed") == 0) mode_ = 2;
    min_rays_ = static_cast<size_t>(env("RERT_SM_TRAVERSAL_MIN_RAYS", 100000));
    rt_slots_ = static_cast<int>(env("RERT_SM_TRAVERSAL_RT_SLOTS", 1));
    sm_slots_ = static_cast<int>(env("RERT_SM_TRAVERSAL_SM_SLOTS", 1));
    leaf_ = static_cast<int>(env("RERT_SM_TRAVERSAL_LEAF", 0));
    const char* b = std::getenv("RERT_SM_TRAVERSAL_BUILD");
    sah_ = b != nullptr && std::strcmp(b, "sah") == 0;
    stats_ = env("RERT_SM_TRAVERSAL_STATS", 0) != 0;
  }
  ~CoreDispatch() {
    if (!enabled() || !stats_) return;
    std::fprintf(stderr,
                 "rert_sm_traversal: filters on the RT cores %llu (%llu rays), on the SMs %llu (%llu rays), "
                 "small ones on the RT cores %llu (%llu rays)\n",
                 static_cast<unsigned long long>(rt_filters_.load()),
                 static_cast<unsigned long long>(rt_rays_.load()),
                 static_cast<unsigned long long>(sm_filters_.load()),
                 static_cast<unsigned long long>(sm_rays_.load()),
                 static_cast<unsigned long long>(small_filters_.load()),
                 static_cast<unsigned long long>(small_rays_.load()));
  }

  int mode_ = 0;  // 0 RT cores only, 1 SMs only, 2 mixed
  size_t min_rays_ = 100000;
  int rt_slots_ = 1, sm_slots_ = 1, leaf_ = 0;
  bool sah_ = false, stats_ = false;
  std::mutex mutex_;
  int rt_in_ = 0, sm_in_ = 0;
  std::atomic<unsigned long long> rt_filters_{0}, sm_filters_{0}, small_filters_{0};
  std::atomic<unsigned long long> rt_rays_{0}, sm_rays_{0}, small_rays_{0};
};

}  // namespace rert
}  // namespace gpuspatial
