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
// ReRT-Mux: RERT_SM_TRAVERSAL, which hardware a ray-tracing step of a spatial join runs on.
//
// A GPU with RT cores has two kinds of hardware that can walk a BVH: the RT cores (an OptiX launch) and the SMs
// (an ordinary CUDA kernel that walks a second BVH of the same boxes, built with cuBQL).  Launches of several
// queries do not add up on the RT cores, while a launch and an ordinary kernel run side by side at full speed.
// Two steps can go either way:
//   the filter      the spatial index's coarse filter (index/rert_sm_index.cuh)
//   the refinement  the exact test of the candidate pairs (src/relate/rert_sm_refine.cuh)
//
//   RERT_SM_TRAVERSAL unset or 0   RT cores only (the original path; no second BVH is built)
//   RERT_SM_TRAVERSAL=sm           SMs only, to check that both give the same answers
//   RERT_SM_TRAVERSAL=mixed        the rule below
//   RERT_SM_TRAVERSAL_STAGES=filter | refine | both (default both): the steps the two lines above apply to; the
//                                  other step stays on the RT cores
//
// The rule (mixed): a step of fewer than RERT_SM_TRAVERSAL_MIN_RAYS rays (default 100000; a refinement counts
// its candidate pairs) goes to the RT cores and is not counted, small launches overlap anyway.  A larger one
// goes to the RT cores while fewer than RERT_SM_TRAVERSAL_RT_SLOTS (default 1) such steps are there, else to the
// SMs while fewer than RERT_SM_TRAVERSAL_SM_SLOTS (default 1) are there, else to the RT cores.  The rule sees
// only the size of a step and what is running, not which query it belongs to.
//
// RERT_SM_TRAVERSAL_LEAF=<n> (default 0: cuBQL's own default, 1): the builder stops splitting at n boxes.
// RERT_SM_TRAVERSAL_BUILD=sah: cuBQL's SAH builder instead of the spatial median one.
//   =radix / =radix32: cuBQL's Morton code builder, with keys of 64 / 32 bits.
// RERT_SM_BUILD_IN_PLACE=1, RERT_SM_BUILD_SMALL_NODES=<n>, RERT_SM_BUILD_CENTERS=1: three ways to build the
//   same spatial median tree with less work, each off unless set; see index/rert_sm_build.cuh.
// RERT_SM_BUILD_MORTON_FROM=<n> (default 200000; 0: never): a tree over at least n boxes is built by cuBQL's
//   Morton code builder with keys of 64 bits, a smaller one by the spatial median builder.  Alone on an L4 the
//   Morton builder takes 0.30 ms over 331 boxes (spatial median 0.09), 0.74 over 100,000 (0.68), 1.00 over
//   300,000 (1.63) and 7.8 over 1,925,000 (20.3; OptiX 7.3), and the refinement's rays walk its tree as fast.
// RERT_SM_TRAVERSAL_BLOCK=<n> (default 128): how the refinement's kernel on the SMs is launched.  n > 0: a
//   kernel of our own with blocks of n threads and one pair a thread (128 is what the kernels of RT-Benchmarks
//   use).  0: with thrust::for_each (blocks of 256 threads, two pairs a thread, one after the other).
// RERT_SM_TRAVERSAL_STATS=1: at exit, per step, how many went where and why.
// RERT_SM_TRAVERSAL_LOG=<file>: one line per step when it ends:
//   start_ms,held_ms,step,rays,where,why,rt_busy,sm_busy,unix_ms
// start_ms from the first step of the process, rt_busy / sm_busy the counted steps on the RT cores / on the SMs
// at the moment this one was placed (not counting itself), unix_ms the start as wall-clock time.
// The log is also written with RERT_SM_TRAVERSAL off, and it has one more line (why = phase) for every part of
// a step, see Phase: step = filter_build | filter_walk | refine_boxes | refine_build | refine_walk.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace gpuspatial {
namespace rert {

class CoreDispatch {
 public:
  enum Stage { kFilter = 0, kRefine = 1 };
  // why a step went where it went
  enum Why {
    kSmall = 0,       // under the size threshold: RT cores, not counted
    kRtFree = 1,      // a slot on the RT cores was free: RT cores
    kRtBusy = 2,      // the RT cores were taken and a slot on the SMs was free: SMs
    kBothBusy = 3,    // both were taken: RT cores
    kSmOnly = 4,      // RERT_SM_TRAVERSAL=sm: SMs
    kStageOnRt = 5,   // this step is not among RERT_SM_TRAVERSAL_STAGES: RT cores
    kWhyCount = 6
  };

  static CoreDispatch& Get() {
    static CoreDispatch dispatch;
    return dispatch;
  }

  // RERT_SM_TRAVERSAL_LOG: one part of a step, a line when it ends.  filter_build / refine_build: building a
  // BVH (n = its boxes); refine_boxes: computing those boxes; filter_walk / refine_walk: the launch or the
  // kernel that walks it (n = its rays).  The time is that of the device's work only if the caller waits for the
  // device before and at the end of the part (logged()).  Without the log it does nothing.
  class Phase {
   public:
    Phase(const char* step, size_t n, bool sm) : step_(step), n_(n), sm_(sm) {
      if (Get().log_ != nullptr) start_ = std::chrono::steady_clock::now();
    }
    ~Phase() { End(); }
    Phase(const Phase&) = delete;
    Phase& operator=(const Phase&) = delete;
    void set_n(size_t n) { n_ = n; }
    void End() {
      if (step_ != nullptr && Get().log_ != nullptr) Get().LogLine(start_, step_, n_, sm_, "phase", 0, 0);
      step_ = nullptr;
    }

   private:
    const char* step_;
    size_t n_;
    bool sm_;
    std::chrono::steady_clock::time_point start_;
  };
  bool enabled() const { return mode_ != 0; }
  // true when steps of this kind can be sent to the SMs, so the second BVH is needed
  bool enabled(Stage stage) const { return mode_ != 0 && (stages_ & (1 << stage)) != 0; }
  // true when RERT_SM_TRAVERSAL_LOG is written: callers then wait for the device where a Phase ends
  bool logged() const { return log_ != nullptr; }
  int leaf() const { return leaf_; }
  unsigned block() const { return block_; }
  bool sah() const { return sah_; }
  int radix() const { return radix_; }  // 0: not the Morton code builder; else the bits of its keys
  // Three ways to build the same tree faster, each off unless set (index/rert_sm_build.cuh)
  bool build_in_place() const { return build_in_place_; }
  unsigned build_small_nodes() const { return build_small_nodes_; }
  bool build_centers() const { return build_centers_; }
  size_t build_morton_from() const { return build_morton_from_; }

  // One step of `rays` rays: where it runs, for the lifetime of the ticket.
  class Ticket {
   public:
    // sm_possible: false when this step has no BVH for the SMs and so can only go to the RT cores
    explicit Ticket(size_t rays, Stage stage = kFilter, bool sm_possible = true)
        : rays_(rays), stage_(stage) {
      auto& d = Get();
      if (d.mode_ == 0) return;
      const bool stage_on = d.enabled(stage) && sm_possible;
      if (d.mode_ == 1) {
        sm_ = stage_on;
        why_ = stage_on ? kSmOnly : kStageOnRt;
      } else if (rays < d.min_rays_) {
        why_ = kSmall;
      } else {
        std::lock_guard<std::mutex> lock(d.mutex_);
        counted_ = true;
        rt_busy_ = d.rt_in_;
        sm_busy_ = d.sm_in_;
        if (d.rt_in_ < d.rt_slots_) {
          d.rt_in_++;
          why_ = kRtFree;
        } else if (stage_on && d.sm_in_ < d.sm_slots_) {
          d.sm_in_++;
          sm_ = true;
          why_ = kRtBusy;
        } else {
          d.rt_in_++;
          why_ = stage_on ? kBothBusy : kStageOnRt;
        }
      }
      d.steps_[stage][why_]++;
      d.rays_[stage][why_] += rays;
      if (d.log_ != nullptr) start_ = std::chrono::steady_clock::now();
    }
    ~Ticket() {
      auto& d = Get();
      if (d.mode_ == 0) return;
      if (counted_) {
        std::lock_guard<std::mutex> lock(d.mutex_);
        (sm_ ? d.sm_in_ : d.rt_in_)--;
      }
      if (d.log_ != nullptr) d.Log(*this);
    }
    Ticket(const Ticket&) = delete;
    Ticket& operator=(const Ticket&) = delete;
    bool sm() const { return sm_; }

   private:
    friend class CoreDispatch;
    size_t rays_;
    Stage stage_;
    bool sm_ = false;
    bool counted_ = false;
    int why_ = kSmall;
    int rt_busy_ = 0, sm_busy_ = 0;
    std::chrono::steady_clock::time_point start_;
  };

 private:
  static long env(const char* name, long otherwise) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' ? std::atol(v) : otherwise;
  }
  static const char* WhyName(int why) {
    static const char* names[kWhyCount] = {"small",     "rt_free", "rt_busy",
                                           "both_busy", "sm_only", "stage_on_rt"};
    return names[why];
  }
  CoreDispatch() {
    const char* m = std::getenv("RERT_SM_TRAVERSAL");
    if (m != nullptr && std::strcmp(m, "sm") == 0) mode_ = 1;
    if (m != nullptr && std::strcmp(m, "mixed") == 0) mode_ = 2;
    const char* st = std::getenv("RERT_SM_TRAVERSAL_STAGES");
    if (st != nullptr && std::strcmp(st, "filter") == 0) stages_ = 1 << kFilter;
    if (st != nullptr && std::strcmp(st, "refine") == 0) stages_ = 1 << kRefine;
    min_rays_ = static_cast<size_t>(env("RERT_SM_TRAVERSAL_MIN_RAYS", 100000));
    rt_slots_ = static_cast<int>(env("RERT_SM_TRAVERSAL_RT_SLOTS", 1));
    sm_slots_ = static_cast<int>(env("RERT_SM_TRAVERSAL_SM_SLOTS", 1));
    leaf_ = static_cast<int>(env("RERT_SM_TRAVERSAL_LEAF", 0));
    block_ = static_cast<unsigned>(env("RERT_SM_TRAVERSAL_BLOCK", 128));
    const char* b = std::getenv("RERT_SM_TRAVERSAL_BUILD");
    sah_ = b != nullptr && std::strcmp(b, "sah") == 0;
    if (b != nullptr && std::strcmp(b, "radix") == 0) radix_ = 64;
    if (b != nullptr && std::strcmp(b, "radix32") == 0) radix_ = 32;
    stats_ = env("RERT_SM_TRAVERSAL_STATS", 0) != 0;
    build_in_place_ = env("RERT_SM_BUILD_IN_PLACE", 0) != 0;
    build_small_nodes_ = static_cast<unsigned>(env("RERT_SM_BUILD_SMALL_NODES", 0));
    build_centers_ = env("RERT_SM_BUILD_CENTERS", 0) != 0;
    build_morton_from_ = static_cast<size_t>(env("RERT_SM_BUILD_MORTON_FROM", 200000));
    const char* log = std::getenv("RERT_SM_TRAVERSAL_LOG");
    if (log != nullptr && log[0] != '\0') {
      log_ = std::fopen(log, "w");
      if (log_ != nullptr) {
        std::fprintf(log_, "start_ms,held_ms,step,rays,where,why,rt_busy,sm_busy,unix_ms\n");
      }
      epoch_ = std::chrono::steady_clock::now();
      epoch_unix_ms_ = std::chrono::duration<double, std::milli>(
                           std::chrono::system_clock::now().time_since_epoch())
                           .count();
    }
  }
  ~CoreDispatch() {
    if (log_ != nullptr) std::fclose(log_);
    if (!enabled() || !stats_) return;
    for (int stage = 0; stage < 2; stage++) {
      std::fprintf(stderr, "rert_sm_traversal: %s:", stage == kFilter ? "filter" : "refine");
      for (int why = 0; why < kWhyCount; why++) {
        std::fprintf(stderr, " %s %llu (%llu rays)%s", WhyName(why),
                     static_cast<unsigned long long>(steps_[stage][why].load()),
                     static_cast<unsigned long long>(rays_[stage][why].load()),
                     why + 1 < kWhyCount ? "," : "\n");
      }
    }
  }
  void Log(const Ticket& t) {
    LogLine(t.start_, t.stage_ == kFilter ? "filter" : "refine", t.rays_, t.sm_, WhyName(t.why_),
            t.rt_busy_, t.sm_busy_);
  }
  void LogLine(std::chrono::steady_clock::time_point start, const char* step, size_t rays, bool sm,
               const char* why, int rt_busy, int sm_busy) {
    auto now = std::chrono::steady_clock::now();
    const double start_ms = std::chrono::duration<double, std::milli>(start - epoch_).count();
    std::lock_guard<std::mutex> lock(log_mutex_);
    std::fprintf(log_, "%.3f,%.3f,%s,%zu,%s,%s,%d,%d,%.3f\n", start_ms,
                 std::chrono::duration<double, std::milli>(now - start).count(), step, rays,
                 sm ? "sm" : "rt", why, rt_busy, sm_busy, epoch_unix_ms_ + start_ms);
  }

  int mode_ = 0;  // 0 RT cores only, 1 SMs only, 2 mixed
  int stages_ = (1 << kFilter) | (1 << kRefine);
  size_t min_rays_ = 100000;
  int rt_slots_ = 1, sm_slots_ = 1, leaf_ = 0;
  bool sah_ = false, stats_ = false;
  unsigned block_ = 128;
  int radix_ = 0;
  bool build_in_place_ = false, build_centers_ = false;
  unsigned build_small_nodes_ = 0;
  size_t build_morton_from_ = 200000;
  std::mutex mutex_;
  int rt_in_ = 0, sm_in_ = 0;
  std::atomic<unsigned long long> steps_[2][kWhyCount] = {};
  std::atomic<unsigned long long> rays_[2][kWhyCount] = {};
  std::FILE* log_ = nullptr;
  std::mutex log_mutex_;
  std::chrono::steady_clock::time_point epoch_;
  double epoch_unix_ms_ = 0;
};

}  // namespace rert
}  // namespace gpuspatial
