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
// RERT_SM_TRAVERSAL_STATS=1: at exit, per step, how many went where and why.
// RERT_SM_TRAVERSAL_LOG=<file>: one line per step when it ends:
//   start_ms,held_ms,step,rays,where,why,rt_busy,sm_busy,unix_ms,join,thread,alloc_ms
// start_ms from the first step of the process, rt_busy / sm_busy the counted steps on the RT cores / on the SMs
// at the moment this one was placed (not counting itself), unix_ms the start as wall-clock time.
// The log is also written with RERT_SM_TRAVERSAL off, and it has one more line (why = phase) for every part of
// a step, see Phase: step = filter_build | filter_walk | refine_boxes | refine_build | refine_walk.
// With RERT_SM_GROUPS (rt/rert_sm_groups.hpp) the `where` of such a line on the SMs names the group the part was
// given: sm_large | sm_large_idle | sm_small.
// One more kind of line (why = section, where = lib) for every call of a join into this library and for the
// parts of a refinement, see Section: step = index.push_build | index.finish_building | index.decode_point_wkb |
// index.probe | refiner.push_build | refiner.finish_building | refiner.refine | refiner.refine.load |
// refiner.refine.evaluate | refiner.refine.copy_result | refiner.refine_pipelined, and (gpuspatial_c.cc) for the
// making, clearing and releasing of an index and of a refiner: index.create | index.clear | index.release |
// refiner.create | refiner.clear | refiner.release.  join: the join the line's
// thread was working for (a number per index, from 1; 0: none), thread: a number per thread, from 1.  With these
// a join's time is the sum of three parts on the clock: in a step, elsewhere in the library, outside it.
#include <atomic>
#include <chrono>
#include <cstdint>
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
  // kernel that walks it (n = its rays).  The log never makes the program wait for the device, so that it does
  // not change what is measured: the time of a part is the time its host code took, which is the device's time
  // only where the code waits for the device anyway.  Without the log it does nothing.
  class Phase {
   public:
    Phase(const char* step, size_t n, bool sm) : step_(step), n_(n), sm_(sm), alloc0_(ThreadAllocNanos()) {
      StepPlace() = nullptr;
      if (Get().log_ != nullptr) start_ = std::chrono::steady_clock::now();
    }
    ~Phase() { End(); }
    Phase(const Phase&) = delete;
    Phase& operator=(const Phase&) = delete;
    void set_n(size_t n) { n_ = n; }
    void End() {
      if (step_ != nullptr && Get().log_ != nullptr) {
        const char* place = StepPlace();
        Get().LogLine(start_, step_, n_, !sm_ ? "rt" : place != nullptr ? place : "sm", "phase", 0, 0,
                      alloc0_);
      }
      step_ = nullptr;
    }

   private:
    const char* step_;
    size_t n_;
    bool sm_;
    uint64_t alloc0_;
    std::chrono::steady_clock::time_point start_;
  };
  // RERT_SM_TRAVERSAL_LOG: the time the calling thread has spent inside the library's device memory resource
  // (allocations and returns: the pool's lock, and what the pool waits for when it takes a block that another
  // stream returned).  A line's alloc_ms is how much of its held_ms that was.  Counted by AllocTimer
  // (memory_manager.cc), only for the library's single pool or arena.
  static uint64_t& ThreadAllocNanos() {
    static thread_local uint64_t nanos = 0;
    return nanos;
  }
  struct AllocTimer {
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~AllocTimer() {
      ThreadAllocNanos() +=
          std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
    }
  };
  // RERT_SM_TRAVERSAL_LOG: a call of a join into the library, or a part of one; a line when it ends, and the
  // lines of the calling thread in between carry the join.  n: what the call was given (boxes, geometries, pairs).
  class Section {
   public:
    Section(const char* what, uint64_t join, size_t n = 0)
        : what_(what), n_(n), outer_(ThreadJoin()), alloc0_(ThreadAllocNanos()) {
      ThreadJoin() = join;
      if (Get().log_ != nullptr) start_ = std::chrono::steady_clock::now();
    }
    ~Section() {
      if (Get().log_ != nullptr) Get().LogLine(start_, what_, n_, "lib", "section", 0, 0, alloc0_);
      ThreadJoin() = outer_;
    }
    Section(const Section&) = delete;
    Section& operator=(const Section&) = delete;

   private:
    const char* what_;
    size_t n_;
    uint64_t outer_;
    uint64_t alloc0_;
    std::chrono::steady_clock::time_point start_;
  };
  // The join the calling thread is working for (0: none), for the log.
  static uint64_t& ThreadJoin() {
    static thread_local uint64_t join = 0;
    return join;
  }
  // A join's number, for the log.  An index takes a new one when it is made; the refiner of the same join is made
  // next by the same thread (gpu_spatial_index_builder.rs) and takes the last one its thread made.
  static uint64_t NewJoin() {
    static std::atomic<uint64_t> joins{0};
    return LastJoinOfThread() = ++joins;
  }
  static uint64_t& LastJoinOfThread() {
    static thread_local uint64_t join = 0;
    return join;
  }
  // RERT_SM_GROUPS (rt/rert_sm_groups.hpp): a line (why = wait, step = large_wait) for a large step that waited
  // for its turn on the large group, from `start` to now; n its boxes or rays, ahead: the large steps then on
  // the group.  The wait is also inside the step's own line.
  void LogWait(std::chrono::steady_clock::time_point start, size_t n, int ahead) {
    if (log_ != nullptr) LogLine(start, "large_wait", n, "sm_large", "wait", 0, ahead, ThreadAllocNanos());
  }
  // RERT_SM_GROUPS (rt/rert_sm_groups.hpp): the group the calling thread's last step on the SMs was given, for
  // the `where` of the step's log line.  A Phase clears it when it begins and reads it when it ends.
  static const char*& StepPlace() {
    static thread_local const char* place = nullptr;
    return place;
  }
  bool enabled() const { return mode_ != 0; }
  // RERT_SM_TRAVERSAL=sm: every step that can run on the SMs does
  bool sm_only() const { return mode_ == 1; }
  // true when steps of this kind can be sent to the SMs, so the second BVH is needed
  bool enabled(Stage stage) const { return mode_ != 0 && (stages_ & (1 << stage)) != 0; }
  // true when RERT_SM_TRAVERSAL_LOG is written
  bool logged() const { return log_ != nullptr; }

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
    stats_ = env("RERT_SM_TRAVERSAL_STATS", 0) != 0;
    const char* log = std::getenv("RERT_SM_TRAVERSAL_LOG");
    if (log != nullptr && log[0] != '\0') {
      log_ = std::fopen(log, "w");
      if (log_ != nullptr) {
        std::fprintf(log_, "start_ms,held_ms,step,rays,where,why,rt_busy,sm_busy,unix_ms,join,thread,alloc_ms\n");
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
    LogLine(t.start_, t.stage_ == kFilter ? "filter" : "refine", t.rays_, t.sm_ ? "sm" : "rt", WhyName(t.why_),
            t.rt_busy_, t.sm_busy_, ThreadAllocNanos());
  }
  void LogLine(std::chrono::steady_clock::time_point start, const char* step, size_t rays, const char* where,
               const char* why, int rt_busy, int sm_busy, uint64_t alloc0) {
    auto now = std::chrono::steady_clock::now();
    const double start_ms = std::chrono::duration<double, std::milli>(start - epoch_).count();
    std::lock_guard<std::mutex> lock(log_mutex_);
    static std::atomic<unsigned> threads{0};
    static thread_local unsigned thread = ++threads;
    std::fprintf(log_, "%.3f,%.3f,%s,%zu,%s,%s,%d,%d,%.3f,%llu,%u,%.3f\n", start_ms,
                 std::chrono::duration<double, std::milli>(now - start).count(), step, rays,
                 where, why, rt_busy, sm_busy, epoch_unix_ms_ + start_ms,
                 static_cast<unsigned long long>(ThreadJoin()), thread, (ThreadAllocNanos() - alloc0) / 1e6);
  }

  int mode_ = 0;  // 0 RT cores only, 1 SMs only, 2 mixed
  int stages_ = (1 << kFilter) | (1 << kRefine);
  size_t min_rays_ = 100000;
  int rt_slots_ = 1, sm_slots_ = 1;
  bool stats_ = false;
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
