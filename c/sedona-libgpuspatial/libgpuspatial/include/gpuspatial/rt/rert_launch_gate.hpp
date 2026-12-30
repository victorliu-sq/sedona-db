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
// ReRT-Mux: RERT_LAUNCH_GATE=<microseconds>, a gate that keeps OptiX calls and ordinary CUDA work apart.
//
// An optixLaunch or optixAccelBuild call takes much longer while other threads of the process copy memory or
// start kernels, and it holds OptiX's own lock for that time, so every other launch and build waits behind it.
// The gate has two rooms.  A thread is in the ordinary room while it is inside one of the entry points of the
// index or the refiner (many threads at once).  Before an OptiX call the thread leaves the ordinary room and
// waits until that room is empty, at most <microseconds>; while a thread waits, no thread enters the ordinary
// room.  All waiting OptiX calls then run together, undisturbed, and the threads go back to the ordinary room.
// Unset or 0: the gate does nothing.
//
// RERT_OPTIX_HOLD_STATS=1 (a measurement, separate from the gate): every OptiX call runs under one mutex of this
// file and is timed, so that the time is the call alone and not the wait for OptiX's own lock; at exit, the
// number of calls and the time they held the mutex, for launches and for builds.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace gpuspatial {
namespace rert {

class LaunchGate {
 public:
  static LaunchGate& Get() {
    static LaunchGate gate;
    return gate;
  }
  bool enabled() const { return max_wait_us_ > 0; }
  using clock = std::chrono::steady_clock;
  static long long since(clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - t).count();
  }

  // In the ordinary room for its lifetime; nested scopes of one thread count once.
  class OrdinaryScope {
   public:
    OrdinaryScope() {
      if (Get().enabled() && depth()++ == 0) Get().EnterOrdinary();
    }
    ~OrdinaryScope() {
      if (Get().enabled() && --depth() == 0) Get().LeaveOrdinary();
    }
    OrdinaryScope(const OrdinaryScope&) = delete;
    OrdinaryScope& operator=(const OrdinaryScope&) = delete;
  };

  // In the OptiX room for its lifetime; a thread that is in the ordinary room leaves it for that time.
  class OptixScope {
   public:
    explicit OptixScope(bool build = false) : was_ordinary_(Get().enabled() && depth() > 0), build_(build) {
      if (Get().hold_stats_) {
        Get().hold_mutex_.lock();
        entered_ = clock::now();
      }
      if (!Get().enabled()) return;
      if (was_ordinary_) Get().LeaveOrdinary();
      Get().EnterOptix();
      entered_ = clock::now();
    }
    ~OptixScope() {
      if (Get().hold_stats_) {
        const long long ns = since(entered_);
        (build_ ? Get().hold_build_ns_ : Get().hold_launch_ns_) += ns;
        (build_ ? Get().hold_builds_ : Get().hold_launches_)++;
        Get().hold_mutex_.unlock();
      }
      if (!Get().enabled()) return;
      if (Get().stats_) Get().optix_in_ns_ += since(entered_);
      Get().LeaveOptix();
      if (was_ordinary_) Get().EnterOrdinary();
    }
    OptixScope(const OptixScope&) = delete;
    OptixScope& operator=(const OptixScope&) = delete;

   private:
    bool was_ordinary_;
    bool build_;
    std::chrono::steady_clock::time_point entered_;
  };

 private:
  LaunchGate() {
    const char* v = std::getenv("RERT_LAUNCH_GATE");
    max_wait_us_ = v != nullptr ? std::atol(v) : 0;
    const char* s = std::getenv("RERT_LAUNCH_GATE_STATS");
    stats_ = s != nullptr && s[0] == '1';
    const char* h = std::getenv("RERT_OPTIX_HOLD_STATS");
    hold_stats_ = h != nullptr && h[0] == '1';
    start_ = clock::now();
  }
  ~LaunchGate() {
    if (hold_stats_) {
      std::fprintf(stderr,
                   "rert_optix_hold: process lived %.1f s; launches %llu held %.1f ms; builds %llu held %.1f ms\n",
                   since(start_) / 1e9, static_cast<unsigned long long>(hold_launches_.load()),
                   hold_launch_ns_.load() / 1e6, static_cast<unsigned long long>(hold_builds_.load()),
                   hold_build_ns_.load() / 1e6);
    }
    if (enabled() && stats_) {
      std::fprintf(stderr,
                   "rert_launch_gate: optix calls %llu, of them entered after the wait limit %llu, "
                   "waited for the ordinary room %.1f ms in all; inside the optix calls %.1f ms in all; waited to enter the "
                   "ordinary room %.1f ms in all\n",
                   static_cast<unsigned long long>(optix_calls_.load()),
                   static_cast<unsigned long long>(timeouts_.load()), optix_wait_ns_.load() / 1e6,
                   optix_in_ns_.load() / 1e6,
                   ordinary_wait_ns_.load() / 1e6);
    }
  }
  static int& depth() {
    thread_local int d = 0;
    return d;
  }
  void EnterOrdinary() {
    const auto t0 = clock::now();
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait(lock, [this] { return optix_waiting_ == 0 && optix_in_ == 0; });
    ordinary_in_++;
    if (stats_) ordinary_wait_ns_ += since(t0);
  }
  void LeaveOrdinary() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (--ordinary_in_ == 0) changed_.notify_all();
  }
  void EnterOptix() {
    const auto t0 = clock::now();
    std::unique_lock<std::mutex> lock(mutex_);
    optix_waiting_++;
    const bool empty = changed_.wait_for(lock, std::chrono::microseconds(max_wait_us_),
                                         [this] { return ordinary_in_ == 0; });
    optix_waiting_--;
    optix_in_++;
    if (stats_) {
      optix_calls_++;
      if (!empty) timeouts_++;
      optix_wait_ns_ += since(t0);
    }
  }
  void LeaveOptix() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (--optix_in_ == 0 && optix_waiting_ == 0) changed_.notify_all();
  }

  long max_wait_us_ = 0;
  bool hold_stats_ = false;
  std::mutex hold_mutex_;
  clock::time_point start_;
  std::atomic<unsigned long long> hold_launches_{0}, hold_builds_{0};
  std::atomic<long long> hold_launch_ns_{0}, hold_build_ns_{0};
  bool stats_ = false;
  std::mutex mutex_;
  std::condition_variable changed_;
  int ordinary_in_ = 0;
  int optix_in_ = 0;
  int optix_waiting_ = 0;
  std::atomic<unsigned long long> optix_calls_{0}, timeouts_{0};
  std::atomic<long long> optix_wait_ns_{0}, ordinary_wait_ns_{0}, optix_in_ns_{0};
};

}  // namespace rert
}  // namespace gpuspatial
