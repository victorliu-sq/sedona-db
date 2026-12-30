// ReRT-Mux: host side of the three-pass measurement (see rert_three_pass.cuh).  Off unless the environment has
// RERT_THREE_PASS=<csv file>.  Then every RTEngine::Render call is serialized and runs its launch three times, each
// timed from the launch call to the end of a cudaStreamSynchronize: shader disabled, probe, full.  One CSV line per
// launch:
//   micros,shader,dim_x,dim_y,dim_z,disabled_ms,probe_ms,full_ms,traces,is_calls,is_own_ring,segments
// The last four are -1 unless RERT_THREE_PASS_STATS=1 and the launch is a point-in-polygon one (rert_three_pass.cuh).
// With RERT_THREE_PASS_REPEAT=n the two disabled passes run n times before the full one (one line each, the full
// time on the last).  The shares are, as in Re-RTBench: ray generation = probe / full, traversal = (disabled - probe)
// / full, shader = (full - disabled) / full.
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
    OptixScope() : was_ordinary_(Get().enabled() && depth() > 0) {
      if (!Get().enabled()) return;
      if (was_ordinary_) Get().LeaveOrdinary();
      Get().EnterOptix();
    }
    ~OptixScope() {
      if (!Get().enabled()) return;
      Get().LeaveOptix();
      if (was_ordinary_) Get().EnterOrdinary();
    }
    OptixScope(const OptixScope&) = delete;
    OptixScope& operator=(const OptixScope&) = delete;

   private:
    bool was_ordinary_;
  };

 private:
  LaunchGate() {
    const char* v = std::getenv("RERT_LAUNCH_GATE");
    max_wait_us_ = v != nullptr ? std::atol(v) : 0;
    const char* s = std::getenv("RERT_LAUNCH_GATE_STATS");
    stats_ = s != nullptr && s[0] == '1';
  }
  ~LaunchGate() {
    if (enabled() && stats_) {
      std::fprintf(stderr,
                   "rert_launch_gate: optix calls %llu, of them entered after the wait limit %llu, "
                   "waited for the ordinary room %.1f ms in all; waited to enter the ordinary room %.1f ms in all\n",
                   static_cast<unsigned long long>(optix_calls_.load()),
                   static_cast<unsigned long long>(timeouts_.load()), optix_wait_ns_.load() / 1e6,
                   ordinary_wait_ns_.load() / 1e6);
    }
  }
  static int& depth() {
    thread_local int d = 0;
    return d;
  }
  using clock = std::chrono::steady_clock;
  static long long since(clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - t).count();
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
  bool stats_ = false;
  std::mutex mutex_;
  std::condition_variable changed_;
  int ordinary_in_ = 0;
  int optix_in_ = 0;
  int optix_waiting_ = 0;
  std::atomic<unsigned long long> optix_calls_{0}, timeouts_{0};
  std::atomic<long long> optix_wait_ns_{0}, ordinary_wait_ns_{0};
};

}  // namespace rert
}  // namespace gpuspatial
