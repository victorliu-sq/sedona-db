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
// ReRT-Mux: RERT_CUDA_CONTEXT_STATS=<directory>, what every CUDA context of the process (rert_cuda_contexts.hpp;
// one context when RERT_CUDA_CONTEXTS is unset) holds and does, written into that directory:
//
//   context_memory.csv      every 10 ms, one row per context: ms since the start, the context, the megabytes of
//                           device memory reserved for it, the megabytes handed out of them right now, and the
//                           calls into the GPU library that run in it right now
//   context_summary.csv     at the end, one row per context: megabytes reserved, the most megabytes handed out at
//                           once, the calls into the GPU library, the seconds at least one such call ran, and the
//                           seconds the process lived
//   failed_allocation.txt   for every allocation of device memory that failed: when, in which context, how many
//                           megabytes it asked for, and for every context the megabytes reserved, handed out and
//                           left at that moment
//
// Measurement only: counters and a sampling thread; nothing is decided by them.  Unset: no file, no thread.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace gpuspatial {
namespace rert {

class CudaContextStats {
 public:
  // One per process, never destroyed.
  static CudaContextStats& instance() {
    static auto* stats = new CudaContextStats();
    return *stats;
  }

  bool enabled() const { return !dir_.empty(); }

  // Called once, when the device memory of the contexts has been set up.  reserved[i]: the bytes reserved for
  // context i.
  void Start(const std::vector<size_t>& reserved) {
    if (!enabled() || started_.exchange(true)) return;
    slots_ = std::vector<Slot>(reserved.size());
    for (size_t i = 0; i < reserved.size(); i++) slots_[i].reserved = reserved[i];
    begin_ = clock::now();
    sampler_ = std::thread([this] { Sample(); });
    sampler_.detach();
    std::atexit([] { instance().Finish(); });
  }

  void Allocated(int slot, size_t bytes) {
    if (!started_) return;
    auto& s = slots_[slot];
    size_t now = s.in_use.fetch_add(bytes) + bytes;
    size_t peak = s.peak.load();
    while (now > peak && !s.peak.compare_exchange_weak(peak, now)) {
    }
  }

  void Returned(int slot, size_t bytes) {
    if (started_) slots_[slot].in_use.fetch_sub(bytes);
  }

  void Failed(int slot, size_t bytes) {
    if (!started_) return;
    std::lock_guard<std::mutex> lock(file_mutex_);
    FILE* f = std::fopen((dir_ + "/failed_allocation.txt").c_str(), "a");
    if (f == nullptr) return;
    std::fprintf(f, "at %.3f s: context %d asked for %.1f MB and did not get it\n", Seconds(), slot,
                 bytes / 1048576.0);
    for (size_t i = 0; i < slots_.size(); i++) {
      const double reserved = slots_[i].reserved / 1048576.0, in_use = slots_[i].in_use.load() / 1048576.0;
      std::fprintf(f, "  context %zu: reserved %.1f MB, handed out %.1f MB, left %.1f MB\n", i, reserved,
                   in_use, reserved - in_use);
    }
    std::fclose(f);
  }

  // A call into the GPU library that runs in context `slot`, from its start to its end.
  class Call {
   public:
    explicit Call(int slot) : slot_(slot) {
      auto& stats = instance();
      if (!stats.started_) return;
      auto& s = stats.slots_[slot_];
      std::lock_guard<std::mutex> lock(s.mutex);
      if (s.active++ == 0) s.busy_since = clock::now();
      s.calls++;
    }
    ~Call() {
      auto& stats = instance();
      if (!stats.started_) return;
      auto& s = stats.slots_[slot_];
      std::lock_guard<std::mutex> lock(s.mutex);
      if (--s.active == 0) s.busy_seconds += std::chrono::duration<double>(clock::now() - s.busy_since).count();
    }

   private:
    int slot_;
  };

 private:
  using clock = std::chrono::steady_clock;
  struct Slot {
    Slot() = default;
    Slot(const Slot&) {}
    size_t reserved = 0;
    std::atomic<size_t> in_use{0};
    std::atomic<size_t> peak{0};
    std::mutex mutex;  // of the next four
    int active = 0;
    uint64_t calls = 0;
    double busy_seconds = 0;
    clock::time_point busy_since;
  };

  CudaContextStats() {
    const char* dir = std::getenv("RERT_CUDA_CONTEXT_STATS");
    if (dir != nullptr) dir_ = dir;
  }

  double Seconds() const { return std::chrono::duration<double>(clock::now() - begin_).count(); }

  void Sample() {
    FILE* f = std::fopen((dir_ + "/context_memory.csv").c_str(), "w");
    if (f == nullptr) return;
    std::fprintf(f, "ms,context,reserved_mb,in_use_mb,calls_running\n");
    while (!finished_) {
      const double ms = Seconds() * 1000;
      for (size_t i = 0; i < slots_.size(); i++) {
        int active;
        {
          std::lock_guard<std::mutex> lock(slots_[i].mutex);
          active = slots_[i].active;
        }
        std::fprintf(f, "%.0f,%zu,%.1f,%.1f,%d\n", ms, i, slots_[i].reserved / 1048576.0,
                     slots_[i].in_use.load() / 1048576.0, active);
      }
      std::fflush(f);
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::fclose(f);
    sampler_done_ = true;
  }

  void Finish() {
    finished_ = true;
    for (int i = 0; i < 100 && !sampler_done_; i++) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    FILE* f = std::fopen((dir_ + "/context_summary.csv").c_str(), "w");
    if (f == nullptr) return;
    std::fprintf(f, "context,reserved_mb,peak_in_use_mb,calls,seconds_with_a_call_running,process_seconds\n");
    const double lived = Seconds();
    for (size_t i = 0; i < slots_.size(); i++) {
      std::lock_guard<std::mutex> lock(slots_[i].mutex);
      std::fprintf(f, "%zu,%.1f,%.1f,%llu,%.3f,%.3f\n", i, slots_[i].reserved / 1048576.0,
                   slots_[i].peak.load() / 1048576.0, static_cast<unsigned long long>(slots_[i].calls),
                   slots_[i].busy_seconds, lived);
    }
    std::fclose(f);
  }

  std::string dir_;
  std::atomic<bool> started_{false};
  std::atomic<bool> finished_{false};
  std::atomic<bool> sampler_done_{false};
  std::vector<Slot> slots_;
  clock::time_point begin_;
  std::thread sampler_;
  std::mutex file_mutex_;
};

}  // namespace rert
}  // namespace gpuspatial
