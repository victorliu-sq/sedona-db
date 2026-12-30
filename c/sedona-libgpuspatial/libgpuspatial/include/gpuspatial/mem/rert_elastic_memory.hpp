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
// ReRT-Mux: RERT_DEVICE_ELASTIC=<MB>.  Device memory that follows the joins instead of being split between the CUDA
// contexts when the process starts (memory_manager.cc).
//
// Every context keeps only a small arena of <MB> megabytes for the blocks below RERT_DEVICE_ELASTIC_MIN_MB (4 unless
// set).  A block of that size or more, and a small one its arena cannot give, is taken from the device with
// cudaMalloc in the context that asks and goes back to the device with cudaFree when it is returned, so the
// memory a join in one context has returned is there for a join in any other context.
//
// This file keeps the count of the bytes taken from the device this way ("elastic bytes"), in all and per join:
// the thread that works for a join says so (Enter), and what it takes from then on is the join's until it is
// returned.  The scheduler (rust/sedona-spatial-join-gpu/src/rert_scheduler) reads these counts: the peak of a
// join is its estimate the next time, and the bytes that no running join holds are what the caches keep.
//
// RERT_DEVICE_ELASTIC_WAIT_MS=<ms>: a cudaMalloc that fails waits for memory to be returned and tries again, for
// at most that long in all (0 unless set: it fails at once).

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace gpuspatial {
namespace rert {

class ElasticMemory {
 public:
  static ElasticMemory& instance() {
    static ElasticMemory* m = new ElasticMemory();
    return *m;
  }

  /// Megabytes of the small-block arena of every context; 0: not elastic
  size_t arena_mb() const { return arena_mb_; }
  bool enabled() const { return arena_mb_ > 0; }
  /// Blocks of this many bytes or more are taken from the device
  size_t direct_bytes() const { return direct_bytes_; }
  int wait_ms() const { return wait_ms_; }

  /// The join the calling thread works for; 0: none
  static uint64_t& ThreadJoin() {
    static thread_local uint64_t join = 0;
    return join;
  }

  /// The free device memory once every context has its arena: what the elastic bytes can add up to
  void SetDeviceFree(size_t bytes) { device_free_ = bytes; }
  size_t device_free() const { return device_free_; }
  /// What the elastic bytes can add up to now: device_free() less what has been taken from the device since
  /// then outside this account (the OptiX pipelines and the driver's own memory of every CUDA context)
  size_t device_free_for_joins() const {
    const size_t free = device_free_, outside = outside_;
    return free > outside ? free - outside : 0;
  }
  /// Whether it is time to look at the device's free memory again (at most every 20 ms)
  bool TimeToObserve() {
    const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t last = observed_ms_;
    return now - last >= 20 && observed_ms_.compare_exchange_strong(last, now);
  }
  /// The device says `free_now` bytes are free
  void Observe(size_t free_now) {
    const size_t free = device_free_, used = in_use_;
    outside_ = free > used + free_now ? free - used - free_now : 0;
  }
  size_t in_use() const { return in_use_; }
  /// The elastic bytes held by the joins that have begun and not ended
  size_t in_use_of_running_joins() const { return running_; }
  size_t waits() const { return waits_; }

  void JoinBegin(uint64_t join) {
    std::lock_guard<std::mutex> lock(mutex_);
    joins_[join] = Join{};
  }

  /// The most elastic bytes the join held at one time, and those it still holds (what it leaves in the caches)
  void JoinEnd(uint64_t join, uint64_t* peak, uint64_t* held) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = joins_.find(join);
    if (it == joins_.end()) {
      *peak = *held = 0;
      return;
    }
    *peak = it->second.peak;
    *held = it->second.in_use;
    running_ -= it->second.in_use;
    joins_.erase(it);
  }

  /// A block has been taken from the device
  void Taken(void* p, size_t bytes) {
    const uint64_t join = ThreadJoin();
    std::lock_guard<std::mutex> lock(mutex_);
    blocks_[p] = join;
    in_use_ += bytes;
    auto it = joins_.find(join);
    if (it != joins_.end()) {
      it->second.in_use += bytes;
      if (it->second.in_use > it->second.peak) it->second.peak = it->second.in_use;
      running_ += bytes;
    }
  }

  /// Whether `p` is a block taken from the device (then it is forgotten: the caller gives it back)
  bool Given(void* p, size_t bytes) {
    if (bytes < direct_bytes_ && small_direct_ == 0) return false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto block = blocks_.find(p);
      if (block == blocks_.end()) return false;
      auto it = joins_.find(block->second);
      if (it != joins_.end()) {
        it->second.in_use -= bytes;
        running_ -= bytes;
      }
      blocks_.erase(block);
      in_use_ -= bytes;
      if (bytes < direct_bytes_) small_direct_--;
    }
    returned_.notify_all();
    return true;
  }

  /// A small block that its arena could not give is about to be taken from the device
  void SmallFromDevice() { small_direct_++; }
  void SmallFromDeviceFailed() { small_direct_--; }

  /// Wait until a block has been given back, at most until `deadline`; false: the time is over
  bool WaitForReturn(std::chrono::steady_clock::time_point deadline) {
    waits_++;
    std::unique_lock<std::mutex> lock(mutex_);
    return returned_.wait_until(lock, deadline) == std::cv_status::no_timeout ||
           std::chrono::steady_clock::now() < deadline;
  }

 private:
  ElasticMemory() {
    const char* mb = std::getenv("RERT_DEVICE_ELASTIC");
    arena_mb_ = mb != nullptr && std::atoi(mb) > 0 ? std::atoi(mb) : 0;
    const char* min_mb = std::getenv("RERT_DEVICE_ELASTIC_MIN_MB");
    direct_bytes_ = static_cast<size_t>(min_mb != nullptr && std::atoi(min_mb) > 0 ? std::atoi(min_mb) : 4) << 20;
    const char* wait = std::getenv("RERT_DEVICE_ELASTIC_WAIT_MS");
    wait_ms_ = wait != nullptr ? std::atoi(wait) : 0;
  }

  struct Join {
    size_t in_use = 0;
    size_t peak = 0;
  };
  size_t arena_mb_ = 0;
  size_t direct_bytes_ = 0;
  int wait_ms_ = 0;
  std::atomic<size_t> device_free_{0};
  std::atomic<size_t> outside_{0};
  std::atomic<int64_t> observed_ms_{0};
  std::atomic<size_t> in_use_{0};
  std::atomic<size_t> running_{0};
  std::atomic<size_t> small_direct_{0};
  std::atomic<size_t> waits_{0};
  std::mutex mutex_;
  std::condition_variable returned_;
  std::unordered_map<void*, uint64_t> blocks_;
  std::unordered_map<uint64_t, Join> joins_;
};

}  // namespace rert
}  // namespace gpuspatial
