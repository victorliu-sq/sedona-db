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
// RERT_DEVICE_POOL=<MB> (rert_device_pool.hpp): the blocks a join works in come from one pool of the process instead of
// the driver.  The pool is set aside for them when the library starts, so it is outside this account: the elastic
// bytes, a join's peak and what the elastic bytes can add up to are all about the device memory that is NOT the
// pool (what is kept from one query to the next, and the blocks the pool had no place for).  The pool bytes are
// counted apart, in all and per join.  What is kept still comes from the driver: the thread that makes it says so
// (KeptMemory), and a join's count of the pool bytes it still holds when it ends says whether that was said
// everywhere (it should be 0).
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

  /// RERT_DEVICE_POOL: whether what the calling thread takes now is kept from one query to the next (it comes from
  /// the driver, not from the pool)
  static bool& ThreadKept() {
    static thread_local bool kept = false;
    return kept;
  }
  /// RERT_DEVICE_POOL: whether the index and the refiner the calling thread creates next will be kept by a cache
  /// (GpuSpatialRertSetKeptMemory)
  static bool& NextKept() {
    static thread_local bool kept = false;
    return kept;
  }
  /// RERT_DEVICE_POOL: the bytes of the pool, all taken from the device when the library started
  void SetPoolBytes(size_t bytes) { pool_bytes_ = bytes; }

  /// The free device memory once every context has its arena: what the elastic bytes can add up to
  void SetDeviceFree(size_t bytes) { device_free_ = bytes; }
  size_t device_free() const { return device_free_; }
  /// What the elastic bytes can add up to now: device_free() less what has been taken from the device since
  /// then outside this account (the OptiX pipelines and the driver's own memory of every CUDA context)
  size_t device_free_for_joins() const {
    const size_t free = device_free_, outside = outside_ + pool_bytes_;  // the pool is set aside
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
    // taken from the device by this process: the whole pool, and the elastic bytes
    const size_t free = device_free_, used = in_use_ + pool_bytes_;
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

  /// The most elastic bytes the join held at one time, those it still holds (what it leaves in the caches), and
  /// those of them that are in the pool (RERT_DEVICE_POOL: kept memory that was not said to be kept)
  void JoinEnd(uint64_t join, uint64_t* peak, uint64_t* held, uint64_t* held_in_pool) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = joins_.find(join);
    if (it == joins_.end()) {
      *peak = *held = *held_in_pool = 0;
      return;
    }
    *peak = it->second.peak;
    *held = it->second.in_use;
    *held_in_pool = it->second.pool_in_use;
    running_ -= it->second.in_use;
    joins_.erase(it);
  }

  /// A block has been taken from the device, or from the pool (RERT_DEVICE_POOL)
  void Taken(void* p, size_t bytes, bool from_pool = false) {
    const uint64_t join = ThreadJoin();
    std::lock_guard<std::mutex> lock(mutex_);
    blocks_[p] = Block{join, from_pool};
    auto it = joins_.find(join);
    if (from_pool) {  // counted apart
      pool_in_use_ += bytes;
      if (it != joins_.end()) it->second.pool_in_use += bytes;
      return;
    }
    in_use_ += bytes;
    if (it != joins_.end()) {
      it->second.in_use += bytes;
      if (it->second.in_use > it->second.peak) it->second.peak = it->second.in_use;
      running_ += bytes;
    }
  }

  /// Where the block `p` was taken from: kNot (an arena's), kDevice or kPool.  A block of the device or the pool is
  /// forgotten: the caller gives it back.
  enum From { kNot, kDevice, kPool };
  From Given(void* p, size_t bytes) {
    if (bytes < direct_bytes_ && small_direct_ == 0) return kNot;
    bool from_pool = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto block = blocks_.find(p);
      if (block == blocks_.end()) return kNot;
      from_pool = block->second.from_pool;
      auto it = joins_.find(block->second.join);
      if (from_pool) {
        pool_in_use_ -= bytes;
        if (it != joins_.end()) it->second.pool_in_use -= bytes;
      } else {
        in_use_ -= bytes;
        if (it != joins_.end()) {
          it->second.in_use -= bytes;
          running_ -= bytes;
        }
      }
      blocks_.erase(block);
      if (bytes < direct_bytes_) small_direct_--;
    }
    returned_.notify_all();
    return from_pool ? kPool : kDevice;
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
    size_t pool_in_use = 0;
  };
  struct Block {
    uint64_t join = 0;
    bool from_pool = false;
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
  std::atomic<size_t> pool_bytes_{0};
  std::atomic<size_t> pool_in_use_{0};
  std::unordered_map<void*, Block> blocks_;
  std::unordered_map<uint64_t, Join> joins_;
};

/// RERT_DEVICE_POOL: while this lives (and `kept` is true), what the calling thread takes is kept from one query to
/// the next and comes from the driver, not from the pool.
struct KeptMemory {
  explicit KeptMemory(bool kept) : before_(ElasticMemory::ThreadKept()) {
    if (kept) ElasticMemory::ThreadKept() = true;
  }
  ~KeptMemory() { ElasticMemory::ThreadKept() = before_; }
  KeptMemory(const KeptMemory&) = delete;
  KeptMemory& operator=(const KeptMemory&) = delete;

 private:
  bool before_;
};

}  // namespace rert
}  // namespace gpuspatial
