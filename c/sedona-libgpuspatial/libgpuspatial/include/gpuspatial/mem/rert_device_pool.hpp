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

// ReRT-Mux: RERT_DEVICE_POOL=<MB> with RERT_DEVICE_ELASTIC.  One pool of device memory for the whole process, for
// the memory the joins work in.
//
// With RERT_DEVICE_ELASTIC alone every block of 4 MB or more is taken from the driver when it is needed and given
// back when it is returned, so that memory can go from one CUDA context to another.  Each of those calls takes a
// lock inside the driver, and with eight query streams the joins spend most of their waiting there.  This pool
// takes <MB> megabytes from the driver once, when the library starts, and the joins of every context take their
// working memory from it and give it back to it, without a call to the driver.
//
// Two things make that possible.
// * Device memory that one CUDA context of a process took can be read and written by the kernels, memsets and
//   copies of its other contexts (measured on this driver, with and without MPS; not a documented guarantee).  So
//   the pool belongs to the process, not to a context, and is not split between the contexts.
// * Only working memory goes into the pool: blocks that are given back before their join ends.  What is kept from
//   one query to the next (the index and the refiner of a build side that the cache keeps, the refinement BVH, the
//   cached probe geometries) is still taken from the driver (rert_elastic_memory.hpp, KeptMemory).  A pool that
//   held both would be cut into pieces by the kept blocks and, with enough memory free in all, have no place for a
//   large block.  With working memory alone nothing stays: when the joins that run have ended the pool is one free
//   piece again.
//
// A block the pool has no place for (too large for the free pieces while several joins run) is taken from the
// driver as before.  With RERT_CUDA_CONTEXT_STATS=<dir>, <dir>/device_pool.csv is written when the process ends:
// megabytes of the pool, blocks and megabytes taken from it, blocks and megabytes it had no place for, and the most
// megabytes in use at one time.

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <utility>

namespace gpuspatial {
namespace rert {

class DevicePool {
 public:
  // One per process, never destroyed.
  static DevicePool& instance() {
    static auto* pool = new DevicePool();
    return *pool;
  }

  /// RERT_DEVICE_POOL in bytes; 0: no pool
  static size_t ConfiguredBytes() {
    static const size_t bytes = [] {
      const char* v = std::getenv("RERT_DEVICE_POOL");
      return v != nullptr && std::atoll(v) > 0 ? static_cast<size_t>(std::atoll(v)) << 20 : size_t{0};
    }();
    return bytes;
  }

  bool enabled() const { return bytes_ > 0; }
  size_t bytes() const { return bytes_; }
  size_t in_use() const { return in_use_; }
  size_t free_bytes() const { return bytes_ - in_use_; }

  /// The pool's memory: `bytes` at `base`, taken from the driver by the caller and never given back
  void Init(void* base, size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    base_ = reinterpret_cast<uintptr_t>(base);
    bytes_ = bytes;
    Insert(base_, bytes);
    if (std::getenv("RERT_CUDA_CONTEXT_STATS") != nullptr) std::atexit([] { instance().Write(); });
  }

  bool Owns(const void* p) const {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return bytes_ > 0 && address >= base_ && address - base_ < bytes_;
  }

  /// A block of `n` bytes: the smallest free piece that holds it; nullptr: no piece does
  void* Take(size_t n) {
    n = Round(n);
    std::lock_guard<std::mutex> lock(mutex_);
    auto piece = by_size_.lower_bound({n, 0});
    if (piece == by_size_.end()) {
      misses_++;
      miss_bytes_ += n;
      return nullptr;
    }
    const size_t size = piece->first;
    const uintptr_t address = piece->second;
    by_size_.erase(piece);
    by_address_.erase(address);
    if (size > n) Insert(address + n, size - n);
    takes_++;
    take_bytes_ += n;
    in_use_ += n;
    if (in_use_ > high_water_) high_water_ = in_use_.load();
    return reinterpret_cast<void*>(address);
  }

  /// The block of `n` bytes at `p`, taken with Take(n), is free again; it joins the free pieces next to it
  void Give(void* p, size_t n) {
    n = Round(n);
    uintptr_t address = reinterpret_cast<uintptr_t>(p);
    std::lock_guard<std::mutex> lock(mutex_);
    in_use_ -= n;
    auto next = by_address_.lower_bound(address);
    if (next != by_address_.end() && next->first == address + n) {
      n += next->second;
      by_size_.erase({next->second, next->first});
      next = by_address_.erase(next);
    }
    if (next != by_address_.begin()) {
      auto before = std::prev(next);
      if (before->first + before->second == address) {
        address = before->first;
        n += before->second;
        by_size_.erase({before->second, before->first});
        by_address_.erase(before);
      }
    }
    Insert(address, n);
  }

 private:
  static size_t Round(size_t n) { return (n + 255) / 256 * 256; }

  void Insert(uintptr_t address, size_t size) {
    by_address_.emplace(address, size);
    by_size_.emplace(size, address);  // (size, address): the smallest piece that fits is found first
  }

  void Write() {
    const char* dir = std::getenv("RERT_CUDA_CONTEXT_STATS");
    if (dir == nullptr) return;
    FILE* file = std::fopen((std::string(dir) + "/device_pool.csv").c_str(), "w");
    if (file == nullptr) return;
    const double mb = 1048576.0;
    std::fprintf(file, "pool_mb,takes,take_mb,no_place,no_place_mb,most_in_use_mb,in_use_at_end_mb\n");
    std::fprintf(file, "%.0f,%llu,%.0f,%llu,%.0f,%.0f,%.1f\n", bytes_ / mb,
                 static_cast<unsigned long long>(takes_), take_bytes_ / mb,
                 static_cast<unsigned long long>(misses_), miss_bytes_ / mb, high_water_ / mb,
                 in_use_.load() / mb);
    std::fclose(file);
  }

  std::mutex mutex_;
  uintptr_t base_ = 0;
  size_t bytes_ = 0;
  // the free pieces: address -> size, and (size, address)
  std::map<uintptr_t, size_t> by_address_;
  std::set<std::pair<size_t, uintptr_t>> by_size_;
  std::atomic<size_t> in_use_{0};
  size_t high_water_ = 0;
  uint64_t takes_ = 0, misses_ = 0;
  size_t take_bytes_ = 0, miss_bytes_ = 0;
};

}  // namespace rert
}  // namespace gpuspatial
