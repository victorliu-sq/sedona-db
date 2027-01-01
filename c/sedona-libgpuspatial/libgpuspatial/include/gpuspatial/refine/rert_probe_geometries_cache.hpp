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

// ReRT-Mux: reuse, from one refinement to the next, the probe side's geometries on the device.
//
// A refinement (RTSpatialRefiner::Refine) parses the WKB of the probe rows that have candidates on the CPU and
// copies the result to the device, every time.  When the probe side is a table of polygons that every query
// reads (the zones of SpatialBench, when the points are the indexed side), the same rows are parsed again by
// every query of every stream.  With RERT_CACHE_PROBE_GEOMETRIES=<MB> in the environment, the device geometries of
// one refinement are kept, by the addresses and lengths of the WKB of its rows, and the next refinement of the same
// rows uses them without parsing.  <MB> bounds the WKB bytes of the rows that are kept; past it nothing more is
// kept.  Unset or 0: off, the original path.
//
// Limits (this is a switch for measurements): an entry is found by where the WKB bytes are, their lengths and a
// hash of the first and last bytes of every row, not by all their bytes, so the tables must stay in place while
// the process runs (gpu.rert_cache_index_skip_copy does that for the indexed side; the probe side's WKB stays in
// the table's buffers as long as no operator copies it).  The cache is not destroyed.  Arrays with nulls are not
// kept.
// RERT_CACHE_INDEX_LOG in the environment: one line on stderr per refinement (hit, miss, full or bypass).
//
// RERT_SCHEDULER (rust/sedona-spatial-join-gpu/src/rert_scheduler/reclaim.rs): the scheduler of the joins drops
// entries, the least recently used one that no refinement holds first, when a join would wait for device memory
// (Oldest, DropOldest).  Without the scheduler entries are never dropped.  The CUDA stream an entry's memory was taken
// on may be gone by then (it is the refiner's), and returning memory on a stream that is gone crashes, so a dropped
// entry is cleared on the calling thread's own stream, which is always there.

#include "gpuspatial/rt/rert_cuda_contexts.hpp"

#include "rmm/cuda_stream_view.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

namespace gpuspatial {

struct RertProbeGeometriesKey {
  const uint8_t* first = nullptr;  // where the WKB of the first row is
  const uint8_t* last = nullptr;   // ... of the last row
  uint64_t rows = 0;
  uint64_t bytes = 0;  // WKB bytes of the rows
  uint64_t hash = 0;   // of every row's address, length, and first and last 16 bytes
  // the CUDA context the geometries are in (RERT_CUDA_CONTEXTS, rt/rert_cuda_contexts.hpp): the caller sets it
  int cuda_context = 0;

  bool operator==(const RertProbeGeometriesKey& o) const {
    return first == o.first && last == o.last && rows == o.rows && bytes == o.bytes &&
           hash == o.hash && cuda_context == o.cuda_context;
  }

  // Adds one row, in row order.
  void Add(const uint8_t* data, uint64_t size) {
    if (rows == 0) first = data;
    last = data;
    rows++;
    bytes += size;
    Mix(reinterpret_cast<uintptr_t>(data));
    Mix(size);
    uint64_t head[2] = {0, 0}, tail[2] = {0, 0};
    uint64_t n = size < 16 ? size : 16;
    std::memcpy(head, data, n);
    std::memcpy(tail, data + size - n, n);
    Mix(head[0]);
    Mix(head[1]);
    Mix(tail[0]);
    Mix(tail[1]);
  }

 private:
  void Mix(uint64_t v) {
    v *= 0x9E3779B97F4A7C15ull;
    v ^= v >> 32;
    hash = (hash ^ v) * 0xFF51AFD7ED558CCDull;
    hash ^= hash >> 29;
  }
};

struct RertProbeGeometriesKeyHash {
  size_t operator()(const RertProbeGeometriesKey& k) const {
    return static_cast<size_t>(k.hash ^ ((k.rows + k.cuda_context) * 0x9E3779B97F4A7C15ull));
  }
};

// The WKB megabytes the cache may keep; 0: off.
inline uint64_t RertCacheProbeGeometriesMB() {
  static const uint64_t mb = [] {
    const char* v = std::getenv("RERT_CACHE_PROBE_GEOMETRIES");
    return v != nullptr ? std::strtoull(v, nullptr, 10) : 0ull;
  }();
  return mb;
}

inline bool RertCacheProbeGeometriesLog() {
  static const bool enabled = std::getenv("RERT_CACHE_INDEX_LOG") != nullptr;
  return enabled;
}

// The clock of "last used" of the cached device data, the index cache of SedonaDB included (rert_cache_index_gpu.rs):
// one clock, so that the scheduler can tell which piece of either cache was used least recently.
inline uint64_t RertCacheClockTick() {
  static std::atomic<uint64_t> clock{0};
  return ++clock;
}

template <typename GEOMS_T>
class RertProbeGeometriesCache {
 public:
  static constexpr uint64_t kNone = ~0ull;

  // One per process, never destroyed (see the limits above).
  static RertProbeGeometriesCache& instance() {
    static auto* cache = new RertProbeGeometriesCache();
    return *cache;
  }

  std::shared_ptr<const GEOMS_T> Find(const RertProbeGeometriesKey& key) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    auto it = entries_.find(key);
    if (it == entries_.end()) return nullptr;
    it->second->used = RertCacheClockTick();
    return it->second->geoms;
  }

  // Keeps geoms unless the cache is full; false when it is.  The caller has waited for the device to finish
  // writing geoms.
  bool Insert(const RertProbeGeometriesKey& key, std::shared_ptr<GEOMS_T> geoms) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    if (entries_.count(key) != 0) return true;
    if (bytes_ + key.bytes > RertCacheProbeGeometriesMB() * 1024 * 1024) return false;
    bytes_ += key.bytes;
    auto entry = std::make_shared<Entry>();
    entry->geoms = std::move(geoms);
    entry->used = RertCacheClockTick();
    entries_.emplace(key, std::move(entry));
    return true;
  }

  // RERT_SCHEDULER reclaim: when the least recently used entry that no refinement holds was last used (a tick of
  // RertCacheClockTick); kNone: there is no such entry.
  uint64_t Oldest() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    uint64_t oldest = kNone;
    for (const auto& [key, entry] : entries_) {
      const uint64_t used = entry->used;
      if (entry->geoms.use_count() == 1 && used < oldest) oldest = used;
    }
    return oldest;
  }

  // RERT_SCHEDULER reclaim: drops that entry and returns its device memory; false: there is none.
  bool DropOldest() {
    std::shared_ptr<GEOMS_T> geoms;
    int cuda_context = 0;
    {
      std::unique_lock<std::shared_mutex> lock(mutex_);
      auto oldest = entries_.end();
      for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        // held by the cache alone, and nobody can take it while the cache is locked
        if (it->second->geoms.use_count() != 1) continue;
        if (oldest == entries_.end() || it->second->used < oldest->second->used) oldest = it;
      }
      if (oldest == entries_.end()) return false;
      geoms = std::move(oldest->second->geoms);
      cuda_context = oldest->first.cuda_context;
      bytes_ -= oldest->first.bytes;
      entries_.erase(oldest);
    }
    // in the entry's CUDA context, on a stream that is always there (see the top of the file)
    auto& contexts = rert::CudaContexts::instance();
    const int before = rert::CudaContexts::ThreadSlot();
    contexts.Use(cuda_context);
    geoms->Clear(rmm::cuda_stream_per_thread);
    geoms.reset();
    contexts.Use(before);
    return true;
  }

  static void Log(const char* what, const RertProbeGeometriesKey& key) {
    if (RertCacheProbeGeometriesLog()) {
      std::fprintf(stderr, "rert_cache_probe_geometries %s: %llu rows, %llu WKB bytes\n", what,
                   static_cast<unsigned long long>(key.rows),
                   static_cast<unsigned long long>(key.bytes));
    }
  }

 private:
  struct Entry {
    std::shared_ptr<GEOMS_T> geoms;
    // a tick of RertCacheClockTick, written by Find under the shared lock
    std::atomic<uint64_t> used{0};
  };
  mutable std::shared_mutex mutex_;
  std::unordered_map<RertProbeGeometriesKey, std::shared_ptr<Entry>, RertProbeGeometriesKeyHash> entries_;
  uint64_t bytes_ = 0;
};

}  // namespace gpuspatial
