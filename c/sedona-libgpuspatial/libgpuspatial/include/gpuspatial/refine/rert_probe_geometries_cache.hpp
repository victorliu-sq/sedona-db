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
// the table's buffers as long as no operator copies it).  Entries are never dropped: the cache is not destroyed,
// so no device memory is returned on a CUDA stream that is gone.  Arrays with nulls are not kept.
// RERT_CACHE_INDEX_LOG in the environment: one line on stderr per refinement (hit, miss, full or bypass).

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

template <typename GEOMS_T>
class RertProbeGeometriesCache {
 public:
  // One per process, never destroyed (see the limits above).
  static RertProbeGeometriesCache& instance() {
    static auto* cache = new RertProbeGeometriesCache();
    return *cache;
  }

  std::shared_ptr<const GEOMS_T> Find(const RertProbeGeometriesKey& key) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    auto it = entries_.find(key);
    return it == entries_.end() ? nullptr : it->second;
  }

  // Keeps geoms unless the cache is full; false when it is.  The caller has waited for the device to finish
  // writing geoms.
  bool Insert(const RertProbeGeometriesKey& key, std::shared_ptr<const GEOMS_T> geoms) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    if (entries_.count(key) != 0) return true;
    if (bytes_ + key.bytes > RertCacheProbeGeometriesMB() * 1024 * 1024) return false;
    bytes_ += key.bytes;
    entries_.emplace(key, std::move(geoms));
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
  mutable std::shared_mutex mutex_;
  std::unordered_map<RertProbeGeometriesKey, std::shared_ptr<const GEOMS_T>,
                     RertProbeGeometriesKeyHash>
      entries_;
  uint64_t bytes_ = 0;
};

}  // namespace gpuspatial
