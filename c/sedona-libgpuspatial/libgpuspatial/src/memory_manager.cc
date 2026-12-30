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

#include "gpuspatial/mem/memory_manager.hpp"
#include "gpuspatial/utils/logger.hpp"
#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <sys/sysinfo.h>
#else  // POSIX (BSD, Solaris, etc.)
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <mutex>

namespace gpuspatial {
namespace detail {
inline long long get_free_physical_memory() {
#if defined(_WIN32)
  // --- Windows ---
  MEMORYSTATUSEX status;
  status.dwLength = sizeof(status);
  if (GlobalMemoryStatusEx(&status)) {
    return (long long)status.ullAvailPhys;
  }
  return 0;

#elif defined(__linux__)
  // --- Linux (sysinfo) ---
  struct sysinfo info;
  if (sysinfo(&info) == 0) {
    return (long long)info.freeram * (long long)info.mem_unit;
  }
  return 0;

#else
  // --- Generic POSIX ---
  // _SC_AVPHYS_PAGES: The number of physical memory pages not currently in use.
  long pages = sysconf(_SC_AVPHYS_PAGES);
  long page_size = sysconf(_SC_PAGESIZE);

  if (pages > 0 && page_size > 0) {
    return (long long)pages * (long long)page_size;
  }
  return 0;
#endif
}
}  // namespace detail

MemoryManager& MemoryManager::instance() {
  // Use a heap allocation to bypass automatic static destruction.
  // This prevents the destructor from running after RMM has already been torn down.
  // This is an intentional memory leak.
  static MemoryManager* instance = new MemoryManager();
  return *instance;
}

MemoryManager::~MemoryManager() { Shutdown(); }

void MemoryManager::Shutdown() {
  GPUSPATIAL_LOG_INFO("Shutdown MemoryManager and releasing all resources.");
  if (is_initialized_) {
    rmm::mr::reset_current_device_resource();
    tracker_.reset();
    is_initialized_ = false;
  }
}

void MemoryManager::Init(bool use_pool, int init_pool_precent) {
  static std::mutex init_mtx;
  std::lock_guard<std::mutex> lock(init_mtx);

  if (is_initialized_) {
    GPUSPATIAL_LOG_WARN(
        "MemoryManager is already initialized. Skipping re-initialization.");
    return;
  }
  GPUSPATIAL_LOG_INFO("Init Memory Manager");
  CudaMR cuda_mr{};
  use_pool_ = use_pool;

  if (use_pool_) {
    auto safe_precent = std::max(0, std::min(init_pool_precent, 100));
    auto pool_bytes = rmm::percent_of_free_device_memory(safe_precent);

    GPUSPATIAL_LOG_INFO("Creating RMM pool memory resource with size %zu MB",
                        pool_bytes / 1024 / 1024);

    // ReRT-Mux: RERT_DEVICE_ARENA=<percent> in the environment: rmm's arena_memory_resource in place of the pool,
    // its global arena that percent of the free device memory (it does not grow).  The pool has one mutex for
    // every allocation and return of every thread, and records a CUDA event at each return; the arena gives each
    // CUDA stream an arena of its own (superblocks of 1 MiB or more, taken from the global arena), so allocations
    // on different streams do not meet at one lock.  Unset: the pool, as before.
    const char* rert_arena = std::getenv("RERT_DEVICE_ARENA");
    int rert_arena_percent = rert_arena != nullptr ? std::atoi(rert_arena) : 0;
    if (rert_arena_percent > 0) {
      auto arena_bytes =
          rmm::percent_of_free_device_memory(std::min(rert_arena_percent, 100));
      GPUSPATIAL_LOG_INFO("ReRT-Mux: RMM arena memory resource with size %zu MB",
                          arena_bytes / 1024 / 1024);
      rmm::mr::arena_memory_resource arena_mr{cuda_mr, arena_bytes};
      tracker_.emplace(arena_mr);
    } else {
      PoolMR pool_mr{cuda_mr, pool_bytes};
      tracker_.emplace(pool_mr);
    }
  } else {
    tracker_.emplace(cuda_mr);
  }

  rmm::mr::set_current_device_resource(*tracker_);
  is_initialized_ = true;
}

size_t MemoryManager::get_available_device_memory() const {
  auto avail_bytes = rmm::available_device_memory().first;
  if (!is_initialized_ || !use_pool_ || !tracker_.has_value()) {
    return avail_bytes;
  }

  // --- POOL STRATEGY ---
  size_t used = tracker_->get_allocated_bytes();

  // Safety Buffer: 5% of TOTAL capacity (not just pool capacity)
  // ReRT-Mux: bug fix.  This took the device memory that is FREE now, not the TOTAL: the pool's own memory is not
  // free, so once the pool had grown over the rest of the device the result was 0 for good, however much of the pool
  // was unused.  The line above and memory_manager.hpp both say TOTAL; this now takes it.
  // (Total counts what other processes hold on the device: right when this process has the device to itself.)
  size_t total_bytes = rmm::available_device_memory().second;
  size_t safe_limit = static_cast<size_t>(total_bytes * 0.95);

  return (used < safe_limit) ? (safe_limit - used) : 0;
}

size_t MemoryManager::get_available_host_memory() {
  return detail::get_free_physical_memory();
}
}  // namespace gpuspatial
