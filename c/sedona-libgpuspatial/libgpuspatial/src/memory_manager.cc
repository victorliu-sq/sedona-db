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
#include "gpuspatial/mem/rert_elastic_memory.hpp"  // ReRT-Mux
#include "gpuspatial/rt/rert_cuda_context_stats.hpp"  // ReRT-Mux
#include "gpuspatial/rt/rert_cuda_contexts.hpp"  // ReRT-Mux
#include "rmm/aligned.hpp"
#include "rmm/mr/callback_memory_resource.hpp"
#include "rmm/mr/cuda_memory_resource.hpp"
#include "gpuspatial/utils/logger.hpp"
#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <sys/sysinfo.h>
#else  // POSIX (BSD, Solaris, etc.)
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace gpuspatial {
namespace {
// ReRT-Mux: the resource that hands every allocation and every return to the resource of the CUDA context that is
// current on the calling thread (RERT_CUDA_CONTEXTS), and counts them for RERT_CUDA_CONTEXT_STATS.  `slots` is
// never destroyed.
using RertSlots = std::vector<cuda::mr::any_resource<cuda::mr::device_accessible>>;
rmm::mr::callback_memory_resource RertDispatch(RertSlots* slots) {
  return rmm::mr::callback_memory_resource{
      [slots](std::size_t n, cuda::stream_ref stream, void*) {
        const int slot = rert::CudaContexts::ThreadSlot();
        void* p = nullptr;
        try {
          p = (*slots)[slot].allocate(stream, n, rmm::CUDA_ALLOCATION_ALIGNMENT);
        } catch (...) {
          rert::CudaContextStats::instance().Failed(slot, n);
          throw;
        }
        rert::CudaContextStats::instance().Allocated(slot, n);
        return p;
      },
      [slots](void* p, std::size_t n, cuda::stream_ref stream, void*) {
        const int slot = rert::CudaContexts::ThreadSlot();
        (*slots)[slot].deallocate(stream, p, n, rmm::CUDA_ALLOCATION_ALIGNMENT);
        rert::CudaContextStats::instance().Returned(slot, n);
      }};
}

// ReRT-Mux: RERT_DEVICE_SHARED=1 with RERT_CUDA_CONTEXTS.  One resource for every CUDA context of the process: the
// device memory one context allocates can be used in the others of the same process (measured on this driver:
// kernels and OptiX launches in one context read and write what another allocated), so the contexts need no memory
// of their own.  Counted for RERT_CUDA_CONTEXT_STATS under the context of the calling thread.  `mr` is never
// destroyed.
rmm::mr::callback_memory_resource RertShared(cuda::mr::any_resource<cuda::mr::device_accessible>* mr) {
  return rmm::mr::callback_memory_resource{
      [mr](std::size_t n, cuda::stream_ref stream, void*) {
        const int slot = rert::CudaContexts::ThreadSlot();
        void* p = nullptr;
        try {
          p = mr->allocate(stream, n, rmm::CUDA_ALLOCATION_ALIGNMENT);
        } catch (...) {
          rert::CudaContextStats::instance().Failed(slot, n);
          throw;
        }
        rert::CudaContextStats::instance().Allocated(slot, n);
        return p;
      },
      [mr](void* p, std::size_t n, cuda::stream_ref stream, void*) {
        mr->deallocate(stream, p, n, rmm::CUDA_ALLOCATION_ALIGNMENT);
        rert::CudaContextStats::instance().Returned(rert::CudaContexts::ThreadSlot(), n);
      }};
}

// ReRT-Mux: RERT_DEVICE_ELASTIC (rert_elastic_memory.hpp).  `arenas` holds the small blocks of every context; the
// other blocks are taken from the device and given back to it, in the context that is current on the calling
// thread.  Neither `arenas` nor `device` is ever destroyed.
rmm::mr::callback_memory_resource RertElastic(RertSlots* arenas) {
  auto* device = new cuda::mr::any_resource<cuda::mr::device_accessible>(rmm::mr::cuda_memory_resource{});
  return rmm::mr::callback_memory_resource{
      [arenas, device](std::size_t n, cuda::stream_ref stream, void*) {
        auto& elastic = rert::ElasticMemory::instance();
        const int slot = rert::CudaContexts::ThreadSlot();
        const bool small = n < elastic.direct_bytes();
        void* p = nullptr;
        if (small) {
          try {
            p = (*arenas)[slot].allocate(stream, n, rmm::CUDA_ALLOCATION_ALIGNMENT);
            rert::CudaContextStats::instance().Allocated(slot, n);
            return p;
          } catch (...) {
            // the arena is full: this block comes from the device as well
          }
          elastic.SmallFromDevice();
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(elastic.wait_ms());
        for (;;) {
          try {
            p = device->allocate(stream, n, rmm::CUDA_ALLOCATION_ALIGNMENT);
            break;
          } catch (...) {
            if (elastic.wait_ms() > 0 && elastic.WaitForReturn(deadline)) continue;
            if (small) elastic.SmallFromDeviceFailed();
            rert::CudaContextStats::instance().Failed(slot, n);
            throw;
          }
        }
        elastic.Taken(p, n);
        rert::CudaContextStats::instance().Allocated(slot, n);
        return p;
      },
      [arenas, device](void* p, std::size_t n, cuda::stream_ref stream, void*) {
        const int slot = rert::CudaContexts::ThreadSlot();
        if (rert::ElasticMemory::instance().Given(p, n)) {
          device->deallocate(stream, p, n, rmm::CUDA_ALLOCATION_ALIGNMENT);
        } else {
          (*arenas)[slot].deallocate(stream, p, n, rmm::CUDA_ALLOCATION_ALIGNMENT);
        }
        rert::CudaContextStats::instance().Returned(slot, n);
      }};
}
}  // namespace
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

  // ReRT-Mux: RERT_CUDA_CONTEXTS=<K>, K > 1.  Device memory belongs to the CUDA context it was allocated in, so
  // every context gets a resource of its own (an arena with RERT_DEVICE_ARENA, else a pool, else plain cudaMalloc),
  // each 1/K of what the single one would get.  The resource that rmm hands out to the library forwards every
  // allocation and every return to the resource of the context that is current on the calling thread
  // (rert_cuda_contexts.hpp: an object's calls all run in the object's context).  These resources are never
  // destroyed: their memory would have to be returned with their context current.
  const int rert_contexts = rert::CudaContextCount();
  // RERT_CUDA_CONTEXT_STATS with one context: the same resource as without it, behind the counting one
  auto rert_single = [this](cuda::mr::any_resource<cuda::mr::device_accessible> mr, size_t reserved) {
    if (!rert::CudaContextStats::instance().enabled()) {
      tracker_.emplace(mr);
      return;
    }
    rert::CudaContextStats::instance().Start({reserved});
    tracker_.emplace(RertDispatch(new RertSlots{mr}));
  };
  const char* rert_shared = std::getenv("RERT_DEVICE_SHARED");
  if (rert_contexts > 1 && rert_shared != nullptr && std::atoi(rert_shared) > 0) {
    // ReRT-Mux: RERT_DEVICE_SHARED, one arena (RERT_DEVICE_ARENA percent of the free device memory, else the
    // pool's percent), allocated in context 0 and used by every context
    const char* arena = std::getenv("RERT_DEVICE_ARENA");
    const int percent = arena != nullptr && std::atoi(arena) > 0 ? std::min(std::atoi(arena), 100)
                                                                  : std::max(1, std::min(init_pool_precent, 100));
    const size_t bytes = rmm::percent_of_free_device_memory(percent);
    rert::CudaContexts::instance().Use(0);
    auto* shared = new cuda::mr::any_resource<cuda::mr::device_accessible>(
        rmm::mr::arena_memory_resource{cuda_mr, bytes});
    GPUSPATIAL_LOG_INFO("ReRT-Mux: %d CUDA contexts share one arena of %zu MB", rert_contexts, bytes >> 20);
    std::vector<size_t> reserved(rert_contexts, 0);
    reserved[0] = bytes;
    rert::CudaContextStats::instance().Start(reserved);
    tracker_.emplace(RertShared(shared));
  } else if (rert::ElasticMemory::instance().enabled()) {
    // ReRT-Mux: RERT_DEVICE_ELASTIC, with one context or with several
    const size_t arena_bytes = rert::ElasticMemory::instance().arena_mb() << 20;
    auto* arenas = new RertSlots();
    for (int slot = 0; slot < rert_contexts; slot++) {
      if (rert_contexts > 1) rert::CudaContexts::instance().Use(slot);
      rmm::mr::cuda_memory_resource upstream{};
      arenas->emplace_back(rmm::mr::arena_memory_resource{upstream, arena_bytes});
    }
    if (rert_contexts > 1) rert::CudaContexts::instance().Use(0);
    rert::ElasticMemory::instance().SetDeviceFree(rmm::available_device_memory().first);
    GPUSPATIAL_LOG_INFO("ReRT-Mux: elastic device memory, %d CUDA contexts, an arena of %zu MB each, %zu MB free",
                        rert_contexts, arena_bytes >> 20, rert::ElasticMemory::instance().device_free() >> 20);
    rert::CudaContextStats::instance().Start(std::vector<size_t>(rert_contexts, arena_bytes));
    tracker_.emplace(RertElastic(arenas));
  } else if (rert_contexts > 1) {
    const char* arena = std::getenv("RERT_DEVICE_ARENA");
    const int arena_percent = arena != nullptr ? std::min(std::atoi(arena), 100) : 0;
    const int pool_percent = std::max(0, std::min(init_pool_precent, 100));
    const size_t total_bytes =
        rmm::percent_of_free_device_memory(arena_percent > 0 ? arena_percent : pool_percent);
    // RERT_CUDA_CONTEXT_BIG_PERCENT=<P>: the big contexts, contexts 0 .. B-1, share P percent of that memory
    // equally and the others share the rest (the big contexts are where the joins with a large build side go,
    // rert_cuda_context.rs); B is RERT_CUDA_CONTEXT_BIG_COUNT, 1 unless set.  Unset: equal shares for all.
    const char* big = std::getenv("RERT_CUDA_CONTEXT_BIG_PERCENT");
    const char* big_count_env = std::getenv("RERT_CUDA_CONTEXT_BIG_COUNT");
    const int big_count =
        std::max(1, std::min(big_count_env != nullptr ? std::atoi(big_count_env) : 1, rert_contexts - 1));
    const int big_percent = big != nullptr ? std::max(1, std::min(std::atoi(big), 99)) : 0;
    const size_t big_bytes =
        big_percent > 0 ? total_bytes / 100 * big_percent / big_count : total_bytes / rert_contexts;
    const size_t small_bytes = (total_bytes - big_bytes * big_count) / (rert_contexts - big_count);
    auto* slots = new std::vector<cuda::mr::any_resource<cuda::mr::device_accessible>>();
    for (int slot = 0; slot < rert_contexts; slot++) {
      rert::CudaContexts::instance().Use(slot);
      rmm::mr::cuda_memory_resource upstream{};
      const size_t bytes = slot < big_count ? big_bytes : small_bytes;
      if (use_pool_ && arena_percent > 0) {
        slots->emplace_back(rmm::mr::arena_memory_resource{upstream, bytes});
      } else if (use_pool_) {
        slots->emplace_back(PoolMR{upstream, bytes});
      } else {
        slots->emplace_back(upstream);
      }
    }
    rert::CudaContexts::instance().Use(0);
    GPUSPATIAL_LOG_INFO("ReRT-Mux: %d CUDA contexts, %zu MB of device memory for each of the %d big ones, %zu MB for each other",
                        rert_contexts, big_bytes / 1024 / 1024, big_count, small_bytes / 1024 / 1024);
    std::vector<size_t> reserved(rert_contexts, small_bytes);
    for (int slot = 0; slot < big_count; slot++) reserved[slot] = big_bytes;
    rert::CudaContextStats::instance().Start(reserved);
    tracker_.emplace(RertDispatch(slots));
  } else if (use_pool_) {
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
      rert_single(arena_mr, arena_bytes);
    } else {
      PoolMR pool_mr{cuda_mr, pool_bytes};
      rert_single(pool_mr, pool_bytes);
    }
  } else {
    rert_single(cuda_mr, 0);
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
