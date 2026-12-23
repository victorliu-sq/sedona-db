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

// ReRT-Mux: see gpuspatial/mem/rert_memory_ledger.hpp
#include "gpuspatial/mem/rert_memory_ledger.hpp"

#include "gpuspatial/mem/memory_manager.hpp"

#include "rmm/cuda_device.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <thread>

namespace gpuspatial {
namespace {

std::atomic<int> g_state{0};  // 0: not looked yet, 1: off, 2: on
std::mutex g_mutex;
FILE* g_file = nullptr;
std::chrono::steady_clock::time_point g_start;

uint64_t Micros() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now() - g_start)
      .count();
}

uint64_t ThreadNumber() {
  return std::hash<std::thread::id>{}(std::this_thread::get_id()) % 1000000;
}

void Sampler(long every_us) {
  size_t last = static_cast<size_t>(-1);
  for (;;) {
    size_t now = MemoryManager::instance().rert_in_use_bytes();
    if (now != last) {
      last = now;
      std::lock_guard<std::mutex> lock(g_mutex);
      std::fprintf(g_file, "%llu,0,sampler,sample,0,0,0,%zu,\n",
                   static_cast<unsigned long long>(Micros()), now);
    }
    std::this_thread::sleep_for(std::chrono::microseconds(every_us));
  }
}

void Open() {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_state.load() != 0) return;
  const char* path = std::getenv("RERT_MEMORY_LEDGER");
  if (path == nullptr || *path == '\0' || (g_file = std::fopen(path, "a")) == nullptr) {
    g_state.store(1);
    return;
  }
  g_start = std::chrono::steady_clock::now();
  std::fprintf(g_file, "micros,thread,what,phase,a,b,c,in_use_bytes,device_free_bytes\n");
  const char* every = std::getenv("RERT_MEMORY_LEDGER_SAMPLE_US");
  long every_us = every != nullptr ? std::atol(every) : 1000;
  if (every_us > 0) std::thread(Sampler, every_us).detach();
  g_state.store(2);
}

}  // namespace

bool RertMemoryLedgerOn() {
  int state = g_state.load(std::memory_order_relaxed);
  if (state == 0) {
    Open();
    state = g_state.load();
  }
  return state == 2;
}

void RertMemoryLedger(const char* what, const char* phase, uint64_t a, uint64_t b,
                      uint64_t c) {
  if (!RertMemoryLedgerOn()) return;
  size_t in_use = MemoryManager::instance().rert_in_use_bytes();
  size_t device_free = rmm::available_device_memory().first;
  std::lock_guard<std::mutex> lock(g_mutex);
  std::fprintf(g_file, "%llu,%llu,%s,%s,%llu,%llu,%llu,%zu,%zu\n",
               static_cast<unsigned long long>(Micros()),
               static_cast<unsigned long long>(ThreadNumber()), what, phase,
               static_cast<unsigned long long>(a), static_cast<unsigned long long>(b),
               static_cast<unsigned long long>(c), in_use, device_free);
  std::fflush(g_file);
}

}  // namespace gpuspatial
