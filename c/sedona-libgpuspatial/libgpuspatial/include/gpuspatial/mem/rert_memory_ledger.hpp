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

// ReRT-Mux: the device-memory ledger, a measurement that is off unless the environment variable
// RERT_MEMORY_LEDGER names a file.  With it, the library appends one CSV line to that file
//   - at the begin and the end of every stage of a GPU join (RertMemoryLedgerScope),
//   - for every BVH it builds: the sizes OptiX asks for and the size after compaction,
//   - every time a sampler thread sees the device memory in use change (it looks every
//     RERT_MEMORY_LEDGER_SAMPLE_US microseconds, 1000 unless set).
// Columns: micros (since the ledger opened), thread, what, phase (begin, end, at, sample), a, b, c (what they
// are depends on `what`, see the call), in_use_bytes (device memory handed out by the library's memory resource
// and not returned: what is in use INSIDE the pool, which nvidia-smi cannot see), device_free_bytes (free on the
// device as CUDA reports it; empty on sample lines).
// Without the variable a call is one load of a flag.

#include <cstdint>

namespace gpuspatial {

bool RertMemoryLedgerOn();

void RertMemoryLedger(const char* what, const char* phase = "at", uint64_t a = 0,
                      uint64_t b = 0, uint64_t c = 0);

struct RertMemoryLedgerScope {
  const char* what;
  explicit RertMemoryLedgerScope(const char* what_, uint64_t a = 0) : what(what_) {
    if (RertMemoryLedgerOn()) RertMemoryLedger(what, "begin", a);
  }
  ~RertMemoryLedgerScope() {
    if (RertMemoryLedgerOn()) RertMemoryLedger(what, "end");
  }
  RertMemoryLedgerScope(const RertMemoryLedgerScope&) = delete;
  RertMemoryLedgerScope& operator=(const RertMemoryLedgerScope&) = delete;
};

}  // namespace gpuspatial
