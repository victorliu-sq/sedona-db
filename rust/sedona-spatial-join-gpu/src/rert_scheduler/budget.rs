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

//! ReRT-Mux, the scheduler's memory budget.  The budget is RERT_SCHEDULER_BUDGET_PERCENT (90 unless set) of the
//! device memory that was free when the GPU library started.  Against it count
//! * the device memory that no running join holds: what the caches keep (measured, libgpuspatial), and
//! * the estimate of every running join.
//!
//! A join fits if its estimate still goes in.  The first join always fits: with nothing running there is nobody
//! to wait for.

pub(super) struct Budget {
    percent: u64,
    /// the estimates of the running joins, bytes
    reserved: u64,
}

impl Budget {
    pub(super) fn new() -> Self {
        Self {
            percent: super::env_number("RERT_SCHEDULER_BUDGET_PERCENT", 90).min(100),
            reserved: 0,
        }
    }

    pub(super) fn fits(&self, estimate: u64, running_joins: usize) -> bool {
        let (device_free, in_use, in_use_of_running_joins) = sedona_libgpuspatial::rert_device_memory();
        if device_free == 0 || running_joins == 0 {
            return true;
        }
        let kept = in_use.saturating_sub(in_use_of_running_joins);
        kept + self.reserved + estimate <= device_free / 100 * self.percent
    }

    /// RERT_SCHEDULER_RECLAIM: whether the join would fit if the caches kept nothing.  If not, it waits for other
    /// joins to end, and dropping cached data would not let it in.
    pub(super) fn fits_without_caches(&self, estimate: u64) -> bool {
        let (device_free, _, _) = sedona_libgpuspatial::rert_device_memory();
        self.reserved + estimate <= device_free / 100 * self.percent
    }

    /// For the record of a join: bytes kept by no running join, bytes reserved for the running joins, the limit
    pub(super) fn account(&self) -> (u64, u64, u64) {
        let (device_free, in_use, in_use_of_running_joins) = sedona_libgpuspatial::rert_device_memory();
        (
            in_use.saturating_sub(in_use_of_running_joins),
            self.reserved,
            device_free / 100 * self.percent,
        )
    }

    pub(super) fn reserve(&mut self, estimate: u64) {
        self.reserved += estimate;
    }

    pub(super) fn release(&mut self, estimate: u64) {
        self.reserved = self.reserved.saturating_sub(estimate);
    }
}
