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

//! ReRT-Mux, the scheduler's estimate of the device memory a join needs at its peak.
//!
//! A join of a build side that has run before: 1.2 times the highest peak measured among the last
//! RERT_SCHEDULER_ESTIMATE_WINDOW joins of that build side (8 unless set; libgpuspatial counts the device memory
//! per join), separately for the joins that built their index and for those that found it in the cache.  The first
//! time: 2.5 times the bytes of the build side's geometries plus 32 MB if the join builds its index, 0.5 times plus
//! 32 MB if it finds it.
//!
//! Why the last few joins and not the highest peak ever (RERT_SCHEDULER_ESTIMATE_WINDOW=0, what this file did
//! first): the first joins of a build side fill the caches (the refinement tree, the probe geometries), and what
//! they put there is part of their peak.  That memory stays and is counted by the budget from then on as what the
//! caches keep (budget.rs), so a highest-ever peak counted it a second time for every running join, for good.
//! Measured with 8 streams of SpatialBench Q10 and Q11: a join of zone was estimated at 1,553 MB and held 49 MB at
//! its peak, the estimates of the running joins filled the budget, and a join waited 233 ms for memory before
//! running 477 ms, with 9.5 of 23 GB of the device in use.
//!
//! For the same reason a join that found its index is learnt without what it left behind in the caches (the
//! refinement tree is built by the first join that refines, which need not be the one that built the index): its
//! peak minus what it still held when it ended, the memory it needed and gave back.  Measured with 8 streams of
//! the six queries: the second join of zone in the process found the index and filled 1.2 GB of cache, the next
//! eight joins of zone were each estimated at 1,553 MB, the budget was full when the 8 streams started, and the
//! reclaim dropped the index of the 6,000,000 pickup points, which took 2.7 s to build again.  A join that fills
//! a cache while it runs is over its estimate by that much, once; the budget leaves a tenth of the device free.

use std::collections::{HashMap, VecDeque};

use super::{RertBuildKey, RertJoinRequest};

pub(super) struct Estimate {
    /// (build side, built its index) -> the peaks of its last `window` joins, bytes, oldest first (with a window
    /// of 0: one entry, the highest peak ever)
    peaks: HashMap<(RertBuildKey, bool), VecDeque<u64>>,
    window: usize,
}

impl Estimate {
    pub(super) fn new() -> Self {
        Self {
            peaks: HashMap::new(),
            window: super::env_number("RERT_SCHEDULER_ESTIMATE_WINDOW", 8) as usize,
        }
    }

    pub(super) fn of(&self, request: &RertJoinRequest, builds: bool) -> u64 {
        let known = self
            .peaks
            .get(&(request.build_key, builds))
            .and_then(|peaks| peaks.iter().max());
        match known {
            Some(peak) => peak / 5 * 6,
            None => {
                let bytes = request.build_bytes as u64;
                (32 << 20) + if builds { bytes / 2 * 5 } else { bytes / 2 }
            }
        }
    }

    /// The build side is gone for good (its data was freed): nothing will ask for it again.
    pub(super) fn forget(&mut self, key: &RertBuildKey) {
        self.peaks.remove(&(*key, true));
        self.peaks.remove(&(*key, false));
    }

    /// `left`: the device memory the join still held when it ended (it is the caches' from then on).
    pub(super) fn learn(&mut self, key: &RertBuildKey, built: bool, peak: u64, left: u64) {
        let peak = if built { peak } else { peak.saturating_sub(left) };
        let peaks = self.peaks.entry((*key, built)).or_default();
        if self.window == 0 {
            let highest = peaks.front().copied().unwrap_or(0).max(peak);
            peaks.clear();
            peaks.push_back(highest);
            return;
        }
        peaks.push_back(peak);
        while peaks.len() > self.window {
            peaks.pop_front();
        }
    }
}
