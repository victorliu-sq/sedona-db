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
//! A join of a build side that has run before: 1.2 times the highest peak measured for that build side
//! (libgpuspatial counts the device memory per join), separately for the joins that built their index and for
//! those that found it in the cache.  The first time: 2.5 times the bytes of the build side's geometries plus
//! 32 MB if the join builds its index, 0.5 times plus 32 MB if it finds it.

use std::collections::HashMap;

use super::{RertBuildKey, RertJoinRequest};

pub(super) struct Estimate {
    /// (build side, built its index) -> the highest peak measured, bytes
    peak: HashMap<(RertBuildKey, bool), u64>,
}

impl Estimate {
    pub(super) fn new() -> Self {
        Self {
            peak: HashMap::new(),
        }
    }

    pub(super) fn of(&self, request: &RertJoinRequest, builds: bool) -> u64 {
        match self.peak.get(&(request.build_key, builds)) {
            Some(peak) => peak / 5 * 6,
            None => {
                let bytes = request.build_bytes as u64;
                (32 << 20) + if builds { bytes / 2 * 5 } else { bytes / 2 }
            }
        }
    }

    /// The build side is gone for good (its data was freed): nothing will ask for it again.
    pub(super) fn forget(&mut self, key: &RertBuildKey) {
        self.peak.remove(&(*key, true));
        self.peak.remove(&(*key, false));
    }

    pub(super) fn learn(&mut self, key: &RertBuildKey, built: bool, peak: u64) {
        let known = self.peak.entry((*key, built)).or_insert(0);
        *known = (*known).max(peak);
    }
}
