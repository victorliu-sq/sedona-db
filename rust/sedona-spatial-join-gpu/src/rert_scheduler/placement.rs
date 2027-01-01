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

//! ReRT-Mux, the scheduler's placement: the CUDA context of a join.  The contexts are all alike; what tells
//! them apart is which build sides their caches hold and how many joins run in them now.
//!
//! * A context that holds the join's build side and runs no join: that one.
//! * Otherwise, if the build side may be kept in one more context, the context with the fewest running joins
//!   among those without it, if it runs fewer than every context that holds it: the join builds a copy there.
//! * Otherwise the context with the fewest running joins among those that hold it.
//! * Held nowhere and being built in as many contexts as it may be kept in: the join waits for a build to end.
//!
//! With RERT_SHARED_DEVICE_DATA a build side is kept once for all contexts: the join takes the context with the
//! fewest running joins, and builds the index only if no join has built it or is building it.
//!
//! A build side of RERT_SCHEDULER_HEAVY_MB megabytes of geometry or more (16 unless set) is kept in at most
//! RERT_SCHEDULER_HEAVY_COPIES contexts (2 unless set); a smaller one in every context.

use std::collections::{HashMap, HashSet};

use super::RertBuildKey;

pub(super) struct Placement {
    /// running joins per context
    running: Vec<usize>,
    /// build side -> the contexts whose cache holds it
    resident: HashMap<RertBuildKey, Vec<usize>>,
    /// build side -> the contexts in which a join is building it
    building: HashMap<RertBuildKey, Vec<usize>>,
    /// build sides whose index a join built and the cache did not keep (the cache cannot tell their geometries
    /// apart, e.g. the same geometry in two rows): every join builds its own, so none waits for another's
    unkept: HashSet<RertBuildKey>,
    /// build side -> the context of every running join that was told its index is in the cache there (one entry
    /// per join).  Such a join may not have taken the index out of the cache yet, so nothing holds the index but
    /// this promise: the reclaim leaves it alone (reclaim.rs).
    promised: HashMap<RertBuildKey, Vec<usize>>,
    heavy_bytes: usize,
    heavy_copies: usize,
}

impl Placement {
    pub(super) fn new(contexts: usize) -> Self {
        Self {
            running: vec![0; contexts],
            resident: HashMap::new(),
            building: HashMap::new(),
            unkept: HashSet::new(),
            promised: HashMap::new(),
            heavy_bytes: (super::env_number("RERT_SCHEDULER_HEAVY_MB", 16) as usize) << 20,
            heavy_copies: (super::env_number("RERT_SCHEDULER_HEAVY_COPIES", 2) as usize).max(1),
        }
    }

    pub(super) fn running_joins(&self) -> usize {
        self.running.iter().sum()
    }

    pub(super) fn least_busy(&self) -> usize {
        (0..self.running.len())
            .min_by_key(|c| self.running[*c])
            .unwrap_or(0)
    }

    /// (context, whether the join builds its index there); None: wait.
    pub(super) fn choose(&self, key: &RertBuildKey, build_bytes: usize) -> Option<(usize, bool)> {
        let empty = Vec::new();
        let resident = self.resident.get(key).unwrap_or(&empty);
        let building = self.building.get(key).unwrap_or(&empty);
        if super::shared_device_data() {
            // one copy for all contexts: the context with the fewest running joins; a build side that a join is
            // building is waited for
            return match (resident.is_empty(), building.is_empty()) {
                (false, _) => Some((self.least_busy(), false)),
                (true, true) => Some((self.least_busy(), true)),
                (true, false) => None,
            };
        }
        let copies = resident.len() + building.len();
        let may_keep = if build_bytes >= self.heavy_bytes {
            self.heavy_copies
        } else {
            self.running.len()
        };
        let holder = resident.iter().copied().min_by_key(|c| self.running[*c]);
        let other = (0..self.running.len())
            .filter(|c| !resident.contains(c) && !building.contains(c))
            .min_by_key(|c| self.running[*c]);
        let other = if copies < may_keep { other } else { None };
        match (holder, other) {
            (Some(holder), Some(other))
                if self.running[holder] > 0 && self.running[other] < self.running[holder] =>
            {
                Some((other, true))
            }
            (Some(holder), _) => Some((holder, false)),
            (None, Some(other)) => Some((other, true)),
            (None, None) => None,
        }
    }

    /// `builds`: the join builds the index that the cache will keep; `finds`: it was told the index is there.
    pub(super) fn admitted(&mut self, key: &RertBuildKey, context: usize, builds: bool, finds: bool) {
        self.running[context] += 1;
        if builds {
            self.building.entry(*key).or_default().push(context);
        }
        if finds {
            self.promised.entry(*key).or_default().push(context);
        }
    }

    /// Whether a running join was told that the index of the build side is in the cache of `context`.
    pub(super) fn promised(&self, key: &RertBuildKey, context: usize) -> bool {
        self.promised.get(key).is_some_and(|contexts| {
            // one copy for all contexts: a join of any context counts
            !contexts.is_empty() && (super::shared_device_data() || contexts.contains(&context))
        })
    }

    /// The join in `context` has its index: `resident` says whether the cache of the context holds it now.
    pub(super) fn never_kept(&self, key: &RertBuildKey) -> bool {
        self.unkept.contains(key)
    }

    pub(super) fn settled(&mut self, key: &RertBuildKey, context: usize, resident: bool) {
        self.forget_building(key, context);
        if !resident {
            self.unkept.insert(*key);
        }
        let holders = self.resident.entry(*key).or_default();
        if resident && !holders.contains(&context) {
            holders.push(context);
        }
    }

    /// The reclaim: the cache of `context` has dropped the build side (reclaim.rs).
    pub(super) fn evicted(&mut self, key: &RertBuildKey, context: usize) {
        if let Some(holders) = self.resident.get_mut(key) {
            if super::shared_device_data() {
                // one copy for all contexts: it is gone for all of them
                holders.clear();
            } else {
                holders.retain(|c| *c != context);
            }
            if holders.is_empty() {
                self.resident.remove(key);
            }
        }
    }

    /// A join that was told the index is in the cache of `context` did not find it there (RertJoinTicket::missed):
    /// its promise ends, and the cache of the context no longer counts as holding the build side.
    pub(super) fn missed(&mut self, key: &RertBuildKey, context: usize) {
        self.forget_promise(key, context);
        self.evicted(key, context);
    }

    /// Whether the cache of `context` holds the build side (with one copy for all contexts: any cache).
    pub(super) fn is_resident(&self, key: &RertBuildKey, context: usize) -> bool {
        self.resident.get(key).is_some_and(|holders| {
            !holders.is_empty() && (super::shared_device_data() || holders.contains(&context))
        })
    }

    /// Whether a join is building the build side in `context` (with one copy for all contexts: in any).
    pub(super) fn is_building(&self, key: &RertBuildKey, context: usize) -> bool {
        self.building.get(key).is_some_and(|contexts| {
            !contexts.is_empty() && (super::shared_device_data() || contexts.contains(&context))
        })
    }

    /// A running join is told that the index is in the cache of `context` after all (another join built it).
    pub(super) fn promise(&mut self, key: &RertBuildKey, context: usize) {
        self.promised.entry(*key).or_default().push(context);
    }

    /// A running join builds the index in `context` after all: the joins to come wait for it.
    pub(super) fn rebuilds(&mut self, key: &RertBuildKey, context: usize) {
        self.building.entry(*key).or_default().push(context);
    }

    /// `found`: the join was admitted with `finds` (its promise ends here).
    pub(super) fn finished(&mut self, key: &RertBuildKey, context: usize, found: bool) {
        self.running[context] = self.running[context].saturating_sub(1);
        self.forget_building(key, context);
        if found {
            self.forget_promise(key, context);
        }
    }

    fn forget_promise(&mut self, key: &RertBuildKey, context: usize) {
        if let Some(contexts) = self.promised.get_mut(key) {
            if let Some(at) = contexts.iter().position(|c| *c == context) {
                contexts.remove(at);
            }
            if contexts.is_empty() {
                self.promised.remove(key);
            }
        }
    }

    fn forget_building(&mut self, key: &RertBuildKey, context: usize) {
        if let Some(building) = self.building.get_mut(key) {
            if let Some(at) = building.iter().position(|c| *c == context) {
                building.remove(at);
            }
            if building.is_empty() {
                self.building.remove(key);
            }
        }
    }
}
