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

//! ReRT-Mux, the scheduler's queue.  The joins that wait for admission, in the order they arrived.  A join goes
//! in as soon as it is ready (it has a context and fits the memory budget) and no join that arrived before it
//! is ready too: a join that waits for memory does not hold up the joins behind it that need less.

use std::collections::BTreeMap;

pub(super) struct Queue {
    next_turn: u64,
    /// turn -> whether that join was ready when it last looked
    waiting: BTreeMap<u64, bool>,
}

impl Queue {
    pub(super) fn new() -> Self {
        Self {
            next_turn: 0,
            waiting: BTreeMap::new(),
        }
    }

    pub(super) fn arrive(&mut self) -> u64 {
        let turn = self.next_turn;
        self.next_turn += 1;
        self.waiting.insert(turn, false);
        turn
    }

    pub(super) fn set_ready(&mut self, turn: u64, ready: bool) {
        self.waiting.insert(turn, ready);
    }

    /// Whether no join that arrived before `turn` is ready.
    pub(super) fn may_pass(&self, turn: u64) -> bool {
        !self.waiting.range(..turn).any(|(_, ready)| *ready)
    }

    pub(super) fn leave(&mut self, turn: u64) {
        self.waiting.remove(&turn);
    }
}
