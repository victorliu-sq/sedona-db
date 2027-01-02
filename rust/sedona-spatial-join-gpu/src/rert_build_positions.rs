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

//! ReRT-Mux: where the geometry with a data id of the index is in the build side of this join: (batch, row).
//!
//! A join that builds its index numbers the geometries as it walks its batches and writes the (batch, row) of
//! every one into a table.  A join that finds the index of its build side batch by batch
//! (RERT_BUILD_SIDE_BY_BATCH, rert_cache_index_gpu.rs) knows that the data ids of a batch are consecutive, so it
//! keeps one entry per batch instead: the table of a build side of 6,000,000 points is 48 MB that every query
//! would write and then read at random, the runs of its 60 batches are 720 bytes.

/// The (batch, row) of every data id.
pub(crate) enum RertBuildPositions {
    /// `table[data id]`
    Table(Vec<(i32, i32)>),
    /// `first[i]` is the first data id of batch `batch[i]`, ascending; the ids up to `first[i + 1]` are its rows
    /// in order.
    Runs { first: Vec<u32>, batch: Vec<i32> },
}

impl Default for RertBuildPositions {
    fn default() -> Self {
        Self::Table(Vec::new())
    }
}

impl RertBuildPositions {
    /// The runs of batches given as (first data id, batch).
    pub(crate) fn runs(mut runs: Vec<(u32, i32)>) -> Self {
        runs.sort_unstable();
        Self::Runs {
            first: runs.iter().map(|run| run.0).collect(),
            batch: runs.iter().map(|run| run.1).collect(),
        }
    }

    #[inline]
    pub(crate) fn get(&self, data_id: usize) -> (i32, i32) {
        match self {
            Self::Table(table) => table[data_id],
            Self::Runs { first, batch } => {
                // the last run that starts at or before the id
                let run = first.partition_point(|first| *first as usize <= data_id) - 1;
                (batch[run], (data_id - first[run] as usize) as i32)
            }
        }
    }
}
