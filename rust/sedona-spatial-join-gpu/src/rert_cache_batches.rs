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

//! ReRT-Mux: a batch of a build side recognised as a whole.  Everything this file does is behind
//! RERT_BUILD_SIDE_BY_BATCH=1 in the environment, off unless set.
//!
//! The caches of the build side (rert_cache_index.rs, rert_cache_index_gpu.rs) know a geometry by the address and
//! length of its WKB bytes and look every geometry of a build side up in a hash map, in every join: the work of a
//! join whose index is already on the device still grows with the rows of its build side.  Measured on SpatialBench
//! at scale factor 1: a join on the 156,095 zones spent about 100 ms of thread time on its build side with the
//! index in the cache, and a join on the 6,000,000 pickup points of trip about 1.2 s, more than the join took
//! with the other side indexed.
//!
//! A batch of geometries is a view array: per row 16 bytes that say which data buffer, which offset and how many
//! bytes.  Two batches with the same views over the same data buffers hold the same geometries in the same order,
//! so a batch is known here by its [`Shape`]: the addresses of its data buffers and its views.  Finding a batch
//! again is one pass over its views (a hash, then a comparison with the views kept from the first time), at the
//! speed of memory, and nothing per geometry.  The data buffers are kept alive by rert_cache_buffers.rs, as for
//! the other caches, so an address cannot be given to other data.
//!
//! Two things are found by it:
//! * the index and the refiner on the device (rert_cache_index_gpu.rs `find_by_batch`): the positions of a batch's
//!   geometries in them are a run of consecutive numbers, so the join gets them without a look at the geometries;
//! * the statistics that the join collects of every build-side batch by walking its geometries (their number,
//!   bounding box, kinds; sedona-spatial-join build_side_collector.rs), kept here per batch.  The sample of boxes
//!   that is taken in the same walk is not kept: it is only read when the build side does not fit in the memory
//!   the join may use and is split in space, and a build side without samples is then split into one part.
//!
//! With gpu.rert_gpu_decode_point_wkb the batches are also left undecoded until something asks for their boxes or
//! their WKB readers (rert_gpu_decode_point_wkb.rs), so a build side that is found here is not decoded at all.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::LazyLock;

use arrow::buffer::ScalarBuffer;
use arrow_array::{Array, ArrayRef, BinaryViewArray};
use parking_lot::Mutex;
use sedona_expr::statistics::GeoStatistics;
use sedona_spatial_join::evaluated_batch::EvaluatedBatch;

/// RERT_BUILD_SIDE_BY_BATCH=1 in the environment.
pub(crate) static ON: LazyLock<bool> =
    LazyLock::new(|| std::env::var("RERT_BUILD_SIDE_BY_BATCH").is_ok_and(|v| v == "1"));

/// RERT_CACHE_INDEX_LOG=1 in the environment: one line on stderr per batch whose statistics are asked for.
static LOG: LazyLock<bool> = LazyLock::new(|| std::env::var_os("RERT_CACHE_INDEX_LOG").is_some());

/// The statistics of a batch with fewer rows are not kept: walking it costs no more than finding it.
const FEWEST_ROWS_KEPT: usize = 4096;
/// The statistics of at most this many batches are kept; the half used least recently goes when it is full.
const MOST_BATCHES_KEPT: usize = 4096;

/// What a batch of geometries is known by: its data buffers and its views.
#[derive(Clone)]
pub(crate) struct Shape {
    hash: u64,
    /// the addresses of the data buffers, in the array's order (a view names its buffer by position)
    buffers: Vec<usize>,
    views: ScalarBuffer<u128>,
}

impl Shape {
    /// None: not a view array, or one with nulls.
    pub(crate) fn of(array: &ArrayRef) -> Option<Self> {
        let array = array.as_any().downcast_ref::<BinaryViewArray>()?;
        if array.null_count() > 0 {
            return None;
        }
        let buffers: Vec<usize> = array.data_buffers().iter().map(|b| b.as_ptr() as usize).collect();
        let views = array.views().clone();
        // two chains that do not wait for each other, over the two halves of a view
        let (mut low, mut high) = (0x9E37_79B9_7F4A_7C15u64 ^ views.len() as u64, 0xC2B2_AE3D_27D4_EB4Fu64);
        for address in &buffers {
            low = (low ^ *address as u64).wrapping_mul(0xFF51_AFD7_ED55_8CCD).rotate_left(29);
        }
        for view in views.iter() {
            low = (low ^ *view as u64).wrapping_mul(0xFF51_AFD7_ED55_8CCD).rotate_left(29);
            high = (high ^ (*view >> 64) as u64).wrapping_mul(0xC4CE_B9FE_1A85_EC53).rotate_left(31);
        }
        Some(Self {
            hash: low ^ high.rotate_left(7),
            buffers,
            views,
        })
    }

    pub(crate) fn rows(&self) -> usize {
        self.views.len()
    }

    pub(crate) fn hash(&self) -> u64 {
        self.hash
    }

    /// The same geometries in the same order.
    pub(crate) fn same(&self, other: &Shape) -> bool {
        self.hash == other.hash
            && self.buffers == other.buffers
            && self.views.len() == other.views.len()
            && (self.views.as_ptr() == other.views.as_ptr() || self.views[..] == other.views[..])
    }
}

/// The shapes of the batches of a build side; None if the switch is off or a batch has no shape.
pub(crate) fn shapes_of(batches: &[EvaluatedBatch]) -> Option<Vec<Shape>> {
    if !*ON {
        return None;
    }
    batches
        .iter()
        .map(|batch| Shape::of(batch.geom_array.geometry_array()))
        .collect()
}

struct Known {
    shape: Shape,
    /// What rert_cache_buffers.rs keeps the data buffers alive by.
    allocations: Vec<usize>,
    statistics: GeoStatistics,
    used: u64,
}

static STATISTICS: LazyLock<Mutex<HashMap<u64, Vec<Known>>>> = LazyLock::new(|| Mutex::new(HashMap::new()));
static CLOCK: AtomicU64 = AtomicU64::new(0);

fn kept_shape(batch: &EvaluatedBatch) -> Option<Shape> {
    if !*ON || batch.num_rows() < FEWEST_ROWS_KEPT {
        return None;
    }
    Shape::of(batch.geom_array.geometry_array())
}

/// The statistics an earlier join collected of this batch.
pub(crate) fn known_statistics(batch: &EvaluatedBatch) -> Option<GeoStatistics> {
    let shape = kept_shape(batch)?;
    // the views are compared with nothing locked
    let candidates: Vec<(Shape, GeoStatistics)> = {
        let mut kept = STATISTICS.lock();
        let tick = CLOCK.fetch_add(1, Ordering::Relaxed);
        kept.get_mut(&shape.hash())
            .map(|list| {
                list.iter_mut()
                    .map(|known| {
                        known.used = tick;
                        (known.shape.clone(), known.statistics.clone())
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    let found = candidates
        .into_iter()
        .find(|(known, _)| known.same(&shape))
        .map(|(_, statistics)| statistics);
    if *LOG {
        eprintln!(
            "rert_cache_batches statistics {} {}",
            if found.is_some() { "hit" } else { "miss" },
            shape.rows()
        );
    }
    found
}

/// Keeps the statistics that were just collected of this batch.
pub(crate) fn learn_statistics(batch: &EvaluatedBatch, statistics: &GeoStatistics) {
    let Some(shape) = kept_shape(batch) else {
        return;
    };
    let Some(array) = batch.geom_array.geometry_array().as_any().downcast_ref::<BinaryViewArray>() else {
        return;
    };
    let allocations: Vec<usize> = array.data_buffers().iter().map(crate::rert_cache_buffers::keep).collect();
    let mut kept = STATISTICS.lock();
    if kept.values().map(Vec::len).sum::<usize>() >= MOST_BATCHES_KEPT {
        let mut ticks: Vec<u64> = kept.values().flatten().map(|known| known.used).collect();
        ticks.sort_unstable();
        let newer = ticks[ticks.len() / 2];
        kept.retain(|_, list| {
            list.retain(|known| known.used >= newer);
            !list.is_empty()
        });
    }
    let list = kept.entry(shape.hash()).or_default();
    if !list.iter().any(|known| known.shape.same(&shape)) {
        list.push(Known {
            shape,
            allocations,
            statistics: statistics.clone(),
            used: CLOCK.fetch_add(1, Ordering::Relaxed),
        });
    }
}

/// rert_cache_buffers.rs: the statistics of the batches with geometries in the allocations `gone` are dropped.
pub(crate) fn forget(gone: &HashSet<usize>) {
    STATISTICS.lock().retain(|_, list| {
        list.retain(|known| !known.allocations.iter().any(|allocation| gone.contains(allocation)));
        !list.is_empty()
    });
}
