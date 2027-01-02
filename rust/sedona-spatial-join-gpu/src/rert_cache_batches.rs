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
//!
//! A batch of a stored table comes with the same views buffer in every query (the table keeps the array), so a
//! batch that is kept here is found by the address of its views, without the pass over them.  Kept with it, so
//! that nothing about a stored batch is computed twice:
//! * that ST_GeomFromWKB has validated it (sedona-functions st_geomfromwkb.rs asks before it parses every value);
//! * the bytes of its geometries and the size of its array in memory, which the scheduler and the join's memory
//!   accounting otherwise add up view by view.
//! What is left per query for a build side that is found is a few lookups per batch and one table of the
//! (batch, row) of every geometry.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::LazyLock;

use arrow::buffer::ScalarBuffer;
use arrow_array::{Array, ArrayRef, BinaryViewArray};
use datafusion_common::Result;
use parking_lot::RwLock;
use sedona_expr::statistics::GeoStatistics;
use sedona_spatial_join::evaluated_batch::{rert_array_in_mem_size, EvaluatedBatch};

/// RERT_BUILD_SIDE_BY_BATCH=1 in the environment.
pub(crate) static ON: LazyLock<bool> =
    LazyLock::new(|| std::env::var("RERT_BUILD_SIDE_BY_BATCH").is_ok_and(|v| v == "1"));

/// RERT_CACHE_INDEX_LOG=1 in the environment: one line on stderr per batch whose statistics are asked for.
static LOG: LazyLock<bool> = LazyLock::new(|| std::env::var_os("RERT_CACHE_INDEX_LOG").is_some());

/// A batch with fewer rows is not kept: walking it costs no more than finding it.
const FEWEST_ROWS_KEPT: usize = 4096;
/// At most this many batches are kept, and at most this many bytes of their views (16 a row); the half used
/// least recently goes when either is full.  Only build-side batches of joins are kept (`learn_statistics`), so
/// what fills it besides the stored tables is build sides that queries compute, which are never found again.
const MOST_BATCHES_KEPT: usize = 4096;
const MOST_VIEW_BYTES_KEPT: usize = 2 << 30;

/// What a batch of geometries is known by: its data buffers and its views.
#[derive(Clone)]
pub(crate) struct Shape {
    hash: u64,
    /// the addresses of the data buffers, in the array's order (a view names its buffer by position)
    buffers: Vec<usize>,
    views: ScalarBuffer<u128>,
}

fn buffer_addresses(array: &BinaryViewArray) -> Vec<usize> {
    array.data_buffers().iter().map(|b| b.as_ptr() as usize).collect()
}

impl Shape {
    /// None: not a view array, or one with nulls.  A batch that is kept is found by the address of its views;
    /// of any other the views are read once.
    pub(crate) fn of(array: &ArrayRef) -> Option<Self> {
        let array = array.as_any().downcast_ref::<BinaryViewArray>()?;
        if array.null_count() > 0 {
            return None;
        }
        if let Some(kept) = kept_by_views(array) {
            return Some(kept.shape);
        }
        Some(Self::read(array))
    }

    fn read(array: &BinaryViewArray) -> Self {
        let buffers = buffer_addresses(array);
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
        Self {
            hash: low ^ high.rotate_left(7),
            buffers,
            views,
        }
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

/// What is kept of one batch.
struct Batch {
    shape: Shape,
    /// What rert_cache_buffers.rs keeps the data buffers alive by.
    allocations: Vec<usize>,
    used: AtomicU64,
    facts: Facts,
}

#[derive(Clone, Default)]
struct Facts {
    /// ST_GeomFromWKB has validated the array (or left it to the GPU join, gpu.rert_skip_point_wkb_check).
    validated: bool,
    /// The bytes of the geometries (BinaryViewArray::total_buffer_bytes_used).
    bytes_used: Option<usize>,
    /// The statistics the join collects of a build-side batch, and EvaluatedGeometryArray::in_mem_size.
    statistics: Option<(GeoStatistics, usize)>,
    /// The size in memory of the array alone (sedona_spatial_join::evaluated_batch::rert_array_in_mem_size):
    /// what the column of the table that the geometries were made of counts for in its batch.
    array_size: Option<usize>,
}

struct Kept {
    shape: Shape,
    facts: Facts,
}

#[derive(Default)]
struct Table {
    by_hash: HashMap<u64, Vec<Batch>>,
    /// (address of the views, rows) -> hash.  The kept shape holds the views, so the address stays theirs.
    by_views: HashMap<(usize, usize), u64>,
}

static TABLE: LazyLock<RwLock<Table>> = LazyLock::new(|| RwLock::new(Table::default()));
static CLOCK: AtomicU64 = AtomicU64::new(0);

/// The kept batch with these very views (the same buffer), found without reading them.
fn kept_by_views(array: &BinaryViewArray) -> Option<Kept> {
    if !*ON || array.len() < FEWEST_ROWS_KEPT {
        return None;
    }
    let views = array.views();
    let table = TABLE.read();
    let hash = table.by_views.get(&(views.as_ptr() as usize, views.len()))?;
    let batch = table.by_hash.get(hash)?.iter().find(|batch| {
        batch.shape.views.as_ptr() == views.as_ptr()
            && batch.shape.views.len() == views.len()
            && batch.shape.buffers.iter().copied().eq(array.data_buffers().iter().map(|b| b.as_ptr() as usize))
    })?;
    batch.used.store(CLOCK.fetch_add(1, Ordering::Relaxed), Ordering::Relaxed);
    Some(Kept {
        shape: batch.shape.clone(),
        facts: batch.facts.clone(),
    })
}

/// The kept batch with the same geometries, by the address of the views or else by their content.
fn kept(array: &BinaryViewArray) -> Option<Kept> {
    if !*ON || array.len() < FEWEST_ROWS_KEPT || array.null_count() > 0 {
        return None;
    }
    if let Some(found) = kept_by_views(array) {
        return Some(found);
    }
    let shape = Shape::read(array);
    // the views are compared with nothing locked
    let candidates: Vec<Kept> = TABLE
        .read()
        .by_hash
        .get(&shape.hash())
        .map(|list| {
            list.iter()
                .map(|batch| Kept {
                    shape: batch.shape.clone(),
                    facts: batch.facts.clone(),
                })
                .collect()
        })
        .unwrap_or_default();
    candidates.into_iter().find(|kept| kept.shape.same(&shape))
}

/// Keeps the batch (if it is not kept yet) and writes down what `learn` knows of it.
fn keep(array: &BinaryViewArray, learn: impl FnOnce(&mut Facts)) {
    if !*ON || array.len() < FEWEST_ROWS_KEPT || array.null_count() > 0 {
        return;
    }
    let shape = match kept_by_views(array) {
        Some(kept) => kept.shape,
        None => Shape::read(array),
    };
    let allocations: Vec<usize> = array.data_buffers().iter().map(crate::rert_cache_buffers::keep).collect();
    let mut table = TABLE.write();
    let (batches, view_bytes) = table
        .by_hash
        .values()
        .flatten()
        .fold((0, 0), |(batches, bytes), batch| (batches + 1, bytes + batch.shape.rows() * 16));
    if batches >= MOST_BATCHES_KEPT || view_bytes + shape.rows() * 16 > MOST_VIEW_BYTES_KEPT {
        let mut ticks: Vec<u64> =
            table.by_hash.values().flatten().map(|batch| batch.used.load(Ordering::Relaxed)).collect();
        ticks.sort_unstable();
        let newer = ticks[ticks.len() / 2];
        table.by_hash.retain(|_, list| {
            list.retain(|batch| batch.used.load(Ordering::Relaxed) >= newer);
            !list.is_empty()
        });
        let Table { by_hash, by_views } = &mut *table;
        by_views.retain(|_, hash| by_hash.contains_key(hash));
    }
    let Table { by_hash, by_views } = &mut *table;
    let list = by_hash.entry(shape.hash()).or_default();
    let at = match list.iter().position(|batch| batch.shape.same(&shape)) {
        Some(at) => at,
        None => {
            by_views.insert((shape.views.as_ptr() as usize, shape.views.len()), shape.hash());
            list.push(Batch {
                shape,
                allocations,
                used: AtomicU64::new(CLOCK.fetch_add(1, Ordering::Relaxed)),
                facts: Facts::default(),
            });
            list.len() - 1
        }
    };
    learn(&mut list[at].facts);
}

fn views_of(array: &ArrayRef) -> Option<&BinaryViewArray> {
    array.as_any().downcast_ref::<BinaryViewArray>()
}

/// The statistics an earlier join collected of this batch, and the size in memory of its geometry array.
pub(crate) fn known_statistics(batch: &EvaluatedBatch) -> Option<(GeoStatistics, usize)> {
    let array = views_of(batch.geom_array.geometry_array())?;
    let found = kept(array).and_then(|kept| kept.facts.statistics);
    if *LOG && *ON && array.len() >= FEWEST_ROWS_KEPT {
        eprintln!(
            "rert_cache_batches statistics {} {}",
            if found.is_some() { "hit" } else { "miss" },
            array.len()
        );
    }
    found
}

/// Keeps the statistics that were just collected of this batch.
pub(crate) fn learn_statistics(batch: &EvaluatedBatch, statistics: &GeoStatistics) {
    let Some(array) = views_of(batch.geom_array.geometry_array()) else {
        return;
    };
    let geometries = batch.geom_array.geometry_array();
    let (Ok(size), Ok(array_size)) = (batch.geom_array.in_mem_size(), rert_array_in_mem_size(geometries)) else {
        return;
    };
    keep(array, |facts| {
        facts.statistics = Some((statistics.clone(), size));
        facts.array_size = Some(array_size);
    });
}

/// The size in memory of an array that is kept: the geometry array of a batch, or the column of the stored table
/// it was made of (the same views).
pub(crate) fn array_size(array: &ArrayRef) -> Option<usize> {
    views_of(array).and_then(kept_by_views).and_then(|kept| kept.facts.array_size)
}

/// The size in memory of a batch (EvaluatedBatch::in_mem_size), without a pass over the views of a geometry
/// array whose size is kept.
pub(crate) fn in_mem_size(batch: &EvaluatedBatch) -> Result<usize> {
    let known = views_of(batch.geom_array.geometry_array())
        .and_then(kept_by_views)
        .and_then(|kept| kept.facts.statistics);
    match known {
        Some((_, geometry_array_size)) => batch.rert_in_mem_size(Some(geometry_array_size), &array_size),
        None => batch.in_mem_size(),
    }
}

/// BinaryViewArray::total_buffer_bytes_used, kept for a batch that is kept.
pub(crate) fn bytes_used(array: &BinaryViewArray) -> usize {
    if let Some(bytes) = kept_by_views(array).and_then(|kept| kept.facts.bytes_used) {
        return bytes;
    }
    let bytes = array.total_buffer_bytes_used();
    // only a batch that is kept already: this is asked of every build side
    if kept_by_views(array).is_some() {
        keep(array, |facts| facts.bytes_used = Some(bytes));
    }
    bytes
}

/// What ST_GeomFromWKB asks (sedona-functions st_geomfromwkb.rs): has it validated this very array before?
#[derive(Debug)]
pub(crate) struct ValidatedArrays;

impl sedona_functions::RertGeomFromWkbCache for ValidatedArrays {
    fn validated(&self, input: &ArrayRef) -> bool {
        views_of(input)
            .and_then(kept_by_views)
            .is_some_and(|kept| kept.facts.validated)
    }

    fn keep(&self, input: &ArrayRef) {
        // only a batch that a join has kept as a batch of its build side: ST_GeomFromWKB also sees the arrays
        // that queries compute, every one new, and keeping those would hold their views for nothing
        if let Some(array) = views_of(input).filter(|array| kept_by_views(array).is_some()) {
            keep(array, |facts| facts.validated = true);
        }
    }
}

/// rert_cache_buffers.rs: the batches with geometries in the allocations `gone` are dropped.
pub(crate) fn forget(gone: &HashSet<usize>) {
    let mut table = TABLE.write();
    let Table { by_hash, by_views } = &mut *table;
    by_hash.retain(|_, list| {
        list.retain(|batch| {
            let stays = !batch.allocations.iter().any(|allocation| gone.contains(allocation));
            if !stays {
                by_views.remove(&(batch.shape.views.as_ptr() as usize, batch.shape.views.len()));
            }
            stays
        });
        !list.is_empty()
    });
}
