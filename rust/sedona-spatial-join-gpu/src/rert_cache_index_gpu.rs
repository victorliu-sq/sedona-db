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

//! ReRT-Mux: reuse, from one query to the next, what the GPU holds for the indexed (build) side of a spatial
//! join: the geometries in the GPU library's format (the refiner) and the BVH over their bounding boxes (the
//! index).  Behind `gpu.rert_cache_index_reuse_index`, off by default (options.rs).
//!
//! A build side is recognised by its geometries: the address and length of each one's WKB bytes, in any order
//! (the partitions of the build side arrive in a different order in every query).  On a hit the builder skips
//! the conversion of the geometries, their transfer to the GPU and the BVH build, and only works out where each
//! cached geometry is in this query's batches.  The cache lives in this process and keeps GPU memory: the
//! entries stay on the device until their table is gone (rert_cache_buffers.rs) or they are pushed out by newer
//! ones, or, with RERT_SCHEDULER, by a join that needs the memory.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock};

use arrow::buffer::Buffer;
use arrow_array::{Array, BinaryViewArray};
use parking_lot::Mutex;
use sedona_libgpuspatial::{GpuSpatialIndex, GpuSpatialRefiner};
use sedona_spatial_join::evaluated_batch::EvaluatedBatch;

use crate::rert_cache_index::view_parts;
use crate::rert_scheduler::RertBuildKey;

/// Built sides kept at most per CUDA context (RERT_CUDA_CONTEXTS: a build side is kept once in every context
/// that a query used it in); the oldest goes first.  Not with RERT_SCHEDULER (see `store`).
const MAX_ENTRIES: usize = 4;

/// (address of the WKB bytes, their length)
type GeometryId = (usize, u32);

struct Entry {
    /// What else the built objects depend on (see [BuildSide::settings]).
    settings: String,
    /// geometry -> its position in the refiner and in the index (the "data id")
    data_ids: HashMap<GeometryId, u32>,
    /// What rert_cache_buffers.rs keeps the geometries' buffers, and with them their addresses, alive by.
    allocations: Vec<usize>,
    index: Arc<GpuSpatialIndex>,
    refiner: Arc<GpuSpatialRefiner>,
    /// RERT_SCHEDULER reclaim: when a join last found or stored it (a tick of rert_cache_clock)
    used: u64,
    /// RERT_SCHEDULER: the build side and the CUDA context the scheduler knows it by
    placed: Option<(RertBuildKey, usize)>,
}

impl Entry {
    /// Whether no join holds the index or the refiner now.  Joins take them in `lookup`, with the cache locked.
    fn idle(&self) -> bool {
        Arc::strong_count(&self.index) == 1 && Arc::strong_count(&self.refiner) == 1
    }
}

static CACHE: LazyLock<Mutex<Vec<Entry>>> = LazyLock::new(|| Mutex::new(Vec::new()));

/// RERT_CACHE_INDEX_LOG=1 in the environment: one line on stderr per build side (hit or miss).
static LOG: LazyLock<bool> = LazyLock::new(|| std::env::var_os("RERT_CACHE_INDEX_LOG").is_some());

/// The build side of the join being planned, as the cache sees it.
pub(crate) struct BuildSide {
    settings: String,
    /// The geometry of every row, batch after batch: the order in which a fresh build numbers them.
    ids: Vec<GeometryId>,
    /// (batch, row) of every entry of `ids`
    positions: Vec<(i32, i32)>,
    buffers: Vec<Buffer>,
}

impl BuildSide {
    /// None if this build side cannot be cached: a geometry array that is not a view array, a null, a geometry
    /// stored inline in its view (no address of its own), or the same geometry twice.
    pub(crate) fn of(batches: &[EvaluatedBatch], settings: String) -> Option<Self> {
        let rows: usize = batches.iter().map(|b| b.batch.num_rows()).sum();
        let mut ids = Vec::with_capacity(rows);
        let mut positions = Vec::with_capacity(rows);
        let mut buffers: HashMap<usize, Buffer> = HashMap::new();
        for (batch_idx, batch) in batches.iter().enumerate() {
            let array = batch.geom_array.geometry_array();
            let views = array.as_any().downcast_ref::<BinaryViewArray>()?;
            if views.null_count() > 0 {
                return None;
            }
            let data_buffers = views.data_buffers();
            for (row, view) in views.views().iter().enumerate() {
                let (buffer_index, offset, len) = view_parts(*view);
                if len <= 12 {
                    return None;
                }
                let buffer = data_buffers.get(buffer_index)?;
                let address = buffer.as_ptr() as usize;
                buffers.entry(address).or_insert_with(|| buffer.clone());
                ids.push((address + offset as usize, len));
                positions.push((batch_idx as i32, row as i32));
            }
        }
        let mut distinct = ids.clone();
        distinct.sort_unstable();
        distinct.dedup();
        if distinct.len() != ids.len() {
            return None;
        }
        Some(Self {
            settings,
            ids,
            positions,
            buffers: buffers.into_values().collect(),
        })
    }

    /// The index and refiner built for these geometries by an earlier query, and where each of their data ids
    /// is in this query's batches.
    #[allow(clippy::type_complexity)]
    pub(crate) fn lookup(
        &self,
    ) -> Option<(Arc<GpuSpatialIndex>, Arc<GpuSpatialRefiner>, Vec<(i32, i32)>)> {
        // entries whose buffers nobody but the caches holds any more: their table is gone
        crate::rert_cache_buffers::drop_gone_without_scheduler();
        let mut cache = CACHE.lock();
        for entry in cache.iter_mut() {
            if entry.settings != self.settings || entry.data_ids.len() != self.ids.len() {
                continue;
            }
            let mut data_id_to_batch_pos = vec![(-1, -1); self.ids.len()];
            let all_found = self.ids.iter().zip(&self.positions).all(|(id, pos)| {
                match entry.data_ids.get(id) {
                    Some(data_id) => {
                        data_id_to_batch_pos[*data_id as usize] = *pos;
                        true
                    }
                    None => false,
                }
            });
            // the ids are distinct on both sides and equally many, so every data id has been given a position
            if all_found {
                if *LOG {
                    eprintln!("rert_cache_index_gpu hit {}", self.ids.len());
                }
                entry.used = sedona_libgpuspatial::rert_cache_clock();
                return Some((
                    Arc::clone(&entry.index),
                    Arc::clone(&entry.refiner),
                    data_id_to_batch_pos,
                ));
            }
        }
        if *LOG {
            eprintln!("rert_cache_index_gpu miss {}", self.ids.len());
        }
        None
    }

    /// Keep what has just been built for these geometries.  `placed`: the build side and the CUDA context the
    /// scheduler knows them by (RERT_SCHEDULER).
    pub(crate) fn store(
        self,
        index: &Arc<GpuSpatialIndex>,
        refiner: &Arc<GpuSpatialRefiner>,
        placed: Option<(RertBuildKey, usize)>,
    ) {
        let data_ids = self
            .ids
            .into_iter()
            .enumerate()
            .map(|(data_id, id)| (id, data_id as u32))
            .collect();
        let allocations = self.buffers.iter().map(crate::rert_cache_buffers::keep).collect();
        let mut cache = CACHE.lock();
        // ReRT-Mux: with RERT_SCHEDULER what the entries hold on the device is the scheduler's to give and take:
        // its reclaim drops the entry used least recently when a join needs the memory, and it knows of every
        // entry it drops.  This count would push out the entry stored first, whatever its size and however
        // recently used, without the scheduler knowing.
        if crate::rert_scheduler::RertScheduler::global().is_none()
            && cache.len() >= MAX_ENTRIES * sedona_libgpuspatial::rert_cuda_contexts()
        {
            cache.remove(0);
        }
        cache.push(Entry {
            settings: self.settings,
            data_ids,
            allocations,
            index: Arc::clone(index),
            refiner: Arc::clone(refiner),
            used: sedona_libgpuspatial::rert_cache_clock(),
            placed,
        });
    }
}

/// Entries taken out of the cache; dropping them releases their indexes and refiners on the device.
pub(crate) struct Dropped(Vec<Entry>);

impl Dropped {
    /// What the scheduler knows the entries by (RertJoinTicket::placed).  Consumes, and so releases, them.
    pub(crate) fn placed(self) -> Vec<(RertBuildKey, usize)> {
        self.0.iter().filter_map(|entry| entry.placed).collect()
    }
}

/// rert_cache_buffers.rs: the entries with a geometry in one of the allocations `gone` are taken out.
pub(crate) fn forget(gone: &HashSet<usize>) -> Dropped {
    let mut cache = CACHE.lock();
    let (dropped, left): (Vec<Entry>, Vec<Entry>) = cache
        .drain(..)
        .partition(|entry| entry.allocations.iter().any(|allocation| gone.contains(allocation)));
    *cache = left;
    if *LOG && !dropped.is_empty() {
        eprintln!("rert_cache_index_gpu dropped {} entries whose data is gone", dropped.len());
    }
    Dropped(dropped)
}

/// RERT_SCHEDULER reclaim (rert_scheduler/reclaim.rs): when the least recently used entry that no join holds was
/// last used.  The entries that `spare` (build side, CUDA context) says to leave alone are not looked at.
pub(crate) fn oldest_idle(spare: impl Fn(&RertBuildKey, usize) -> bool) -> Option<u64> {
    let cache = CACHE.lock();
    cache
        .iter()
        .filter(|e| e.idle() && !e.placed.is_some_and(|(key, context)| spare(&key, context)))
        .map(|e| e.used)
        .min()
}

/// RERT_SCHEDULER reclaim: drops that entry, and with it the device memory of its index and its refiner.  Returns
/// what the scheduler knows it by; None: there is no such entry.
#[allow(clippy::type_complexity)]
pub(crate) fn drop_oldest_idle(
    spare: impl Fn(&RertBuildKey, usize) -> bool,
) -> Option<Option<(RertBuildKey, usize)>> {
    let entry = {
        let mut cache = CACHE.lock();
        let at = cache
            .iter()
            .enumerate()
            .filter(|(_, e)| e.idle() && !e.placed.is_some_and(|(key, context)| spare(&key, context)))
            .min_by_key(|(_, e)| e.used)
            .map(|(at, _)| at)?;
        cache.remove(at)
    };
    if *LOG {
        eprintln!("rert_cache_index_gpu reclaimed {}", entry.data_ids.len());
    }
    let placed = entry.placed;
    // the index and the refiner are released here, each in its own CUDA context (gpuspatial_c.cc)
    drop(entry);
    Some(placed)
}
