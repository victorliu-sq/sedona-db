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

//! ReRT-Mux: reuse, from one query to the next, what the host computes for the indexed (build) side of a GPU
//! spatial join.  Everything this file does is behind two options that are off by default (options.rs):
//!
//! * `gpu.rert_cache_index_skip_copy`: the build side is not copied into compact buffers before it is evaluated
//!   (join_provider.rs passes this on; the copy itself lives in sedona-spatial-join).  The geometries then stay
//!   where the table keeps them, at the same addresses in every query.
//! * `gpu.rert_cache_index_reuse_bb`: the bounding box of a geometry is computed once and found again by the
//!   address and length of the geometry's WKB bytes.
//!
//! The cache lives in host memory, one per process.  Every data buffer it has boxes for is kept alive
//! (rert_cache_buffers.rs), so an address cannot be given to other data while its boxes are cached; once nothing
//! else holds a buffer (the table is gone), the buffer and its boxes are dropped.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock};

use arrow_array::{Array, ArrayRef, BinaryViewArray};
use datafusion::logical_expr::ColumnarValue;
use datafusion_common::Result;
use parking_lot::RwLock;
use sedona_schema::datatypes::SedonaType;
use sedona_spatial_join::operand_evaluator::{
    EvaluatedGeometryArray, EvaluatedGeometryArrayFactory,
};
use sedona_spatial_join::utils::bounds::Bounds2D;

use crate::join_provider::DefaultGeometryArrayFactory;

/// A WKB point in XY takes 21 bytes; nothing shorter than a point's box is worth looking up, since reading the
/// point costs no more than finding its box.  An array that starts with such a geometry bypasses the cache.
const LONGEST_UNCACHED_WKB: u32 = 21;

/// The boxes of the geometries stored in one data buffer.
struct BufferBoxes {
    /// What rert_cache_buffers.rs keeps the buffer, and with it the addresses of its geometries, alive by.
    allocation: usize,
    /// (offset of the geometry in the buffer, length in bytes) -> its box
    boxes: HashMap<(u32, u32), Bounds2D>,
}

/// Address of a data buffer -> the boxes of its geometries.
static CACHE: LazyLock<RwLock<HashMap<usize, BufferBoxes>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// RERT_CACHE_INDEX_LOG=1 in the environment: one line on stderr per evaluated array (hit, miss or bypass).
static LOG: LazyLock<bool> = LazyLock::new(|| std::env::var_os("RERT_CACHE_INDEX_LOG").is_some());

/// (buffer index, offset, length) of a view that does not hold its bytes inline.
#[inline]
pub(crate) fn view_parts(view: u128) -> (usize, u32, u32) {
    ((view >> 64) as u32 as usize, (view >> 96) as u32, view as u32)
}

/// The boxes of every row of `array`, if all of them are cached.
fn lookup(array: &BinaryViewArray) -> Option<Vec<Bounds2D>> {
    let cache = CACHE.read();
    let per_buffer: Vec<Option<&BufferBoxes>> = array
        .data_buffers()
        .iter()
        .map(|b| cache.get(&(b.as_ptr() as usize)))
        .collect();
    let mut rects = Vec::with_capacity(array.len());
    for (row, view) in array.views().iter().enumerate() {
        if array.is_null(row) {
            rects.push(Bounds2D::empty());
            continue;
        }
        let (buffer_index, offset, len) = view_parts(*view);
        if len <= LONGEST_UNCACHED_WKB {
            return None;
        }
        rects.push((*per_buffer.get(buffer_index)?)?.boxes.get(&(offset, len))?.clone());
    }
    Some(rects)
}

/// Remember the boxes that were just computed for `array`.
fn insert(array: &BinaryViewArray, rects: &[Bounds2D]) {
    // buffers nobody but the caches holds any more: their table is gone
    crate::rert_cache_buffers::drop_gone_without_scheduler();
    let buffers = array.data_buffers();
    let allocations: Vec<usize> = buffers.iter().map(crate::rert_cache_buffers::keep).collect();
    let mut cache = CACHE.write();
    for (row, view) in array.views().iter().enumerate() {
        if array.is_null(row) {
            continue;
        }
        let (buffer_index, offset, len) = view_parts(*view);
        if len <= LONGEST_UNCACHED_WKB {
            continue;
        }
        let Some(buffer) = buffers.get(buffer_index) else {
            continue;
        };
        cache
            .entry(buffer.as_ptr() as usize)
            .or_insert_with(|| BufferBoxes {
                allocation: allocations[buffer_index],
                boxes: HashMap::new(),
            })
            .boxes
            .insert((offset, len), rects[row].clone());
    }
}

/// rert_cache_buffers.rs: the boxes of the geometries in the allocations `gone` are dropped.
pub(crate) fn forget(gone: &HashSet<usize>) {
    CACHE.write().retain(|_, entry| !gone.contains(&entry.allocation));
}

/// True if the cache is not meant for this array: its first geometry is a point (or shorter).
fn starts_with_point(array: &BinaryViewArray) -> bool {
    match (0..array.len()).find(|row| array.is_valid(*row)) {
        Some(row) => (array.views()[row] as u32) <= LONGEST_UNCACHED_WKB,
        None => true,
    }
}

/// The GPU join's factory with the cache in front of it: on a miss the original factory computes the boxes.
#[derive(Debug)]
pub(crate) struct RertCachingGeometryArrayFactory;

impl EvaluatedGeometryArrayFactory for RertCachingGeometryArrayFactory {
    fn try_new_evaluated_array(
        &self,
        geometry_array: ArrayRef,
        sedona_type: &SedonaType,
        distance_columnar_value: Option<&ColumnarValue>,
    ) -> Result<EvaluatedGeometryArray> {
        let cacheable = distance_columnar_value.is_none()
            && geometry_array
                .as_any()
                .downcast_ref::<BinaryViewArray>()
                .is_some_and(|views| !starts_with_point(views));
        if !cacheable {
            if *LOG {
                eprintln!("rert_cache_index bypass {}", geometry_array.len());
            }
            return DefaultGeometryArrayFactory.try_new_evaluated_array(
                geometry_array,
                sedona_type,
                distance_columnar_value,
            );
        }
        let hit = lookup(geometry_array.as_any().downcast_ref::<BinaryViewArray>().unwrap());
        if let Some(rects) = hit {
            if *LOG {
                eprintln!("rert_cache_index hit {}", geometry_array.len());
            }
            return EvaluatedGeometryArray::try_new_with_rects(geometry_array, rects, sedona_type);
        }
        if *LOG {
            eprintln!("rert_cache_index miss {}", geometry_array.len());
        }
        let evaluated = DefaultGeometryArrayFactory.try_new_evaluated_array(
            Arc::clone(&geometry_array),
            sedona_type,
            None,
        )?;
        insert(
            geometry_array.as_any().downcast_ref::<BinaryViewArray>().unwrap(),
            evaluated.rects(),
        );
        Ok(evaluated)
    }
}
