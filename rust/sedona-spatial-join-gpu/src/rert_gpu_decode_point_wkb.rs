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

//! ReRT-Mux: the points of the probe side decoded on the GPU instead of on the CPU.  Everything this file
//! does is behind `gpu.rert_gpu_decode_point_wkb`, off by default (options.rs).
//!
//! The join evaluates every batch of both sides into its geometries plus, per geometry, a bounding box and
//! a WKB reader, all computed on the CPU by walking the WKB.  For the probe side of a GPU join the boxes
//! are only what the filter is probed with, and the readers are not used at all.  A 2D point, though, is
//! always the same 21 bytes of WKB with the coordinates at fixed offsets, so the device can read them
//! itself.  With the option on:
//!
//! * [`RertUndecodedPointsFactory`] leaves an array that looks like points undecoded
//!   (`EvaluatedGeometryArray::rert_new_undecoded`): nothing is computed from it until something asks.
//! * [`probe`] hands the WKB of such an array to the device as it is (`rert_probe_point_wkb`); bytes that
//!   lie scattered over many buffers are copied into one piece first.
//!   With RERT_POINTS_ONE_PASS=1 in the environment it hands over the array's views instead
//!   (`rert_probe_point_views`): the library reads the coordinates in one pass over the views, straight into
//!   memory the device is sent from (libgpuspatial index/rert_point_staging.hpp), and nothing is listed or
//!   copied here.
//!
//! With RERT_BUILD_SIDE_BY_BATCH=1 (rert_cache_batches.rs) the factory leaves every array undecoded, points or
//! not; [`probe`] still takes only the arrays of points.
//!
//! Whatever else asks for the boxes or the readers of an undecoded array (the build side, a spill, a
//! partitioned probe) gets them from the original factory on first use, and so does this file when the
//! device refuses the bytes.  The refinement is unchanged: it parses the points of the candidate pairs
//! on the CPU, as before.

use std::ops::Range;
use std::sync::{Arc, LazyLock};

use arrow_array::{Array, ArrayRef, BinaryViewArray};
use datafusion::logical_expr::ColumnarValue;
use datafusion_common::{DataFusionError, Result};
use sedona_libgpuspatial::GpuSpatialIndex;
use sedona_schema::datatypes::SedonaType;
use sedona_spatial_join::operand_evaluator::{
    EvaluatedGeometryArray, EvaluatedGeometryArrayFactory,
};

use crate::rert_cache_index::view_parts;

/// The length of the WKB of a 2D point.
const POINT_WKB_BYTES: u32 = 21;
/// A batch whose points lie in more runs of consecutive bytes than this is first copied into one run on the
/// host (a copy of the bytes, 21 a point; nothing is parsed), so that the device is sent one piece and not
/// thousands of small ones.
const MOST_RUNS: usize = 64;

/// RERT_POINTS_ONE_PASS=1 in the environment: see the top of this file.
static ONE_PASS: LazyLock<bool> =
    LazyLock::new(|| std::env::var("RERT_POINTS_ONE_PASS").is_ok_and(|v| v == "1"));

/// RERT_GPU_DECODE_POINT_WKB_LOG=1 in the environment: one line on stderr per evaluated array and per probe.
static LOG: LazyLock<bool> =
    LazyLock::new(|| std::env::var_os("RERT_GPU_DECODE_POINT_WKB_LOG").is_some());

/// The factory given at construction, except that an array that looks like points is left undecoded.
#[derive(Debug)]
pub(crate) struct RertUndecodedPointsFactory {
    decoder: Arc<dyn EvaluatedGeometryArrayFactory>,
}

impl RertUndecodedPointsFactory {
    pub(crate) fn new(decoder: Arc<dyn EvaluatedGeometryArrayFactory>) -> Self {
        Self { decoder }
    }
}

impl EvaluatedGeometryArrayFactory for RertUndecodedPointsFactory {
    fn try_new_evaluated_array(
        &self,
        geometry_array: ArrayRef,
        sedona_type: &SedonaType,
        distance_columnar_value: Option<&ColumnarValue>,
    ) -> Result<EvaluatedGeometryArray> {
        // A cheap look only: the first and the last row. `probe` checks every row.
        let looks_like_points = distance_columnar_value.is_none()
            && geometry_array
                .as_any()
                .downcast_ref::<BinaryViewArray>()
                .is_some_and(|views| {
                    let rows = views.len();
                    rows > 0
                        && views.null_count() == 0
                        && views.views()[0] as u32 == POINT_WKB_BYTES
                        && views.views()[rows - 1] as u32 == POINT_WKB_BYTES
                });
        if *LOG {
            eprintln!(
                "rert_gpu_decode_point_wkb evaluate: {} rows of {:?}, nulls {}, {}",
                geometry_array.len(),
                geometry_array.data_type(),
                geometry_array.null_count(),
                if looks_like_points { "left undecoded" } else { "decoded on the CPU" }
            );
        }
        // RERT_BUILD_SIDE_BY_BATCH (rert_cache_batches.rs): no array is decoded before something asks for its
        // boxes or its WKB readers, so a build side whose index and statistics are found is not decoded at all
        let left_for_later = *crate::rert_cache_batches::ON
            && distance_columnar_value.is_none()
            && geometry_array.as_any().is::<BinaryViewArray>();
        if !looks_like_points && !left_for_later {
            return self.decoder.try_new_evaluated_array(
                geometry_array,
                sedona_type,
                distance_columnar_value,
            );
        }
        Ok(EvaluatedGeometryArray::rert_new_undecoded(
            geometry_array,
            sedona_type,
            Arc::clone(&self.decoder),
        ))
    }
}

/// The rows `range` of `array` as runs of consecutive 21-byte WKBs, in row order; `None` if some row is
/// not 21 bytes long.
fn point_runs(array: &BinaryViewArray, range: Range<usize>) -> Option<Vec<&[u8]>> {
    let buffers = array.data_buffers();
    let step = POINT_WKB_BYTES as usize;
    // (buffer index, offset of the run's first byte, bytes in the run)
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for view in &array.views()[range] {
        let (buffer_index, offset, len) = view_parts(*view);
        if len != POINT_WKB_BYTES {
            return None;
        }
        let offset = offset as usize;
        match runs.last_mut() {
            Some(run) if run.0 == buffer_index && run.1 + run.2 == offset => run.2 += step,
            _ => runs.push((buffer_index, offset, step)),
        }
    }
    runs.into_iter()
        .map(|(buffer_index, offset, bytes)| {
            buffers
                .get(buffer_index)
                .and_then(|buffer| buffer.as_slice().get(offset..offset + bytes))
        })
        .collect()
}

/// Probes `index` with the rows `range` of `geom_array` without decoding them on the CPU.  `None`, with
/// nothing probed, if this is not an undecoded array of 2D points (the caller then probes with the boxes);
/// otherwise the candidate pairs, the probe index of a pair counted from the start of `range`.
pub(crate) fn probe(
    index: &GpuSpatialIndex,
    geom_array: &EvaluatedGeometryArray,
    range: Range<usize>,
) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
    if !geom_array.rert_is_undecoded() {
        return Ok(None);
    }
    let Some(views) = geom_array
        .geometry_array()
        .as_any()
        .downcast_ref::<BinaryViewArray>()
    else {
        return Ok(None);
    };
    if views.null_count() != 0 {
        return Ok(None);
    }
    // an undecoded array that does not start with a point (RERT_BUILD_SIDE_BY_BATCH leaves every array undecoded)
    if !matches!(views.views()[range.clone()].first(), Some(view) if *view as u32 == POINT_WKB_BYTES) {
        return Ok(None);
    }
    if *ONE_PASS {
        let buffers: Vec<&[u8]> = views.data_buffers().iter().map(|b| b.as_slice()).collect();
        let pairs = index
            .rert_probe_point_views(&views.views()[range.clone()], &buffers)
            .map_err(|e| DataFusionError::Execution(format!("GPU spatial query failed: {:?}", e)))?;
        if *LOG {
            eprintln!(
                "rert_gpu_decode_point_wkb probe: {} rows sent in one pass, {}",
                range.len(),
                if pairs.is_some() { "taken" } else { "refused" }
            );
        }
        if pairs.is_some() {
            return Ok(pairs);
        }
        // refused (a value that is not a little-endian 2D point): the way below says what is wrong with it
    }
    let Some(runs) = point_runs(views, range.clone()) else {
        if *LOG {
            eprintln!("rert_gpu_decode_point_wkb probe: {} rows, not runs of points", range.len());
        }
        return Ok(None);
    };
    let gathered: Vec<u8>;
    let runs = if runs.len() > MOST_RUNS {
        gathered = runs.concat();
        vec![gathered.as_slice()]
    } else {
        runs
    };
    let pairs = index
        .rert_probe_point_wkb(&runs)
        .map_err(|e| DataFusionError::Execution(format!("GPU spatial query failed: {:?}", e)))?;
    if pairs.is_none() {
        // The device found a value that is not a little-endian 2D point.  A big-endian one is still valid
        // WKB (the caller decodes the batch on the CPU); anything else in 21 bytes is not, and with
        // gpu.rert_skip_point_wkb_check nothing has validated it before this.
        let big_endian_point = [0u8, 0, 0, 0, 1];
        let little_endian_point = [1u8, 1, 0, 0, 0];
        for run in &runs {
            for wkb in run.chunks_exact(POINT_WKB_BYTES as usize) {
                if wkb[..5] != little_endian_point && wkb[..5] != big_endian_point {
                    return Err(DataFusionError::Execution(format!(
                        "Invalid WKB: 21 bytes that are not a 2D point (header {:02x?})",
                        &wkb[..5]
                    )));
                }
            }
        }
    }
    if *LOG {
        eprintln!(
            "rert_gpu_decode_point_wkb probe: {} rows sent in {} runs, {}",
            range.len(),
            runs.len(),
            if pairs.is_some() { "decoded on the GPU" } else { "refused by the GPU" }
        );
    }
    Ok(pairs)
}
