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

//! ReRT-Mux: RERT_FILTER_BBOX_FIRST=1 (off by default).
//!
//! A predicate between a column and a constant geometry (`ST_Intersects(<constant>, z.z_boundary)`) is
//! evaluated by tg row by row: every row's WKB is parsed into a tg geometry, with tg's index built over its
//! rings, and then tested.  SpatialBench Q6 does that for all 156,095 zones to keep 3 of them, and it is more
//! than half of the CPU time of the four light queries.
//!
//! With the switch on, the bounding box of each row is read straight from its WKB (one pass over the
//! coordinates, nothing allocated) and compared with the constant's; a row whose box does not touch the
//! constant's cannot satisfy any of the predicates here except ST_Disjoint, so it is false without being
//! parsed.  The rows that are left go through tg as before, so the answers are the same.  Anything this file
//! does not understand (an empty geometry, a NaN coordinate, an unknown geometry type) is left to tg.

use std::sync::{Arc, LazyLock};

use arrow_array::builder::BooleanBuilder;
use datafusion_common::error::Result;
use datafusion_expr::ColumnarValue;
use sedona_functions::executor::WkbBytesExecutor;
use sedona_schema::datatypes::SedonaType;

use crate::tg;

static SWITCH: LazyLock<bool> = LazyLock::new(|| {
    std::env::var("RERT_FILTER_BBOX_FIRST")
        .map(|v| v.starts_with('1'))
        .unwrap_or(false)
});

/// xmin, ymin, xmax, ymax
type BBox = [f64; 4];

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let out = self.buf.get(self.pos..end)?;
        self.pos = end;
        Some(out)
    }
    fn u32(&mut self, little: bool) -> Option<u32> {
        let b: [u8; 4] = self.take(4)?.try_into().ok()?;
        Some(if little { u32::from_le_bytes(b) } else { u32::from_be_bytes(b) })
    }
    /// n coordinates of `dims` doubles each; only x and y are looked at
    fn coords(&mut self, n: usize, dims: usize, little: bool, bbox: &mut BBox) -> Option<()> {
        let bytes = self.take(n.checked_mul(dims * 8)?)?;
        for c in bytes.chunks_exact(dims * 8) {
            let xb: [u8; 8] = c[0..8].try_into().ok()?;
            let yb: [u8; 8] = c[8..16].try_into().ok()?;
            let (x, y) = if little {
                (f64::from_le_bytes(xb), f64::from_le_bytes(yb))
            } else {
                (f64::from_be_bytes(xb), f64::from_be_bytes(yb))
            };
            if x.is_nan() || y.is_nan() {
                return None;
            }
            bbox[0] = bbox[0].min(x);
            bbox[1] = bbox[1].min(y);
            bbox[2] = bbox[2].max(x);
            bbox[3] = bbox[3].max(y);
        }
        Some(())
    }
    fn geometry(&mut self, bbox: &mut BBox, depth: u32) -> Option<()> {
        if depth > 8 {
            return None;
        }
        let little = match self.take(1)?[0] {
            0 => false,
            1 => true,
            _ => return None,
        };
        let raw = self.u32(little)?;
        // ISO WKB keeps the dimensions in the thousands, EWKB in the high bits (and may carry an SRID)
        let (code, mut dims) = match (raw & 0x1fff_ffff) / 1000 {
            0 => (raw & 0x1fff_ffff, 2),
            1 | 2 => ((raw & 0x1fff_ffff) % 1000, 3),
            3 => ((raw & 0x1fff_ffff) % 1000, 4),
            _ => return None,
        };
        if raw & 0x8000_0000 != 0 {
            dims += 1;
        }
        if raw & 0x4000_0000 != 0 {
            dims += 1;
        }
        if raw & 0x2000_0000 != 0 {
            self.take(4)?;
        }
        if dims > 4 {
            return None;
        }
        match code {
            1 => self.coords(1, dims, little, bbox),
            2 => {
                let n = self.u32(little)? as usize;
                self.coords(n, dims, little, bbox)
            }
            3 => {
                for _ in 0..self.u32(little)? {
                    let n = self.u32(little)? as usize;
                    self.coords(n, dims, little, bbox)?;
                }
                Some(())
            }
            4..=7 => {
                for _ in 0..self.u32(little)? {
                    self.geometry(bbox, depth + 1)?;
                }
                Some(())
            }
            _ => None,
        }
    }
}

/// The bounding box of a WKB geometry, or None when this file should not decide (see the module comment).
fn wkb_bbox(wkb: &[u8]) -> Option<BBox> {
    let mut bbox = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    let mut reader = Reader { buf: wkb, pos: 0 };
    reader.geometry(&mut bbox, 0)?;
    (reader.pos == wkb.len() && bbox[0] <= bbox[2] && bbox[1] <= bbox[3]).then_some(bbox)
}

fn apart(a: &BBox, b: &BBox) -> bool {
    a[2] < b[0] || b[2] < a[0] || a[3] < b[1] || b[3] < a[1]
}

/// The whole predicate, when the switch is on and one side is a constant; None hands the batch back to the
/// kernel's own path.  `Op` must be a predicate that is false for two geometries whose boxes are apart.
pub(crate) fn invoke<Op: tg::BinaryPredicate>(
    arg_types: &[SedonaType],
    args: &[ColumnarValue],
) -> Result<Option<ColumnarValue>> {
    if !*SWITCH || std::any::type_name::<Op>().ends_with("Disjoint") {
        return Ok(None);
    }
    let constant_first = match (&args[0], &args[1]) {
        (ColumnarValue::Scalar(_), ColumnarValue::Array(_)) => true,
        (ColumnarValue::Array(_), ColumnarValue::Scalar(_)) => false,
        _ => return Ok(None),
    };
    let executor = WkbBytesExecutor::new(arg_types, args);
    let mut builder = BooleanBuilder::with_capacity(executor.num_iterations());
    // the constant: its box, when it has one, and its tg geometry, parsed once
    let mut constant: Option<(Option<BBox>, tg::Geom)> = None;
    executor.execute_wkb_wkb_void(|lhs, rhs| {
        let (Some(lhs), Some(rhs)) = (lhs, rhs) else {
            builder.append_null();
            return Ok(());
        };
        let (constant_wkb, row_wkb): (&[u8], &[u8]) =
            if constant_first { (*lhs, *rhs) } else { (*rhs, *lhs) };
        if constant.is_none() {
            constant = Some((
                wkb_bbox(constant_wkb),
                tg::Geom::parse_wkb(constant_wkb, tg::IndexType::Natural)?,
            ));
        }
        let (constant_bbox, constant_geom) = constant.as_ref().unwrap();
        if let (Some(a), Some(b)) = (constant_bbox, wkb_bbox(row_wkb)) {
            if apart(a, &b) {
                builder.append_value(false);
                return Ok(());
            }
        }
        let row_geom = tg::Geom::parse_wkb(row_wkb, tg::IndexType::Natural)?;
        builder.append_value(if constant_first {
            Op::evaluate(constant_geom, &row_geom)?
        } else {
            Op::evaluate(&row_geom, constant_geom)?
        });
        Ok(())
    })?;
    Ok(Some(executor.finish(Arc::new(builder.finish()))?))
}
