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

//! ReRT-Mux: which input of a spatial join is indexed (the build side) when many queries run at once.
//! Behind RERT_BUILD_SHAREABLE_SIDE=1 in the environment, off unless set.
//!
//! SedonaDB indexes the input with fewer rows (sedona-spatial-join physical_planner.rs
//! `should_swap_join_order`): for one query alone the smaller index is the cheaper one to build.  With the build
//! side caches (gpu.rert_cache_index_*) an index is built once and kept on the device, but only if its input is
//! the same data in every query: a stored table, read whole.  The index of such an input is shared by every query
//! and every stream that joins with the table; the index of an input that a query computes (the rows a filter
//! leaves, the first rows of a sort, the result of another join) is built by that query, used once and dropped.
//!
//! SpatialBench, scale factor 1: Q2 and Q6 join one and three zones (a filter's result) with the 6,000,000 trips.
//! The rule of fewer rows indexes the zones, so every run of them sends the 6,000,000 pickup points to the
//! device as the probe side; Q4 indexes the 1,000 trips of a top-1000 and probes with the 156,095 zones.  With
//! this switch the stored table is indexed in all three: the pickup points once, for Q2 and Q6 of every stream,
//! and the zones, whose index Q10 and Q11 keep on the device anyway.  What is left per query is the other input:
//! one polygon, three polygons, 1,000 points.
//!
//! The rule: if exactly one input is a stored table handed on whole and its geometry is a column of the table
//! (or ST_GeomFromWKB of one), that input builds.  Two such inputs, or none: the rule of fewer rows decides, as
//! before.  It needs a join that finds a cached build side at a cost that does not grow with the build side's
//! rows, which is RERT_BUILD_SIDE_BY_BATCH (rert_cache_batches.rs): without it, finding the 6,000,000 points
//! again in every query costs more than the join saves.

use std::sync::{Arc, LazyLock};

use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::datasource::source::{DataSource, DataSourceExec};
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::expressions::Column;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::{ExecutionPlan, Partitioning};
use datafusion_physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use sedona_query_planner::spatial_predicate::SpatialPredicate;

use crate::options::GpuOptions;

/// RERT_BUILD_SHAREABLE_SIDE=1 in the environment.
static ON: LazyLock<bool> =
    LazyLock::new(|| std::env::var("RERT_BUILD_SHAREABLE_SIDE").is_ok_and(|v| v == "1"));

/// What the index and the refiner of a join with `probe_threads` probe threads are created for.  They divide
/// their working memory by that number, and an index is only reused by a join with the same number
/// (rert_cache_index_gpu.rs), so the 1,000 points of Q4 (one probe thread) would build a second index of the
/// zones beside the one of Q10 and Q11 (one probe thread per partition).  With the switch every join asks for
/// the number of CPUs, or for its own number if that is larger, and one index serves them all.
pub(crate) fn concurrency(probe_threads: usize) -> usize {
    if !*ON {
        return probe_threads;
    }
    probe_threads.max(std::thread::available_parallelism().map_or(1, |n| n.get()))
}

/// A stored table with more rows is not preferred: its index may not fit on the device beside the others.
const MOST_ROWS: usize = 20_000_000;

/// The rows of the stored table that `plan` hands on whole, in the batches the table keeps them in; None if
/// `plan` is anything else.  A table in memory only: its buffers are the same in every query.
fn stored_table_rows(plan: &Arc<dyn ExecutionPlan>) -> Option<usize> {
    if let Some(source) = plan.downcast_ref::<DataSourceExec>() {
        let memory = source.data_source().downcast_ref::<MemorySourceConfig>()?;
        if memory.fetch().is_some() {
            return None;
        }
        return Some(memory.partitions().iter().flatten().map(|batch| batch.num_rows()).sum());
    }
    if let Some(repartition) = plan.downcast_ref::<RepartitionExec>() {
        // batches dealt out in turn stay whole; a hash partitioning cuts them anew
        if !matches!(repartition.partitioning(), Partitioning::RoundRobinBatch(_)) {
            return None;
        }
        return stored_table_rows(repartition.input());
    }
    if let Some(merge) = plan.downcast_ref::<CoalescePartitionsExec>() {
        if merge.fetch().is_some() {
            return None;
        }
        return stored_table_rows(merge.input());
    }
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        if !projection.expr().iter().all(|column| column.expr.is::<Column>()) {
            return None;
        }
        return stored_table_rows(projection.input());
    }
    None
}

/// A column, or ST_GeomFromWKB of a column: the geometries are the table's own bytes.
fn is_stored_geometry(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.is::<Column>()
        || expr.downcast_ref::<ScalarFunctionExpr>().is_some_and(|function| {
            function.name().eq_ignore_ascii_case("st_geomfromwkb")
                && function.args().len() == 1
                && function.args()[0].is::<Column>()
        })
}

/// Some(true): the right input is to be the build side (the planner swaps the inputs), Some(false): the left
/// one.  None: the rule does not decide.
pub(crate) fn right_builds(
    gpu_options: &GpuOptions,
    left: &Arc<dyn ExecutionPlan>,
    right: &Arc<dyn ExecutionPlan>,
    predicate: &SpatialPredicate,
) -> Option<bool> {
    if !*ON || !gpu_options.rert_cache_index_reuse_index || !gpu_options.rert_cache_index_skip_copy {
        return None;
    }
    let SpatialPredicate::Relation(relation) = predicate else {
        return None;
    };
    let shareable = |plan: &Arc<dyn ExecutionPlan>, geometry: &Arc<dyn PhysicalExpr>| {
        is_stored_geometry(geometry)
            && stored_table_rows(plan).is_some_and(|rows| rows > 0 && rows <= MOST_ROWS)
    };
    let decision = match (shareable(left, &relation.left), shareable(right, &relation.right)) {
        (true, false) => Some(false),
        (false, true) => Some(true),
        _ => None,
    };
    log::info!("rert_build_shareable_side: the right input builds: {decision:?}");
    decision
}
