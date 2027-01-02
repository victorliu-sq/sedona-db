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

use std::sync::Arc;

use arrow_schema::SchemaRef;
use datafusion_common::Result;
use datafusion_expr::JoinType;
use sedona_common::SpatialJoinOptions;
use sedona_expr::statistics::GeoStatistics;

use crate::{
    SpatialPredicate,
    evaluated_batch::EvaluatedBatch, // ReRT-Mux
    index::{
        DefaultSpatialIndexBuilder,
        spatial_index_builder::{SpatialIndexBuilder, SpatialJoinBuildMetrics},
    },
    operand_evaluator::{DefaultGeometryArrayFactory, EvaluatedGeometryArrayFactory},
    refine::DefaultIndexQueryResultRefinerFactory,
};

/// Provider for join internals
///
/// This trait provides an extension point for overriding the evaluation
/// details of a spatial join. In particular it allows plugging in a custom
/// index for accelerated joins on specific hardware (e.g., GPU) and a custom
/// bounder for specific data types (e.g., geography).
pub trait SpatialJoinProvider: std::fmt::Debug + Send + Sync {
    /// Create a new [SpatialIndexBuilder]
    fn try_new_spatial_index_builder(
        &self,
        schema: SchemaRef,
        spatial_predicate: SpatialPredicate,
        options: SpatialJoinOptions,
        join_type: JoinType,
        probe_threads_count: usize,
        metrics: SpatialJoinBuildMetrics,
    ) -> Result<Box<dyn SpatialIndexBuilder>>;

    /// Estimate the amount of memory required by the index and refiner evaluating spatial predicates
    ///
    /// The estimated memory usage should not include the memory required for holding the build side
    /// batches.
    fn estimate_extra_memory_usage(
        &self,
        geo_stats: &GeoStatistics,
        spatial_predicate: &SpatialPredicate,
        options: &SpatialJoinOptions,
    ) -> usize;

    fn evaluated_array_factory(&self) -> Arc<dyn EvaluatedGeometryArrayFactory>;

    /// ReRT-Mux: whether build-side batches are copied into compact buffers before they are evaluated
    /// (see create_evaluated_build_stream); a provider may turn the copy off.
    fn compact_build_batches(&self) -> bool {
        true
    }

    /// ReRT-Mux: the statistics of a build-side batch that the provider has from an earlier join, and
    /// the size in memory of its geometry array (`EvaluatedGeometryArray::in_mem_size`). The collector
    /// (build_side_collector.rs) then does not walk the batch's geometries, takes no sample of their
    /// boxes from it, and does not add up the size of the array.
    fn rert_known_build_statistics(
        &self,
        _batch: &EvaluatedBatch,
    ) -> Option<(GeoStatistics, usize)> {
        None
    }

    /// ReRT-Mux: the size in memory of an array (`evaluated_batch::rert_array_in_mem_size`) that the
    /// provider has from an earlier join, so that the collector does not add its values up again.
    fn rert_known_array_size(&self, _array: &arrow_array::ArrayRef) -> Option<usize> {
        None
    }

    /// ReRT-Mux: true if the collector is to collect the statistics of every build-side batch on its
    /// own and hand them to [`SpatialJoinProvider::rert_learn_build_statistics`].
    fn rert_learns_build_statistics(&self) -> bool {
        false
    }

    /// ReRT-Mux: the statistics the collector has just collected of one build-side batch.
    fn rert_learn_build_statistics(&self, _batch: &EvaluatedBatch, _statistics: &GeoStatistics) {}
}

/// Default implementation of the [SpatialJoinProvider]
#[derive(Debug)]
pub struct DefaultSpatialJoinProvider;

impl SpatialJoinProvider for DefaultSpatialJoinProvider {
    fn try_new_spatial_index_builder(
        &self,
        schema: SchemaRef,
        spatial_predicate: SpatialPredicate,
        options: SpatialJoinOptions,
        join_type: JoinType,
        probe_threads_count: usize,
        metrics: SpatialJoinBuildMetrics,
    ) -> Result<Box<dyn SpatialIndexBuilder>> {
        let builder = DefaultSpatialIndexBuilder::new(
            schema,
            spatial_predicate,
            options,
            join_type,
            probe_threads_count,
            metrics,
        )?;
        Ok(Box::new(builder))
    }

    fn estimate_extra_memory_usage(
        &self,
        geo_stats: &GeoStatistics,
        spatial_predicate: &SpatialPredicate,
        options: &SpatialJoinOptions,
    ) -> usize {
        DefaultSpatialIndexBuilder::estimate_extra_memory_usage(
            geo_stats,
            spatial_predicate,
            options,
            Arc::new(DefaultIndexQueryResultRefinerFactory),
        )
    }

    fn evaluated_array_factory(&self) -> Arc<dyn EvaluatedGeometryArrayFactory> {
        Arc::new(DefaultGeometryArrayFactory)
    }
}
