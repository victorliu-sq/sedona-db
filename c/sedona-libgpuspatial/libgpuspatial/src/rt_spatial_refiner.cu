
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
#include "gpuspatial/mem/rert_elastic_memory.hpp"  // ReRT-Mux
#include "gpuspatial/mem/rert_memory_ledger.hpp"  // ReRT-Mux
#include "gpuspatial/rt/rert_launch_gate.hpp"  // ReRT-Mux
#include "gpuspatial/rt/rert_launch_stats.hpp"  // ReRT-Mux
#include "gpuspatial/rt/rert_sm_groups.hpp"  // ReRT-Mux
#include "gpuspatial/loader/parallel_wkb_loader.hpp"
#include "gpuspatial/refine/rert_probe_geometries_cache.hpp"  // ReRT-Mux
#include "gpuspatial/refine/rt_spatial_refiner.cuh"
#include "gpuspatial/relate/relate_engine.cuh"
#include "gpuspatial/utils/logger.hpp"

#include "rt/shaders/shader_id.hpp"

#include "gpuspatial/rt/rert_cuda_contexts.hpp"  // ReRT-Mux
#include "rmm/cuda_stream_pool.hpp"
#include "rmm/exec_policy.hpp"

#include <thrust/gather.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <future>
#include <locale>
#include <numeric>
#include <optional>
#include <vector>

#define OPTIX_MAX_RAYS (1lu << 30)

namespace gpuspatial {

namespace detail {
template <typename INDEX_IT>
void ReorderIndices(rmm::cuda_stream_view stream, INDEX_IT index_begin,
                    INDEX_IT index_end,
                    rmm::device_uvector<uint32_t>& sorted_uniq_indices,
                    rmm::device_uvector<uint32_t>& reordered_indices) {
  auto sorted_begin = sorted_uniq_indices.begin();
  auto sorted_end = sorted_uniq_indices.end();
  thrust::transform(rmm::exec_policy_nosync(stream), index_begin, index_end,
                    reordered_indices.begin(), [=] __device__(uint32_t val) -> uint32_t {
                      auto it =
                          thrust::lower_bound(thrust::seq, sorted_begin, sorted_end, val);
                      return cuda::std::distance(sorted_begin, it);
                    });
}

template <typename LoaderT, typename DeviceGeomT>
struct PipelineSlot {
  rmm::cuda_stream_view stream;
  std::unique_ptr<LoaderT> loader;
  std::future<DeviceGeomT> prep_future;

  RTSpatialRefiner::IndicesMap indices_map;

  // These will be moved out after every batch
  rmm::device_uvector<uint32_t> d_batch_build_indices;
  rmm::device_uvector<uint32_t> d_batch_probe_indices;

  PipelineSlot(rmm::cuda_stream_view s, const std::shared_ptr<ThreadPool>& tp,
               typename LoaderT::Config config)
      : stream(s), d_batch_build_indices(0, s), d_batch_probe_indices(0, s) {
    loader = std::make_unique<LoaderT>(tp);
    loader->Init(config);
  }
};
}  // namespace detail

RTSpatialRefiner::RTSpatialRefiner(const RTSpatialRefinerConfig& config)
    : config_(config) {
  thread_pool_ = std::make_shared<ThreadPool>(config_.parsing_threads);
  stream_pool_ = std::make_unique<rmm::cuda_stream_pool>(config_.concurrency);
  CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, config_.stack_size_bytes));
  wkb_loader_ = std::make_unique<loader_t>(thread_pool_);

  ParallelWkbLoader<point_t, index_t>::Config loader_config;

  loader_config.memory_quota = config_.wkb_parser_memory_quota;

  wkb_loader_->Init(loader_config);
  // ReRT-Mux: gpu.rert_cache_index_reuse_refine_bvh, as it is when this refiner is created
  if (RertReuseRefineBvhSwitch().load()) {
    rert_refine_bvh_ = std::make_unique<RertRefineBvh<index_t>>();
    rert_refine_bvh_->kept = rert::ElasticMemory::NextKept();  // RERT_DEVICE_POOL
  }
}

void RTSpatialRefiner::Clear() {
  // ReRT-Mux: a stream of the index's or refiner's own, not CUDA's default stream.  Work on the default stream
  // waits for the work of every other stream of the process, and theirs waits for it: with several queries in
  // the process each such call stopped all of them.
  auto stream = rert_stream();
#ifdef GPUSPATIAL_PROFILING
  push_build_ms_ = 0.0;
  finish_building_ms_ = 0.0;
#endif
  wkb_loader_->Clear(stream);
  build_geometries_.Clear(stream);
  if (rert_refine_bvh_) rert_refine_bvh_->Reset();  // ReRT-Mux
  stream.sync();  // ReRT-Mux: the next call may be on another stream
}

void RTSpatialRefiner::PushBuild(const ArrowArrayView* build_array) {
  rert::LaunchGate::OrdinaryScope rert_gate;  // ReRT-Mux: RERT_LAUNCH_GATE
  // ReRT-Mux: stage marker for the end-to-end time breakdown (NVTX range, a no-op without GPUSPATIAL_MARKERS or GPUSPATIAL_PROFILING)
  Instrument::Range rert_range("rert:wkb_to_gpu");
  RertMemoryLedgerScope rert_ledger("refiner.push_build", build_array->length);  // ReRT-Mux: a = build geometries
  rert::CoreDispatch::Section rert_section("refiner.push_build", rert_join_, build_array->length);  // ReRT-Mux
  auto stream = rert_stream();  // ReRT-Mux: not the default stream, see Clear
#ifdef GPUSPATIAL_PROFILING
  Stopwatch sw(true);
#endif
  wkb_loader_->Parse(stream, build_array, 0, build_array->length);
  stream.sync();  // ReRT-Mux: the next call may be on another stream
#ifdef GPUSPATIAL_PROFILING
  stream.sync();
  push_build_ms_ += sw.stop();
#endif
}

void RTSpatialRefiner::FinishBuilding() {
  rert::LaunchGate::OrdinaryScope rert_gate;  // ReRT-Mux: RERT_LAUNCH_GATE
  // ReRT-Mux: stage marker for the end-to-end time breakdown (NVTX range, a no-op without GPUSPATIAL_MARKERS or GPUSPATIAL_PROFILING)
  Instrument::Range rert_range("rert:wkb_to_gpu");
  RertMemoryLedgerScope rert_ledger("refiner.finish_building");  // ReRT-Mux
  rert::CoreDispatch::Section rert_section("refiner.finish_building", rert_join_);  // ReRT-Mux
  auto stream = rert_stream();  // ReRT-Mux: not the default stream, see Clear
#ifdef GPUSPATIAL_PROFILING
  Stopwatch sw(true);
#endif
  build_geometries_ = std::move(wkb_loader_->Finish(stream));
  if (rert_refine_bvh_) rert_refine_bvh_->Reset();  // ReRT-Mux: new build side
  stream.sync();
#ifdef GPUSPATIAL_PROFILING
  finish_building_ms_ = sw.stop();
  GPUSPATIAL_LOG_INFO(
      "RTSpatialRefiner %p (Free %zu MB), Profiling Results. PushBuild: %.2lf ms, FinishBuilding: %.2lf ms",
      this, rmm::available_device_memory().first / 1024 / 1024, push_build_ms_,
      finish_building_ms_);
#endif
  GPUSPATIAL_LOG_INFO(
      "RTSpatialRefiner %p (Free %zu MB), FinishBuilding Refiner, Total geoms: %zu", this,
      rmm::available_device_memory().first / 1024 / 1024,
      build_geometries_.num_features());
}

uint32_t RTSpatialRefiner::Refine(const ArrowArrayView* probe_array, Predicate predicate,
                                  uint32_t* build_indices, uint32_t* probe_indices,
                                  uint32_t len) {
  if (len == 0) {
    return 0;
  }
  rert::LaunchGate::OrdinaryScope rert_gate;  // ReRT-Mux: RERT_LAUNCH_GATE

  if (config_.pipeline_batches > 1) {
    return RefinePipelined(probe_array, predicate, build_indices, probe_indices, len);
  }

  // ReRT-Mux: stage markers for the end-to-end time breakdown, one after the other: the probe side's WKB to the
  // device, the refinement, the results back (NVTX ranges, no-ops without GPUSPATIAL_MARKERS or GPUSPATIAL_PROFILING)
  std::optional<Instrument::Range> rert_range;
  rert_range.emplace("rert:wkb_to_gpu");
  RertMemoryLedgerScope rert_ledger("refiner.refine", len);  // ReRT-Mux: a = candidate pairs
  rert::CoreDispatch::Section rert_section("refiner.refine", rert_join_, len);  // ReRT-Mux
  std::optional<rert::CoreDispatch::Section> rert_section_step;                 // ReRT-Mux: its three parts
  rert_section_step.emplace("refiner.refine.load", rert_join_, len);
  // ReRT-Mux: the three steps of a refinement, one after the other (the same as the stage markers)
  std::optional<RertMemoryLedgerScope> rert_step;
  rert_step.emplace("refiner.refine.load");
#ifdef GPUSPATIAL_PROFILING
  Stopwatch sw(true);
#endif
  SpatialRefinerContext ctx;
  ctx.cuda_stream = rert_stream();
  // ReRT-Mux: RERT_SM_GROUPS, a refinement on the SMs issues everything on a stream of its group
  rert::SmGroups::Call rert_call(len, rert::CoreDispatch::Get().enabled(rert::CoreDispatch::kRefine));
  if (rert_call.on()) ctx.cuda_stream = rmm::cuda_stream_view(rert_call.stream());
  std::optional<rert::LaunchStats::Step> rert_stats;  // ReRT-Mux: RERT_LAUNCH_STATS
  rert_stats.emplace("refine.load", ctx.cuda_stream.value());

  IndicesMap probe_indices_map;
  rmm::device_uvector<uint32_t> d_probe_indices(len, ctx.cuda_stream);

  CUDA_CHECK(cudaMemcpyAsync(d_probe_indices.data(), probe_indices,
                             sizeof(uint32_t) * len, cudaMemcpyHostToDevice,
                             ctx.cuda_stream));

  buildIndicesMap(ctx.cuda_stream, d_probe_indices.begin(), d_probe_indices.end(),
                  probe_indices_map);
  ctx.cuda_stream.synchronize();  // Ensure h_uniq_indices is ready before parsing

  // ReRT-Mux: RERT_CACHE_PROBE_GEOMETRIES, the device geometries of these probe rows from an earlier refinement
  // (rert_probe_geometries_cache.hpp); rert_probe_geoms stays nullptr when the switch is off
  using rert_probe_cache_t = RertProbeGeometriesCache<dev_geometries_t>;
  std::shared_ptr<const dev_geometries_t> rert_probe_geoms;
  RertProbeGeometriesKey rert_probe_key;
  bool rert_probe_cache = RertCacheProbeGeometriesMB() > 0 && probe_array->null_count == 0;
  if (rert_probe_cache) {
    for (auto row : probe_indices_map.h_uniq_indices) {
      auto item = ArrowArrayViewGetBytesUnsafe(probe_array, row);
      rert_probe_key.Add(item.data.as_uint8, item.size_bytes);
    }
    // RERT_CUDA_CONTEXTS: a context's own copy; RERT_SHARED_DEVICE_DATA: one copy, read from every context
    rert_probe_key.cuda_context = rert::SharedDeviceData() ? 0 : rert::CudaContexts::ThreadSlot();
    rert_probe_geoms = rert_probe_cache_t::instance().Find(rert_probe_key);
    if (rert_probe_geoms) rert_probe_cache_t::Log("hit", rert_probe_key);
  } else if (RertCacheProbeGeometriesMB() > 0) {
    rert_probe_cache_t::Log("bypass", rert_probe_key);
  }
  if (!rert_probe_geoms) {
    rert::KeptMemory rert_kept(rert_probe_cache);  // RERT_DEVICE_POOL: the cache keeps what is parsed here
    loader_t loader(thread_pool_);
    loader_t::Config loader_config;
    loader_config.memory_quota = config_.wkb_parser_memory_quota / config_.concurrency;

    loader.Init(loader_config);
    loader.Parse(ctx.cuda_stream, probe_array, probe_indices_map.h_uniq_indices.begin(),
                 probe_indices_map.h_uniq_indices.end());
    auto rert_parsed =
        std::make_shared<dev_geometries_t>(std::move(loader.Finish(ctx.cuda_stream)));
    if (rert_probe_cache) {
      ctx.cuda_stream.synchronize();  // other CUDA streams will read these
      bool kept = rert_probe_cache_t::instance().Insert(rert_probe_key, rert_parsed);
      rert_probe_cache_t::Log(kept ? "miss" : "full", rert_probe_key);
    }
    rert_probe_geoms = std::move(rert_parsed);
  }
  const dev_geometries_t& probe_geoms = *rert_probe_geoms;

#ifdef GPUSPATIAL_PROFILING
  ctx.cuda_stream.synchronize();
  ctx.parse_ms = sw.stop();
#endif

  GPUSPATIAL_LOG_INFO(
      "RTSpatialRefiner %p (Free %zu MB), Loaded Geometries, ProbeArray %ld, Loaded %u, Type %s",
      this, rmm::available_device_memory().first / 1024 / 1024, probe_array->length,
      probe_geoms.num_features(),
      GeometryTypeToString(probe_geoms.get_geometry_type()).c_str());

  rert_range.emplace("rert:refine");
  rert_step.emplace("refiner.refine.evaluate");  // ReRT-Mux
  rert_section_step.reset();
  rert_section_step.emplace("refiner.refine.evaluate", rert_join_, len);  // ReRT-Mux
  rert_stats.emplace("refine.evaluate", ctx.cuda_stream.value());  // ReRT-Mux
#ifdef GPUSPATIAL_PROFILING
  sw.start();
#endif
  RelateEngine<point_t, index_t> relate_engine(&build_geometries_,
                                               rert_engine());
  RelateEngine<point_t, index_t>::Config re_config;

  re_config.memory_quota = config_.relate_engine_memory_quota / config_.concurrency;
  re_config.bvh_fast_build = config_.prefer_fast_build;
  re_config.bvh_compact = config_.compact;

  relate_engine.set_config(re_config);
  relate_engine.set_rert_refine_bvh(rert_refine_bvh_.get());  // ReRT-Mux

  rmm::device_uvector<uint32_t> d_build_indices(len, ctx.cuda_stream);
  CUDA_CHECK(cudaMemcpyAsync(d_build_indices.data(), build_indices,
                             sizeof(uint32_t) * len, cudaMemcpyHostToDevice,
                             ctx.cuda_stream));

  GPUSPATIAL_LOG_INFO(
      "RTSpatialRefiner %p (Free %zu MB), Evaluating %u Geometry Pairs with Predicate %s",
      this, rmm::available_device_memory().first / 1024 / 1024, len,
      PredicateToString(predicate));

  relate_engine.Evaluate(ctx.cuda_stream, probe_geoms, predicate, d_build_indices,
                         probe_indices_map.d_reordered_indices);
  auto new_size = d_build_indices.size();
#ifdef GPUSPATIAL_PROFILING
  ctx.cuda_stream.synchronize();
  ctx.refine_ms = sw.stop();
  sw.start();
#endif
  rert_range.emplace("rert:copy_result");
  rert_step.emplace("refiner.refine.copy_result");  // ReRT-Mux
  rert_section_step.reset();
  rert_section_step.emplace("refiner.refine.copy_result", rert_join_, len);  // ReRT-Mux
  rert_stats.emplace("refine.copy_result", ctx.cuda_stream.value());  // ReRT-Mux
  d_probe_indices.resize(new_size, ctx.cuda_stream);

  thrust::gather(rmm::exec_policy_nosync(ctx.cuda_stream),
                 probe_indices_map.d_reordered_indices.begin(),
                 probe_indices_map.d_reordered_indices.end(),
                 probe_indices_map.d_uniq_indices.begin(), d_probe_indices.begin());

  if (config_.sort_probe_indices) {
    thrust::sort_by_key(rmm::exec_policy_nosync(ctx.cuda_stream), d_probe_indices.begin(),
                        d_probe_indices.end(), d_build_indices.begin());
  }

  CUDA_CHECK(cudaMemcpyAsync(build_indices, d_build_indices.data(),
                             sizeof(uint32_t) * new_size, cudaMemcpyDeviceToHost,
                             ctx.cuda_stream));

  CUDA_CHECK(cudaMemcpyAsync(probe_indices, d_probe_indices.data(),
                             sizeof(uint32_t) * new_size, cudaMemcpyDeviceToHost,
                             ctx.cuda_stream));
  ctx.cuda_stream.synchronize();
#ifdef GPUSPATIAL_PROFILING
  ctx.copy_res_ms = sw.stop();

  GPUSPATIAL_LOG_INFO(
      "RTSpatialRefiner %p (Free %zu MB), Profiling Results. Parse: %.2lf ms, Refine: %.2lf ms, Copy Results: %.2lf ms",
      this, rmm::available_device_memory().first / 1024 / 1024, len, ctx.parse_ms,
      ctx.refine_ms, ctx.copy_res_ms);
#endif
  return new_size;
}

uint32_t RTSpatialRefiner::RefinePipelined(const ArrowArrayView* probe_array,
                                           Predicate predicate, uint32_t* build_indices,
                                           uint32_t* probe_indices, uint32_t len) {
  if (len == 0) return 0;
  rert::LaunchGate::OrdinaryScope rert_gate;  // ReRT-Mux: RERT_LAUNCH_GATE
  RertMemoryLedgerScope rert_ledger("refiner.refine_pipelined", len);  // ReRT-Mux: a = candidate pairs
  rert::CoreDispatch::Section rert_section("refiner.refine_pipelined", rert_join_, len);  // ReRT-Mux
  auto main_stream = rert_stream();

  rmm::device_uvector<uint32_t> d_build_indices(len, main_stream);
  rmm::device_uvector<uint32_t> d_probe_indices(len, main_stream);

  CUDA_CHECK(cudaMemcpyAsync(d_build_indices.data(), build_indices,
                             sizeof(uint32_t) * len, cudaMemcpyHostToDevice,
                             main_stream.get()));
  CUDA_CHECK(cudaMemcpyAsync(d_probe_indices.data(), probe_indices,
                             sizeof(uint32_t) * len, cudaMemcpyHostToDevice,
                             main_stream.get()));

  thrust::sort_by_key(rmm::exec_policy_nosync(main_stream), d_probe_indices.begin(),
                      d_probe_indices.end(), d_build_indices.begin());

  rmm::device_uvector<uint32_t> d_final_build_indices(len, main_stream);
  rmm::device_uvector<uint32_t> d_final_probe_indices(len, main_stream);

  uint32_t tail_offset = 0;

  // Capture device ID for thread safety
  int device_id;
  CUDA_CHECK(cudaGetDevice(&device_id));

  // Pipeline Config
  const int NUM_SLOTS = 2;
  int n_batches = config_.pipeline_batches;
  size_t batch_size = (len + n_batches - 1) / n_batches;

  GPUSPATIAL_LOG_INFO(
      "RTSpatialRefiner %p, Pipeline Refinement. Total Len %u, Batches %d, Batch Size %zu",
      this, len, n_batches, batch_size);

  // Resource allocation for slots
  using loader_t = ParallelWkbLoader<point_t, index_t>;
  loader_t::Config loader_config;
  loader_config.memory_quota =
      config_.wkb_parser_memory_quota / config_.concurrency / NUM_SLOTS;

  rmm::cuda_stream_pool local_pool(NUM_SLOTS);
  std::vector<std::unique_ptr<detail::PipelineSlot<loader_t, dev_geometries_t>>> slots;

  for (int i = 0; i < NUM_SLOTS; ++i) {
    slots.push_back(std::make_unique<detail::PipelineSlot<loader_t, dev_geometries_t>>(
        local_pool.get_stream(), thread_pool_, loader_config));
  }

  // Engine Setup (Shared across slots)
  RelateEngine<point_t, index_t> relate_engine(&build_geometries_,
                                               rert_engine());
  RelateEngine<point_t, index_t>::Config re_config;
  re_config.memory_quota =
      config_.relate_engine_memory_quota / config_.concurrency / NUM_SLOTS;
  re_config.bvh_fast_build = config_.prefer_fast_build;
  re_config.bvh_compact = config_.compact;
  relate_engine.set_config(re_config);
  relate_engine.set_rert_refine_bvh(rert_refine_bvh_.get());  // ReRT-Mux

  // --- BACKGROUND TASK (CPU Phase) ---
  // This lambda handles: buildIndicesMap + WKB Parsing
  auto prepare_batch_task = [&](detail::PipelineSlot<loader_t, dev_geometries_t>* slot,
                                size_t offset, size_t count) {
    // 1. Critical: Set context for this thread
    CUDA_CHECK(cudaSetDevice(device_id));
    // ReRT-Mux: stage marker for the end-to-end time breakdown (NVTX range, a no-op without GPUSPATIAL_MARKERS or GPUSPATIAL_PROFILING)
    Instrument::Range rert_range("rert:wkb_to_gpu");

    // 2. Wait for GPU to finish previous work on this slot
    slot->stream.synchronize();

    // 3. Prepare Indices (CPU + H2D)
    const uint32_t* batch_probe_ptr = d_probe_indices.data() + offset;
    buildIndicesMap(slot->stream, batch_probe_ptr, batch_probe_ptr + count,
                    slot->indices_map);

    // 4. Parse WKB (CPU Heavy)
    slot->loader->Clear(slot->stream);
    slot->stream.synchronize();  // Ensure h_uniq_indices is ready!

    slot->loader->Parse(slot->stream, probe_array,
                        slot->indices_map.h_uniq_indices.begin(),
                        slot->indices_map.h_uniq_indices.end());

    // Return future geometries (H2D copy happens on Finish)
    return slot->loader->Finish(slot->stream);
  };

  main_stream.sync();  // Ensure allocation is done before main loop

  // --- PIPELINE PRIMING ---
  // Start processing Batch 0 immediately in background
  size_t first_batch_len = std::min(batch_size, (size_t)len);
  slots[0]->prep_future = std::async(std::launch::async, prepare_batch_task,
                                     slots[0].get(), 0, first_batch_len);

  // --- MAIN PIPELINE LOOP ---
  for (size_t offset = 0; offset < len; offset += batch_size) {
    int curr_idx = (offset / batch_size) % NUM_SLOTS;
    int next_idx = (curr_idx + 1) % NUM_SLOTS;
    auto& curr_slot = slots[curr_idx];
    auto& next_slot = slots[next_idx];
    size_t current_batch_len = std::min(batch_size, len - offset);

    // 1. WAIT & RETRIEVE: Get Geometries from Background Task
    // This will block only if CPU work for this batch is slower than GPU work for
    // previous batch
    dev_geometries_t probe_geoms;
    if (curr_slot->prep_future.valid()) {
      probe_geoms = std::move(curr_slot->prep_future.get());
    }

    // 2. KICKOFF NEXT: Start CPU work for Batch (N+1)
    size_t next_offset = offset + batch_size;
    if (next_offset < len) {
      size_t next_len = std::min(batch_size, len - next_offset);
      next_slot->prep_future = std::async(std::launch::async, prepare_batch_task,
                                          next_slot.get(), next_offset, next_len);
    }

    // 3. GPU EXECUTION PHASE
    const uint32_t* batch_build_ptr = d_build_indices.data() + offset;

    // Copy build indices for this batch
    curr_slot->d_batch_build_indices.resize(current_batch_len, curr_slot->stream);
    CUDA_CHECK(cudaMemcpyAsync(curr_slot->d_batch_build_indices.data(), batch_build_ptr,
                               sizeof(uint32_t) * current_batch_len,
                               cudaMemcpyDeviceToDevice, curr_slot->stream));

    // Relate/Refine
    // Note: Evaluate filters d_batch_build_indices in-place
    {
      // ReRT-Mux: stage marker for the end-to-end time breakdown (NVTX range, a no-op without GPUSPATIAL_MARKERS or GPUSPATIAL_PROFILING)
      Instrument::Range rert_range("rert:refine");
      relate_engine.Evaluate(curr_slot->stream, probe_geoms, predicate,
                             curr_slot->d_batch_build_indices,
                             curr_slot->indices_map.d_reordered_indices);
    }

    // 4. GATHER & APPEND RESULTS
    // We need the size to know how much to gather
    size_t new_size = curr_slot->d_batch_build_indices.size();

    if (new_size > 0) {
      // Gather original probe indices
      curr_slot->d_batch_probe_indices.resize(new_size, curr_slot->stream);
      thrust::gather(rmm::exec_policy_nosync(curr_slot->stream),
                     curr_slot->indices_map.d_reordered_indices.begin(),
                     curr_slot->indices_map.d_reordered_indices.end(),
                     curr_slot->indices_map.d_uniq_indices.begin(),
                     curr_slot->d_batch_probe_indices.begin());

      // Append to Final Buffers (Device-to-Device Copy)
      CUDA_CHECK(cudaMemcpyAsync(d_final_build_indices.data() + tail_offset,
                                 curr_slot->d_batch_build_indices.data(),
                                 sizeof(uint32_t) * new_size, cudaMemcpyDeviceToDevice,
                                 curr_slot->stream));

      CUDA_CHECK(cudaMemcpyAsync(d_final_probe_indices.data() + tail_offset,
                                 curr_slot->d_batch_probe_indices.data(),
                                 sizeof(uint32_t) * new_size, cudaMemcpyDeviceToDevice,
                                 curr_slot->stream));

      tail_offset += new_size;
    }
  }

  // --- FINALIZATION ---

  // Wait for all streams to finish writing to final buffers
  for (auto& slot : slots) {
    slot->stream.synchronize();
  }

  // Shrink probe vector to actual size for sorting
  d_final_probe_indices.resize(tail_offset, main_stream);
  d_final_build_indices.resize(tail_offset, main_stream);

  if (config_.sort_probe_indices) {
    thrust::sort_by_key(rmm::exec_policy_nosync(main_stream),
                        d_final_probe_indices.begin(),
                        d_final_probe_indices.end(),  // Sort only valid range
                        d_final_build_indices.begin());
  }

  // Final Copy to Host
  CUDA_CHECK(cudaMemcpyAsync(build_indices, d_final_build_indices.data(),
                             sizeof(uint32_t) * tail_offset, cudaMemcpyDeviceToHost,
                             main_stream.get()));

  CUDA_CHECK(cudaMemcpyAsync(probe_indices, d_final_probe_indices.data(),
                             sizeof(uint32_t) * tail_offset, cudaMemcpyDeviceToHost,
                             main_stream.get()));

  main_stream.sync();
  return tail_offset;
}

template <typename INDEX_IT>
void RTSpatialRefiner::buildIndicesMap(rmm::cuda_stream_view stream, INDEX_IT index_begin,
                                       INDEX_IT index_end,
                                       IndicesMap& indices_map) const {
  auto len = cuda::std::distance(index_begin, index_end);
  auto& d_uniq_indices = indices_map.d_uniq_indices;
  auto& h_uniq_indices = indices_map.h_uniq_indices;

  d_uniq_indices.resize(len, stream);
  CUDA_CHECK(cudaMemcpyAsync(d_uniq_indices.data(), index_begin, sizeof(uint32_t) * len,
                             cudaMemcpyDeviceToDevice, stream));

  thrust::sort(rmm::exec_policy_nosync(stream), d_uniq_indices.begin(),
               d_uniq_indices.end());
  auto uniq_end = thrust::unique(rmm::exec_policy_nosync(stream), d_uniq_indices.begin(),
                                 d_uniq_indices.end());
  auto uniq_size = cuda::std::distance(d_uniq_indices.begin(), uniq_end);

  d_uniq_indices.resize(uniq_size, stream);
  h_uniq_indices.resize(uniq_size);

  CUDA_CHECK(cudaMemcpyAsync(h_uniq_indices.data(), d_uniq_indices.data(),
                             sizeof(uint32_t) * uniq_size, cudaMemcpyDeviceToHost,
                             stream));

  auto& d_reordered_indices = indices_map.d_reordered_indices;

  d_reordered_indices.resize(len, stream);
  detail::ReorderIndices(stream, index_begin, index_end, d_uniq_indices,
                         d_reordered_indices);
}

// ReRT-Mux
void RertSetReuseRefineBvh(bool enable) { RertReuseRefineBvhSwitch().store(enable); }

// ReRT-Mux: RERT_SCHEDULER reclaim (rert_probe_geometries_cache.hpp)
uint64_t RertCacheClock() { return RertCacheClockTick(); }

// ReRT-Mux: RERT_SCHEDULER reclaim
uint64_t RertProbeGeometriesOldest() {
  return RertProbeGeometriesCache<RTSpatialRefiner::rert_probe_geometries_t>::instance().Oldest();
}

// ReRT-Mux: RERT_SCHEDULER reclaim
bool RertProbeGeometriesDropOldest() {
  return RertProbeGeometriesCache<RTSpatialRefiner::rert_probe_geometries_t>::instance().DropOldest();
}

std::unique_ptr<SpatialRefiner> CreateRTSpatialRefiner(
    const RTSpatialRefinerConfig& config) {
  auto refiner = std::make_unique<RTSpatialRefiner>(config);
  GPUSPATIAL_LOG_INFO(
      "Create RTSpatialRefiner %p, fast_build = %d, compact = %d, "
      "parsing_threads = %u, concurrency = %u, pipeline_batches = %u, "
      "wkb_parser_memory_quota = %.2f, relate_engine_memory_quota = %.2f",
      refiner.get(), config.prefer_fast_build, config.compact, config.parsing_threads,
      config.concurrency, config.pipeline_batches, config.wkb_parser_memory_quota,
      config.relate_engine_memory_quota);
  return std::move(refiner);
}

}  // namespace gpuspatial
