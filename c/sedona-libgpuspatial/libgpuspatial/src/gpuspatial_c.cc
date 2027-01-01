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

#include "gpuspatial/gpuspatial_c.h"
#include "gpuspatial/index/rt_spatial_index.hpp"
#include "gpuspatial/index/spatial_index.hpp"
#include "gpuspatial/mem/memory_manager.hpp"
#include "gpuspatial/refine/rt_spatial_refiner.hpp"
#include "gpuspatial/rt/rert_core_dispatch.hpp"  // ReRT-Mux
#include "gpuspatial/rt/rert_cuda_context_stats.hpp"  // ReRT-Mux
#include "gpuspatial/mem/rert_elastic_memory.hpp"  // ReRT-Mux
#include "gpuspatial/rt/rert_cuda_contexts.hpp"
#include "gpuspatial/rt/rert_launch_stats.hpp"  // ReRT-Mux
#include "gpuspatial/rt/rert_shared_device_data.hpp"  // ReRT-Mux  // ReRT-Mux
#include "gpuspatial/rt/rt_engine.hpp"
#include "gpuspatial/utils/exception.hpp"

#include "nanoarrow/nanoarrow.hpp"

#include <threads.h>
#include <algorithm>
#include <cstring>
#include <memory>

// -----------------------------------------------------------------------------
// INTERNAL HELPERS
// -----------------------------------------------------------------------------
// This is what the private_data points to for the public C interfaces
template <typename T>
struct GpuSpatialWrapper {
  T payload;
  std::string last_error;  // Pointer to std::string to store last error message
};

// The unified error handling wrapper
// Func: The lambda containing the logic
template <typename T, typename Func>
int SafeExecute(GpuSpatialWrapper<T>* wrapper, Func&& func) {
  try {
    func();
    wrapper->last_error.clear();
    return 0;
  } catch (const std::exception& e) {
    wrapper->last_error = std::string(e.what());
    return EINVAL;
  } catch (...) {
    wrapper->last_error = "Unknown internal error";
    return EINVAL;
  }
}

// -----------------------------------------------------------------------------
// IMPLEMENTATION
// -----------------------------------------------------------------------------

// ReRT-Mux: the CUDA context a call on an index or a refiner runs in: the object's own, or with
// RERT_SHARED_DEVICE_DATA the one the calling thread chose (GpuSpatialRertSetCudaContext)
static int RertCallSlot(int object_slot) {
  return gpuspatial::rert::SharedDeviceData() ? gpuspatial::rert::CudaContexts::NextSlot() : object_slot;
}

struct GpuSpatialRuntimeExporter {
  struct Payload {
    std::shared_ptr<gpuspatial::RTEngine> rt_engine;
    int device_id;
    // ReRT-Mux: RERT_CUDA_CONTEXTS, the engines of contexts 1 .. K-1 (rt_engine is context 0's)
    std::vector<std::shared_ptr<gpuspatial::RTEngine>> rert_engines;
    const std::shared_ptr<gpuspatial::RTEngine>& rert_engine(int slot) const {
      return slot == 0 ? rt_engine : rert_engines[slot - 1];
    }
    // ReRT-Mux: before any GPU work on an object of context `slot` (one context: the device, as before)
    void rert_use(int slot) const {
      if (gpuspatial::rert::CudaContextCount() > 1) {
        gpuspatial::rert::CudaContexts::instance().Use(slot);
      } else {
        CUDA_CHECK(cudaSetDevice(device_id));
      }
    }
  };

  using private_data_t = GpuSpatialWrapper<Payload>;
  static void Export(struct GpuSpatialRuntime* out) {
    private_data_t* private_data =
        new private_data_t{Payload{std::make_shared<gpuspatial::RTEngine>()}, ""};
    out->init = CInit;
    out->release = CRelease;
    out->get_last_error = CGetLastError;
    out->private_data = private_data;
  }

  static int CInit(GpuSpatialRuntime* self, GpuSpatialRuntimeConfig* config) {
    return SafeExecute(static_cast<private_data_t*>(self->private_data), [&] {
      std::string ptx_root(config->ptx_root);
      auto rt_config = gpuspatial::get_default_rt_config(ptx_root);

      CUDA_CHECK(cudaSetDevice(config->device_id));
      gpuspatial::rert::CudaContexts::instance().Init(config->device_id);  // ReRT-Mux

      gpuspatial::MemoryManager::instance().Init(config->use_cuda_memory_pool,
                                                 config->cuda_memory_pool_init_precent);

      auto& payload = static_cast<private_data_t*>(self->private_data)->payload;
      payload.rt_engine->Init(rt_config);
      // ReRT-Mux: RERT_CUDA_CONTEXTS, an engine (OptiX context, modules, pipelines) in every other context
      for (int slot = 1; slot < gpuspatial::rert::CudaContextCount(); slot++) {
        gpuspatial::rert::CudaContexts::instance().Use(slot);
        payload.rert_engines.push_back(std::make_shared<gpuspatial::RTEngine>());
        payload.rert_engines.back()->Init(rt_config);
      }
      gpuspatial::rert::CudaContexts::instance().Use(0);
    });
  }

  static void CRelease(GpuSpatialRuntime* self) {
    gpuspatial::MemoryManager::instance().Shutdown();
    delete static_cast<private_data_t*>(self->private_data);
    self->private_data = nullptr;
  }

  static const char* CGetLastError(GpuSpatialRuntime* self) {
    auto* private_data = static_cast<private_data_t*>(self->private_data);
    return private_data->last_error.c_str();
  }
};

void GpuSpatialRuntimeCreate(struct GpuSpatialRuntime* runtime) {
  GpuSpatialRuntimeExporter::Export(runtime);
}

using runtime_data_t = GpuSpatialRuntimeExporter::private_data_t;

struct GpuSpatialIndexFloat2DExporter {
  using scalar_t = float;
  static constexpr int n_dim = 2;
  using self_t = SedonaFloatIndex2D;
  using spatial_index_t = gpuspatial::SpatialIndex<scalar_t, n_dim>;

  struct Payload {
    std::unique_ptr<spatial_index_t> index;
    runtime_data_t* rdata;
    int rert_slot = 0;  // ReRT-Mux: the CUDA context this index lives in
    uint64_t rert_join = 0;  // ReRT-Mux: its join, for RERT_SM_TRAVERSAL_LOG
    bool rert_kept = false;  // ReRT-Mux: RERT_DEVICE_POOL, a cache will keep it (its memory is not working memory)
  };

  struct ResultBuffer {
    std::vector<uint32_t> build_indices;
    std::vector<uint32_t> probe_indices;
    ResultBuffer() = default;

    ResultBuffer(const ResultBuffer&) = delete;
    ResultBuffer& operator=(const ResultBuffer&) = delete;

    ResultBuffer(ResultBuffer&&) = default;
    ResultBuffer& operator=(ResultBuffer&&) = default;
  };

  using private_data_t = GpuSpatialWrapper<Payload>;
  using context_t = GpuSpatialWrapper<ResultBuffer>;

  static void Export(const struct GpuSpatialIndexConfig* config,
                     struct SedonaFloatIndex2D* out) {
    auto* rdata = static_cast<runtime_data_t*>(config->runtime->private_data);

    gpuspatial::RTSpatialIndexConfig index_config;
    // ReRT-Mux: RERT_SM_TRAVERSAL_LOG, a line for the making of an index (its join is known once it is made)
    gpuspatial::rert::CoreDispatch::Section rert_section("index.create", 0);

    const int rert_slot = gpuspatial::rert::CudaContexts::NextSlot();  // ReRT-Mux
    index_config.rt_engine = rdata->payload.rert_engine(rert_slot);
    if (gpuspatial::rert::SharedDeviceData()) {  // ReRT-Mux: every context's engine
      for (int slot = 0; slot < gpuspatial::rert::CudaContextCount(); slot++) {
        index_config.rert_engines.push_back(rdata->payload.rert_engine(slot));
      }
    }
    index_config.concurrency = config->concurrency;

    // Create SpatialIndex may involve GPU operations, set device here
    rdata->payload.rert_use(rert_slot);

    auto uniq_index = gpuspatial::CreateRTSpatialIndex<float, 2>(index_config);
    const uint64_t rert_join = gpuspatial::rert::CoreDispatch::LastJoinOfThread();  // ReRT-Mux
    gpuspatial::rert::CoreDispatch::ThreadJoin() = rert_join;

    out->clear = &CClear;
    out->create_context = &CCreateContext;
    out->destroy_context = &CDestroyContext;
    out->push_build = &CPushBuild;
    out->finish_building = &CFinishBuilding;
    out->probe = &CProbe;
    out->get_last_error = &CGetLastError;
    out->context_get_last_error = &CContextGetLastError;
    out->release = &CRelease;
    out->private_data =
        new private_data_t{Payload{std::move(uniq_index), rdata, rert_slot, rert_join,
                                   gpuspatial::rert::ElasticMemory::NextKept()},
                           ""};
  }

  static void CCreateContext(struct SedonaSpatialIndexContext* context) {
    context->private_data = new context_t();
  }

  static void CDestroyContext(struct SedonaSpatialIndexContext* context) {
    delete static_cast<context_t*>(context->private_data);
    context->private_data = nullptr;
  }

  static int CClear(self_t* self) {
    gpuspatial::rert::CoreDispatch::Section rert_section(  // ReRT-Mux: RERT_SM_TRAVERSAL_LOG
        "index.clear", static_cast<private_data_t*>(self->private_data)->payload.rert_join);
    return SafeExecute(static_cast<private_data_t*>(self->private_data),
                       [=] { use_index(self).Clear(); });
  }

  static int CPushBuild(self_t* self, const float* buf, uint32_t n_rects) {
    gpuspatial::rert::CudaContextStats::Call rert_call(RertCallSlot(
        static_cast<private_data_t*>(self->private_data)->payload.rert_slot));  // ReRT-Mux
    gpuspatial::rert::KeptMemory rert_kept(  // ReRT-Mux: RERT_DEVICE_POOL
        static_cast<private_data_t*>(self->private_data)->payload.rert_kept);
    return SafeExecute(static_cast<private_data_t*>(self->private_data), [&] {
      auto* rects = reinterpret_cast<const spatial_index_t::box_t*>(buf);
      use_index(self).PushBuild(rects, n_rects);
    });
  }

  static int CFinishBuilding(self_t* self) {
    gpuspatial::rert::CudaContextStats::Call rert_call(RertCallSlot(
        static_cast<private_data_t*>(self->private_data)->payload.rert_slot));  // ReRT-Mux
    gpuspatial::rert::LaunchStats::Scope rert_launch_stats("build_index", 0, false);  // ReRT-Mux: RERT_LAUNCH_STATS
    gpuspatial::rert::KeptMemory rert_kept(  // ReRT-Mux: RERT_DEVICE_POOL
        static_cast<private_data_t*>(self->private_data)->payload.rert_kept);
    return SafeExecute(static_cast<private_data_t*>(self->private_data),
                       [&] { use_index(self).FinishBuilding(); });
  }

  static int CProbe(self_t* self, SedonaSpatialIndexContext* context, const float* buf,
                    uint32_t n_rects,
                    int (*callback)(const uint32_t* build_indices,
                                    const uint32_t* probe_indices, uint32_t length,
                                    void* user_data),
                    void* user_data) {
    gpuspatial::rert::CudaContextStats::Call rert_call(RertCallSlot(
        static_cast<private_data_t*>(self->private_data)->payload.rert_slot));  // ReRT-Mux
    gpuspatial::rert::LaunchStats::Scope rert_launch_stats("probe", 0, false);  // ReRT-Mux: RERT_LAUNCH_STATS
    auto* p_ctx = static_cast<context_t*>(context->private_data);
    // Do not use SafeExecute because this method is thread-safe and we don't want to set
    // last_error for the whole index if one thread encounters an error
    try {
      auto* rects = reinterpret_cast<const spatial_index_t::box_t*>(buf);
      auto& buff = p_ctx->payload;
      use_index(self).Probe(rects, n_rects, &buff.build_indices, &buff.probe_indices);

      return callback(buff.build_indices.data(), buff.probe_indices.data(),
                      buff.build_indices.size(), user_data);
    } catch (const std::exception& e) {  // user should call context_get_last_error
      p_ctx->last_error = std::string(e.what());
      return EINVAL;
    } catch (...) {
      p_ctx->last_error = "Unknown internal error";
      return EINVAL;
    }
  }

  // ReRT-Mux: CProbe with the query points given as their WKB; ENOTSUP if they are refused
  static int CRertProbePointWkb(self_t* self, SedonaSpatialIndexContext* context,
                                const uint8_t* const* runs, const uint32_t* run_points,
                                uint32_t n_runs,
                                int (*callback)(const uint32_t* build_indices,
                                                const uint32_t* probe_indices,
                                                uint32_t length, void* user_data),
                                void* user_data) {
    gpuspatial::rert::CudaContextStats::Call rert_call(RertCallSlot(
        static_cast<private_data_t*>(self->private_data)->payload.rert_slot));  // ReRT-Mux
    gpuspatial::rert::LaunchStats::Scope rert_launch_stats("probe", 0, false);  // ReRT-Mux: RERT_LAUNCH_STATS
    auto* p_ctx = static_cast<context_t*>(context->private_data);
    try {
      auto& buff = p_ctx->payload;
      if (!use_index(self).RertProbePointWkb(runs, run_points, n_runs,
                                             &buff.build_indices, &buff.probe_indices)) {
        return ENOTSUP;
      }
      return callback(buff.build_indices.data(), buff.probe_indices.data(),
                      buff.build_indices.size(), user_data);
    } catch (const std::exception& e) {
      p_ctx->last_error = std::string(e.what());
      return EINVAL;
    } catch (...) {
      p_ctx->last_error = "Unknown internal error";
      return EINVAL;
    }
  }

  static void CGetBuildIndicesBuffer(struct SedonaSpatialIndexContext* context,
                                     uint32_t** build_indices,
                                     uint32_t* build_indices_length) {
    auto* ctx = static_cast<context_t*>(context->private_data);
    *build_indices = ctx->payload.build_indices.data();
    *build_indices_length = ctx->payload.build_indices.size();
  }

  // ReRT-Mux: CProbe with the query points given as the views of their WKB (RERT_POINTS_ONE_PASS); ENOTSUP if
  // they are refused
  static int CRertProbePointViews(self_t* self, SedonaSpatialIndexContext* context,
                                  const uint8_t* views, uint32_t n_views,
                                  const uint8_t* const* buffers, const uint64_t* buffer_bytes,
                                  uint32_t n_buffers,
                                  int (*callback)(const uint32_t* build_indices,
                                                  const uint32_t* probe_indices,
                                                  uint32_t length, void* user_data),
                                  void* user_data) {
    gpuspatial::rert::CudaContextStats::Call rert_call(RertCallSlot(
        static_cast<private_data_t*>(self->private_data)->payload.rert_slot));  // ReRT-Mux
    gpuspatial::rert::LaunchStats::Scope rert_launch_stats("probe", 0, false);  // ReRT-Mux: RERT_LAUNCH_STATS
    auto* p_ctx = static_cast<context_t*>(context->private_data);
    try {
      auto& buff = p_ctx->payload;
      if (!use_index(self).RertProbePointViews(views, n_views, buffers, buffer_bytes, n_buffers,
                                               &buff.build_indices, &buff.probe_indices)) {
        return ENOTSUP;
      }
      return callback(buff.build_indices.data(), buff.probe_indices.data(),
                      buff.build_indices.size(), user_data);
    } catch (const std::exception& e) {
      p_ctx->last_error = std::string(e.what());
      return EINVAL;
    } catch (...) {
      p_ctx->last_error = "Unknown internal error";
      return EINVAL;
    }
  }

  static void CGetProbeIndicesBuffer(struct SedonaSpatialIndexContext* context,
                                     uint32_t** probe_indices,
                                     uint32_t* probe_indices_length) {
    auto* ctx = static_cast<context_t*>(context->private_data);
    *probe_indices = ctx->payload.probe_indices.data();
    *probe_indices_length = ctx->payload.probe_indices.size();
  }

  static const char* CGetLastError(self_t* self) {
    auto* private_data = static_cast<private_data_t*>(self->private_data);
    return private_data->last_error.c_str();
  }

  static const char* CContextGetLastError(SedonaSpatialIndexContext* self) {
    auto* private_data = static_cast<context_t*>(self->private_data);
    return private_data->last_error.c_str();
  }

  static void CRelease(self_t* self) {
    auto* rert_data = static_cast<private_data_t*>(self->private_data);
    gpuspatial::rert::CoreDispatch::Section rert_section(  // ReRT-Mux: RERT_SM_TRAVERSAL_LOG
        "index.release", rert_data != nullptr ? rert_data->payload.rert_join : 0);
    if (rert_data != nullptr) rert_data->payload.rdata->payload.rert_use(rert_data->payload.rert_slot);
    delete static_cast<private_data_t*>(self->private_data);
    self->private_data = nullptr;
  }

  static spatial_index_t& use_index(self_t* self) {
    auto* private_data = static_cast<private_data_t*>(self->private_data);
    auto* r_data = private_data->payload.rdata;

    r_data->payload.rert_use(RertCallSlot(private_data->payload.rert_slot));  // ReRT-Mux
    return *(private_data->payload.index);
  }
};

int GpuSpatialIndexFloat2DCreate(struct SedonaFloatIndex2D* index,
                                 const struct GpuSpatialIndexConfig* config) {
  try {
    GpuSpatialIndexFloat2DExporter::Export(config, index);
  } catch (std::exception& e) {
    GPUSPATIAL_LOG_ERROR("Failed to create GpuSpatialIndexFloat2D: %s", e.what());
    return EINVAL;
  }
  return 0;
}

struct GpuSpatialRefinerExporter {
  struct Payload {
    std::unique_ptr<gpuspatial::SpatialRefiner> refiner;
    nanoarrow::UniqueArrayView build_array_view;
    runtime_data_t* rdata;
    int rert_slot = 0;  // ReRT-Mux: the CUDA context this refiner lives in
    uint64_t rert_join = 0;  // ReRT-Mux: its join, for RERT_SM_TRAVERSAL_LOG
    bool rert_kept = false;  // ReRT-Mux: RERT_DEVICE_POOL, a cache will keep it (its memory is not working memory)
  };
  using private_data_t = GpuSpatialWrapper<Payload>;

  static void Export(const GpuSpatialRefinerConfig* config,
                     struct SedonaSpatialRefiner* out) {
    auto* rdata = static_cast<runtime_data_t*>(config->runtime->private_data);

    gpuspatial::RTSpatialRefinerConfig refiner_config;
    // ReRT-Mux: RERT_SM_TRAVERSAL_LOG, a line for the making of a refiner (made after its join's index, by the
    // same thread)
    const uint64_t rert_join = gpuspatial::rert::CoreDispatch::LastJoinOfThread();
    gpuspatial::rert::CoreDispatch::Section rert_section("refiner.create", rert_join);

    const int rert_slot = gpuspatial::rert::CudaContexts::NextSlot();  // ReRT-Mux
    refiner_config.rt_engine = rdata->payload.rert_engine(rert_slot);
    if (gpuspatial::rert::SharedDeviceData()) {  // ReRT-Mux: every context's engine
      for (int slot = 0; slot < gpuspatial::rert::CudaContextCount(); slot++) {
        refiner_config.rert_engines.push_back(rdata->payload.rert_engine(slot));
      }
    }
    refiner_config.concurrency = config->concurrency;
    refiner_config.compact = config->compress_bvh;
    refiner_config.pipeline_batches = config->pipeline_batches;

    // Create Refinner may involve GPU operations, set device here
    rdata->payload.rert_use(rert_slot);

    auto refiner = gpuspatial::CreateRTSpatialRefiner(refiner_config);

    out->clear = &CClear;
    out->init_build_schema = &CInitBuildSchema;
    out->push_build = &CPushBuild;
    out->finish_building = &CFinishBuilding;
    out->refine = &CRefine;
    out->get_last_error = &CGetLastError;
    out->release = &CRelease;
    out->private_data = new private_data_t{
        Payload{std::move(refiner), nanoarrow::UniqueArrayView(), rdata, rert_slot, rert_join,
                gpuspatial::rert::ElasticMemory::NextKept()},
        ""};
  }

  static int CClear(SedonaSpatialRefiner* self) {
    gpuspatial::rert::CoreDispatch::Section rert_section(  // ReRT-Mux: RERT_SM_TRAVERSAL_LOG
        "refiner.clear", static_cast<private_data_t*>(self->private_data)->payload.rert_join);
    return SafeExecute(static_cast<private_data_t*>(self->private_data),
                       [&] { use_refiner(self).Clear(); });
  }

  static int CInitBuildSchema(SedonaSpatialRefiner* self,
                              const ArrowSchema* build_schema) {
    return SafeExecute(static_cast<private_data_t*>(self->private_data), [&] {
      auto* private_data = static_cast<private_data_t*>(self->private_data);
      ArrowError arrow_error;
      if (ArrowArrayViewInitFromSchema(private_data->payload.build_array_view.get(),
                                       build_schema, &arrow_error) != NANOARROW_OK) {
        throw std::runtime_error("ArrowArrayViewInitFromSchema error " +
                                 std::string(arrow_error.message));
      }
    });
  }

  static int CPushBuild(SedonaSpatialRefiner* self, const ArrowArray* build_array) {
    gpuspatial::rert::CudaContextStats::Call rert_call(RertCallSlot(
        static_cast<private_data_t*>(self->private_data)->payload.rert_slot));  // ReRT-Mux
    gpuspatial::rert::LaunchStats::Scope rert_launch_stats("push_refiner", 0, false);  // ReRT-Mux: RERT_LAUNCH_STATS
    gpuspatial::rert::KeptMemory rert_kept(  // ReRT-Mux: RERT_DEVICE_POOL
        static_cast<private_data_t*>(self->private_data)->payload.rert_kept);
    return SafeExecute(static_cast<private_data_t*>(self->private_data), [&] {
      auto* private_data = static_cast<private_data_t*>(self->private_data);
      auto* array_view = private_data->payload.build_array_view.get();
      ArrowError arrow_error;

      if (ArrowArrayViewSetArray(array_view, build_array, &arrow_error) != NANOARROW_OK) {
        throw std::runtime_error("ArrowArrayViewSetArray error " +
                                 std::string(arrow_error.message));
      }

      use_refiner(self).PushBuild(array_view);
    });
  }

  static int CFinishBuilding(SedonaSpatialRefiner* self) {
    gpuspatial::rert::CudaContextStats::Call rert_call(RertCallSlot(
        static_cast<private_data_t*>(self->private_data)->payload.rert_slot));  // ReRT-Mux
    gpuspatial::rert::LaunchStats::Scope rert_launch_stats("build_refiner", 0, false);  // ReRT-Mux: RERT_LAUNCH_STATS
    gpuspatial::rert::KeptMemory rert_kept(  // ReRT-Mux: RERT_DEVICE_POOL
        static_cast<private_data_t*>(self->private_data)->payload.rert_kept);
    return SafeExecute(static_cast<private_data_t*>(self->private_data),
                       [&] { use_refiner(self).FinishBuilding(); });
  }

  static int CRefine(SedonaSpatialRefiner* self, const ArrowSchema* probe_schema,
                     const ArrowArray* probe_array,
                     SedonaSpatialRelationPredicate predicate, uint32_t* build_indices,
                     uint32_t* probe_indices, uint32_t indices_size,
                     uint32_t* new_indices_size) {
    gpuspatial::rert::CudaContextStats::Call rert_call(RertCallSlot(
        static_cast<private_data_t*>(self->private_data)->payload.rert_slot));  // ReRT-Mux
    gpuspatial::rert::LaunchStats::Scope rert_launch_stats("refine", 0, false);  // ReRT-Mux: RERT_LAUNCH_STATS
    return SafeExecute(static_cast<private_data_t*>(self->private_data), [&] {
      // We need to create a local ArrayView to make sure this method is thread-safe
      ArrowError arrow_error;
      nanoarrow::UniqueArrayView probe_array_view;
      if (ArrowArrayViewInitFromSchema(probe_array_view.get(), probe_schema,
                                       &arrow_error) != NANOARROW_OK) {
        throw std::runtime_error("ArrowArrayViewInitFromSchema error " +
                                 std::string(arrow_error.message));
      }
      if (ArrowArrayViewSetArray(probe_array_view.get(), probe_array, &arrow_error) !=
          NANOARROW_OK) {
        throw std::runtime_error("ArrowArrayViewSetArray error " +
                                 std::string(arrow_error.message));
      }

      *new_indices_size = use_refiner(self).Refine(
          probe_array_view.get(), static_cast<gpuspatial::Predicate>(predicate),
          build_indices, probe_indices, indices_size);
    });
  }

  static const char* CGetLastError(SedonaSpatialRefiner* self) {
    auto* private_data = static_cast<private_data_t*>(self->private_data);
    return private_data->last_error.c_str();
  }

  static void CRelease(SedonaSpatialRefiner* self) {
    auto* rert_data = static_cast<private_data_t*>(self->private_data);
    gpuspatial::rert::CoreDispatch::Section rert_section(  // ReRT-Mux: RERT_SM_TRAVERSAL_LOG
        "refiner.release", rert_data != nullptr ? rert_data->payload.rert_join : 0);
    if (rert_data != nullptr) rert_data->payload.rdata->payload.rert_use(rert_data->payload.rert_slot);
    delete static_cast<private_data_t*>(self->private_data);
    self->private_data = nullptr;
  }

  static gpuspatial::SpatialRefiner& use_refiner(SedonaSpatialRefiner* self) {
    auto* private_data = static_cast<private_data_t*>(self->private_data);
    auto* r_data = private_data->payload.rdata;

    r_data->payload.rert_use(RertCallSlot(private_data->payload.rert_slot));  // ReRT-Mux
    return *(private_data->payload.refiner);
  }
};

// ReRT-Mux
int GpuSpatialRertProbePointViews(struct SedonaFloatIndex2D* self,
                                  struct SedonaSpatialIndexContext* context,
                                  const uint8_t* views, uint32_t n_views,
                                  const uint8_t* const* buffers,
                                  const uint64_t* buffer_bytes, uint32_t n_buffers,
                                  int (*callback)(const uint32_t* build_indices,
                                                  const uint32_t* probe_indices,
                                                  uint32_t length, void* user_data),
                                  void* user_data) {
  return GpuSpatialIndexFloat2DExporter::CRertProbePointViews(
      self, context, views, n_views, buffers, buffer_bytes, n_buffers, callback, user_data);
}

// ReRT-Mux
int GpuSpatialRertProbePointWkb(struct SedonaFloatIndex2D* self,
                                struct SedonaSpatialIndexContext* context,
                                const uint8_t* const* runs, const uint32_t* run_points,
                                uint32_t n_runs,
                                int (*callback)(const uint32_t* build_indices,
                                                const uint32_t* probe_indices,
                                                uint32_t length, void* user_data),
                                void* user_data) {
  return GpuSpatialIndexFloat2DExporter::CRertProbePointWkb(self, context, runs,
                                                            run_points, n_runs, callback,
                                                            user_data);
}

// ReRT-Mux
int GpuSpatialRertCudaContexts(void) { return gpuspatial::rert::CudaContextCount(); }

// ReRT-Mux
void GpuSpatialRertSetCudaContext(int slot) {
  const int k = gpuspatial::rert::CudaContextCount();
  gpuspatial::rert::CudaContexts::NextSlot() = slot < 0 ? 0 : slot % k;
}

// ReRT-Mux
void GpuSpatialRertMemory(uint64_t* device_free, uint64_t* in_use, uint64_t* in_use_of_running_joins) {
  auto& elastic = gpuspatial::rert::ElasticMemory::instance();
  *device_free = elastic.enabled() ? elastic.device_free_for_joins() : 0;
  *in_use = elastic.in_use();
  *in_use_of_running_joins = elastic.in_use_of_running_joins();
}

// ReRT-Mux
void GpuSpatialRertJoinBegin(uint64_t join) { gpuspatial::rert::ElasticMemory::instance().JoinBegin(join); }

// ReRT-Mux
void GpuSpatialRertJoinEnd(uint64_t join, uint64_t* peak, uint64_t* held, uint64_t* held_in_pool) {
  gpuspatial::rert::ElasticMemory::instance().JoinEnd(join, peak, held, held_in_pool);
}

// ReRT-Mux: RERT_DEVICE_POOL
void GpuSpatialRertSetKeptMemory(bool kept) { gpuspatial::rert::ElasticMemory::NextKept() = kept; }

// ReRT-Mux
void GpuSpatialRertJoinEnter(uint64_t join) { gpuspatial::rert::ElasticMemory::ThreadJoin() = join; }

// ReRT-Mux: RERT_SCHEDULER reclaim
uint64_t GpuSpatialRertCacheClock(void) { return gpuspatial::RertCacheClock(); }

// ReRT-Mux: RERT_SCHEDULER reclaim
uint64_t GpuSpatialRertProbeCacheOldest(void) { return gpuspatial::RertProbeGeometriesOldest(); }

// ReRT-Mux: RERT_SCHEDULER reclaim
int GpuSpatialRertProbeCacheDropOldest(void) {
  try {
    return gpuspatial::RertProbeGeometriesDropOldest() ? 1 : 0;
  } catch (...) {
    return 0;
  }
}

// ReRT-Mux
void GpuSpatialRertSetReuseRefineBvh(bool enable) {
  gpuspatial::RertSetReuseRefineBvh(enable);
}

int GpuSpatialRefinerCreate(SedonaSpatialRefiner* refiner,
                            const GpuSpatialRefinerConfig* config) {
  try {
    GpuSpatialRefinerExporter::Export(config, refiner);
  } catch (std::exception& e) {
    GPUSPATIAL_LOG_ERROR("Failed to create GpuSpatialRefiner: %s", e.what());
    return EINVAL;
  }
  return 0;
}
