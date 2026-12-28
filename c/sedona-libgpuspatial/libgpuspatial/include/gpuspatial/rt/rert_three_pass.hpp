// ReRT-Mux: host side of the three-pass measurement (see rert_three_pass.cuh).  Off unless the environment has
// RERT_THREE_PASS=<csv file>.  Then every RTEngine::Render call is serialized and runs its launch three times, each
// timed from the launch call to the end of a cudaStreamSynchronize: shader disabled, probe, full.  One CSV line per
// launch:
//   micros,shader,dim_x,dim_y,dim_z,disabled_ms,probe_ms,full_ms,traces,is_calls,is_own_ring,segments
// The last four are -1 unless RERT_THREE_PASS_STATS=1 and the launch is a point-in-polygon one (rert_three_pass.cuh).
// With RERT_THREE_PASS_REPEAT=n the two disabled passes run n times before the full one (one line each, the full
// time on the last).  The shares are, as in Re-RTBench: ray generation = probe / full, traversal = (disabled - probe)
// / full, shader = (full - disabled) / full.
#pragma once
#include "gpuspatial/rt/rert_three_pass.cuh"
#include "gpuspatial/utils/array_view.hpp"
#include "gpuspatial/utils/cuda_utils.hpp"
#include "gpuspatial/utils/exception.hpp"

#include "rmm/device_buffer.hpp"
#include "rmm/device_uvector.hpp"

#include <cuda_runtime.h>
#include <optix_types.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>

namespace gpuspatial {
namespace rert {

class ThreePass {
 public:
  static bool Enabled() { return State().file != nullptr; }

  // launch() starts the launch on cuda_stream, as RTEngine::Render does without this measurement.
  template <typename ENGINE_T, typename LAUNCH_FN>
  static void Run(const ENGINE_T& engine, cudaStream_t cuda_stream, const std::string& id,
                  dim3 dim, const ArrayView<char>& params, LAUNCH_FN&& launch) {
    auto& state = State();
    std::lock_guard<std::mutex> lock(state.mutex);
    OptixTraversableHandle probe = Probe(engine, cuda_stream);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream));
    auto set_pass = [&](uint32_t pass, unsigned long long* stats = nullptr) {
      detail::RertThreePassHeader header;
      header.pass = pass;
      header.stats = stats;
      header.probe_handle = probe;
      CUDA_CHECK(cudaMemcpy(const_cast<ArrayView<char>&>(params).data(), &header,
                            sizeof(header), cudaMemcpyHostToDevice));
    };
    auto timed = [&]() {
      auto begin = std::chrono::steady_clock::now();
      launch();
      CUDA_CHECK(cudaStreamSynchronize(cuda_stream));
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                       begin)
          .count();
    };
    for (int i = 0; i < state.repeat; i++) {
      set_pass(1);
      double disabled_ms = timed();
      set_pass(2);
      double probe_ms = timed();
      double full_ms = -1;
      long long stats[4] = {-1, -1, -1, -1};
      if (i == state.repeat - 1 && state.stats &&
          id.find("polygon_point_query") != std::string::npos) {
        if (state.d_stats == nullptr) {
          CUDA_CHECK(cudaMalloc(&state.d_stats, sizeof(stats)));
        }
        CUDA_CHECK(cudaMemset(state.d_stats, 0, sizeof(stats)));
        set_pass(0, static_cast<unsigned long long*>(state.d_stats));
        timed();
        CUDA_CHECK(cudaMemcpy(stats, state.d_stats, sizeof(stats), cudaMemcpyDeviceToHost));
      }
      if (i == state.repeat - 1) {
        set_pass(0);
        full_ms = timed();
      }
      auto micros = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
      std::fprintf(state.file, "%lld,%s,%u,%u,%u,%.4f,%.4f,%.4f,%lld,%lld,%lld,%lld\n",
                   static_cast<long long>(micros), id.c_str(), dim.x, dim.y, dim.z,
                   disabled_ms, probe_ms, full_ms, stats[0], stats[1], stats[2], stats[3]);
    }
    std::fflush(state.file);
  }

 private:
  struct StateT {
    std::mutex mutex;
    FILE* file = nullptr;
    int repeat = 1;
    bool stats = false;
    void* d_stats = nullptr;
    std::map<const void*, OptixTraversableHandle> probes;
  };

  static StateT& State() {
    static StateT* state = [] {
      auto* s = new StateT();
      const char* path = std::getenv("RERT_THREE_PASS");
      if (path != nullptr && path[0] != '\0') {
        s->file = std::fopen(path, "a");
        if (s->file != nullptr) {
          std::fprintf(s->file,
                       "micros,shader,dim_x,dim_y,dim_z,disabled_ms,probe_ms,full_ms,traces,is_calls,"
                       "is_own_ring,segments\n");
        }
      }
      const char* stats = std::getenv("RERT_THREE_PASS_STATS");
      s->stats = stats != nullptr && stats[0] == '1';
      const char* repeat = std::getenv("RERT_THREE_PASS_REPEAT");
      if (repeat != nullptr && std::atoi(repeat) > 0) s->repeat = std::atoi(repeat);
      return s;
    }();
    return *state;
  }

  // One box far away from every ray: no ray enters it.  Built once per engine and kept for the process's life.
  template <typename ENGINE_T>
  static OptixTraversableHandle Probe(const ENGINE_T& engine, cudaStream_t cuda_stream) {
    auto& state = State();
    auto it = state.probes.find(&engine);
    if (it != state.probes.end()) return it->second;
    OptixAabb box;
    box.minX = box.minY = box.minZ = 1.0e30f;
    box.maxX = box.maxY = box.maxZ = 1.1e30f;
    auto* aabbs = new rmm::device_uvector<OptixAabb>(1, rmm::cuda_stream_view(cuda_stream));
    CUDA_CHECK(cudaMemcpy(aabbs->data(), &box, sizeof(box), cudaMemcpyHostToDevice));
    auto* buffer = new rmm::device_buffer();
    OptixTraversableHandle handle = engine.BuildAccelCustom(
        cuda_stream, ArrayView<OptixAabb>(aabbs->data(), aabbs->size()), *buffer);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream));
    state.probes[&engine] = handle;
    return handle;
  }
};

}  // namespace rert
}  // namespace gpuspatial
