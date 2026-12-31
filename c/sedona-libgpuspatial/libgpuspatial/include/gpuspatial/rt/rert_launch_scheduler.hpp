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
#pragma once
// ReRT-Mux: RERT_LAUNCH_SCHEDULER=1, every OptiX launch of the process goes through one scheduler, and the
// scheduler cuts a large launch into pieces.
//
// The GPU does not interrupt a launch: a launch that another query starts waits until the running one has ended,
// however long that one is.  So a query does not start its launch itself.  RTEngine::Render hands the launch to
// the scheduler as a request (the shader, the CUDA context of the thread, the number of rays), and the scheduler
// decides what goes to the GPU next:
//   - a request of at most RERT_LAUNCH_PIECE_RAYS rays (default 500000) is one launch, started at once;
//   - a larger request enters the queue of its CUDA context and leaves it in pieces of at most that many rays.
//     One piece is on the GPU at a time; the next piece starts when that one has ended.  A context's requests go
//     in the order they came; between contexts, the piece that was asked for first goes first.
// The thread that made the request carries out each piece (its CUDA context is current there and the launch is on
// its stream) and waits for the piece to end before it asks for the next one.
//
// A piece is a launch of the same pipeline with the same parameters, except for two fields of the header that
// every launch-parameter struct starts with (rert_three_pass.cuh): piece_first and piece_end, the elements of the
// whole launch that this piece covers.  The ray generation programs add piece_first to their launch index.  The
// scheduler cuts along x only, so it assumes the launch's width is its number of elements (true for every launch
// of this library below 2^30 elements).
//
// When the process ends, one line per shader on stderr: the requests, how many were cut, into how many pieces, how
// long a piece took (median, longest) and how long the cut requests waited for their turn.
// Unset or 0: RTEngine::Render starts every launch itself, as the library comes.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "gpuspatial/rt/rert_cuda_contexts.hpp"
#include "gpuspatial/rt/rert_three_pass.cuh"
#include "gpuspatial/utils/exception.hpp"

namespace gpuspatial {
namespace rert {

class LaunchScheduler {
  using clock = std::chrono::steady_clock;
  static double MsSince(clock::time_point t) {
    return std::chrono::duration<double, std::milli>(clock::now() - t).count();
  }

 public:
  static LaunchScheduler& Get() {
    static LaunchScheduler scheduler;
    return scheduler;
  }
  bool enabled() const { return piece_rays_ > 0; }

  // RTEngine::Render with the scheduler on.  launch(width) starts a launch of that width on cuda_stream with the
  // parameters at `params`, as Render does without the scheduler.
  template <typename LAUNCH_FN>
  void Run(cudaStream_t cuda_stream, const std::string& shader, dim3 dim, void* params,
           size_t params_size, LAUNCH_FN&& launch) {
    const size_t rays_per_x = static_cast<size_t>(dim.y) * dim.z;
    const size_t rays = dim.x * rays_per_x;
    if (rays <= piece_rays_ || params_size < sizeof(detail::RertThreePassHeader)) {
      CountWhole(shader, rays);
      launch(dim.x);
      return;
    }
    // the parameters as the caller wrote them (the caller's copy to the device is on this stream)
    std::vector<char> host(params_size);
    CUDA_CHECK(cudaMemcpyAsync(host.data(), params, params_size, cudaMemcpyDeviceToHost,
                               cuda_stream));
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream));
    auto* header = reinterpret_cast<detail::RertThreePassHeader*>(host.data());
    const unsigned int piece_x =
        static_cast<unsigned int>(std::max<size_t>(1, piece_rays_ / rays_per_x));

    Request request(*this, shader, CudaContexts::ThreadSlot(), rays);
    for (unsigned int first = 0; first < dim.x;) {
      const unsigned int width = std::min(piece_x, dim.x - first);
      request.Take(width * rays_per_x);  // waits here for the scheduler's go
      header->piece_first = first;
      header->piece_end = first + width;
      CUDA_CHECK(cudaMemcpyAsync(params, host.data(), params_size, cudaMemcpyHostToDevice,
                                 cuda_stream));
      launch(width);
      CUDA_CHECK(cudaStreamSynchronize(cuda_stream));
      request.Done();
      first += width;
    }
    header->piece_first = 0;
    header->piece_end = 0;
    CUDA_CHECK(cudaMemcpyAsync(params, host.data(), params_size, cudaMemcpyHostToDevice,
                               cuda_stream));
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream));
  }

 private:
  // A launch of more rays than a piece: in the queue of its context from construction to destruction.
  class Request {
   public:
    Request(LaunchScheduler& scheduler, const std::string& shader, int context, size_t rays)
        : scheduler_(scheduler), shader_(shader), context_(context) {
      std::lock_guard<std::mutex> lock(scheduler_.mutex_);
      scheduler_.queues_[context_].push_back(this);
      scheduler_.rays_queued_ += rays;
      auto& stats = scheduler_.stats_[shader_];
      stats.cut++;
      stats.cut_rays += rays;
    }
    ~Request() {
      std::lock_guard<std::mutex> lock(scheduler_.mutex_);
      auto& queue = scheduler_.queues_[context_];
      queue.erase(std::find(queue.begin(), queue.end(), this));
      if (on_gpu_) {  // a launch threw: its piece no longer holds the GPU's place
        scheduler_.pieces_on_gpu_--;
        scheduler_.rays_on_gpu_ -= piece_rays_;
      }
      scheduler_.changed_.notify_all();
    }
    // Returns when the scheduler lets this request's next piece, of `rays` rays, go to the GPU.
    void Take(size_t rays) {
      auto asked = clock::now();
      std::unique_lock<std::mutex> lock(scheduler_.mutex_);
      asked_ = ++scheduler_.order_;
      scheduler_.changed_.wait(lock, [&] { return scheduler_.Next() == this; });
      asked_ = 0;
      piece_rays_ = rays;
      on_gpu_ = true;
      scheduler_.pieces_on_gpu_++;
      scheduler_.rays_on_gpu_ += rays;
      scheduler_.rays_queued_ -= rays;
      scheduler_.stats_[shader_].waited_ms += MsSince(asked);
      piece_start_ = clock::now();
    }
    // The piece has ended on the GPU.
    void Done() {
      const double ms = MsSince(piece_start_);
      std::lock_guard<std::mutex> lock(scheduler_.mutex_);
      on_gpu_ = false;
      scheduler_.pieces_on_gpu_--;
      scheduler_.rays_on_gpu_ -= piece_rays_;
      scheduler_.stats_[shader_].piece_ms.push_back(static_cast<float>(ms));
      scheduler_.changed_.notify_all();
    }

   private:
    friend class LaunchScheduler;
    LaunchScheduler& scheduler_;
    const std::string shader_;
    const int context_;
    uint64_t asked_ = 0;  // the order in which pieces were asked for; 0: not asking
    size_t piece_rays_ = 0;
    bool on_gpu_ = false;
    clock::time_point piece_start_;
  };

  // The request whose piece goes next, or nullptr: the GPU has its piece, or nobody asks.  Called with mutex_.
  Request* Next() const {
    if (pieces_on_gpu_ >= kPiecesOnGpu) return nullptr;
    Request* next = nullptr;
    for (const auto& queue : queues_) {
      if (queue.second.empty()) continue;
      Request* head = queue.second.front();
      if (head->asked_ != 0 && (next == nullptr || head->asked_ < next->asked_)) next = head;
    }
    return next;
  }

  void CountWhole(const std::string& shader, size_t rays) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& stats = stats_[shader];
    stats.whole++;
    stats.whole_rays += rays;
  }

  LaunchScheduler() {
    const char* on = std::getenv("RERT_LAUNCH_SCHEDULER");
    if (on == nullptr || std::atoll(on) <= 0) return;
    const char* piece = std::getenv("RERT_LAUNCH_PIECE_RAYS");
    piece_rays_ = piece != nullptr && std::atoll(piece) > 0 ? std::atoll(piece) : 500000;
  }
  ~LaunchScheduler() {
    if (!enabled()) return;
    std::fprintf(stderr, "rert_launch_scheduler: pieces of at most %zu rays, %d on the GPU at a time\n",
                 piece_rays_, kPiecesOnGpu);
    for (auto& entry : stats_) {
      auto& s = entry.second;
      std::sort(s.piece_ms.begin(), s.piece_ms.end());
      const size_t slash = entry.first.find_last_of('/');
      std::fprintf(stderr,
                   "rert_launch_scheduler: %s: %llu launches not cut (%llu rays), %llu cut (%llu rays) into "
                   "%zu pieces, piece ms median %.3f longest %.3f, waited ms %.1f\n",
                   entry.first.c_str() + (slash == std::string::npos ? 0 : slash + 1),
                   s.whole, s.whole_rays, s.cut, s.cut_rays, s.piece_ms.size(),
                   s.piece_ms.empty() ? 0.0 : s.piece_ms[s.piece_ms.size() / 2],
                   s.piece_ms.empty() ? 0.0 : s.piece_ms.back(), s.waited_ms);
    }
  }

  struct Stats {
    unsigned long long whole = 0, whole_rays = 0, cut = 0, cut_rays = 0;
    std::vector<float> piece_ms;
    double waited_ms = 0;
  };

  static constexpr int kPiecesOnGpu = 1;
  size_t piece_rays_ = 0;  // 0: the scheduler is off
  std::mutex mutex_;
  std::condition_variable changed_;
  std::map<int, std::deque<Request*>> queues_;  // CUDA context -> its requests that are not finished
  uint64_t order_ = 0;
  int pieces_on_gpu_ = 0;
  // the scheduler's account, in rays: in pieces that are on the GPU, and in queued requests not yet started
  size_t rays_on_gpu_ = 0, rays_queued_ = 0;
  std::map<std::string, Stats> stats_;
};

}  // namespace rert
}  // namespace gpuspatial
