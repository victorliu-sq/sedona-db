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
// ReRT-Mux: RERT_SM_GROUPS=<S>, two fixed groups of SMs for the ray-tracing steps that run on the SMs
// (RERT_SM_TRAVERSAL, rt/rert_core_dispatch.hpp).
//
// With every step on all the SMs, a small step that is issued while large ones are on the device waits for SMs.
// Here the SMs of the GPU are split once into two CUDA green contexts: a small group of S SMs and a large group
// of the rest (an L4 has 58 SMs: RERT_SM_GROUPS=8 gives 50 + 8).  A step is a tree built on the SMs or a walk of
// one; its size is its boxes or its rays.  The rule:
//   a step of more than kSmallStepMax (100,000)   the large group
//   a step of at most kSmallStepMax               the large group while no step of the first kind is on it,
//                                                 else the small group
// The rule sees the size of a step and what is running, not which query the step belongs to.  A step is not cut
// into parts, and the groups do not change.
//
// RERT_SM_BUILDS_WITH_SMALL=1 (a trial): a tree build of any size is placed like a small step.  A build is a
// chain of short kernels, each of which the thread waits for; a large walk is one long kernel.  On the same SMs
// every kernel of the chain waits behind the long kernels of the other queries.
// RERT_SM_LARGE_STEPS=<k>: at most k steps of the first kind on the large group at a time; a further one waits,
// and of those that wait the one with the fewest boxes or rays goes next.  Each such step can fill the SMs of
// the group by itself, so steps that are there together only share them and all end late; one after the other,
// with the same work, they end earlier on average, most so with the shortest first.  Unset or 0: no limit.  A
// step that waits counts as on the large group for the second line of the rule.
//
// How a step gets to its group: its kernels are issued on a stream of the group's green context
// (cuGreenCtxStreamCreate).  The calling thread keeps its CUDA context and the device memory is the same.  A Lease
// waits for the caller's stream first (the step's inputs were issued there) and for the group's stream when it
// ends (what follows on the caller's stream reads the step's results).  Steps that are in a group at the same
// time each have a stream of their own, as they have without groups.
//
// What else a call does on the device (copies, sorts, counts: many small kernels around its steps) goes on a
// stream of a group as well, see Call: of the small group for a call of at most kSmallStepMax boxes or pairs, of
// the large group for a larger one.  On a stream of the thread's own context that work could use every SM, the
// small group's too, and waited behind the large steps like a small step without groups.  Only with
// RERT_SM_TRAVERSAL=sm, where no step of the call is an OptiX launch (OptiX cannot use a green context's stream).
// The build side of a join stays on a stream of the thread's context: it builds an OptiX BVH.
//
// Unset or 0: no groups; a Lease hands back the caller's stream and waits for nothing.
// Not for use with RERT_CUDA_CONTEXTS: the groups belong to the device's primary context.
// RERT_SM_TRAVERSAL_LOG: the `where` of a step's line names its group: sm_large (a large step), sm_large_idle
// (a small step on the large group), sm_small (a small step on the small group).
#include "gpuspatial/rt/rert_core_dispatch.hpp"

#include "rmm/cuda_stream_view.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpuspatial {
namespace rert {

class SmGroups {
 public:
  static constexpr size_t kSmallStepMax = 100000;
  enum Group { kNone = -1, kLarge = 0, kSmall = 1 };

  static SmGroups& Get() {
    static SmGroups groups;
    return groups;
  }
  bool enabled() const { return small_sms_ > 0; }

  // One step of n boxes or rays whose inputs were issued on `stream`: the stream its kernels go on, for the
  // lifetime of the lease.
  class Lease {
   public:
    Lease(const rmm::cuda_stream_view& stream, size_t n, bool build = false) : caller_(stream) {
      auto& groups = Get();
      if (!groups.enabled()) return;
      stream.synchronize();
      groups.Place(groups.builds_with_small_ && build ? 0 : n, *this);
    }
    ~Lease() {
      if (group_ == kNone) return;
      cudaStreamSynchronize(own_);
      Get().Return(*this);
    }
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    rmm::cuda_stream_view stream() const {
      return group_ == kNone ? caller_ : rmm::cuda_stream_view(own_);
    }
    // the SMs of the step's group; 0 without groups (the step may use all the SMs of the thread's context)
    uint32_t sms() const { return sms_; }

   private:
    friend class SmGroups;
    rmm::cuda_stream_view caller_;
    int group_ = kNone;
    bool large_step_ = false;
    cudaStream_t own_ = nullptr;
    uint32_t sms_ = 0;
  };

  // One call of a join into the library whose steps all run on the SMs (a probe of n boxes, a refinement of n
  // candidate pairs): a stream of its group for everything the call issues, for the lifetime of the object.
  // on() is false without groups, without RERT_SM_TRAVERSAL=sm, or when on_sms is false: the caller keeps its
  // own stream.
  class Call {
   public:
    Call(size_t n, bool on_sms) {
      auto& groups = Get();
      if (!on_sms || !groups.enabled() || !CoreDispatch::Get().sm_only()) return;
      groups.PlaceCall(n, *this);
    }
    ~Call() {
      if (group_ == kNone) return;
      cudaStreamSynchronize(own_);
      Get().ReturnCall(*this);
    }
    Call(const Call&) = delete;
    Call& operator=(const Call&) = delete;
    bool on() const { return group_ != kNone; }
    cudaStream_t stream() const { return own_; }

   private:
    friend class SmGroups;
    int group_ = kNone;
    cudaStream_t own_ = nullptr;
  };

 private:
  SmGroups() {
    const char* v = std::getenv("RERT_SM_GROUPS");
    small_sms_ = v != nullptr ? static_cast<uint32_t>(std::max(0, std::atoi(v))) : 0;
    const char* b = std::getenv("RERT_SM_BUILDS_WITH_SMALL");
    builds_with_small_ = b != nullptr && std::atoi(b) > 0;
    const char* k = std::getenv("RERT_SM_LARGE_STEPS");
    large_limit_ = k != nullptr ? std::max(0, std::atoi(k)) : 0;
  }
  static void Check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("RERT_SM_GROUPS: ") + what + " failed");
  }
  // The two green contexts, on the first step.  The calling thread's device is the one that is split.
  void Make() {
    int id = 0;
    Check(cudaGetDevice(&id) == cudaSuccess, "cudaGetDevice");
    CUdevice device;
    Check(cuDeviceGet(&device, id) == CUDA_SUCCESS, "cuDeviceGet");
    CUdevResource all{};
    Check(cuDeviceGetDevResource(device, &all, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS,
          "cuDeviceGetDevResource (the device's SMs)");
    Check(small_sms_ < all.sm.smCount, "a small group of fewer SMs than the device has");
    CU_DEV_SM_RESOURCE_GROUP_PARAMS split[2] = {};
    split[kLarge].smCount = all.sm.smCount - small_sms_;
    split[kSmall].smCount = small_sms_;
    split[kLarge].coscheduledSmCount = split[kSmall].coscheduledSmCount = all.sm.smCoscheduledAlignment;
    CUdevResource part[2], rest;
    Check(cuDevSmResourceSplit(part, 2, &all, &rest, 0, split) == CUDA_SUCCESS, "cuDevSmResourceSplit");
    for (int g = 0; g < 2; g++) {
      CUdevResource resources[2];
      resources[0] = part[g];
      Check(cuDeviceGetDevResource(device, &resources[1], CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG) ==
                CUDA_SUCCESS,
            "cuDeviceGetDevResource (the work queues)");
      resources[1].wqConfig.sharingScope = CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED;
      CUdevResourceDesc desc;
      Check(cuDevResourceGenerateDesc(&desc, resources, 2) == CUDA_SUCCESS, "cuDevResourceGenerateDesc");
      Check(cuGreenCtxCreate(&green_[g], desc, device, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS,
            "cuGreenCtxCreate");
      sms_[g] = part[g].sm.smCount;
    }
    made_ = true;
  }
  void Place(size_t n, Lease& lease) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!made_) Make();
    lease.large_step_ = n > kSmallStepMax;
    lease.group_ = lease.large_step_ || large_steps_ == 0 ? kLarge : kSmall;
    if (lease.large_step_) large_steps_++;
    if (lease.large_step_ && large_limit_ > 0) {
      // its turn: a place is free and no step that waits is smaller (of equal ones, the one that came first)
      const auto me = waiting_.emplace(n, ++arrivals_).first;
      if (large_running_ >= large_limit_ || waiting_.begin() != me) {
        const auto start = std::chrono::steady_clock::now();
        const int ahead = large_running_;
        turn_.wait(lock, [&] { return large_running_ < large_limit_ && waiting_.begin() == me; });
        CoreDispatch::Get().LogWait(start, n, ahead);
      }
      waiting_.erase(me);
      large_running_++;
      turn_.notify_all();  // a second place may be free for the next one
    }
    lease.own_ = TakeStream(lease.group_);
    lease.sms_ = sms_[lease.group_];
    CoreDispatch::StepPlace() =
        lease.large_step_ ? "sm_large" : lease.group_ == kLarge ? "sm_large_idle" : "sm_small";
  }
  cudaStream_t TakeStream(int group) {  // with mutex_ held
    auto& idle = idle_streams_[group];
    if (idle.empty()) {
      CUstream stream;
      Check(cuGreenCtxStreamCreate(&stream, green_[group], CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS,
            "cuGreenCtxStreamCreate");
      return reinterpret_cast<cudaStream_t>(stream);
    }
    cudaStream_t stream = idle.back();
    idle.pop_back();
    return stream;
  }
  void PlaceCall(size_t n, Call& call) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!made_) Make();
    call.group_ = n > kSmallStepMax ? kLarge : kSmall;
    call.own_ = TakeStream(call.group_);
  }
  void ReturnCall(Call& call) {
    std::lock_guard<std::mutex> lock(mutex_);
    idle_streams_[call.group_].push_back(call.own_);
  }
  void Return(Lease& lease) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (lease.large_step_) large_steps_--;
    if (lease.large_step_ && large_limit_ > 0) {
      large_running_--;
      turn_.notify_all();
    }
    idle_streams_[lease.group_].push_back(lease.own_);
  }

  uint32_t small_sms_ = 0;
  std::mutex mutex_;
  bool made_ = false;
  CUgreenCtx green_[2] = {};
  uint32_t sms_[2] = {};
  int large_steps_ = 0;                        // steps of more than kSmallStepMax that are on the large group
  int large_limit_ = 0;                        // RERT_SM_LARGE_STEPS; 0: no limit
  bool builds_with_small_ = false;             // RERT_SM_BUILDS_WITH_SMALL
  int large_running_ = 0;                      // of large_steps_, those that have had their turn
  std::set<std::pair<size_t, uint64_t>> waiting_;  // (size, arrival) of those that wait for it
  uint64_t arrivals_ = 0;
  std::condition_variable turn_;
  std::vector<cudaStream_t> idle_streams_[2];  // streams of each group that no step is using
};

}  // namespace rert
}  // namespace gpuspatial
