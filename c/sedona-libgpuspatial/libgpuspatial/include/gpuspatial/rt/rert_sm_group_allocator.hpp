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
// ReRT-Mux: RERT_SM_GROUP_CAP=<c>, the SMs of the GPU as many small groups that are handed out to the walks that
// run on the SMs (RERT_SM_TRAVERSAL=sm, rt/rert_core_dispatch.hpp).
//
// A walk that is issued as one kernel on all the SMs fills them until it ends, and every kernel that is issued
// meanwhile, of whatever query, waits behind it.  Here the SMs are split once into groups of kGroupSms (4) SMs,
// a CUDA green context on each (an L4 has 58 SMs: 14 groups of 4 and one of 2), and an allocator keeps which
// groups are free.  A walk asks for groups by its size, is cut into as many parts as it gets groups, and each part
// is issued on its group, so it runs on that group's SMs only.
//
//   wanted   one group per rays_per_group (4096) rays, at least one, at most c
//   given    a walk that wants one group: a free group (the group of 2 SMs first); none free: no group, the walk
//            is issued on the caller's stream as without this switch and the device finds it room
//            a walk that wants more: as many as are free, at most what it wants; none free: it waits until a
//            group comes back, first come first served.  Groups of 4 SMs only.
//   back     a group comes back when its part of the walk has ended
//
// Only a walk's kernels go on a group (one launch and one wait per part).  Everything else a query does on the
// device (tree builds, copies, sorts, events and streams) stays in the CUDA context of the calling thread: every
// green context belongs to the device's primary context, and calls made through green contexts wait for each
// other as the calls of one context do (measured: artifact, src/mb/cuda-kernel-sm-groups/many_groups_every_step.cu).
// With RERT_CUDA_CONTEXTS the walk's parts are issued with the group's green context current on the calling
// thread (cuCtxPushCurrent) and the thread's context is put back after each call; what the parts read and write
// belongs to the thread's context or, with RERT_SHARED_DEVICE_DATA, to another one (one process, one address
// space: measured in the same place, not a documented guarantee).
//
// How a walk uses it: an SmGroupWalk object for the walk's lifetime.  It waits for the caller's stream first (the
// walk's inputs were issued there); Launch issues the parts; its end waits for every part (what follows on the
// caller's stream reads the walk's results) and gives the groups back.
//
// Trials, while the rule is being tuned (unset: the defaults above):
//   RERT_SM_GROUP_SMS=<n>            SMs of a group (4; a multiple of what the device asks for, 2 on an L4)
//   RERT_SM_GROUP_RAYS=<n>           rays per wanted group (4096)
//   RERT_SM_GROUP_LARGE_TOTAL=<t>    walks of more than RERT_SM_GROUP_LARGE_RAYS (100000) rays hold at most t
//                                    groups together; 0: no such limit
//   RERT_SM_GROUP_NO_WAIT=1          a walk that wants more than one group and finds none free does not wait: no
//                                    group, as a walk that wants one
//
// Unset or 0: off.  Not together with RERT_SM_GROUPS (rt/rert_sm_groups.hpp, two fixed groups in one context).
// RERT_SM_TRAVERSAL_LOG: the `where` of a walk's line is sm_groups_<k>, k the groups it was given.
#include "gpuspatial/rt/rert_core_dispatch.hpp"

#include "rmm/cuda_stream_view.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpuspatial {
namespace rert {

class SmGroupAllocator {
 public:
  struct Group {
    CUgreenCtx green = nullptr;
    CUcontext context = nullptr;  // the green context as a CUcontext
    cudaStream_t stream = nullptr;  // of the green context; a group is one walk's at a time
    uint32_t sms = 0;
  };

  // One per process, never destroyed.
  static SmGroupAllocator& Get() {
    static auto* allocator = new SmGroupAllocator();
    return *allocator;
  }
  bool enabled() const { return cap_ > 0 && CoreDispatch::Get().sm_only(); }
  const Group& group(int g) const { return groups_[g]; }

  // The groups of a walk of `rays` rays; empty: none, the walk goes on the caller's stream.
  std::vector<int> Take(size_t rays) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!made_) Make();
    const size_t want = std::min<size_t>(cap_, std::max<size_t>(1, (rays + rays_per_group_ - 1) / rays_per_group_));
    std::vector<int> taken;
    if (want == 1) {
      if (odd_ >= 0 && odd_free_) {
        odd_free_ = false;
        taken.push_back(odd_);
      } else if (!free_.empty()) {
        taken.push_back(free_.back());
        free_.pop_back();
      }
      return taken;
    }
    const bool large = large_total_ > 0 && rays > large_rays_;
    auto room = [&]() -> size_t {  // groups this walk could take now
      const size_t of_large = large ? (large_held_ < large_total_ ? large_total_ - large_held_ : 0) : want;
      return std::min(free_.size(), of_large);
    };
    if (room() == 0) {
      if (no_wait_) return taken;
      const uint64_t ticket = next_ticket_++;
      line_.push_back(ticket);
      came_back_.wait(lock, [&] { return line_.front() == ticket && room() > 0; });
      line_.erase(line_.begin());
      came_back_.notify_all();  // the next in line may find room as well
    }
    const size_t n = std::min(want, room());
    for (size_t i = 0; i < n; i++) {
      taken.push_back(free_.back());
      free_.pop_back();
    }
    if (large) large_held_ += n;
    large_walk_.resize(groups_.size(), false);
    for (int g : taken) large_walk_[g] = large;
    return taken;
  }

  void Return(int g) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (g == odd_) {
      odd_free_ = true;
      return;
    }
    if (g < static_cast<int>(large_walk_.size()) && large_walk_[g]) {
      large_walk_[g] = false;
      large_held_--;
    }
    free_.push_back(g);
    came_back_.notify_all();
  }

  // The name of "k groups" for the log; k up to 64.
  static const char* PlaceName(size_t k) {
    static const std::vector<std::string>* names = [] {
      auto* v = new std::vector<std::string>();
      for (int i = 0; i <= 64; i++) v->push_back("sm_groups_" + std::to_string(i));
      return v;
    }();
    return (*names)[std::min<size_t>(k, 64)].c_str();
  }

 private:
  static size_t Env(const char* name, size_t otherwise) {
    const char* v = std::getenv(name);
    if (v == nullptr) return otherwise;
    const long long n = std::atoll(v);
    return n > 0 ? static_cast<size_t>(n) : 0;
  }
  SmGroupAllocator() {
    cap_ = std::getenv("RERT_SM_GROUPS") != nullptr && std::atoi(std::getenv("RERT_SM_GROUPS")) > 0
               ? 0
               : Env("RERT_SM_GROUP_CAP", 0);
    group_sms_ = static_cast<uint32_t>(std::max<size_t>(1, Env("RERT_SM_GROUP_SMS", 4)));
    rays_per_group_ = std::max<size_t>(1, Env("RERT_SM_GROUP_RAYS", 4096));
    large_total_ = Env("RERT_SM_GROUP_LARGE_TOTAL", 0);
    large_rays_ = Env("RERT_SM_GROUP_LARGE_RAYS", 100000);
    no_wait_ = Env("RERT_SM_GROUP_NO_WAIT", 0) != 0;
  }
  static void Check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("RERT_SM_GROUP_CAP: ") + what + " failed");
  }
  // The groups, on the first walk: the SMs of the calling thread's device, with mutex_ held.  Made with the
  // device's primary context current, whatever the thread's context is.
  void Make() {
    int id = 0;
    Check(cudaGetDevice(&id) == cudaSuccess, "cudaGetDevice");
    CUdevice device;
    Check(cuDeviceGet(&device, id) == CUDA_SUCCESS, "cuDeviceGet");
    CUcontext primary = nullptr;
    Check(cuDevicePrimaryCtxRetain(&primary, device) == CUDA_SUCCESS, "cuDevicePrimaryCtxRetain");
    Check(cuCtxPushCurrent(primary) == CUDA_SUCCESS, "cuCtxPushCurrent");
    CUdevResource all{};
    Check(cuDeviceGetDevResource(device, &all, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS,
          "cuDeviceGetDevResource (the device's SMs)");
    const uint32_t n_full = all.sm.smCount / group_sms_;
    Check(n_full >= 2, "at least two groups of RERT_SM_GROUP_SMS SMs");
    std::vector<CU_DEV_SM_RESOURCE_GROUP_PARAMS> split(n_full);
    for (auto& s : split) {
      s = {};
      s.smCount = group_sms_;
      s.coscheduledSmCount = all.sm.smCoscheduledAlignment;
    }
    std::vector<CUdevResource> parts(n_full);
    CUdevResource rest{};
    Check(cuDevSmResourceSplit(parts.data(), n_full, &all, &rest, 0, split.data()) == CUDA_SUCCESS,
          "cuDevSmResourceSplit");
    if (rest.type == CU_DEV_RESOURCE_TYPE_SM && rest.sm.smCount > 0) parts.push_back(rest);
    for (const CUdevResource& part : parts) {
      CUdevResource resources[2];
      resources[0] = part;
      Check(cuDeviceGetDevResource(device, &resources[1], CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG) == CUDA_SUCCESS,
            "cuDeviceGetDevResource (the work queues)");
      resources[1].wqConfig.sharingScope = CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED;
      CUdevResourceDesc desc;
      Check(cuDevResourceGenerateDesc(&desc, resources, 2) == CUDA_SUCCESS, "cuDevResourceGenerateDesc");
      Group g;
      Check(cuGreenCtxCreate(&g.green, desc, device, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS,
            "cuGreenCtxCreate");
      CUdevResource got{};
      Check(cuGreenCtxGetDevResource(g.green, &got, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS,
            "cuGreenCtxGetDevResource");
      g.sms = got.sm.smCount;
      Check(cuCtxFromGreenCtx(&g.context, g.green) == CUDA_SUCCESS, "cuCtxFromGreenCtx");
      CUstream stream;
      Check(cuGreenCtxStreamCreate(&stream, g.green, CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS,
            "cuGreenCtxStreamCreate");
      g.stream = reinterpret_cast<cudaStream_t>(stream);
      groups_.push_back(g);
    }
    for (int g = 0; g < static_cast<int>(groups_.size()); g++) {
      if (groups_[g].sms == group_sms_) {
        free_.push_back(g);
      } else {
        odd_ = g;
        odd_free_ = true;
      }
    }
    CUcontext popped = nullptr;
    Check(cuCtxPopCurrent(&popped) == CUDA_SUCCESS, "cuCtxPopCurrent");
    made_ = true;
  }

  size_t cap_ = 0;             // RERT_SM_GROUP_CAP; 0: off
  uint32_t group_sms_ = 4;
  size_t rays_per_group_ = 4096;
  size_t large_total_ = 0;     // RERT_SM_GROUP_LARGE_TOTAL; 0: no limit
  size_t large_rays_ = 100000;
  bool no_wait_ = false;
  std::mutex mutex_;
  bool made_ = false;
  std::vector<Group> groups_;
  std::vector<int> free_;      // the free groups of group_sms_ SMs
  int odd_ = -1;               // the group of the SMs that are left over, for walks that want one group; -1: none
  bool odd_free_ = false;
  size_t large_held_ = 0;      // groups that walks of more than large_rays_ rays hold
  std::vector<bool> large_walk_;  // by group: held by such a walk
  std::vector<uint64_t> line_;  // the walks that wait for a group, in the order they came
  uint64_t next_ticket_ = 0;
  std::condition_variable came_back_;
};

// One walk of `rays` rays whose inputs were issued on `stream`: its groups, for the lifetime of the object.
class SmGroupWalk {
 public:
  SmGroupWalk(const rmm::cuda_stream_view& stream, size_t rays) {
    previous_ = Current();
    Current() = this;
    auto& allocator = SmGroupAllocator::Get();
    if (!allocator.enabled() || rays == 0) return;
    stream.synchronize();
    groups_ = allocator.Take(rays);
    issued_.assign(groups_.size(), false);
    for (int g : groups_) sms_ += allocator.group(g).sms;
    CoreDispatch::StepPlace() = SmGroupAllocator::PlaceName(groups_.size());
  }
  ~SmGroupWalk() {
    Current() = previous_;
    auto& allocator = SmGroupAllocator::Get();
    for (size_t j = 0; j < groups_.size(); j++) {
      const auto& group = allocator.group(groups_[j]);
      if (issued_[j] && cuCtxPushCurrent(group.context) == CUDA_SUCCESS) {
        cudaStreamSynchronize(group.stream);
        CUcontext popped = nullptr;
        cuCtxPopCurrent(&popped);
      }
      allocator.Return(groups_[j]);
    }
  }
  SmGroupWalk(const SmGroupWalk&) = delete;
  SmGroupWalk& operator=(const SmGroupWalk&) = delete;

  // The walk the calling thread is in; nullptr: none.
  static SmGroupWalk*& Current() {
    static thread_local SmGroupWalk* walk = nullptr;
    return walk;
  }
  // true: the walk has groups and is issued with Launch.  false: on the caller's stream, as without the switch.
  bool on() const { return !groups_.empty(); }
  // the SMs of the walk's groups; 0 without groups
  uint32_t sms() const { return sms_; }
  // A part of the walk ends at a multiple of this (threads that share a pair stay in one part).
  void set_align(uint32_t align) { align_ = std::max<uint32_t>(1, align); }

  // The walk over [0, n) in parts: issue(stream, first, last) for each part, with the part's green context
  // current.  Does not wait.
  template <typename Issue>
  void Launch(uint32_t n, Issue issue) {
    const uint32_t parts = static_cast<uint32_t>(groups_.size());
    uint32_t per = (n + parts - 1) / parts;
    per = (per + align_ - 1) / align_ * align_;
    auto& allocator = SmGroupAllocator::Get();
    for (uint32_t j = 0; j < parts; j++) {
      const uint64_t first = std::min<uint64_t>(n, static_cast<uint64_t>(j) * per);
      const uint64_t last = std::min<uint64_t>(n, first + per);
      if (first == last) continue;
      const auto& group = allocator.group(groups_[j]);
      InGroup in(group);
      issue(group.stream, static_cast<uint32_t>(first), static_cast<uint32_t>(last));
      issued_[j] = true;
    }
  }

 private:
  struct InGroup {  // the group's green context current on this thread, for a scope
    explicit InGroup(const SmGroupAllocator::Group& group) {
      if (cuCtxPushCurrent(group.context) != CUDA_SUCCESS) {
        throw std::runtime_error("RERT_SM_GROUP_CAP: cuCtxPushCurrent failed");
      }
    }
    ~InGroup() {
      CUcontext popped = nullptr;
      cuCtxPopCurrent(&popped);
    }
  };
  SmGroupWalk* previous_ = nullptr;
  std::vector<int> groups_;
  std::vector<bool> issued_;
  uint32_t sms_ = 0;
  uint32_t align_ = 1;
};

}  // namespace rert
}  // namespace gpuspatial
