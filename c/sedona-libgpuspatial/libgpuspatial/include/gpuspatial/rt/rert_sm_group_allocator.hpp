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
//   given    all the groups a walk wants, or none: a walk on a part of what it wants runs as many times longer
//            as the part is smaller (measured: a walk of 1.8 million rays 6.5 ms on 12 groups, 63 ms on one).
//            a large walk (more than large_rays, 100,000, rays): waits, first come first served, until the
//              groups it wants are free.  Large walks together hold at most all groups of 4 SMs but `reserve`
//              (2) of them, so some SMs never have a large walk on them.
//            any other walk: never waits.  Its groups if they are free and no large walk waits for groups (the
//              group of 2 SMs first for a walk that wants one), else no group: the walk is issued on the
//              caller's stream as without this switch and the device finds it room.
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
//   RERT_SM_GROUP_SMS=<n>          SMs of a group (4; a multiple of what the device asks for, 2 on an L4)
//   RERT_SM_GROUP_RAYS=<n>         rays per wanted group (4096)
//   RERT_SM_GROUP_LARGE_RAYS=<n>   a walk of more rays than this is a large walk (100000)
//   RERT_SM_GROUP_RESERVE=<n>      groups of 4 SMs that large walks never hold (2)
//   RERT_SM_GROUP_MIN_RAYS=<n>     a walk of fewer rays than this takes no group at all (0)
//   RERT_SM_GROUP_PIECES=<c>       a walk is cut into c pieces per group instead of one, dealt to the groups in
//                                  turn (piece i to group i mod groups; a group runs its pieces one after another).
//                                  The rays of a walk come in an order, and where rays that take longer lie
//                                  together one group gets them all: the walk holds all its groups until that one
//                                  ends (measured: the parts of a large refine walk add up to 75% of groups x the
//                                  longest part).  Only while a piece keeps rays_per_group rays.  (1)
//   RERT_SM_GROUP_CHUNKS=<c>       a trial: the groups are handed to CHUNKS of large walks, not to large walks.
//                                  Without it a large walk holds all its groups from its first part to the end
//                                  of its longest part, and the next large walk starts when all of them are
//                                  back: a group whose part ended early stands idle (measured, 8 query streams:
//                                  a kernel runs on a group 62% of the time, 40% to 74% by group, and never on
//                                  the groups large walks may not hold).  With it a large walk is cut into
//                                  chunks of 1/c of what a group's part would be (at least rays_per_group rays),
//                                  and a group that is free gets the next chunk of the first large walk in line
//                                  that has chunks left, so the next walk starts on the groups the one before
//                                  no longer needs.  The walk's own thread issues its chunks and asks each
//                                  group's stream whether its chunk has ended (cudaStreamQuery); a group never
//                                  has two kernels at once.  (They must not queue on the device: a process has
//                                  CUDA_DEVICE_MAX_CONNECTIONS, 2, connections a context for issuing work, and
//                                  a kernel that waits for the one before it on its stream holds back every
//                                  kernel issued after it on the same connection, whatever group that one is
//                                  for; measured with RERT_SM_GROUP_PIECES and in the artifact,
//                                  src/mb/cuda-kernel-sm-groups/group_queue.cu.)  Launch returns when the walk
//                                  has ended.  Other walks as without it.  (0: off)
//                                  What the threads of the walks in line share is kept small: which walk is
//                                  first and how many groups it may take are read without the allocator's
//                                  lock, a group that comes back wakes no thread, and a walk's thread is woken
//                                  alone, when the walk becomes one of the first in line.  (Before: one lock
//                                  and one condition variable for all; every group that came back woke every
//                                  sleeping walk, some 40 with 16 query streams, they queued on the lock, and
//                                  the thread that issues chunks slept behind them, 3600 times a second for
//                                  0.13 ms, while its group stood idle: 11% of the groups' time.)
//   RERT_SM_GROUP_SPIN=<k>         with CHUNKS: the first k walks behind the first in line do not sleep while
//                                  they wait, they keep asking (a sleeping thread takes 0.1 ms and more to
//                                  start when the walk before it has issued its last chunk).  (1)
//   RERT_SM_GROUP_SHORT_FIRST=<f>  with CHUNKS, a trial: the line of large walks is not in the order they came.
//                                  A walk's place is by (when it came) + f x (how long it would run alone on
//                                  all the groups, from what earlier walks of its kind took per ray), so a
//                                  short walk goes before a long one that came less than f x the difference
//                                  earlier, and no walk waits for ever.  The first in line may change while a
//                                  walk runs: it then gets no further group until it is first again.  (0: off,
//                                  the order they came)
//
// Unset or 0: off.  Not together with RERT_SM_GROUPS (rt/rert_sm_groups.hpp, two fixed groups in one context).
// RERT_SM_TRAVERSAL_LOG: the `where` of a walk's line is sm_groups_<k>, k the groups it was given.
#include "gpuspatial/rt/rert_core_dispatch.hpp"

#include "rmm/cuda_stream_view.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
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

  // RERT_SM_GROUP_CHUNKS: what the allocator tells the thread of a large walk in the line; the walk's own.
  struct Waiter {
    std::atomic<bool> early{false};  // one of the first in line: its thread keeps asking and does not sleep
    std::condition_variable turn;    // where its thread sleeps until `early`
  };

  // One per process, never destroyed.
  static SmGroupAllocator& Get() {
    static auto* allocator = new SmGroupAllocator();
    return *allocator;
  }
  bool enabled() const { return cap_ > 0 && CoreDispatch::Get().sm_only(); }
  const Group& group(int g) const { return groups_[g]; }

  // A walk of fewer rays than this takes no group and does not ask.
  size_t min_rays() const { return min_rays_; }
  // RERT_SM_GROUP_PIECES: the pieces per group of a walk of n rays on `groups` groups.
  uint32_t pieces(uint64_t n, uint32_t groups) const {
    const uint64_t most = n / (static_cast<uint64_t>(groups) * rays_per_group_);
    return static_cast<uint32_t>(std::max<uint64_t>(1, std::min<uint64_t>(pieces_, most)));
  }

  // RERT_SM_GROUP_CHUNKS: a walk of `rays` rays is handed groups chunk by chunk.
  bool chunked(size_t rays) const { return chunks_ > 0 && rays > large_rays_; }
  // The rays of a chunk of a walk of n rays.
  uint64_t chunk_rays(uint64_t n) {
    const uint64_t all = static_cast<uint64_t>(large_groups()) * chunks_;
    return std::max<uint64_t>(rays_per_group_, (n + all - 1) / all);
  }
  // The groups that large walks may hold together.
  size_t large_groups() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!made_) Make();
    return budget();
  }
  uint32_t group_sms() const { return group_sms_; }
  // A large walk of `rays` rays of kind `kind` comes into the line; its ticket.
  uint64_t Enter(uint64_t rays, uint32_t kind, Waiter* waiter) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!made_) Make();
    // RERT_SM_GROUP_SHORT_FIRST: the place in the line, see the top of the file
    double key = NowMs();
    if (short_first_ > 0 && kind < kKinds && ms_per_ray_[kind] > 0) {
      key += short_first_ * ms_per_ray_[kind] * static_cast<double>(rays) / static_cast<double>(budget());
    }
    const Waiting walk{next_ticket_, key, waiter};
    auto at = chunk_line_.begin();
    while (at != chunk_line_.end() && at->key <= key) ++at;
    chunk_line_.insert(at, walk);
    PublishLine();
    return next_ticket_++;
  }
  // A free group for a chunk of the walk, if the walk is the first in line and large walks may hold one more;
  // -1: none now.  Asked again and again by the walk's thread: without the lock when there is none.
  int TakeOne(uint64_t ticket) {
    if (first_.load(std::memory_order_acquire) != ticket || takeable_.load(std::memory_order_acquire) == 0) {
      return -1;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (chunk_line_.empty() || chunk_line_.front().ticket != ticket || large_held_ >= budget() || free_.empty()) {
      return -1;
    }
    const int g = free_.back();
    free_.pop_back();
    large_walk_[g] = true;
    large_held_++;
    PublishGroups();
    return g;
  }
  // true: the walk is the first in line (it may issue its next chunk on a group it holds).
  bool First(uint64_t ticket) const { return first_.load(std::memory_order_acquire) == ticket; }
  // The walk has issued its last chunk: the next walk in line may take the groups that come free.
  void Leave(uint64_t ticket) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto at = chunk_line_.begin(); at != chunk_line_.end(); ++at) {
      if (at->ticket == ticket) {
        chunk_line_.erase(at);
        break;
      }
    }
    PublishLine();  // wakes the walk that has become one of the first, and no other
  }
  // A walk of `rays` rays of kind `kind` has ended; its chunks ran for group_ms on their groups, added up.
  void Learn(uint64_t rays, uint32_t kind, double group_ms) {
    if (kind >= kKinds || rays == 0) return;
    std::lock_guard<std::mutex> lock(mutex_);
    const double now = group_ms / static_cast<double>(rays);
    ms_per_ray_[kind] = ms_per_ray_[kind] > 0 ? 0.75 * ms_per_ray_[kind] + 0.25 * now : now;
  }
  // The walk can take no group now and none of its chunks runs.  One of the first in line (RERT_SM_GROUP_SPIN):
  // returns at once, the caller asks again.  Further back: sleeps until it is one of the first.
  void WaitTurn(Waiter& waiter) {
    if (waiter.early.load(std::memory_order_acquire)) {
      std::this_thread::yield();
      return;
    }
    std::unique_lock<std::mutex> lock(mutex_);
    waiter.turn.wait(lock, [&] { return waiter.early.load(std::memory_order_acquire); });
  }
  static double NowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  // The groups of a walk of `rays` rays; empty: none, the walk goes on the caller's stream.
  std::vector<int> Take(size_t rays) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!made_) Make();
    size_t want = std::min<size_t>(cap_, std::max<size_t>(1, (rays + rays_per_group_ - 1) / rays_per_group_));
    std::vector<int> taken;
    if (rays <= large_rays_) {  // never waits: what it wants, or nothing
      if (want == 1 && odd_ >= 0 && odd_free_) {
        odd_free_ = false;
        taken.push_back(odd_);
      } else if (line_.empty() && chunk_line_.empty() && free_.size() >= want) {  // not while a large walk waits
        for (size_t i = 0; i < want; i++) {
          taken.push_back(free_.back());
          free_.pop_back();
        }
        PublishGroups();
      }
      return taken;
    }
    const size_t budget = this->budget();  // of all large walks together
    want = std::min(want, budget);
    auto room = [&] { return std::min(free_.size(), budget - std::min(budget, large_held_)); };
    if (!line_.empty() || room() < want) {
      const uint64_t ticket = next_ticket_++;
      line_.push_back(ticket);
      came_back_.wait(lock, [&] { return line_.front() == ticket && room() >= want; });
      line_.erase(line_.begin());
      came_back_.notify_all();  // the next in line may find room as well
    }
    for (size_t i = 0; i < want; i++) {
      taken.push_back(free_.back());
      free_.pop_back();
      large_walk_[taken.back()] = true;
    }
    large_held_ += want;
    PublishGroups();
    return taken;
  }

  void Return(int g) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (g == odd_) {
      odd_free_ = true;
      return;
    }
    if (large_walk_[g]) {
      large_walk_[g] = false;
      large_held_--;
    }
    free_.push_back(g);
    PublishGroups();
    if (!line_.empty()) came_back_.notify_all();  // large walks that wait for all their groups (without CHUNKS)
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
    large_rays_ = Env("RERT_SM_GROUP_LARGE_RAYS", 100000);
    reserve_ = Env("RERT_SM_GROUP_RESERVE", 2);
    min_rays_ = Env("RERT_SM_GROUP_MIN_RAYS", 0);
    pieces_ = std::max<size_t>(1, Env("RERT_SM_GROUP_PIECES", 1));
    chunks_ = Env("RERT_SM_GROUP_CHUNKS", 0);
    spin_ = Env("RERT_SM_GROUP_SPIN", 1);
    const char* f = std::getenv("RERT_SM_GROUP_SHORT_FIRST");
    short_first_ = f == nullptr ? 0.0 : std::max(0.0, std::atof(f));
  }
  // The groups that large walks may hold together, with mutex_ held and the groups made.
  size_t budget() const { return full_groups_ > reserve_ ? full_groups_ - reserve_ : 1; }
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
    full_groups_ = free_.size();
    large_walk_.assign(groups_.size(), false);
    CUcontext popped = nullptr;
    Check(cuCtxPopCurrent(&popped) == CUDA_SUCCESS, "cuCtxPopCurrent");
    made_ = true;
    PublishGroups();
  }
  // With mutex_ held, after free_ or large_held_ has changed: how many groups the first large walk in line may take.
  void PublishGroups() {
    const size_t b = budget();
    takeable_.store(std::min(free_.size(), b - std::min(b, large_held_)), std::memory_order_release);
  }
  // With mutex_ held, after chunk_line_ has changed: which walk is first, and which walks are among the first
  // (RERT_SM_GROUP_SPIN); a walk that has become one of them is woken.
  void PublishLine() {
    first_.store(chunk_line_.empty() ? kNoTicket : chunk_line_.front().ticket, std::memory_order_release);
    for (size_t i = 0; i < chunk_line_.size(); i++) {
      Waiter* waiter = chunk_line_[i].waiter;
      const bool early = i <= spin_;
      if (waiter->early.load(std::memory_order_relaxed) == early) continue;
      waiter->early.store(early, std::memory_order_release);
      if (early) waiter->turn.notify_one();
    }
  }

  size_t cap_ = 0;             // RERT_SM_GROUP_CAP; 0: off
  uint32_t group_sms_ = 4;
  size_t rays_per_group_ = 4096;
  size_t large_rays_ = 100000;
  size_t reserve_ = 2;
  size_t min_rays_ = 0;
  size_t pieces_ = 1;
  size_t chunks_ = 0;          // RERT_SM_GROUP_CHUNKS; 0: off
  size_t spin_ = 1;            // RERT_SM_GROUP_SPIN
  double short_first_ = 0;     // RERT_SM_GROUP_SHORT_FIRST; 0: off
  static constexpr uint32_t kKinds = 4;
  double ms_per_ray_[kKinds] = {0, 0, 0, 0};  // by kind of walk: group time per ray of the walks so far
  struct Waiting {
    uint64_t ticket;
    double key;  // the line is in the order of this
    Waiter* waiter;
  };
  std::vector<Waiting> chunk_line_;  // RERT_SM_GROUP_CHUNKS: the large walks that have chunks left to issue
  static constexpr uint64_t kNoTicket = ~uint64_t{0};
  std::atomic<uint64_t> first_{kNoTicket};  // the ticket of the first walk in chunk_line_, read without mutex_
  std::atomic<size_t> takeable_{0};         // the groups that walk may take now, read without mutex_
  size_t full_groups_ = 0;     // how many groups of group_sms_ SMs there are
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
  // kind: what the walk is, for RERT_SM_GROUP_SHORT_FIRST (walks of one kind take about as long per ray)
  enum Kind : uint32_t { kFilter = 0, kRefine = 1, kRefinePairs = 2 };
  SmGroupWalk(const rmm::cuda_stream_view& stream, size_t rays, Kind kind = kFilter) : kind_(kind) {
    previous_ = Current();
    Current() = this;
    auto& allocator = SmGroupAllocator::Get();
    if (!allocator.enabled() || rays == 0 || rays < allocator.min_rays()) return;
    stream.synchronize();
    if (allocator.chunked(rays)) {  // RERT_SM_GROUP_CHUNKS: groups are taken chunk by chunk, in Launch
      chunked_ = true;
      const size_t groups = allocator.large_groups();
      sms_ = static_cast<uint32_t>(groups * allocator.group_sms());
      CoreDispatch::StepPlace() = SmGroupAllocator::PlaceName(groups);
      return;
    }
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
  bool on() const { return !groups_.empty() || chunked_; }
  // the SMs of the walk's groups; 0 without groups
  uint32_t sms() const { return sms_; }
  // A part of the walk ends at a multiple of this (threads that share a pair stay in one part).
  void set_align(uint32_t align) { align_ = std::max<uint32_t>(1, align); }

  // The walk over [0, n) in parts: issue(stream, first, last) for each part, with the part's green context
  // current.  Does not wait.
  // With RERT_SM_GROUP_CHUNKS a large walk is issued chunk by chunk and Launch returns when it has ended.
  template <typename Issue>
  void Launch(uint32_t n, Issue issue) {
    if (chunked_) {
      LaunchChunks(n, issue);
      return;
    }
    const uint32_t parts = static_cast<uint32_t>(groups_.size());
    auto& allocator = SmGroupAllocator::Get();
    const uint32_t pieces = allocator.pieces(n, parts);  // RERT_SM_GROUP_PIECES: per group, dealt in turn
    const uint64_t all = static_cast<uint64_t>(parts) * pieces;
    uint64_t per = (n + all - 1) / all;
    per = (per + align_ - 1) / align_ * align_;
    for (uint32_t j = 0; j < parts; j++) {
      const auto& group = allocator.group(groups_[j]);
      InGroup in(group);
      for (uint32_t piece = 0; piece < pieces; piece++) {
        const uint64_t first = std::min<uint64_t>(n, (static_cast<uint64_t>(piece) * parts + j) * per);
        const uint64_t last = std::min<uint64_t>(n, first + per);
        if (first == last) continue;
        issue(group.stream, static_cast<uint32_t>(first), static_cast<uint32_t>(last));
        issued_[j] = true;
      }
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
  // RERT_SM_GROUP_CHUNKS: the walk over [0, n) chunk by chunk, each chunk on a group that is free; returns when
  // every chunk has ended.
  template <typename Issue>
  void LaunchChunks(uint32_t n, Issue& issue) {
    auto& allocator = SmGroupAllocator::Get();
    uint64_t per = allocator.chunk_rays(n);
    per = (per + align_ - 1) / align_ * align_;
    SmGroupAllocator::Waiter waiter;  // in the line until Leave
    const uint64_t ticket = allocator.Enter(n, kind_, &waiter);
    bool in_line = true;
    std::vector<int> running;  // the groups a chunk of this walk runs on
    std::vector<double> since(64, 0.0);  // by group: when its chunk was issued
    double group_ms = 0;       // how long the chunks ran, added up (until this thread saw their end)
    uint64_t next = 0;         // the rays before this one are issued
    auto issue_on = [&](int g) {
      const auto& group = allocator.group(g);
      const uint64_t last = std::min<uint64_t>(n, next + per);
      InGroup in(group);
      issue(group.stream, static_cast<uint32_t>(next), static_cast<uint32_t>(last));
      next = last;
      since[g % 64] = SmGroupAllocator::NowMs();
    };
    auto ended = [&](int g) {
      const auto& group = allocator.group(g);
      InGroup in(group);
      const cudaError_t state = cudaStreamQuery(group.stream);
      if (state != cudaSuccess && state != cudaErrorNotReady) {
        throw std::runtime_error("RERT_SM_GROUP_CHUNKS: cudaStreamQuery failed");
      }
      return state == cudaSuccess;
    };
    try {
      while (next < n || !running.empty()) {
        bool moved = false;
        while (next < n) {  // a chunk on every group that may be taken
          const int g = allocator.TakeOne(ticket);
          if (g < 0) break;
          running.push_back(g);
          issue_on(g);
          moved = true;
        }
        for (size_t i = 0; i < running.size();) {  // the groups whose chunk has ended
          if (!ended(running[i])) {
            i++;
            continue;
          }
          moved = true;
          group_ms += SmGroupAllocator::NowMs() - since[running[i] % 64];
          if (next < n && allocator.First(ticket)) {  // the next chunk on the same group
            issue_on(running[i]);
            i++;
          } else {
            allocator.Return(running[i]);
            running[i] = running.back();
            running.pop_back();
          }
        }
        if (next >= n && in_line) {
          allocator.Leave(ticket);
          in_line = false;
        }
        if (moved) continue;
        if (running.empty()) {
          allocator.WaitTurn(waiter);  // nothing of this walk runs and no group may be taken
        } else {
          std::this_thread::yield();
        }
      }
      if (in_line) allocator.Leave(ticket);  // a walk of no rays
      allocator.Learn(n, kind_, group_ms);
    } catch (...) {
      for (int g : running) {
        const auto& group = allocator.group(g);
        if (cuCtxPushCurrent(group.context) == CUDA_SUCCESS) {
          cudaStreamSynchronize(group.stream);
          CUcontext popped = nullptr;
          cuCtxPopCurrent(&popped);
        }
        allocator.Return(g);
      }
      if (in_line) allocator.Leave(ticket);
      throw;
    }
  }

  SmGroupWalk* previous_ = nullptr;
  Kind kind_ = kFilter;
  bool chunked_ = false;
  std::vector<int> groups_;
  std::vector<bool> issued_;
  uint32_t sms_ = 0;
  uint32_t align_ = 1;
};

}  // namespace rert
}  // namespace gpuspatial
