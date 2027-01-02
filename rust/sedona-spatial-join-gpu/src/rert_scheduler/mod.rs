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

//! ReRT-Mux: RERT_SCHEDULER=1 in the environment.  The scheduler of the spatial joins on the GPU: every join asks
//! it for admission before it builds or looks up its index, and gets a ticket.
//!
//! ```text
//! let ticket = RertScheduler::global()?.admit(RertJoinRequest::of(&build_side));   // may wait here
//! ... ticket.context() is the CUDA context the join's GPU work runs in ...
//! drop(ticket)                                                                     // the join is over
//! ```
//!
//! Behind this interface, one file each:
//! * `budget`: the device memory the running joins and the caches may hold together.  A join that does not fit
//!   waits in `admit` instead of failing in the middle of its work.
//! * `queue`: who goes first among the waiting joins.
//! * `placement`: the CUDA context of a join (RERT_CUDA_CONTEXTS of them, all alike).
//! * `estimate`: the device memory a join will need.
//! * `reclaim`: a join that would wait for memory first has cached data dropped.
//!
//! It needs RERT_DEVICE_ELASTIC (libgpuspatial mem/rert_elastic_memory.hpp): device memory that is taken when a
//! join needs it and returned afterwards, in any context, and counted per join.  Without it the scheduler still
//! places the joins but knows nothing of the memory and lets every join in.
//!
//! RERT_SCHEDULER_LOG=1: one line on stderr per join.  With RERT_CUDA_CONTEXT_STATS=<dir>, one line per join in
//! <dir>/scheduler_joins.csv: ms since the first join when it was admitted, context, megabytes of its build side,
//! whether it built its index (1) or found it (0), megabytes estimated, megabytes at its peak, megabytes it left
//! behind (in the caches), ms it waited for admission, ms from admission to its end, the join's number.  The last
//! three columns are the reclaim's: the pieces of cached data dropped to let the join in, the megabytes that gave
//! back, and the ms it took.  `left_pool_mb` (RERT_DEVICE_POOL, libgpuspatial mem/rert_device_pool.hpp): megabytes
//! the join still held in the pool of working memory when it ended; they should be 0.  `missed`: 1 for a join
//! that was told its index is in the cache, did not find it, and came back to the scheduler before it built
//! (RertJoinTicket::missed); what it waited there is in the waited columns.
//! RERT_SCHEDULER_MAX_WAIT_MS (20000 unless set): a join that has waited this long is let in whatever the budget
//! says, so that joins which wait for each other's memory do not wait for ever.

mod budget;
mod estimate;
mod placement;
mod queue;
mod reclaim;

use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use arrow_array::{Array, BinaryViewArray};
use parking_lot::{Condvar, Mutex};
use sedona_spatial_join::evaluated_batch::EvaluatedBatch;

/// A build side as the scheduler tells one from another: its rows, and the addresses and the number of the
/// buffers of its geometries (the same table gives the same buffers to every query)
pub(crate) type RertBuildKey = (usize, usize, usize);

/// What a join tells the scheduler about itself.
pub(crate) struct RertJoinRequest {
    pub(crate) build_key: RertBuildKey,
    pub(crate) build_bytes: usize,
    pub(crate) build_rows: usize,
    /// Whether another join can have the same build side: false for a build side whose geometries have no
    /// buffers to know it by (the result of an earlier step of the query, made anew every time)
    pub(crate) recurring: bool,
}

impl RertJoinRequest {
    pub(crate) fn of(build: &[EvaluatedBatch]) -> Self {
        let (mut rows, mut bytes) = (0usize, 0usize);
        // every buffer once, however the batches share them: the batches of a build side differ from query to query
        let mut buffers: Vec<usize> = Vec::new();
        for batch in build {
            let array = batch.geom_array.geometry_array();
            rows += array.len();
            match array.as_any().downcast_ref::<BinaryViewArray>() {
                Some(views) => {
                    bytes += crate::rert_cache_batches::bytes_used(views);
                    for buffer in views.data_buffers() {
                        buffers.push(buffer.as_ptr() as usize);
                    }
                }
                None => bytes += array.get_buffer_memory_size(),
            }
        }
        buffers.sort_unstable();
        buffers.dedup();
        let addresses = buffers.iter().fold(0usize, |sum, a| sum.wrapping_add(*a));
        Self {
            build_key: (rows, addresses, buffers.len()),
            build_bytes: bytes,
            build_rows: rows,
            recurring: !buffers.is_empty(),
        }
    }
}

struct State {
    budget: budget::Budget,
    estimate: estimate::Estimate,
    placement: placement::Placement,
    queue: queue::Queue,
    next_join: u64,
}

pub(crate) struct RertScheduler {
    state: Mutex<State>,
    /// a join has ended, or an index has been built
    changed: Condvar,
    started: Instant,
    max_wait: Duration,
    log: bool,
    record: Option<Mutex<File>>,
}

/// RERT_SHARED_DEVICE_DATA=1 with several CUDA contexts (libgpuspatial rt/rert_shared_device_data.hpp): what an
/// index holds on the device is kept once and used from every context, so a join may run in any context
/// whatever context its index was built in.  It needs the scheduler: the ticket tells every thread that works for
/// a join which context to run in.
pub(crate) fn shared_device_data() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        env_number("RERT_SHARED_DEVICE_DATA", 0) > 0
            && sedona_libgpuspatial::rert_cuda_contexts() > 1
    });
    *ON
}

fn env_number(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(default)
}

static GLOBAL: LazyLock<Option<RertScheduler>> = LazyLock::new(|| {
    if env_number("RERT_SCHEDULER", 0) == 0 {
        return None;
    }
    let contexts = sedona_libgpuspatial::rert_cuda_contexts().max(1);
    let record = std::env::var("RERT_CUDA_CONTEXT_STATS").ok().and_then(|dir| {
        let mut file = File::create(format!("{dir}/scheduler_joins.csv")).ok()?;
        writeln!(
            file,
            "admitted_ms,context,build_mb,built,estimate_mb,peak_mb,left_mb,waited_ms,ran_ms,join,waited_build_ms,waited_memory_ms,waited_turn_ms,kept_mb,reserved_mb,limit_mb,running,reclaimed,reclaimed_mb,reclaim_ms,left_pool_mb,missed"
        )
        .ok()?;
        Some(Mutex::new(file))
    });
    Some(RertScheduler {
        state: Mutex::new(State {
            budget: budget::Budget::new(),
            estimate: estimate::Estimate::new(),
            placement: placement::Placement::new(contexts),
            queue: queue::Queue::new(),
            next_join: 1,
        }),
        changed: Condvar::new(),
        started: Instant::now(),
        max_wait: Duration::from_millis(env_number("RERT_SCHEDULER_MAX_WAIT_MS", 20000)),
        log: std::env::var_os("RERT_SCHEDULER_LOG").is_some(),
        record,
    })
});

impl RertScheduler {
    /// The scheduler of the process; None without RERT_SCHEDULER.
    pub(crate) fn global() -> Option<&'static RertScheduler> {
        GLOBAL.as_ref()
    }

    /// The caches drop what they keep for build sides whose data is gone (rert_cache_buffers.rs: no query can
    /// find them again), and the scheduler strikes them from its records.  Done before a join is admitted and
    /// when a join ends, with nothing locked while the device memory is released.
    fn sweep_caches(&self) {
        let dropped = crate::rert_cache_buffers::drop_gone();
        if dropped.is_empty() {
            return;
        }
        let mut state = self.state.lock();
        for (key, context) in dropped {
            state.placement.evicted(&key, context);
            state.estimate.forget(&key);
        }
        drop(state);
        self.changed.notify_all();
    }

    /// Admission of a join: returns when the join may start, with its CUDA context.
    pub(crate) fn admit(&'static self, request: RertJoinRequest) -> RertJoinTicket {
        let arrived = Instant::now();
        self.sweep_caches();
        let mut state = self.state.lock();
        let turn = state.queue.arrive();
        // what the join waited for, ms: another join's build of its build side, memory, an earlier join's turn
        let mut waited_for = [0u64; 3];
        // the reclaim: pieces of cached data dropped for this join, the bytes that gave back, ms it took
        let mut reclaimed = (0u32, 0u64, 0u64);
        let (context, builds, estimate, recurring) = loop {
            let looked = Instant::now();
            // a build side the cache does not keep is built by every join: nothing to find, nothing to wait for
            let recurring =
                request.recurring && !state.placement.never_kept(&request.build_key);
            let overdue = arrived.elapsed() >= self.max_wait;
            let mut place = if recurring {
                state
                    .placement
                    .choose(&request.build_key, request.build_bytes)
            } else {
                // nothing to find and nothing to keep: any context, and no join waits for this build
                Some((state.placement.least_busy(), true))
            };
            if place.is_none() && overdue {
                place = Some((state.placement.least_busy(), true));
            }
            let mut ready = false;
            let mut cause = 0;
            if let Some((context, builds)) = place {
                let estimate = state.estimate.of(&request, builds);
                let running = state.placement.running_joins();
                ready = state.budget.fits(estimate, running);
                // the caches give way to a join that would wait for memory (reclaim.rs)
                if !ready && !overdue {
                    let kept = state.budget.account().0;
                    let dropped = reclaim::make_room(&mut *state, &request, estimate);
                    if dropped > 0 {
                        reclaimed.0 += dropped;
                        reclaimed.1 += kept.saturating_sub(state.budget.account().0);
                        reclaimed.2 += looked.elapsed().as_millis() as u64;
                        // the caches have changed, and with them where the join may go: look again
                        continue;
                    }
                }
                if overdue || (ready && state.queue.may_pass(turn)) {
                    break (context, builds, estimate, recurring);
                }
                cause = if ready { 2 } else { 1 };
            }
            state.queue.set_ready(turn, ready);
            self.changed
                .wait_for(&mut state, Duration::from_millis(50));
            waited_for[cause] += looked.elapsed().as_millis() as u64;
        };
        let account = state.budget.account();
        let running_at_admission = state.placement.running_joins();
        state.queue.leave(turn);
        state.budget.reserve(estimate);
        state
            .placement
            .admitted(&request.build_key, context, builds && recurring, !builds && recurring);
        let join = state.next_join;
        state.next_join += 1;
        drop(state);
        // those behind in the queue may go now
        self.changed.notify_all();
        sedona_libgpuspatial::rert_join_begin(join);
        let waited = arrived.elapsed();
        if self.log {
            eprintln!(
                "rert_scheduler: build side {} rows, {:.2} MB -> context {context}, {}, {:.0} MB estimated, waited {} ms",
                request.build_rows,
                request.build_bytes as f64 / 1048576.0,
                if builds { "builds" } else { "finds" },
                estimate as f64 / 1048576.0,
                waited.as_millis()
            );
        }
        RertJoinTicket {
            scheduler: self,
            join,
            context,
            build_key: request.build_key,
            build_bytes: request.build_bytes,
            recurring,
            promised: !builds && recurring,
            missed: false,
            estimate,
            built: AtomicBool::new(builds),
            waited,
            waited_for,
            reclaimed,
            account,
            running_at_admission,
            admitted: Instant::now(),
        }
    }
}

/// A join's admission.  Dropping it ends the join for the scheduler: its memory budget goes back and the joins
/// that wait are woken.
pub(crate) struct RertJoinTicket {
    scheduler: &'static RertScheduler,
    join: u64,
    context: usize,
    build_key: RertBuildKey,
    build_bytes: usize,
    recurring: bool,
    /// the join was told its index is in the cache of its context (placement.rs, `promised`)
    promised: bool,
    /// the join did not find the index it was told is there, and came back to the scheduler (`missed`)
    missed: bool,
    estimate: u64,
    waited_for: [u64; 3],
    reclaimed: (u32, u64, u64),
    account: (u64, u64, u64),
    running_at_admission: usize,
    built: AtomicBool,
    waited: Duration,
    admitted: Instant,
}

impl RertJoinTicket {
    /// The CUDA context the join's GPU work runs in.
    pub(crate) fn context(&self) -> usize {
        self.context
    }

    /// The calling thread works for this join until the guard is dropped: the device memory it takes is counted
    /// as the join's, and its calls on the join's index run in the join's context (RERT_SHARED_DEVICE_DATA).
    pub(crate) fn enter(&self) -> RertJoinGuard {
        sedona_libgpuspatial::rert_join_enter(self.join);
        sedona_libgpuspatial::rert_set_cuda_context(self.context);
        RertJoinGuard(())
    }

    /// What the scheduler knows the join's build side by, and the join's context: for the cache that keeps its
    /// index (reclaim.rs).  None: a build side no other join can have.
    pub(crate) fn placed(&self) -> Option<(RertBuildKey, usize)> {
        self.recurring.then_some((self.build_key, self.context))
    }

    /// The join looked for its index in the cache of its context and it is not there.  Only a join that was told
    /// the index is there needs this: it was admitted with the little memory a join needs that finds its index,
    /// and the build it now faces takes far more (for a large build side, gigabytes).  So it comes back to the
    /// scheduler before it builds:
    /// * if another join is building the index in this context, it waits for that join and then looks again
    ///   (returns true);
    /// * otherwise it waits until the memory of a build fits, with the caches giving way as in `admit`, reserves
    ///   it, and builds (returns false).  The joins that come after it wait for its build.
    ///
    /// Why an index can be missing although the scheduler had it down as there: the cache holds one entry per
    /// build side and per the settings of the join, and the scheduler knows a build side by its table alone.
    pub(crate) fn missed(&mut self) -> bool {
        if !self.promised {
            return false;
        }
        let scheduler = self.scheduler;
        let (key, context) = (self.build_key, self.context);
        let request = RertJoinRequest {
            build_key: key,
            build_bytes: self.build_bytes,
            build_rows: key.0,
            recurring: true,
        };
        let came = Instant::now();
        let mut state = scheduler.state.lock();
        state.placement.missed(&key, context);
        self.promised = false;
        self.missed = true;
        // what was reserved for finding the index; what the join needs now is reserved below
        state.budget.release(self.estimate);
        self.estimate = 0;
        let look_again = loop {
            let looked = Instant::now();
            if state.placement.is_resident(&key, context) {
                // another join built it meanwhile
                self.estimate = state.estimate.of(&request, false);
                state.placement.promise(&key, context);
                self.promised = true;
                break true;
            }
            let building = state.placement.is_building(&key, context);
            if !building {
                let estimate = state.estimate.of(&request, true);
                let overdue = came.elapsed() >= scheduler.max_wait;
                let running = state.placement.running_joins();
                let ready = state.budget.fits(estimate, running);
                if !ready && !overdue {
                    let kept = state.budget.account().0;
                    let dropped = reclaim::make_room(&mut *state, &request, estimate);
                    if dropped > 0 {
                        self.reclaimed.0 += dropped;
                        self.reclaimed.1 += kept.saturating_sub(state.budget.account().0);
                        self.reclaimed.2 += looked.elapsed().as_millis() as u64;
                        continue;
                    }
                }
                if ready || overdue {
                    self.estimate = estimate;
                    state.placement.rebuilds(&key, context);
                    break false;
                }
            }
            scheduler
                .changed
                .wait_for(&mut state, Duration::from_millis(50));
            // waited for another join's build, or for memory
            self.waited_for[if building { 0 } else { 1 }] += looked.elapsed().as_millis() as u64;
        };
        state.budget.reserve(self.estimate);
        drop(state);
        self.waited += came.elapsed();
        look_again
    }

    /// The join found its index in the cache of its context.
    pub(crate) fn found_index(&self) {
        self.built.store(false, Ordering::Relaxed);
        self.settle(true);
    }

    /// The join has built its index; `kept`: the cache of its context keeps it for the joins to come.
    pub(crate) fn built_index(&self, kept: bool) {
        self.built.store(true, Ordering::Relaxed);
        self.settle(kept);
    }

    fn settle(&self, resident: bool) {
        if !self.recurring {
            return;
        }
        let mut state = self.scheduler.state.lock();
        state
            .placement
            .settled(&self.build_key, self.context, resident);
        drop(state);
        self.scheduler.changed.notify_all();
    }
}

impl Drop for RertJoinTicket {
    fn drop(&mut self) {
        let (peak, left, left_in_pool) = sedona_libgpuspatial::rert_join_end(self.join);
        let built = self.built.load(Ordering::Relaxed);
        let mut state = self.scheduler.state.lock();
        state.budget.release(self.estimate);
        state
            .placement
            .finished(&self.build_key, self.context, self.promised);
        state.estimate.learn(&self.build_key, built, peak, left);
        drop(state);
        self.scheduler.changed.notify_all();
        self.scheduler.sweep_caches();
        if let Some(record) = &self.scheduler.record {
            let mb = |bytes: u64| bytes as f64 / 1048576.0;
            let _ = writeln!(
                record.lock(),
                "{},{},{:.2},{},{:.1},{:.1},{:.1},{},{},{},{},{},{},{:.0},{:.0},{:.0},{},{},{:.0},{},{:.1},{}",
                (self.admitted - self.scheduler.started).as_millis(),
                self.context,
                mb(self.build_bytes as u64),
                built as u8,
                mb(self.estimate),
                mb(peak),
                mb(left),
                self.waited.as_millis(),
                self.admitted.elapsed().as_millis(),
                self.join,
                self.waited_for[0],
                self.waited_for[1],
                self.waited_for[2],
                mb(self.account.0),
                mb(self.account.1),
                mb(self.account.2),
                self.running_at_admission,
                self.reclaimed.0,
                mb(self.reclaimed.1),
                self.reclaimed.2,
                mb(left_in_pool),
                self.missed as u8
            );
        }
    }
}

/// See [RertJoinTicket::enter].
pub(crate) struct RertJoinGuard(());

impl Drop for RertJoinGuard {
    fn drop(&mut self) {
        sedona_libgpuspatial::rert_join_enter(0);
    }
}
