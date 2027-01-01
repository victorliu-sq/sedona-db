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
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ArrowSchema;
struct ArrowArray;

// Interfaces for ray-tracing engine (OptiX)
struct GpuSpatialRuntimeConfig {
  /** Path to PTX files */
  const char* ptx_root;
  /** Device ID to use, 0 is the first GPU */
  int device_id;
  /** Whether to use CUDA memory pool for allocations */
  bool use_cuda_memory_pool;
  /** Ratio of initial memory pool size to total GPU memory, between 0 and 100 */
  int cuda_memory_pool_init_precent;
};

/** Opaque runtime for GPU spatial operations
 * Each process should have exactly one instance of GpuSpatialRuntime
 */
struct GpuSpatialRuntime {
  /** Initialize the runtime (OptiX) with the given configuration
   * @return 0 on success, non-zero on failure
   */
  int (*init)(struct GpuSpatialRuntime* self, struct GpuSpatialRuntimeConfig* config);
  void (*release)(struct GpuSpatialRuntime* self);
  const char* (*get_last_error)(struct GpuSpatialRuntime* self);
  void* private_data;
};

/** Create an instance of GpuSpatialRuntime */
void GpuSpatialRuntimeCreate(struct GpuSpatialRuntime* runtime);

struct GpuSpatialIndexConfig {
  /** Pointer to an initialized GpuSpatialRuntime struct */
  const struct GpuSpatialRuntime* runtime;
  /** How many threads will concurrently call Probe method */
  uint32_t concurrency;
};

// An opaque context for concurrent probing
struct SedonaSpatialIndexContext {
  void* private_data;
};

struct SedonaFloatIndex2D {
  /** Clear the spatial index, removing all built data */
  int (*clear)(struct SedonaFloatIndex2D* self);
  /** Create a new context for concurrent probing */
  void (*create_context)(struct SedonaSpatialIndexContext* context);
  /** Destroy a previously created context */
  void (*destroy_context)(struct SedonaSpatialIndexContext* context);
  /** Push rectangles for building the spatial index.
   * @param buf each rectangle is represented by 4 floats: [min_x, min_y, max_x, max_y].
   * Points can also be indexed by providing degenerated rectangles [x, y, x, y].
   * @param n_rects The number of rectangles in the buffer
   * @return 0 on success, non-zero on failure
   */
  int (*push_build)(struct SedonaFloatIndex2D* self, const float* buf, uint32_t n_rects);
  /**
   * Finish building the spatial index after all rectangles have been pushed
   *
   * @return 0 on success, non-zero on failure
   */
  int (*finish_building)(struct SedonaFloatIndex2D* self);
  /**
   * Probe the spatial index with the given rectangles.
   * @param buf The buffer of rectangles to probe, stored in the same format as the build
   * rectangles.
   * @param n_rects The number of rectangles in the probe buffer.
   * @param callback The callback function to call for each batch of results.
   * The callback should return 0 to continue receiving results, or non-zero to stop the
   * probe early. The callback will be called with arrays of build and probe indices
   * corresponding to candidate pairs of rectangles that intersect.
   * The user-provided callback is required to return a value that will be further passed
   * to the probe function to indicate whether there's an error during the callback
   * execution.
   * @param user_data The user_data pointer will be passed to the callback
   *
   * @return 0 on success, non-zero on failure
   */
  int (*probe)(struct SedonaFloatIndex2D* self, struct SedonaSpatialIndexContext* context,
               const float* buf, uint32_t n_rects,
               int (*callback)(const uint32_t* build_indices,
                               const uint32_t* probe_indices, uint32_t length,
                               void* user_data),
               void* user_data);
  /** Get the last error message from either the index
   *
   * @return A pointer to the error message string
   */
  const char* (*get_last_error)(struct SedonaFloatIndex2D* self);
  /** Get the last error message from the context
   *
   * @return A pointer to the error message string
   */
  const char* (*context_get_last_error)(struct SedonaSpatialIndexContext* context);
  /** Release the spatial index and free all resources */
  void (*release)(struct SedonaFloatIndex2D* self);
  void* private_data;
};

/** Create an instance of GpuSpatialIndex for 2D float rectangles/points
 *  @return 0 on success, non-zero on failure
 */
int GpuSpatialIndexFloat2DCreate(struct SedonaFloatIndex2D* index,
                                 const struct GpuSpatialIndexConfig* config);

struct GpuSpatialRefinerConfig {
  /** Pointer to an initialized GpuSpatialRuntime struct */
  const struct GpuSpatialRuntime* runtime;
  /** How many threads will concurrently call Probe method */
  uint32_t concurrency;
  /** Whether to compress the BVH structures to save memory */
  bool compress_bvh;
  /** Number of batches to pipeline for parsing and refinement; setting to 1 disables
   * pipelining */
  uint32_t pipeline_batches;
};

enum SedonaSpatialRelationPredicate {
  SedonaSpatialPredicateEquals = 0,
  SedonaSpatialPredicateDisjoint,
  SedonaSpatialPredicateTouches,
  SedonaSpatialPredicateContains,
  SedonaSpatialPredicateCovers,
  SedonaSpatialPredicateIntersects,
  SedonaSpatialPredicateWithin,
  SedonaSpatialPredicateCoveredBy
};

/** An opaque spatial refiner that can refine candidate pairs of geometries */
struct SedonaSpatialRefiner {
  /** Clear all built geometries from the refiner */
  int (*clear)(struct SedonaSpatialRefiner* self);

  /** Initialize the spatial refiner with the schema of the build geometries
   *
   * @param build_schema The Arrow schema of the build geometries;
   * @return 0 on success, non-zero on failure
   */
  int (*init_build_schema)(struct SedonaSpatialRefiner* self,
                           const struct ArrowSchema* build_schema);

  /** Push geometries for building the spatial refiner
   *
   * @param build_array The Arrow array of the build geometries
   * @return 0 on success, non-zero on failure
   */
  int (*push_build)(struct SedonaSpatialRefiner* self,
                    const struct ArrowArray* build_array);
  /**
   * Finish building the spatial refiner after all geometries have been pushed
   *
   * @return 0 on success, non-zero on failure
   */
  int (*finish_building)(struct SedonaSpatialRefiner* self);

  /**
   * Refine candidate pairs of geometries
   *
   * @param probe_array The Arrow array of the probe geometries
   * @param probe_schema The Arrow schema of the probe geometries
   * @param predicate The spatial relation predicate to evaluate
   * @param build_indices An array of build-side indices corresponding to candidate pairs.
   * This is a global index from 0 to N-1, where N is the total number of build geometries
   * pushed.
   * @param probe_indices An array of probe-side indices corresponding to candidate pairs.
   * This is a local index from 0 to M - 1, where M is the number of geometries in the
   * probe_array.
   * @param indices_size The number of candidate pairs
   * @param new_indices_size Output parameter to store the number of refined pairs
   * @return 0 on success, non-zero on failure
   */
  int (*refine)(struct SedonaSpatialRefiner* self, const struct ArrowSchema* probe_schema,
                const struct ArrowArray* probe_array,
                enum SedonaSpatialRelationPredicate predicate, uint32_t* build_indices,
                uint32_t* probe_indices, uint32_t indices_size,
                uint32_t* new_indices_size);

  /** Get the last error message
   *
   * @return A pointer to the error message string
   */
  const char* (*get_last_error)(struct SedonaSpatialRefiner* self);

  /** Release the spatial refiner and free all resources */
  void (*release)(struct SedonaSpatialRefiner* self);
  void* private_data;
};

/** Create an instance of GpuSpatialRefiner
 * @return 0 on success, non-zero on failure
 */
int GpuSpatialRefinerCreate(struct SedonaSpatialRefiner* refiner,
                            const struct GpuSpatialRefinerConfig* config);

/** ReRT-Mux: probe with query points given as their WKB, decoded on the device
 *  (gpu.rert_gpu_decode_point_wkb, see index/rert_point_wkb.cuh). `runs` are the
 *  addresses of runs of consecutive 21-byte point WKBs, `run_points` the number of
 *  points in each. The probe index of a pair counts the points in the order of the runs.
 *  @return 0 on success, ENOTSUP with nothing probed if some WKB is not a little-endian
 *  2D point (the caller then calls probe), another value on error (see
 *  context_get_last_error)
 */
int GpuSpatialRertProbePointWkb(struct SedonaFloatIndex2D* self,
                                struct SedonaSpatialIndexContext* context,
                                const uint8_t* const* runs, const uint32_t* run_points,
                                uint32_t n_runs,
                                int (*callback)(const uint32_t* build_indices,
                                                const uint32_t* probe_indices,
                                                uint32_t length, void* user_data),
                                void* user_data);

/** ReRT-Mux: probe with query points given as the Arrow binary views of their WKB, read
 *  by the host in one pass into page-locked memory (RERT_POINTS_ONE_PASS, see
 *  index/rert_point_staging.hpp). `views` are `n_views` views of 16 bytes each, `buffers`
 *  and `buffer_bytes` the data buffers of their array and the lengths of those. The probe
 *  index of a pair counts the views.
 *  @return 0 on success, ENOTSUP with nothing probed if some value is not a little-endian
 *  2D point (the caller then probes another way), another value on error (see
 *  context_get_last_error)
 */
int GpuSpatialRertProbePointViews(struct SedonaFloatIndex2D* self,
                                  struct SedonaSpatialIndexContext* context,
                                  const uint8_t* views, uint32_t n_views,
                                  const uint8_t* const* buffers,
                                  const uint64_t* buffer_bytes, uint32_t n_buffers,
                                  int (*callback)(const uint32_t* build_indices,
                                                  const uint32_t* probe_indices,
                                                  uint32_t length, void* user_data),
                                  void* user_data);

/** ReRT-Mux: whether refiners created from now on keep the refinement BVH of their build side
 *  between calls (gpu.rert_cache_index_reuse_refine_bvh, see relate/rert_refine_bvh.hpp)
 */
void GpuSpatialRertSetReuseRefineBvh(bool enable);

/** ReRT-Mux: the number of CUDA contexts of the process, RERT_CUDA_CONTEXTS in the environment (1 unless set;
 *  see rt/rert_cuda_contexts.hpp)
 */
int GpuSpatialRertCudaContexts(void);

/** ReRT-Mux: the CUDA context (0 .. GpuSpatialRertCudaContexts() - 1) of the indexes and refiners that the
 *  calling thread creates from now on.  Every call on such an object runs in its context.
 */
void GpuSpatialRertSetCudaContext(int slot);

/** ReRT-Mux: RERT_DEVICE_ELASTIC (mem/rert_elastic_memory.hpp), for the scheduler of the joins.
 *  Memory: the free device memory when the library started (0: not started, or not elastic), the bytes taken from
 *  the device now, and those of them that joins which have begun and not ended hold.
 *  JoinBegin / JoinEnd: a join, by a number of the caller's; at its end the most bytes it held at one time, the
 *  bytes it still holds, and those of them that are in the pool of RERT_DEVICE_POOL (mem/rert_device_pool.hpp; they
 *  should be none).  JoinEnter: the calling thread works for this join from now on (0: for none).
 *  SetKeptMemory: RERT_DEVICE_POOL, whether a cache will keep the index and the refiner the calling thread creates
 *  next; their memory then comes from the driver and not from the pool of working memory.
 */
void GpuSpatialRertMemory(uint64_t* device_free, uint64_t* in_use, uint64_t* in_use_of_running_joins);
void GpuSpatialRertJoinBegin(uint64_t join);
void GpuSpatialRertJoinEnd(uint64_t join, uint64_t* peak, uint64_t* held, uint64_t* held_in_pool);
void GpuSpatialRertSetKeptMemory(bool kept);
void GpuSpatialRertJoinEnter(uint64_t join);

/** ReRT-Mux: RERT_SCHEDULER reclaim, the caches give way to the joins (refine/rert_probe_geometries_cache.hpp).
 *  CacheClock: the next tick of the clock of "last used" of the cached device data (SedonaDB's index cache uses the
 *  same clock).  ProbeCacheOldest: when the least recently used cached probe geometries that no refinement holds
 *  were last used (UINT64_MAX: there are none).  ProbeCacheDropOldest: drops them and returns their device memory
 *  (0: there are none).
 */
uint64_t GpuSpatialRertCacheClock(void);
uint64_t GpuSpatialRertProbeCacheOldest(void);
int GpuSpatialRertProbeCacheDropOldest(void);
#ifdef __cplusplus
}
#endif
