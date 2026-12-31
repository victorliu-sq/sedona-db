// ReRT-Mux: the three-pass measurement of a launch, the method of Re-RTBench (its pass_with_disable switch).
//
// Every launch-parameter struct starts with a RertThreePassHeader.  In production it is all zero and the shaders
// behave as before.  With RERT_THREE_PASS=<csv> set, RTEngine::Render runs every launch three times:
//   pass 1 (shader disabled): the intersection programs return at once and the ray generation program does not
//           write its result, so the launch is ray generation + traversal;
//   pass 2 (probe): as pass 1, and the rays are traced against a structure that no ray enters, so the launch is
//           ray generation alone;
//   pass 0 (full): the launch as it is, the one whose results are used.
// See rert_three_pass.hpp for the host side.
#pragma once
#include <optix_types.h>

#include <cstdint>

namespace gpuspatial {
namespace detail {

struct RertThreePassHeader {
  uint32_t pass = 0;
  uint32_t reserved = 0;
  OptixTraversableHandle probe_handle = 0;
  // RERT_THREE_PASS_STATS=1: four counters of one more full pass of a point-in-polygon launch (run before the
  // real one): trace calls, intersection program calls, those for the pair's own ring, segments tested
  unsigned long long* stats = nullptr;
  // split refinement (relate/rert_split_refine.cuh), pass RERT_PASS_COLLECT_VALUE: where the intersection
  // program records (pair << 32 | box)
  unsigned int* candidate_count = nullptr;
  unsigned long long* candidates = nullptr;
  unsigned long long candidate_capacity = 0;
  // RERT_SPLIT_REFINE_RAYS (relate/rert_split_refine_rays.hpp): the mode, and for mode 1 the bounding box of
  // every polygon (min x, min y, max x, max y), indexed as the polygons' z-planes are
  unsigned long long rays = 0;
  const double* part_boxes = nullptr;
  // RERT_LAUNCH_SCHEDULER (rert_launch_scheduler.hpp): this launch is one piece of a larger one and covers its
  // elements [piece_first, piece_end).  Both 0: the launch is whole
  unsigned int piece_first = 0;
  unsigned int piece_end = 0;
};

}  // namespace detail
}  // namespace gpuspatial

// true in pass 1 and pass 2: skip the application logic of the shader
#define RERT_PASS_DISABLED(params) ((params).rert.pass == 1 || (params).rert.pass == 2)
// split refinement: the launch only records the boxes its rays enter
#define RERT_PASS_COLLECT_VALUE 4
#define RERT_PASS_COLLECT(params) ((params).rert.pass == RERT_PASS_COLLECT_VALUE)
// the structure a trace call goes against: the probe in pass 2, the launch's own otherwise
#define RERT_TRACE_HANDLE(params) \
  ((params).rert.pass == 2 ? (params).rert.probe_handle : (params).handle)

// RERT_LAUNCH_SCHEDULER: the element of the whole launch that this launch index stands for, and where the
// elements of this launch end (n: the number of elements of the whole launch)
#define RERT_LAUNCH_X(params) ((params).rert.piece_first + optixGetLaunchIndex().x)
#define RERT_LAUNCH_END(params, n) \
  ((params).rert.piece_end != 0 ? static_cast<size_t>((params).rert.piece_end) : static_cast<size_t>(n))

#ifdef __CUDACC__
#define RERT_STAT(params, k, n)                                                  \
  if ((params).rert.stats != nullptr) {                                          \
    atomicAdd((params).rert.stats + (k), static_cast<unsigned long long>(n));    \
  }
namespace gpuspatial {
namespace detail {
// an atomicOr into the results that the disabled passes leave out
template <typename PARAMS_T>
__device__ __forceinline__ void RertAtomicOr(const PARAMS_T& params, int* address, int value) {
  if (!RERT_PASS_DISABLED(params)) {
    atomicOr(address, value);
  }
}
}  // namespace detail
}  // namespace gpuspatial
#endif
