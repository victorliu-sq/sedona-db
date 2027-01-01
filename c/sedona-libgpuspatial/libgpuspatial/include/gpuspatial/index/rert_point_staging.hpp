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
#ifndef GPUSPATIAL_INDEX_RERT_POINT_STAGING_HPP
#define GPUSPATIAL_INDEX_RERT_POINT_STAGING_HPP
// ReRT-Mux: RERT_POINTS_ONE_PASS=1, the query points of a probe sent to the device in one pass over the host's
// memory (with gpu.rert_gpu_decode_point_wkb).
//
// A batch of query points arrives as an Arrow view array: per point 16 bytes that say where its 21 bytes of WKB
// lie.  Parquet leaves a length before every value, so no two points are neighbours and the WKB cannot be sent as
// it lies.  Without this switch the host makes a list of the pieces (40 bytes a point), copies the pieces into one
// new block (21 bytes a point), and the driver copies that block once more into memory it can send from (21 bytes
// a point), because the block is ordinary pageable memory; the device then checks and decodes the WKB with two
// kernels.  For SpatialBench Q2 and Q6 that is 6 million points a query, and with 8 query streams the memory bus
// of the host is what those queries wait for.
//
// With the switch the host walks the views once, checks the 5 header bytes of each point and writes its two
// coordinates, 8 bytes, into a page-locked block (this file).  The device is sent that block as it is: it is the
// array of query points.  Per point the host reads 16 + 21 bytes and writes 8, the driver copies nothing, and the
// device runs no kernel to decode.
//
// The coordinates are rounded from double to the index's scalar type by the host instead of the device; both
// round to nearest, so the query points are the same bit for bit.
//
// The page-locked blocks are taken from and given back to a list of this process and never returned to the driver:
// page-locking is a slow call, and there are never more blocks than probes that ran at one time.

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace gpuspatial {
namespace rert {

class PointStaging {
 public:
  // One per process, never destroyed.
  static PointStaging& instance() {
    static auto* staging = new PointStaging();
    return *staging;
  }

  /// A block of at least `bytes` bytes for the calling thread, given back when this goes out of scope.
  /// A CUDA context must be current.
  class Lease {
   public:
    explicit Lease(size_t bytes) : block_(PointStaging::instance().Take(bytes)) {}
    ~Lease() { PointStaging::instance().Give(block_); }
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    void* data() const { return block_.data; }

   private:
    friend class PointStaging;
    struct Block {
      void* data = nullptr;
      size_t bytes = 0;
      bool page_locked = false;
    };
    Block block_;
  };

 private:
  using Block = Lease::Block;

  Block Take(size_t bytes) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      // the smallest free block that is large enough
      size_t best = free_.size();
      for (size_t i = 0; i < free_.size(); i++) {
        if (free_[i].bytes >= bytes && (best == free_.size() || free_[i].bytes < free_[best].bytes)) best = i;
      }
      if (best != free_.size()) {
        Block block = free_[best];
        free_[best] = free_.back();
        free_.pop_back();
        return block;
      }
    }
    Block block;
    block.bytes = size_t{1} << 20;  // whole megabytes, doubled until large enough: few sizes, so blocks are found again
    while (block.bytes < bytes) block.bytes <<= 1;
    // usable from every CUDA context of the process
    block.page_locked = cudaHostAlloc(&block.data, block.bytes, cudaHostAllocPortable) == cudaSuccess;
    if (!block.page_locked) {
      cudaGetLastError();
      block.data = std::malloc(block.bytes);  // pageable: the driver copies it once more, as without the switch
    }
    return block;
  }

  void Give(const Block& block) {
    if (!block.page_locked) {
      std::free(block.data);
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    free_.push_back(block);
  }

  std::mutex mutex_;
  std::vector<Block> free_;
};

/**
 * The query points of Arrow binary views, read on the host.
 *
 * @param views `n_views` views of 16 bytes each: the length of the value, 4 bytes of its prefix, the index of its
 * buffer and its offset in that buffer (the layout of a value longer than 12 bytes)
 * @param buffers the data buffers of the array, `buffer_bytes` their lengths
 * @param xy out: N_DIM coordinates per point, in the order of the views, rounded to the nearest SCALAR_T
 * @return false, with `xy` unspecified, if some value is not the 21 bytes of a little-endian 2D point that lie
 * inside its buffer
 */
template <typename SCALAR_T>
inline bool GatherPointViews(const uint8_t* views, uint32_t n_views, const uint8_t* const* buffers,
                             const uint64_t* buffer_bytes, uint32_t n_buffers, SCALAR_T* xy) {
  const uint32_t kBytes = 21;
  for (uint32_t i = 0; i < n_views; i++) {
    uint32_t view[4];  // length, prefix, buffer, offset
    std::memcpy(view, views + size_t{i} * 16, 16);
    if (view[0] != kBytes || view[2] >= n_buffers || uint64_t{view[3]} + kBytes > buffer_bytes[view[2]]) {
      return false;
    }
    const uint8_t* wkb = buffers[view[2]] + view[3];
    uint32_t type;
    std::memcpy(&type, wkb + 1, 4);
    if (wkb[0] != 1 || type != 1) return false;  // byte order 1 (little-endian), geometry type 1 (2D point)
    double coordinates[2];
    std::memcpy(coordinates, wkb + 5, 16);
    xy[size_t{i} * 2] = static_cast<SCALAR_T>(coordinates[0]);
    xy[size_t{i} * 2 + 1] = static_cast<SCALAR_T>(coordinates[1]);
  }
  return true;
}

}  // namespace rert
}  // namespace gpuspatial
#endif
