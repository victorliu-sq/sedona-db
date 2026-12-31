# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

# ReRT-Mux: cuBQL (a header-only BVH library for CUDA), for RERT_SM_TRAVERSAL (index/rert_sm_index.cuh).
#
# The revision is the one RT-Benchmarks uses: the fork victorliu-sq/cuBQL (private, so fetched over SSH) with
# RT-Benchmarks' patch 0003 on top.  The patch makes the two BinaryBVH ray traversals replace a zero direction
# component by 1e-20, as the WideBVH ones already do: without it a ray whose origin lies on a box's boundary
# along an axis it does not move on computes 0 * inf = NaN in the slab test and misses the box.
include(FetchContent)
set(RERT_CUBQL_PATCH
    ${CMAKE_CURRENT_LIST_DIR}/patches/rert-cubql-binary-ray-zero-direction.patch)
# Headers only: SOURCE_SUBDIR names a directory without a CMakeLists.txt, so cuBQL's own targets are not added.
# The patch step restores the file first, so that running it again does not fail.
FetchContent_Declare(cubql
                     GIT_REPOSITORY git@github.com:victorliu-sq/cuBQL.git
                     GIT_TAG 2ab3ac474a34e4aa800fad2c5f2b744d258ae534
                     PATCH_COMMAND git checkout -- cuBQL/traversal/rayQueries.h
                     COMMAND git apply ${RERT_CUBQL_PATCH}
                     SOURCE_SUBDIR rert-headers-only)
FetchContent_MakeAvailable(cubql)
set(RERT_CUBQL_INCLUDE_DIR ${cubql_SOURCE_DIR})
