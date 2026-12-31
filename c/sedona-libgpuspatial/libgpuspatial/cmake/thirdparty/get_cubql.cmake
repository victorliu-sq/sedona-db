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
# The revision is the branch rert-nvidia-2026-12-15 of the fork victorliu-sq/cuBQL (private, so fetched over
# SSH): the revision RT-Benchmarks uses (2ab3ac4) merged with NVIDIA/cuBQL main of 2026-12-15 (02890f8), plus
# one commit that makes the two BinaryBVH fixed ray traversals replace a zero direction component by 1e-20, as
# the WideBVH ones already do: without it a ray whose origin lies on a box's boundary along an axis it does not
# move on computes 0 * inf = NaN in the slab test and misses the box (before, that fix was the patch below), and
# one that gives every call of the Morton code builder its own host copy of the build state.
# The patch: patches/rert-cubql-binary-ray-zero-direction.patch on top of 2ab3ac4.
include(FetchContent)
# Headers only: SOURCE_SUBDIR names a directory without a CMakeLists.txt, so cuBQL's own targets are not added.
FetchContent_Declare(cubql
                     GIT_REPOSITORY git@github.com:victorliu-sq/cuBQL.git
                     GIT_TAG d3b670caef748c539178ac970754b628f08c605b
                     SOURCE_SUBDIR rert-headers-only)
FetchContent_MakeAvailable(cubql)
set(RERT_CUBQL_INCLUDE_DIR ${cubql_SOURCE_DIR})
