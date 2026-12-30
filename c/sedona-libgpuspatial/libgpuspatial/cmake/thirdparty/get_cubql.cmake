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
include(FetchContent)
# Headers only: SOURCE_SUBDIR names a directory without a CMakeLists.txt, so cuBQL's own targets are not added.
FetchContent_Declare(cubql
                     GIT_REPOSITORY https://github.com/ingowald/cuBQL.git
                     GIT_TAG d2e62a39b83c1b8ca72c266703fdc0dfdcb67952
                     SOURCE_SUBDIR rert-headers-only)
FetchContent_MakeAvailable(cubql)
set(RERT_CUBQL_INCLUDE_DIR ${cubql_SOURCE_DIR})
