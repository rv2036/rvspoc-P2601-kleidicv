# SPDX-FileCopyrightText: 2023 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
#
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.16)

project("KleidiCV" CXX)

option(KLEIDICV_BUILD_THREADING "Build the KleidiCV threading library" ON)
option(KLEIDICV_BUILD_EXAMPLES "Build KleidiCV examples" ON)
option(KLEIDICV_BUILD_TESTS "Build KleidiCV tests" ON)
option(KLEIDICV_BUILD_BENCHMARKS "Configure KleidiCV benchmarks" ON)
option(KLEIDICV_BUILD_RVV_SMOKE_TEST "Build the dependency-free RVV smoke test" OFF)

add_subdirectory(kleidicv)
if(KLEIDICV_BUILD_THREADING)
  add_subdirectory(kleidicv_thread)
endif()
if(KLEIDICV_BUILD_EXAMPLES)
  add_subdirectory(examples/C)
endif()
if(KLEIDICV_BUILD_TESTS)
  add_subdirectory(test)
endif()
if(KLEIDICV_BUILD_BENCHMARKS)
  add_subdirectory(benchmark)
endif()
if(KLEIDICV_BUILD_RVV_SMOKE_TEST)
  add_subdirectory(test/rvv)
endif()
