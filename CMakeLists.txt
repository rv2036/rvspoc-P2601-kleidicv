# SPDX-FileCopyrightText: 2023 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
#
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.16)

project("KleidiCV" CXX)

option(KLEIDICV_BUILD_THREAD "Build the optional thread support library" ON)
option(KLEIDICV_BUILD_EXAMPLES "Build the C example" ON)
option(KLEIDICV_BUILD_TESTS "Build tests" ON)
option(KLEIDICV_BUILD_FULL_API_TESTS "Build the API/framework tests on RISC-V" OFF)

if(KLEIDICV_BUILD_FULL_API_TESTS AND NOT KLEIDICV_BUILD_THREAD)
  message(FATAL_ERROR "KLEIDICV_BUILD_FULL_API_TESTS requires KLEIDICV_BUILD_THREAD=ON")
endif()

add_subdirectory(kleidicv)
if(KLEIDICV_BUILD_THREAD)
  add_subdirectory(kleidicv_thread)
endif()
if(KLEIDICV_BUILD_EXAMPLES)
  add_subdirectory(examples/C)
endif()
if(KLEIDICV_BUILD_TESTS)
  enable_testing()
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "riscv")
    add_subdirectory(test/rvv)
    if(KLEIDICV_BUILD_FULL_API_TESTS)
      add_subdirectory(test)
    endif()
  else()
    add_subdirectory(test)
  endif()
endif()
add_subdirectory(benchmark)
