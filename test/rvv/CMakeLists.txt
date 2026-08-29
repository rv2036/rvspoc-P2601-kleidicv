# SPDX-FileCopyrightText: 2026 Zhuozhao Xia
#
# SPDX-License-Identifier: Apache-2.0

if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(riscv64|riscv)$")
  message(FATAL_ERROR "KLEIDICV_BUILD_RVV_SMOKE_TEST requires a riscv64 target")
endif()

add_executable(kleidicv-rvv-smoke-test test_core_rvv.cpp)
set_target_properties(kleidicv-rvv-smoke-test PROPERTIES CXX_STANDARD 17)
target_include_directories(
  kleidicv-rvv-smoke-test
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../kleidicv/include
    ${CMAKE_CURRENT_BINARY_DIR}/../../kleidicv/include
)
target_link_libraries(kleidicv-rvv-smoke-test PRIVATE kleidicv)

add_executable(kleidicv-rvv-microbenchmark benchmark_core_rvv.cpp)
set_target_properties(kleidicv-rvv-microbenchmark PROPERTIES CXX_STANDARD 17)
target_include_directories(
  kleidicv-rvv-microbenchmark
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../kleidicv/include
    ${CMAKE_CURRENT_BINARY_DIR}/../../kleidicv/include
)
target_link_libraries(kleidicv-rvv-microbenchmark PRIVATE kleidicv)
