# SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-FileCopyrightText: 2026 P2601 contributors
#
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.16)

enable_testing()

add_executable(kleidicv-rvv-add-smoke add_smoke.cpp)
target_include_directories(kleidicv-rvv-add-smoke PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../kleidicv/include
  ${CMAKE_CURRENT_BINARY_DIR}/../../kleidicv/include
)
set_target_properties(kleidicv-rvv-add-smoke PROPERTIES CXX_STANDARD 17)
target_link_libraries(kleidicv-rvv-add-smoke PRIVATE kleidicv)

if(KLEIDICV_ENABLE_RVV)
  target_compile_options(kleidicv-rvv-add-smoke PRIVATE "-march=rv64gcv")
else()
  target_compile_options(kleidicv-rvv-add-smoke PRIVATE "-march=rv64gc")
endif()

add_test(NAME kleidicv-rvv-add-smoke COMMAND kleidicv-rvv-add-smoke)

add_executable(kleidicv-rvv-elementwise-smoke elementwise_smoke.cpp)
target_include_directories(kleidicv-rvv-elementwise-smoke PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../kleidicv/include
  ${CMAKE_CURRENT_BINARY_DIR}/../../kleidicv/include
)
set_target_properties(kleidicv-rvv-elementwise-smoke PROPERTIES CXX_STANDARD 17)
target_link_libraries(kleidicv-rvv-elementwise-smoke PRIVATE kleidicv)

if(KLEIDICV_ENABLE_RVV)
  target_compile_options(kleidicv-rvv-elementwise-smoke PRIVATE "-march=rv64gcv")
else()
  target_compile_options(kleidicv-rvv-elementwise-smoke PRIVATE "-march=rv64gc")
endif()

add_test(NAME kleidicv-rvv-elementwise-smoke COMMAND kleidicv-rvv-elementwise-smoke)

add_executable(kleidicv-rvv-conversions-smoke conversions_smoke.cpp)
target_include_directories(kleidicv-rvv-conversions-smoke PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../kleidicv/include
  ${CMAKE_CURRENT_BINARY_DIR}/../../kleidicv/include
)
set_target_properties(kleidicv-rvv-conversions-smoke PROPERTIES CXX_STANDARD 17)
target_link_libraries(kleidicv-rvv-conversions-smoke PRIVATE kleidicv)

if(KLEIDICV_ENABLE_RVV)
  target_compile_options(kleidicv-rvv-conversions-smoke PRIVATE "-march=rv64gcv")
else()
  target_compile_options(kleidicv-rvv-conversions-smoke PRIVATE "-march=rv64gc")
endif()

add_test(NAME kleidicv-rvv-conversions-smoke COMMAND kleidicv-rvv-conversions-smoke)

add_executable(kleidicv-rvv-analysis-smoke analysis_smoke.cpp)
target_include_directories(kleidicv-rvv-analysis-smoke PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../kleidicv/include
  ${CMAKE_CURRENT_BINARY_DIR}/../../kleidicv/include
)
set_target_properties(kleidicv-rvv-analysis-smoke PROPERTIES CXX_STANDARD 17)
target_link_libraries(kleidicv-rvv-analysis-smoke PRIVATE kleidicv)

if(KLEIDICV_ENABLE_RVV)
  target_compile_options(kleidicv-rvv-analysis-smoke PRIVATE "-march=rv64gcv")
else()
  target_compile_options(kleidicv-rvv-analysis-smoke PRIVATE "-march=rv64gc")
endif()

add_test(NAME kleidicv-rvv-analysis-smoke COMMAND kleidicv-rvv-analysis-smoke)

add_executable(kleidicv-rvv-transform-smoke transform_smoke.cpp)
target_include_directories(kleidicv-rvv-transform-smoke PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../kleidicv/include
  ${CMAKE_CURRENT_BINARY_DIR}/../../kleidicv/include
)
set_target_properties(kleidicv-rvv-transform-smoke PROPERTIES CXX_STANDARD 17)
target_link_libraries(kleidicv-rvv-transform-smoke PRIVATE kleidicv)

if(KLEIDICV_ENABLE_RVV)
  target_compile_options(kleidicv-rvv-transform-smoke PRIVATE "-march=rv64gcv")
else()
  target_compile_options(kleidicv-rvv-transform-smoke PRIVATE "-march=rv64gc")
endif()

add_test(NAME kleidicv-rvv-transform-smoke COMMAND kleidicv-rvv-transform-smoke)

add_executable(kleidicv-rvv-resize-smoke resize_smoke.cpp)
target_include_directories(kleidicv-rvv-resize-smoke PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../kleidicv/include
  ${CMAKE_CURRENT_BINARY_DIR}/../../kleidicv/include
)
set_target_properties(kleidicv-rvv-resize-smoke PROPERTIES CXX_STANDARD 17)
target_link_libraries(kleidicv-rvv-resize-smoke PRIVATE kleidicv)

if(KLEIDICV_ENABLE_RVV)
  target_compile_options(kleidicv-rvv-resize-smoke PRIVATE "-march=rv64gcv")
else()
  target_compile_options(kleidicv-rvv-resize-smoke PRIVATE "-march=rv64gc")
endif()

add_test(NAME kleidicv-rvv-resize-smoke COMMAND kleidicv-rvv-resize-smoke)

add_executable(kleidicv-rvv-morphology-smoke morphology_smoke.cpp)
target_include_directories(kleidicv-rvv-morphology-smoke PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../kleidicv/include
  ${CMAKE_CURRENT_BINARY_DIR}/../../kleidicv/include
)
set_target_properties(kleidicv-rvv-morphology-smoke PROPERTIES CXX_STANDARD 17)
target_link_libraries(kleidicv-rvv-morphology-smoke PRIVATE kleidicv)

if(KLEIDICV_ENABLE_RVV)
  target_compile_options(kleidicv-rvv-morphology-smoke PRIVATE "-march=rv64gcv")
else()
  target_compile_options(kleidicv-rvv-morphology-smoke PRIVATE "-march=rv64gc")
endif()

add_test(NAME kleidicv-rvv-morphology-smoke COMMAND kleidicv-rvv-morphology-smoke)

add_executable(kleidicv-rvv-filters-smoke filters_smoke.cpp)
target_include_directories(kleidicv-rvv-filters-smoke PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../kleidicv/include
  ${CMAKE_CURRENT_BINARY_DIR}/../../kleidicv/include
)
set_target_properties(kleidicv-rvv-filters-smoke PROPERTIES CXX_STANDARD 17)
target_link_libraries(kleidicv-rvv-filters-smoke PRIVATE kleidicv)

if(KLEIDICV_ENABLE_RVV)
  target_compile_options(kleidicv-rvv-filters-smoke PRIVATE "-march=rv64gcv")
else()
  target_compile_options(kleidicv-rvv-filters-smoke PRIVATE "-march=rv64gc")
endif()

add_test(NAME kleidicv-rvv-filters-smoke COMMAND kleidicv-rvv-filters-smoke)

add_executable(kleidicv-rvv-yuv-smoke yuv_smoke.cpp)
target_include_directories(kleidicv-rvv-yuv-smoke PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../kleidicv/include
  ${CMAKE_CURRENT_BINARY_DIR}/../../kleidicv/include
)
set_target_properties(kleidicv-rvv-yuv-smoke PROPERTIES CXX_STANDARD 17)
target_link_libraries(kleidicv-rvv-yuv-smoke PRIVATE kleidicv)

if(KLEIDICV_ENABLE_RVV)
  target_compile_options(kleidicv-rvv-yuv-smoke PRIVATE "-march=rv64gcv")
else()
  target_compile_options(kleidicv-rvv-yuv-smoke PRIVATE "-march=rv64gc")
endif()

add_test(NAME kleidicv-rvv-yuv-smoke COMMAND kleidicv-rvv-yuv-smoke)

add_executable(kleidicv-rvv-lk-smoke lk_smoke.cpp)
target_include_directories(kleidicv-rvv-lk-smoke PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../kleidicv/include
  ${CMAKE_CURRENT_BINARY_DIR}/../../kleidicv/include
)
set_target_properties(kleidicv-rvv-lk-smoke PROPERTIES CXX_STANDARD 17)
target_link_libraries(kleidicv-rvv-lk-smoke PRIVATE kleidicv)

if(KLEIDICV_ENABLE_RVV)
  target_compile_options(kleidicv-rvv-lk-smoke PRIVATE "-march=rv64gcv")
else()
  target_compile_options(kleidicv-rvv-lk-smoke PRIVATE "-march=rv64gc")
endif()

add_test(NAME kleidicv-rvv-lk-smoke COMMAND kleidicv-rvv-lk-smoke)

add_executable(kleidicv-rvv-lk-pyramid-smoke lk_pyramid_smoke.cpp)
target_include_directories(kleidicv-rvv-lk-pyramid-smoke PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../kleidicv/include
  ${CMAKE_CURRENT_BINARY_DIR}/../../kleidicv/include
)
set_target_properties(kleidicv-rvv-lk-pyramid-smoke PROPERTIES CXX_STANDARD 17)
target_link_libraries(kleidicv-rvv-lk-pyramid-smoke PRIVATE kleidicv)

if(KLEIDICV_ENABLE_RVV)
  target_compile_options(kleidicv-rvv-lk-pyramid-smoke PRIVATE "-march=rv64gcv")
else()
  target_compile_options(kleidicv-rvv-lk-pyramid-smoke PRIVATE "-march=rv64gc")
endif()

add_test(NAME kleidicv-rvv-lk-pyramid-smoke COMMAND kleidicv-rvv-lk-pyramid-smoke)
