#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 P2601 contributors
#
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

SOURCE_DIR="${1:?usage: $0 SOURCE_DIR [BUILD_DIR] [REPORT_PATH]}"
BUILD_DIR="${2:-${SOURCE_DIR}/build/rvspoc-a210}"
REPORT_PATH="${3:-${BUILD_DIR}/rvspoc-a210-validation.txt}"
CMAKE="${CMAKE:-cmake}"
CMAKE_GENERATOR="${CMAKE_GENERATOR:-Unix Makefiles}"
BUILD_JOBS="${BUILD_JOBS:-4}"
API_FILTER="${KLEIDICV_API_FILTER:--*CornerCasesLargeLoad:*BigSourceImage*}"

fail() {
    echo "rvspoc_a210_validate: $*" >&2
    exit 1
}

[[ -f "${SOURCE_DIR}/CMakeLists.txt" ]] || fail "SOURCE_DIR is not a project root: ${SOURCE_DIR}"
[[ "$(uname -m)" == "riscv64" ]] || fail "must run on A210 riscv64, got $(uname -m)"
command -v "${CMAKE}" >/dev/null || fail "cmake is not installed"
command -v ctest >/dev/null || fail "ctest is not installed"
command -v g++ >/dev/null || fail "g++ is not installed"

mkdir -p "$(dirname "${REPORT_PATH}")"
exec > >(tee "${REPORT_PATH}") 2>&1

echo "RVSPOC_A210_VALIDATION"
date -Is
uname -a
g++ --version | head -1
"${CMAKE}" --version | head -1
echo "source=${SOURCE_DIR}"
echo "build=${BUILD_DIR}"
echo "api_filter=${API_FILTER}"

cmake_args=(
    -S "${SOURCE_DIR}"
    -B "${BUILD_DIR}"
    -G "${CMAKE_GENERATOR}"
    -DCMAKE_BUILD_TYPE=Release
    "-DCMAKE_C_FLAGS=-march=rv64gcv -mabi=lp64d"
    "-DCMAKE_CXX_FLAGS=-march=rv64gcv -mabi=lp64d"
    -DKLEIDICV_BUILD_TESTS=ON
    -DKLEIDICV_BUILD_FULL_API_TESTS=ON
    -DKLEIDICV_BUILD_EXAMPLES=OFF
    -DKLEIDICV_BUILD_THREAD=ON
    -DKLEIDICV_BENCHMARK=OFF
)

"${CMAKE}" "${cmake_args[@]}"
"${CMAKE}" --build "${BUILD_DIR}" --parallel "${BUILD_JOBS}"
ctest --test-dir "${BUILD_DIR}" --output-on-failure -R '^kleidicv-rvv-'

api_test="${BUILD_DIR}/test/api/kleidicv-api-test"
[[ -x "${api_test}" ]] || fail "API test binary was not built: ${api_test}"
"${api_test}" --gtest_color=no --gtest_filter="${API_FILTER}"

echo "RVSPOC_A210_VALIDATION_OK"
