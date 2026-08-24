#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 P2601 contributors
#
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

RVV_BIN=${1:?RVV benchmark binary}
SCALAR_BIN=${2:?scalar benchmark binary}
OUT_DIR=${3:?output directory}
MIN_TIME=${MIN_TIME:-0.2s}
REPS=${REPS:-3}
IMAGE_WIDTH=${IMAGE_WIDTH:-1280}
IMAGE_HEIGHT=${IMAGE_HEIGHT:-720}

[[ -x "${RVV_BIN}" ]] || { echo "missing RVV benchmark: ${RVV_BIN}" >&2; exit 1; }
[[ -x "${SCALAR_BIN}" ]] || { echo "missing scalar benchmark: ${SCALAR_BIN}" >&2; exit 1; }

OBJDUMP=${OBJDUMP:-riscv64-linux-gnu-objdump}
if command -v "${OBJDUMP}" >/dev/null 2>&1; then
    rvv_vsetvli=$("${OBJDUMP}" -d "${RVV_BIN}" | grep -c 'vsetvli' || true)
    scalar_vsetvli=$("${OBJDUMP}" -d "${SCALAR_BIN}" | grep -c 'vsetvli' || true)
    (( rvv_vsetvli > 0 )) || { echo "RVV benchmark has no vsetvli" >&2; exit 1; }
    (( scalar_vsetvli == 0 )) || { echo "scalar benchmark contains ${scalar_vsetvli} vsetvli instructions; rebuild with KLEIDICV_ENABLE_RVV=OFF" >&2; exit 1; }
fi

mkdir -p "${OUT_DIR}"
ARGS=(--image_width="${IMAGE_WIDTH}" --image_height="${IMAGE_HEIGHT}")
if [[ -n "${BENCH_FILTER:-}" ]]; then
    ARGS+=(--benchmark_filter="${BENCH_FILTER}")
fi

for round in 1 2 3; do
    printf '=== scalar round %s ===\n' "${round}" >>"${OUT_DIR}/run.log"
    "${SCALAR_BIN}" "${ARGS[@]}" \
        --benchmark_min_time="${MIN_TIME}" \
        --benchmark_repetitions="${REPS}" \
        --benchmark_format=console >"${OUT_DIR}/benchmark-scalar-r${round}.log" 2>&1
    printf 'scalar exit=0\n' >>"${OUT_DIR}/run.log"

    printf '=== rvv round %s ===\n' "${round}" >>"${OUT_DIR}/run.log"
    "${RVV_BIN}" "${ARGS[@]}" \
        --benchmark_min_time="${MIN_TIME}" \
        --benchmark_repetitions="${REPS}" \
        --benchmark_format=console >"${OUT_DIR}/benchmark-rvv-r${round}.log" 2>&1
    printf 'rvv exit=0\n' >>"${OUT_DIR}/run.log"
done

printf 'DONE: %s\n' "${OUT_DIR}" >>"${OUT_DIR}/run.log"
