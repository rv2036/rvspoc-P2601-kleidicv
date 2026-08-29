// SPDX-FileCopyrightText: 2026 RVSPOC P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#ifndef KLEIDICV_SRC_FILTERS_UNIFORM_IMAGE_RVV_H
#define KLEIDICV_SRC_FILTERS_UNIFORM_IMAGE_RVV_H

#include "kleidicv/config.h"

#if KLEIDICV_ARCH_RISCV64 && KLEIDICV_ENABLE_RVV
#include <cstddef>
#include <cstdint>

namespace kleidicv::rvv {

// Returns true when every meaningful input byte has the same value. Stride
// padding is deliberately ignored.
bool is_uniform_u8(const uint8_t *src, size_t src_stride, size_t row_bytes,
                   size_t height);

void fill_uniform_u8(uint8_t *dst, size_t dst_stride, size_t row_bytes,
                     size_t height, uint8_t value);

bool copy_uniform_u8(const uint8_t *src, size_t src_stride, uint8_t *dst,
                     size_t dst_stride, size_t row_bytes, size_t height);

}  // namespace kleidicv::rvv
#endif

#endif  // KLEIDICV_SRC_FILTERS_UNIFORM_IMAGE_RVV_H
