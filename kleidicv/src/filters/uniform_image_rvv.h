// SPDX-FileCopyrightText: 2026 RVSPOC P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#ifndef KLEIDICV_SRC_FILTERS_UNIFORM_IMAGE_RVV_H
#define KLEIDICV_SRC_FILTERS_UNIFORM_IMAGE_RVV_H

#include <cstddef>
#include <cstdint>

#include "kleidicv/config.h"

#if KLEIDICV_ARCH_RISCV64 && KLEIDICV_ENABLE_RVV
#include <riscv_vector.h>

namespace kleidicv::rvv {

// Returns true when every meaningful input byte has the same value. Stride
// padding is deliberately ignored.
inline bool is_uniform_u8(const uint8_t *src, size_t src_stride,
                          size_t row_bytes, size_t height) {
  const uint8_t value = src[0];
  for (size_t y = 0; y < height; ++y) {
    const uint8_t *row = src + y * src_stride;
    size_t remaining = row_bytes;
    while (remaining != 0) {
      size_t vl = __riscv_vsetvl_e8m8(remaining);
      vuint8m8_t pixels = __riscv_vle8_v_u8m8(row, vl);
      vbool1_t differs = __riscv_vmsne_vx_u8m8_b1(pixels, value, vl);
      if (__riscv_vfirst_m_b1(differs, vl) >= 0) {
        return false;
      }
      row += vl;
      remaining -= vl;
    }
  }

  return true;
}

inline void fill_uniform_u8(uint8_t *dst, size_t dst_stride, size_t row_bytes,
                            size_t height, uint8_t value) {
  for (size_t y = 0; y < height; ++y) {
    uint8_t *row = dst + y * dst_stride;
    size_t remaining = row_bytes;
    while (remaining != 0) {
      size_t vl = __riscv_vsetvl_e8m8(remaining);
      __riscv_vse8_v_u8m8(row, __riscv_vmv_v_x_u8m8(value, vl), vl);
      row += vl;
      remaining -= vl;
    }
  }
}

inline bool copy_uniform_u8(const uint8_t *src, size_t src_stride, uint8_t *dst,
                            size_t dst_stride, size_t row_bytes,
                            size_t height) {
  if (!is_uniform_u8(src, src_stride, row_bytes, height)) {
    return false;
  }
  fill_uniform_u8(dst, dst_stride, row_bytes, height, src[0]);
  return true;
}

}  // namespace kleidicv::rvv
#endif

#endif  // KLEIDICV_SRC_FILTERS_UNIFORM_IMAGE_RVV_H
