// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "kleidicv/config.h"

#if KLEIDICV_ENABLE_RVV
#include <riscv_vector.h>
#endif

#include "kleidicv/kleidicv.h"
#include "kleidicv/resize/resize_linear.h"

namespace kleidicv::rvv {

kleidicv_error_t resize_to_quarter_u8(const uint8_t *src, size_t src_stride,
                                      size_t src_width, size_t src_height,
                                      uint8_t *dst, size_t dst_stride) {
  const size_t dst_width = src_width / 2;
  for (size_t y = 0; y + 1 < src_height; y += 2) {
    const uint8_t *top = src + y * src_stride;
    const uint8_t *bottom = top + src_stride;
    uint8_t *out = dst + (y / 2) * dst_stride;
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    while (x < dst_width) {
      const size_t vl = __riscv_vsetvl_e8m1(dst_width - x);
      const vuint8m1x2_t top_pair =
          __riscv_vlseg2e8_v_u8m1x2(top + 2 * x, vl);
      const vuint8m1x2_t bottom_pair =
          __riscv_vlseg2e8_v_u8m1x2(bottom + 2 * x, vl);
      const vuint8m1_t top_left =
          __riscv_vget_v_u8m1x2_u8m1(top_pair, 0);
      const vuint8m1_t top_right =
          __riscv_vget_v_u8m1x2_u8m1(top_pair, 1);
      const vuint8m1_t bottom_left =
          __riscv_vget_v_u8m1x2_u8m1(bottom_pair, 0);
      const vuint8m1_t bottom_right =
          __riscv_vget_v_u8m1x2_u8m1(bottom_pair, 1);
      vuint16m2_t sum = __riscv_vzext_vf2_u16m2(top_left, vl);
      sum = __riscv_vwaddu_wv_u16m2(sum, top_right, vl);
      sum = __riscv_vwaddu_wv_u16m2(sum, bottom_left, vl);
      sum = __riscv_vwaddu_wv_u16m2(sum, bottom_right, vl);
      sum = __riscv_vadd_vx_u16m2(sum, 2, vl);
      sum = __riscv_vsrl_vx_u16m2(sum, 2, vl);
      const vuint8m1_t result = __riscv_vnsrl_wx_u8m1(sum, 0, vl);
      __riscv_vse8_v_u8m1(out + x, result, vl);
      x += vl;
    }
#else
    for (; x < dst_width; ++x) {
      const size_t source_x = 2 * x;
      const uint16_t sum = static_cast<uint16_t>(top[source_x]) +
                           top[source_x + 1] + bottom[source_x] +
                           bottom[source_x + 1];
      out[x] = static_cast<uint8_t>((sum + 2) >> 2);
    }
#endif
  }
  return KLEIDICV_OK;
}

}  // namespace kleidicv::rvv
