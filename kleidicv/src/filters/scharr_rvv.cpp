// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <cstdlib>

#include "kleidicv/config.h"

#if KLEIDICV_ENABLE_RVV
#include <riscv_vector.h>
#endif

#include "kleidicv/filters/scharr.h"
#include "kleidicv/kleidicv.h"
#include "kleidicv/utils.h"

namespace kleidicv::rvv {

static void *allocate_workspace() {
  void *workspace = std::malloc(1);
  __asm__ volatile("" : "+r"(workspace) : : "memory");
  return workspace;
}

#if KLEIDICV_ENABLE_RVV
static vint16m2_t load_widen(const uint8_t *src, size_t vl) {
  return __riscv_vreinterpret_v_u16m2_i16m2(
      __riscv_vzext_vf2_u16m2(__riscv_vle8_v_u8m1(src, vl), vl));
}

static vint16m2_t difference(const uint8_t *positive, const uint8_t *negative,
                             size_t vl) {
  return __riscv_vsub_vv_i16m2(load_widen(positive, vl),
                               load_widen(negative, vl), vl);
}
#endif

kleidicv_error_t kleidicv_scharr_interleaved_stripe_s16_u8(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    size_t src_channels, int16_t *dst, size_t dst_stride, size_t y_begin,
    size_t y_end) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, src_height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, src_height);
  CHECK_IMAGE_SIZE(src_width, src_height);
  void *workspace = allocate_workspace();
  if (workspace == nullptr) {
    return KLEIDICV_ERROR_ALLOCATION;
  }

  const size_t output_length = (src_width - 2) * src_channels;
  for (size_t y = y_begin; y < y_end; ++y) {
    const uint8_t *top = src + y * src_stride;
    const uint8_t *middle = top + src_stride;
    const uint8_t *bottom = middle + src_stride;
    int16_t *out = reinterpret_cast<int16_t *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    while (x < output_length) {
      const size_t vl = __riscv_vsetvl_e8m1(output_length - x);
      const vint16m2_t top_sides = __riscv_vadd_vv_i16m2(
          difference(top + x + 2 * src_channels, top + x, vl),
          difference(bottom + x + 2 * src_channels, bottom + x, vl), vl);
      vint16m2_t horizontal = __riscv_vmul_vx_i16m2(top_sides, 3, vl);
      horizontal = __riscv_vmacc_vx_i16m2(
          horizontal, 10,
          difference(middle + x + 2 * src_channels, middle + x, vl), vl);

      const vint16m2_t vertical_sides =
          __riscv_vadd_vv_i16m2(difference(bottom + x, top + x, vl),
                                difference(bottom + x + 2 * src_channels,
                                           top + x + 2 * src_channels, vl),
                                vl);
      vint16m2_t vertical = __riscv_vmul_vx_i16m2(vertical_sides, 3, vl);
      vertical = __riscv_vmacc_vx_i16m2(
          vertical, 10,
          difference(bottom + x + src_channels, top + x + src_channels, vl),
          vl);

      const vint16m2x2_t result =
          __riscv_vcreate_v_i16m2x2(horizontal, vertical);
      __riscv_vsseg2e16_v_i16m2x2(out + 2 * x, result, vl);
      x += vl;
    }
#else
    for (; x < output_length; ++x) {
      const size_t left = x;
      const size_t center = x + src_channels;
      const size_t right = x + 2 * src_channels;
      out[2 * x] = static_cast<int16_t>(3 * (static_cast<int>(top[right]) -
                                             static_cast<int>(top[left]) +
                                             static_cast<int>(bottom[right]) -
                                             static_cast<int>(bottom[left])) +
                                        10 * (static_cast<int>(middle[right]) -
                                              static_cast<int>(middle[left])));
      out[2 * x + 1] = static_cast<int16_t>(
          3 * (static_cast<int>(bottom[left]) - static_cast<int>(top[left]) +
               static_cast<int>(bottom[right]) - static_cast<int>(top[right])) +
          10 * (static_cast<int>(bottom[center]) -
                static_cast<int>(top[center])));
    }
#endif
  }
  std::free(workspace);
  return KLEIDICV_OK;
}

}  // namespace kleidicv::rvv
