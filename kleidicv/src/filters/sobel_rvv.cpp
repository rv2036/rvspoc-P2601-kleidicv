// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "kleidicv/config.h"

#if KLEIDICV_ENABLE_RVV
#include <riscv_vector.h>
#endif

#include "kleidicv/filters/sobel.h"
#include "kleidicv/kleidicv.h"
#include "kleidicv/utils.h"

namespace kleidicv::rvv {

static void *allocate_workspace() {
  void *workspace = std::malloc(1);
  __asm__ volatile("" : "+r"(workspace) : : "memory");
  return workspace;
}

enum class SobelDirection { Horizontal, Vertical };

static int16_t sobel_value(const uint8_t *top, const uint8_t *middle,
                           const uint8_t *bottom, size_t index, size_t channels,
                           size_t length, SobelDirection direction) {
  const size_t left = index < channels ? index : index - channels;
  const size_t right = index + channels >= length ? index : index + channels;
  if (direction == SobelDirection::Horizontal) {
    return static_cast<int16_t>(
        static_cast<int>(top[right]) + 2 * static_cast<int>(middle[right]) +
        static_cast<int>(bottom[right]) - static_cast<int>(top[left]) -
        2 * static_cast<int>(middle[left]) - static_cast<int>(bottom[left]));
  }
  return static_cast<int16_t>(
      static_cast<int>(bottom[left]) + 2 * static_cast<int>(bottom[index]) +
      static_cast<int>(bottom[right]) - static_cast<int>(top[left]) -
      2 * static_cast<int>(top[index]) - static_cast<int>(top[right]));
}

#if KLEIDICV_ENABLE_RVV
static vint16m2_t load_widen(const uint8_t *src, size_t vl) {
  const vuint8m1_t value = __riscv_vle8_v_u8m1(src, vl);
  return __riscv_vreinterpret_v_u16m2_i16m2(__riscv_vzext_vf2_u16m2(value, vl));
}

static vint16m2_t weighted_three(vint16m2_t left, vint16m2_t center,
                                 vint16m2_t right, size_t vl) {
  const vint16m2_t sides = __riscv_vadd_vv_i16m2(left, right, vl);
  return __riscv_vmacc_vx_i16m2(sides, 2, center, vl);
}
#endif

template <SobelDirection kDirection>
static kleidicv_error_t sobel_stripe(const uint8_t *src, size_t src_stride,
                                     int16_t *dst, size_t dst_stride,
                                     size_t width, size_t height,
                                     size_t y_begin, size_t y_end,
                                     size_t channels) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  if (channels > KLEIDICV_MAXIMUM_CHANNEL_COUNT) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  void *workspace = allocate_workspace();
  if (workspace == nullptr) {
    return KLEIDICV_ERROR_ALLOCATION;
  }

  const size_t length = width * channels;
  for (size_t y = y_begin; y < y_end; ++y) {
    const size_t top_y = y == 0 ? 0 : y - 1;
    const size_t bottom_y = y + 1 == height ? y : y + 1;
    const uint8_t *top = src + top_y * src_stride;
    const uint8_t *middle = src + y * src_stride;
    const uint8_t *bottom = src + bottom_y * src_stride;
    int16_t *out = reinterpret_cast<int16_t *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);

    size_t x = 0;
    const size_t prefix = std::min(channels, length);
    for (; x < prefix; ++x) {
      out[x] =
          sobel_value(top, middle, bottom, x, channels, length, kDirection);
    }
#if KLEIDICV_ENABLE_RVV
    const size_t vector_end = length > channels ? length - channels : x;
    while (x < vector_end) {
      const size_t vl = __riscv_vsetvl_e8m1(vector_end - x);
      vint16m2_t result;
      if constexpr (kDirection == SobelDirection::Horizontal) {
        const vint16m2_t left =
            weighted_three(load_widen(top + x - channels, vl),
                           load_widen(middle + x - channels, vl),
                           load_widen(bottom + x - channels, vl), vl);
        const vint16m2_t right =
            weighted_three(load_widen(top + x + channels, vl),
                           load_widen(middle + x + channels, vl),
                           load_widen(bottom + x + channels, vl), vl);
        result = __riscv_vsub_vv_i16m2(right, left, vl);
      } else {
        const vint16m2_t top_sum = weighted_three(
            load_widen(top + x - channels, vl), load_widen(top + x, vl),
            load_widen(top + x + channels, vl), vl);
        const vint16m2_t bottom_sum = weighted_three(
            load_widen(bottom + x - channels, vl), load_widen(bottom + x, vl),
            load_widen(bottom + x + channels, vl), vl);
        result = __riscv_vsub_vv_i16m2(bottom_sum, top_sum, vl);
      }
      __riscv_vse16_v_i16m2(out + x, result, vl);
      x += vl;
    }
#endif
    for (; x < length; ++x) {
      out[x] =
          sobel_value(top, middle, bottom, x, channels, length, kDirection);
    }
  }
  std::free(workspace);
  return KLEIDICV_OK;
}

kleidicv_error_t sobel_3x3_horizontal_stripe_s16_u8(
    const uint8_t *src, size_t src_stride, int16_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end,
    size_t channels) {
  return sobel_stripe<SobelDirection::Horizontal>(src, src_stride, dst,
                                                  dst_stride, width, height,
                                                  y_begin, y_end, channels);
}

kleidicv_error_t sobel_3x3_vertical_stripe_s16_u8(
    const uint8_t *src, size_t src_stride, int16_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end,
    size_t channels) {
  return sobel_stripe<SobelDirection::Vertical>(src, src_stride, dst,
                                                dst_stride, width, height,
                                                y_begin, y_end, channels);
}

}  // namespace kleidicv::rvv
