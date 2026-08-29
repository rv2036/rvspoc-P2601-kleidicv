// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

#include "kleidicv/config.h"

#if KLEIDICV_ENABLE_RVV
#include <riscv_vector.h>
#endif

#include "kleidicv/kleidicv.h"
#include "kleidicv/types.h"
#include "kleidicv/utils.h"

namespace kleidicv::rvv {

template <typename T, typename U>
kleidicv_error_t scale(const T *src, size_t src_stride, U *dst,
                       size_t dst_stride, size_t width, size_t height,
                       double scale, double shift);

static uint8_t scale_u8_value(uint8_t value, double scale, double shift) {
  const float result = static_cast<float>(value * scale + shift);
  if (result < 0.0F) {
    return 0;
  }
  if (result > static_cast<float>(std::numeric_limits<uint8_t>::max())) {
    return std::numeric_limits<uint8_t>::max();
  }
  return static_cast<uint8_t>(std::lrintf(result));
}

template <>
kleidicv_error_t scale(const uint8_t *src, size_t src_stride, uint8_t *dst,
                       size_t dst_stride, size_t width, size_t height,
                       double scale, double shift) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);

  // For short rows, calculating the handful of results is cheaper than
  // initializing and reading a complete lookup table.
  if (width * height < 256) {
    for (size_t y = 0; y < height; ++y) {
      const uint8_t *in = src + y * src_stride;
      uint8_t *out = dst + y * dst_stride;
      for (size_t x = 0; x < width; ++x) {
        out[x] = scale_u8_value(in[x], scale, shift);
      }
    }
    return KLEIDICV_OK;
  }

  std::array<uint8_t, 256> table{};
  for (size_t i = 0; i < table.size(); ++i) {
    table[i] = scale_u8_value(static_cast<uint8_t>(i), scale, shift);
  }

  for (size_t y = 0; y < height; ++y) {
    const uint8_t *in = src + y * src_stride;
    uint8_t *out = dst + y * dst_stride;
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    while (x < width) {
      const size_t vl = __riscv_vsetvl_e8m1(width - x);
      const vuint8m1_t indices = __riscv_vle8_v_u8m1(in + x, vl);
      const vuint8m1_t result =
          __riscv_vluxei8_v_u8m1(table.data(), indices, vl);
      __riscv_vse8_v_u8m1(out + x, result, vl);
      x += vl;
    }
#else
    for (; x < width; ++x) {
      out[x] = table[in[x]];
    }
#endif
  }
  return KLEIDICV_OK;
}

template <>
kleidicv_error_t scale(const float *src, size_t src_stride, float *dst,
                       size_t dst_stride, size_t width, size_t height,
                       double scale, double shift) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);

  const float fscale = static_cast<float>(scale);
  const float fshift = static_cast<float>(shift);
  for (size_t y = 0; y < height; ++y) {
    const float *in = reinterpret_cast<const float *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    float *out = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(dst) +
                                           y * dst_stride);
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    while (x < width) {
      const size_t vl = __riscv_vsetvl_e32m1(width - x);
      const vfloat32m1_t input = __riscv_vle32_v_f32m1(in + x, vl);
      vfloat32m1_t result;
      if (scale == 1.0) {
        result = __riscv_vfadd_vf_f32m1(input, fshift, vl);
      } else {
        result = __riscv_vfmacc_vf_f32m1(
            __riscv_vfmv_v_f_f32m1(fshift, vl), fscale, input, vl);
      }
      __riscv_vse32_v_f32m1(out + x, result, vl);
      x += vl;
    }
#else
    for (; x < width; ++x) {
      out[x] = scale == 1.0 ? in[x] + fshift
                            : std::fma(in[x], fscale, fshift);
    }
#endif
  }
  return KLEIDICV_OK;
}

template <>
kleidicv_error_t scale(const uint8_t *src, size_t src_stride, float16_t *dst,
                       size_t dst_stride, size_t width, size_t height,
                       double scale, double shift) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);

  const float fscale = static_cast<float>(scale);
  const float fshift = static_cast<float>(shift);
  for (size_t y = 0; y < height; ++y) {
    const uint8_t *in = src + y * src_stride;
    float16_t *out = reinterpret_cast<float16_t *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t x = 0; x < width; ++x) {
      out[x] = static_cast<float16_t>(
          static_cast<float>(in[x]) * fscale + fshift);
    }
  }
  return KLEIDICV_OK;
}

}  // namespace kleidicv::rvv
