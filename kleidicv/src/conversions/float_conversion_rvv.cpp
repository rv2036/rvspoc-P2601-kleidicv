// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "kleidicv/config.h"

#if KLEIDICV_ENABLE_RVV
#include <riscv_vector.h>
#endif

#include "kleidicv/conversions/float_conversion.h"
#include "kleidicv/kleidicv.h"
#include "kleidicv/utils.h"

namespace kleidicv::rvv {

template <typename T>
static T scalar_float_to_integer(float value) {
  if (std::isnan(value)) {
    return 0;
  }
  const float rounded = std::nearbyint(value);
  const float clamped =
      std::max(static_cast<float>(std::numeric_limits<T>::lowest()),
               std::min(rounded,
                        static_cast<float>(std::numeric_limits<T>::max())));
  return static_cast<T>(clamped);
}

template <typename T>
static kleidicv_error_t f32_to_integer(const float *src, size_t src_stride,
                                       T *dst, size_t dst_stride, size_t width,
                                       size_t height) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);

  for (size_t y = 0; y < height; ++y) {
    const float *in = reinterpret_cast<const float *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    T *out = reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(dst) +
                                   y * dst_stride);
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    while (x < width) {
      const size_t vl = __riscv_vsetvl_e8m1(width - x);
      const vfloat32m4_t input = __riscv_vle32_v_f32m4(in + x, vl);
      const vbool8_t nan = __riscv_vmfne_vv_f32m4_b8(input, input, vl);
      if constexpr (std::is_signed_v<T>) {
        const vint32m4_t wide = __riscv_vfcvt_x_f_v_i32m4(input, vl);
        const vint16m2_t half = __riscv_vnclip_wx_i16m2(wide, 0, 0, vl);
        vint8m1_t result = __riscv_vnclip_wx_i8m1(half, 0, 0, vl);
        result = __riscv_vmerge_vxm_i8m1(result, 0, nan, vl);
        __riscv_vse8_v_i8m1(out + x, result, vl);
      } else {
        const vuint32m4_t wide = __riscv_vfcvt_xu_f_v_u32m4(input, vl);
        const vuint16m2_t half =
            __riscv_vnclipu_wx_u16m2(wide, 0, 0, vl);
        vuint8m1_t result = __riscv_vnclipu_wx_u8m1(half, 0, 0, vl);
        result = __riscv_vmerge_vxm_u8m1(result, 0, nan, vl);
        __riscv_vse8_v_u8m1(out + x, result, vl);
      }
      x += vl;
    }
#else
    for (; x < width; ++x) {
      out[x] = scalar_float_to_integer<T>(in[x]);
    }
#endif
  }
  return KLEIDICV_OK;
}

kleidicv_error_t f32_to_s8(const float *src, size_t src_stride, int8_t *dst,
                           size_t dst_stride, size_t width, size_t height) {
  return f32_to_integer(src, src_stride, dst, dst_stride, width, height);
}

kleidicv_error_t f32_to_u8(const float *src, size_t src_stride, uint8_t *dst,
                           size_t dst_stride, size_t width, size_t height) {
  return f32_to_integer(src, src_stride, dst, dst_stride, width, height);
}

template <typename T>
static kleidicv_error_t integer_to_f32(const T *src, size_t src_stride,
                                       float *dst, size_t dst_stride,
                                       size_t width, size_t height) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);

  for (size_t y = 0; y < height; ++y) {
    const T *in = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    float *out = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(dst) +
                                           y * dst_stride);
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    while (x < width) {
      const size_t vl = __riscv_vsetvl_e8m1(width - x);
      if constexpr (std::is_signed_v<T>) {
        const vint8m1_t input = __riscv_vle8_v_i8m1(in + x, vl);
        const vint16m2_t half = __riscv_vsext_vf2_i16m2(input, vl);
        const vint32m4_t wide = __riscv_vsext_vf2_i32m4(half, vl);
        const vfloat32m4_t result = __riscv_vfcvt_f_x_v_f32m4(wide, vl);
        __riscv_vse32_v_f32m4(out + x, result, vl);
      } else {
        const vuint8m1_t input = __riscv_vle8_v_u8m1(in + x, vl);
        const vuint16m2_t half = __riscv_vzext_vf2_u16m2(input, vl);
        const vuint32m4_t wide = __riscv_vzext_vf2_u32m4(half, vl);
        const vfloat32m4_t result = __riscv_vfcvt_f_xu_v_f32m4(wide, vl);
        __riscv_vse32_v_f32m4(out + x, result, vl);
      }
      x += vl;
    }
#else
    for (; x < width; ++x) {
      out[x] = static_cast<float>(in[x]);
    }
#endif
  }
  return KLEIDICV_OK;
}

kleidicv_error_t s8_to_f32(const int8_t *src, size_t src_stride, float *dst,
                           size_t dst_stride, size_t width, size_t height) {
  return integer_to_f32(src, src_stride, dst, dst_stride, width, height);
}

kleidicv_error_t u8_to_f32(const uint8_t *src, size_t src_stride, float *dst,
                           size_t dst_stride, size_t width, size_t height) {
  return integer_to_f32(src, src_stride, dst, dst_stride, width, height);
}

}  // namespace kleidicv::rvv
