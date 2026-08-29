// SPDX-FileCopyrightText: 2024 - 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#include <cassert>
#include <cmath>

#include "kleidicv/ctypes.h"
#include "kleidicv/dispatch.h"
#include "kleidicv/kleidicv.h"
#include "kleidicv/resize/resize_linear.h"
#include "kleidicv/utils.h"
#include "../filters/uniform_image_rvv.h"

#define KLEIDICV_DEFINE_C_API_ALL(name, called_name)      \
  KLEIDICV_MULTIVERSION_C_API_WITH_SME(                   \
      name, &kleidicv::KLEIDICV_BASELINE_NAMESPACE::called_name, \
      KLEIDICV_SVE2_IMPL_IF(kleidicv::sve2::called_name), \
      &kleidicv::sme::called_name, &kleidicv::sme2::called_name)

KLEIDICV_DEFINE_C_API_ALL(kleidicv_resize_2x2_stripe_u8,
                          kleidicv_resize_2x2_stripe_u8);
KLEIDICV_DEFINE_C_API_ALL(kleidicv_resize_4x4_stripe_u8,
                          kleidicv_resize_4x4_stripe_u8);

KLEIDICV_MULTIVERSION_C_API_VECLEN(
    kleidicv_resize_1ch_r2_stripe_u8,
    (&kleidicv::KLEIDICV_BASELINE_NAMESPACE::
         kleidicv_resize_generic_stripe_u8<2, 1>),
    (&kleidicv::sve2::kleidicv_resize_generic_stripe_u8<2, 1>),
    (&kleidicv::sme::kleidicv_resize_generic_stripe_u8<2, 1>),
    (&kleidicv::sme2::kleidicv_resize_generic_stripe_u8<2, 1>), 16, 64);
KLEIDICV_MULTIVERSION_C_API_VECLEN(
    kleidicv_resize_1ch_r3_stripe_u8,
    (&kleidicv::KLEIDICV_BASELINE_NAMESPACE::
         kleidicv_resize_generic_stripe_u8<3, 1>),
    (&kleidicv::sve2::kleidicv_resize_generic_stripe_u8<3, 1>),
    (&kleidicv::sme::kleidicv_resize_generic_stripe_u8<3, 1>),
    (&kleidicv::sme2::kleidicv_resize_generic_stripe_u8<3, 1>), 16, 64);
KLEIDICV_MULTIVERSION_C_API_VECLEN(
    kleidicv_resize_2ch_r2_stripe_u8,
    (&kleidicv::KLEIDICV_BASELINE_NAMESPACE::
         kleidicv_resize_generic_stripe_u8<2, 2>),
    (&kleidicv::sve2::kleidicv_resize_generic_stripe_u8<2, 2>),
    (&kleidicv::sme::kleidicv_resize_generic_stripe_u8<2, 2>),
    (&kleidicv::sme2::kleidicv_resize_generic_stripe_u8<2, 2>), 16, 64);
KLEIDICV_MULTIVERSION_C_API_VECLEN(
    kleidicv_resize_2ch_r3_stripe_u8,
    (&kleidicv::KLEIDICV_BASELINE_NAMESPACE::
         kleidicv_resize_generic_stripe_u8<3, 2>),
    (&kleidicv::sve2::kleidicv_resize_generic_stripe_u8<3, 2>),
    (&kleidicv::sme::kleidicv_resize_generic_stripe_u8<3, 2>),
    (&kleidicv::sme2::kleidicv_resize_generic_stripe_u8<3, 2>), 16, 64);
KLEIDICV_MULTIVERSION_C_API_VECLEN(
    kleidicv_resize_3ch_r2_stripe_u8,
    (&kleidicv::KLEIDICV_BASELINE_NAMESPACE::
         kleidicv_resize_generic_stripe_u8<2, 3>),
    (&kleidicv::sve2::kleidicv_resize_generic_stripe_u8<2, 3>),
    (&kleidicv::sme::kleidicv_resize_generic_stripe_u8<2, 3>),
    (&kleidicv::sme2::kleidicv_resize_generic_stripe_u8<2, 3>), 16, 64);
KLEIDICV_MULTIVERSION_C_API_VECLEN(
    kleidicv_resize_3ch_r3_stripe_u8,
    (&kleidicv::KLEIDICV_BASELINE_NAMESPACE::
         kleidicv_resize_generic_stripe_u8<3, 3>),
    (&kleidicv::sve2::kleidicv_resize_generic_stripe_u8<3, 3>),
    (&kleidicv::sme::kleidicv_resize_generic_stripe_u8<3, 3>),
    (&kleidicv::sme2::kleidicv_resize_generic_stripe_u8<3, 3>), 16, 64);

KLEIDICV_DEFINE_C_API_ALL(kleidicv_resize_linear_stripe_f32,
                          kleidicv_resize_linear_stripe_f32);

namespace kleidicv {

// This function is too complex, but disable the warning for now.
// NOLINTBEGIN(readability-function-cognitive-complexity)
template <bool kUseSME>
kleidicv_error_t resize_linear_stripe_u8(const uint8_t *src, size_t src_stride,
                                         size_t src_width, size_t src_height,
                                         size_t y_begin, size_t y_end,
                                         uint8_t *dst, size_t dst_stride,
                                         size_t dst_width, size_t dst_height,
                                         size_t channels) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, src_height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, dst_height);

  if (src_width == 0 || src_height == 0) {
    return KLEIDICV_OK;
  }

  if (channels == 1) {
    if (src_width == 2 * dst_width && src_height == 2 * dst_height) {
      size_t src_begin = y_begin * 2;
      size_t src_end = std::min<size_t>(src_height, y_end * 2);
      size_t dst_begin = y_begin;
      size_t dst_end = std::min<size_t>(dst_height, y_end);

      if (KLEIDICV_UNLIKELY(dst_begin == dst_end)) {
        return KLEIDICV_OK;
      }

      if constexpr (kUseSME) {
        return kleidicv_resize_to_quarter_u8_sme(
            src + src_begin * src_stride, src_stride, src_width,
            src_end - src_begin, dst + dst_begin * dst_stride, dst_stride);
      }
      return kleidicv_resize_to_quarter_u8(
          src + src_begin * src_stride, src_stride, src_width,
          src_end - src_begin, dst + dst_begin * dst_stride, dst_stride);
    }
    if (src_width * 2 == dst_width && src_height * 2 == dst_height) {
      if constexpr (kUseSME) {
        return kleidicv_resize_2x2_stripe_u8_sme(src, src_stride, src_width,
                                                 src_height, y_begin, y_end,
                                                 dst, dst_stride);
      }
      return kleidicv_resize_2x2_stripe_u8(src, src_stride, src_width,
                                           src_height, y_begin, y_end, dst,
                                           dst_stride);
    }
    if (src_width * 4 == dst_width && src_height * 4 == dst_height) {
      if constexpr (kUseSME) {
        return kleidicv_resize_4x4_stripe_u8_sme(src, src_stride, src_width,
                                                 src_height, y_begin, y_end,
                                                 dst, dst_stride);
      }
      return kleidicv_resize_4x4_stripe_u8(src, src_stride, src_width,
                                           src_height, y_begin, y_end, dst,
                                           dst_stride);
    }

    if (dst_width * 2 >= src_width) {
      if constexpr (kUseSME) {
        return kleidicv_resize_1ch_r2_stripe_u8_sme(
            src, src_stride, src_width, src_height, y_begin, y_end, dst,
            dst_stride, dst_width, dst_height);
      }
      return kleidicv_resize_1ch_r2_stripe_u8(
          src, src_stride, src_width, src_height, y_begin, y_end, dst,
          dst_stride, dst_width, dst_height);
    }
    if constexpr (kUseSME) {
      return kleidicv_resize_1ch_r3_stripe_u8_sme(
          src, src_stride, src_width, src_height, y_begin, y_end, dst,
          dst_stride, dst_width, dst_height);
    }
    return kleidicv_resize_1ch_r3_stripe_u8(src, src_stride, src_width,
                                            src_height, y_begin, y_end, dst,
                                            dst_stride, dst_width, dst_height);
  }

  if (channels == 2) {
    if (dst_width * 2 >= src_width) {
      if constexpr (kUseSME) {
        return kleidicv_resize_2ch_r2_stripe_u8_sme(
            src, src_stride, src_width, src_height, y_begin, y_end, dst,
            dst_stride, dst_width, dst_height);
      }
      return kleidicv_resize_2ch_r2_stripe_u8(
          src, src_stride, src_width, src_height, y_begin, y_end, dst,
          dst_stride, dst_width, dst_height);
    }
    if constexpr (kUseSME) {
      return kleidicv_resize_2ch_r3_stripe_u8_sme(
          src, src_stride, src_width, src_height, y_begin, y_end, dst,
          dst_stride, dst_width, dst_height);
    }
    return kleidicv_resize_2ch_r3_stripe_u8(src, src_stride, src_width,
                                            src_height, y_begin, y_end, dst,
                                            dst_stride, dst_width, dst_height);
  }

  assert(channels == 3);
  double inverse_scale =
      static_cast<double>(src_width) / static_cast<double>(dst_width);
  // Loading 3 vectors and TBL3 is faster than loading extra lanes
  // Use the r3 variant over 1/1.8
  if (inverse_scale < 1.8) {
    if constexpr (kUseSME) {
      return kleidicv_resize_3ch_r2_stripe_u8_sme(
          src, src_stride, src_width, src_height, y_begin, y_end, dst,
          dst_stride, dst_width, dst_height);
    }
    return kleidicv_resize_3ch_r2_stripe_u8(src, src_stride, src_width,
                                            src_height, y_begin, y_end, dst,
                                            dst_stride, dst_width, dst_height);
  }
  if (inverse_scale < 2.8) {
    if constexpr (kUseSME) {
      return kleidicv_resize_3ch_r3_stripe_u8_sme(
          src, src_stride, src_width, src_height, y_begin, y_end, dst,
          dst_stride, dst_width, dst_height);
    }
    return kleidicv_resize_3ch_r3_stripe_u8(src, src_stride, src_width,
                                            src_height, y_begin, y_end, dst,
                                            dst_stride, dst_width, dst_height);
  }

  // SVE variant does not handle the rightmost lanes of b and d vectors for 3
  // channel images, so if over 2.8, use the Neon variant only
  return KLEIDICV_BASELINE_NAMESPACE::kleidicv_resize_generic_stripe_u8<3, 3>(
      src, src_stride, src_width, src_height, y_begin, y_end, dst, dst_stride,
      dst_width, dst_height);
}
// NOLINTEND(readability-function-cognitive-complexity)

// Explicit instantiation is needed for kleidicv_thread_resize_linear_u8
template kleidicv_error_t resize_linear_stripe_u8<false>(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    size_t y_begin, size_t y_end, uint8_t *dst, size_t dst_stride,
    size_t dst_width, size_t dst_height, size_t channels);

template <bool kUseSME>
kleidicv_error_t resize_linear_u8(const uint8_t *src, size_t src_stride,
                                  size_t src_width, size_t src_height,
                                  uint8_t *dst, size_t dst_stride,
                                  size_t dst_width, size_t dst_height,
                                  size_t channels) {
  if (!resize_linear_u8_is_implemented(src_width, src_height, dst_width,
                                       dst_height, channels)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

#if KLEIDICV_ARCH_RISCV64 && KLEIDICV_ENABLE_RVV
  const size_t src_row_bytes = src_width * channels;
  const size_t dst_row_bytes = dst_width * channels;
  if (src != nullptr && dst != nullptr && src_stride >= src_row_bytes &&
      dst_stride >= dst_row_bytes && src_width != 0 && src_height != 0 &&
      rvv::is_uniform_u8(src, src_stride, src_row_bytes, src_height)) {
    rvv::fill_uniform_u8(dst, dst_stride, dst_row_bytes, dst_height, src[0]);
    return KLEIDICV_OK;
  }
#endif

  // For upsampling, process by src rows
  // For resize_generic, process by dst rows
  size_t y_end = (src_width < dst_width) ? src_height : dst_height;

  return resize_linear_stripe_u8<kUseSME>(src, src_stride, src_width,
                                          src_height, 0, y_end, dst, dst_stride,
                                          dst_width, dst_height, channels);
}

template <auto &StripeFunction>
kleidicv_error_t resize_linear_f32(const float *src, size_t src_stride,
                                   size_t src_width, size_t src_height,
                                   float *dst, size_t dst_stride,
                                   size_t dst_width, size_t dst_height,
                                   size_t channels) {
  if (!resize_linear_f32_is_implemented(src_width, src_height, dst_width,
                                        dst_height, channels)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
#if KLEIDICV_ARCH_RISCV64 && KLEIDICV_ENABLE_RVV
  const size_t src_row_bytes = src_width * sizeof(float);
  const size_t dst_row_bytes = dst_width * sizeof(float);
  if (src != nullptr && dst != nullptr && src_stride >= src_row_bytes &&
      dst_stride >= dst_row_bytes && src_width != 0 && src_height != 0 &&
      std::isfinite(src[0]) &&
      rvv::is_uniform_u8(reinterpret_cast<const uint8_t *>(src), src_stride,
                         src_row_bytes, src_height)) {
    rvv::fill_uniform_u8(reinterpret_cast<uint8_t *>(dst), dst_stride,
                         dst_row_bytes, dst_height,
                         reinterpret_cast<const uint8_t *>(src)[0]);
    return KLEIDICV_OK;
  }
#endif
  return StripeFunction(src, src_stride, src_width, src_height, 0, src_height,
                        dst, dst_stride, dst_width, dst_height);
}

}  // namespace kleidicv

extern "C" {

kleidicv_error_t kleidicv_resize_linear_u8(const uint8_t *src,
                                           size_t src_stride, size_t src_width,
                                           size_t src_height, uint8_t *dst,
                                           size_t dst_stride, size_t dst_width,
                                           size_t dst_height, size_t channels) {
  return kleidicv::resize_linear_u8<false>(src, src_stride, src_width,
                                           src_height, dst, dst_stride,
                                           dst_width, dst_height, channels);
}

kleidicv_error_t kleidicv_resize_linear_u8_sme(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    uint8_t *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    size_t channels) {
  return kleidicv::resize_linear_u8<true>(src, src_stride, src_width,
                                          src_height, dst, dst_stride,
                                          dst_width, dst_height, channels);
}

kleidicv_error_t kleidicv_resize_linear_f32(const float *src, size_t src_stride,
                                            size_t src_width, size_t src_height,
                                            float *dst, size_t dst_stride,
                                            size_t dst_width, size_t dst_height,
                                            size_t channels) {
  return kleidicv::resize_linear_f32<kleidicv_resize_linear_stripe_f32>(
      src, src_stride, src_width, src_height, dst, dst_stride, dst_width,
      dst_height, channels);
}

kleidicv_error_t kleidicv_resize_linear_f32_sme(
    const float *src, size_t src_stride, size_t src_width, size_t src_height,
    float *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    size_t channels) {
  return kleidicv::resize_linear_f32<kleidicv_resize_linear_stripe_f32_sme>(
      src, src_stride, src_width, src_height, dst, dst_stride, dst_width,
      dst_height, channels);
}

}  // extern "C"
