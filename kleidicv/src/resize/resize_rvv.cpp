// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: 2026 P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>

#include "kleidicv/resize/resize_linear.h"
#include "kleidicv/utils.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace kleidicv::rvv {

namespace {

template <typename T>
T linear_sample(const T *src, size_t src_stride, size_t src_width,
               size_t src_height, size_t channels, double x, double y,
               size_t channel) {
  const size_t x0 = std::min(src_width - 1, static_cast<size_t>(std::floor(x)));
  const size_t y0 =
      std::min(src_height - 1, static_cast<size_t>(std::floor(y)));
  const size_t x1 = std::min(src_width - 1, x0 + 1);
  const size_t y1 = std::min(src_height - 1, y0 + 1);
  const double xfrac = x - std::floor(x);
  const double yfrac = y - std::floor(y);
  const auto *row0 = reinterpret_cast<const T *>(
      reinterpret_cast<const uint8_t *>(src) + y0 * src_stride);
  const auto *row1 = reinterpret_cast<const T *>(
      reinterpret_cast<const uint8_t *>(src) + y1 * src_stride);
  const double a = static_cast<double>(row0[x0 * channels + channel]);
  const double b = static_cast<double>(row0[x1 * channels + channel]);
  const double c = static_cast<double>(row1[x0 * channels + channel]);
  const double d = static_cast<double>(row1[x1 * channels + channel]);
  const double value = (a + (b - a) * xfrac) * (1.0 - yfrac) +
                       (c + (d - c) * xfrac) * yfrac;
  if constexpr (std::is_same_v<T, uint8_t>) {
    return static_cast<T>(std::clamp(std::lround(value), 0L, 255L));
  }
  return static_cast<T>(value);
}

#if defined(__riscv_vector)

bool resize_generic_u8_rvv(
    const uint8_t *src, size_t src_stride, size_t src_width,
    size_t src_height, size_t y_begin, size_t y_end, uint8_t *dst,
    size_t dst_stride, size_t dst_width, size_t dst_height, size_t channels) {
  constexpr size_t kFractionScale = 256;
  constexpr size_t kMaxLanes = 256;
  constexpr size_t kMaxOffset =
      static_cast<size_t>(std::numeric_limits<uint32_t>::max());

  if (src_width > kMaxOffset / channels) {
    return false;
  }
  const size_t source_row_bytes = src_width * channels;
  if (src_height > 1 &&
      src_stride > (kMaxOffset - (source_row_bytes - 1)) / (src_height - 1)) {
    return false;
  }

  // Precompute the source-x decomposition for every destination column once
  // (x0, x1, 8-bit fraction).  The row loop then only loads table slices and
  // gathers, removing the per-lane double floor/clamp/lround work.
  size_t table_bytes = 0;
  if (__builtin_mul_overflow(
          dst_width, sizeof(uint32_t) * 2 + sizeof(uint16_t) * 2,
          &table_bytes)) {
    return false;
  }
  auto tables = std::unique_ptr<uint8_t[], decltype(&std::free)>(
      static_cast<uint8_t *>(std::malloc(table_bytes)), &std::free);
  if (!tables) {
    return false;
  }
  auto *x0_table = reinterpret_cast<uint32_t *>(tables.get());
  auto *x1_table = x0_table + dst_width;
  auto *xfrac_table = reinterpret_cast<uint16_t *>(x1_table + dst_width);
  auto *nxfrac_table = xfrac_table + dst_width;
  const double x_scale = static_cast<double>(src_width) / dst_width;
  for (size_t x = 0; x != dst_width; ++x) {
    const double source_x = std::max(
        0.0, (static_cast<double>(x) + 0.5) * x_scale - 0.5);
    const double source_x_floor = std::floor(source_x);
    const size_t x0 = std::min(
        src_width - 1, static_cast<size_t>(source_x_floor));
    const size_t x1 = std::min(src_width - 1, x0 + 1);
    const auto fraction = static_cast<size_t>(std::clamp(
        std::lround((source_x - source_x_floor) * kFractionScale), 0L,
        static_cast<long>(kFractionScale)));
    x0_table[x] = static_cast<uint32_t>(x0 * channels);
    x1_table[x] = static_cast<uint32_t>(x1 * channels);
    xfrac_table[x] = static_cast<uint16_t>(fraction);
    nxfrac_table[x] = static_cast<uint16_t>(kFractionScale - fraction);
  }
  const size_t begin = std::min(y_begin, dst_height);
  const size_t end = std::min(y_end, dst_height);
  for (size_t y = begin; y != end; ++y) {
    const double source_y = std::max(
        0.0, (static_cast<double>(y) + 0.5) * src_height / dst_height - 0.5);
    const double source_y_floor = std::floor(source_y);
    const size_t y0 = std::min(
        src_height - 1, static_cast<size_t>(source_y_floor));
    const size_t y1 = std::min(src_height - 1, y0 + 1);
    const auto yfrac = static_cast<size_t>(std::clamp(
        std::lround((source_y - source_y_floor) * kFractionScale), 0L,
        static_cast<long>(kFractionScale)));
    const size_t nyfrac = kFractionScale - yfrac;
    const size_t row0_offset = y0 * src_stride;
    const size_t row1_offset = y1 * src_stride;
    uint8_t *dst_row = reinterpret_cast<uint8_t *>(dst) + y * dst_stride;

    for (size_t x = 0; x < dst_width;) {
      const size_t vl = __riscv_vsetvl_e8m1(
          std::min(dst_width - x, kMaxLanes));
      if (vl == 0) {
        return false;
      }
      const auto base_indices_a =
          __riscv_vle32_v_u32m4(x0_table + x, vl);
      const auto base_indices_b =
          __riscv_vle32_v_u32m4(x1_table + x, vl);
      const auto xfrac16 =
          __riscv_vle16_v_u16m2(xfrac_table + x, vl);
      const auto nxfrac16 =
          __riscv_vle16_v_u16m2(nxfrac_table + x, vl);
      for (size_t channel = 0; channel != channels; ++channel) {
        const auto indices_a = __riscv_vadd_vx_u32m4(
            base_indices_a, static_cast<uint32_t>(row0_offset + channel), vl);
        const auto indices_b = __riscv_vadd_vx_u32m4(
            base_indices_b, static_cast<uint32_t>(row0_offset + channel), vl);
        const auto indices_c = __riscv_vadd_vx_u32m4(
            indices_a, static_cast<uint32_t>(row1_offset - row0_offset), vl);
        const auto indices_d = __riscv_vadd_vx_u32m4(
            indices_b, static_cast<uint32_t>(row1_offset - row0_offset), vl);
        const auto a = __riscv_vluxei32_v_u8m1(src, indices_a, vl);
        const auto b = __riscv_vluxei32_v_u8m1(src, indices_b, vl);
        const auto c = __riscv_vluxei32_v_u8m1(src, indices_c, vl);
        const auto d = __riscv_vluxei32_v_u8m1(src, indices_d, vl);
        const auto zero = __riscv_vmv_v_x_u8m1(0, vl);
        const auto a16 = __riscv_vwaddu_vv_u16m2(a, zero, vl);
        const auto b16 = __riscv_vwaddu_vv_u16m2(b, zero, vl);
        const auto c16 = __riscv_vwaddu_vv_u16m2(c, zero, vl);
        const auto d16 = __riscv_vwaddu_vv_u16m2(d, zero, vl);
        const auto line0 = __riscv_vadd_vv_u16m2(
            __riscv_vmul_vv_u16m2(nxfrac16, a16, vl),
            __riscv_vmul_vv_u16m2(xfrac16, b16, vl), vl);
        const auto line1 = __riscv_vadd_vv_u16m2(
            __riscv_vmul_vv_u16m2(nxfrac16, c16, vl),
            __riscv_vmul_vv_u16m2(xfrac16, d16, vl), vl);
        auto value = __riscv_vadd_vv_u32m4(
            __riscv_vwmulu_vv_u32m4(line0,
                                    __riscv_vmv_v_x_u16m2(nyfrac, vl), vl),
            __riscv_vwmulu_vv_u32m4(line1,
                                    __riscv_vmv_v_x_u16m2(yfrac, vl), vl),
            vl);
        value = __riscv_vadd_vx_u32m4(value, kFractionScale * kFractionScale / 2,
                                      vl);
        const auto value16 = __riscv_vnsrl_wx_u16m2(value, 16, vl);
        const auto value8 = __riscv_vnsrl_wx_u8m1(value16, 0, vl);
        __riscv_vsse8_v_u8m1(
            dst_row + x * channels + channel, channels, value8, vl);
      }
      x += vl;
    }
  }
  return true;
}

bool resize_generic_f32_rvv(
    const float *src, size_t src_stride, size_t src_width, size_t src_height,
    size_t y_begin, size_t y_end, float *dst, size_t dst_stride,
    size_t dst_width, size_t dst_height, size_t channels) {
  constexpr size_t kMaxOffset =
      static_cast<size_t>(std::numeric_limits<uint32_t>::max());
  if (src_width > kMaxOffset / (channels * sizeof(float))) {
    return false;
  }
  const size_t source_row_bytes = src_width * channels * sizeof(float);
  if (src_height > 1 &&
      src_stride > (kMaxOffset - (source_row_bytes - 1)) / (src_height - 1)) {
    return false;
  }

  // Precompute the source-x decomposition for every destination column
  // once (x0, x1, fraction), then each row only re-derives the y part.
  // This removes the per-lane double floor/clamp/lround work from the hot
  // row loop and lets the gather+interpolate path run at m8 width.
  size_t table_bytes = 0;
  if (__builtin_mul_overflow(dst_width,
                             sizeof(uint32_t) * 2 + sizeof(float) * 2,
                             &table_bytes)) {
    return false;
  }
  auto tables = std::unique_ptr<uint8_t[], decltype(&std::free)>(
      static_cast<uint8_t *>(std::malloc(table_bytes)), &std::free);
  if (!tables) {
    return false;
  }
  auto *x0_table = reinterpret_cast<uint32_t *>(tables.get());
  auto *x1_table = x0_table + dst_width;
  auto *xfrac_table = reinterpret_cast<float *>(x1_table + dst_width);
  auto *nxfrac_table = xfrac_table + dst_width;
  const double x_scale = static_cast<double>(src_width) / dst_width;
  for (size_t x = 0; x != dst_width; ++x) {
    const double source_x = std::max(
        0.0, (static_cast<double>(x) + 0.5) * x_scale - 0.5);
    const double source_x_floor = std::floor(source_x);
    const size_t x0 = std::min(
        src_width - 1, static_cast<size_t>(source_x_floor));
    const size_t x1 = std::min(src_width - 1, x0 + 1);
    const float fraction =
        static_cast<float>(source_x - source_x_floor);
    x0_table[x] = static_cast<uint32_t>(x0 * channels * sizeof(float));
    x1_table[x] = static_cast<uint32_t>(x1 * channels * sizeof(float));
    xfrac_table[x] = fraction;
    nxfrac_table[x] = 1.0F - fraction;
  }
  const size_t begin = std::min(y_begin, dst_height);
  const size_t end = std::min(y_end, dst_height);
  for (size_t y = begin; y != end; ++y) {
    const double source_y = std::max(
        0.0, (static_cast<double>(y) + 0.5) * src_height / dst_height - 0.5);
    const double source_y_floor = std::floor(source_y);
    const size_t y0 = std::min(
        src_height - 1, static_cast<size_t>(source_y_floor));
    const size_t y1 = std::min(src_height - 1, y0 + 1);
    const float yfrac = static_cast<float>(source_y - source_y_floor);
    const float nyfrac = 1.0F - yfrac;
    const size_t row0_offset = y0 * src_stride;
    const size_t row1_offset = y1 * src_stride;
    float *dst_row = reinterpret_cast<float *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);

    for (size_t x = 0; x < dst_width;) {
      const size_t vl = __riscv_vsetvl_e32m8(dst_width - x);
      if (vl == 0) {
        return false;
      }
      const auto base_indices_a =
          __riscv_vle32_v_u32m8(x0_table + x, vl);
      const auto base_indices_b =
          __riscv_vle32_v_u32m8(x1_table + x, vl);
      const auto xfrac_v = __riscv_vle32_v_f32m8(xfrac_table + x, vl);
      const auto nxfrac_v =
          __riscv_vle32_v_f32m8(nxfrac_table + x, vl);
      const auto indices_a = __riscv_vadd_vx_u32m8(
          base_indices_a, static_cast<uint32_t>(row0_offset), vl);
      const auto indices_b = __riscv_vadd_vx_u32m8(
          base_indices_b, static_cast<uint32_t>(row0_offset), vl);
      const auto y1_indices = __riscv_vadd_vx_u32m8(
          indices_a, static_cast<uint32_t>(row1_offset - row0_offset), vl);
      for (size_t channel = 0; channel != channels; ++channel) {
        const auto channel_a = __riscv_vadd_vx_u32m8(
            indices_a, static_cast<uint32_t>(channel * sizeof(float)), vl);
        const auto channel_b = __riscv_vadd_vx_u32m8(
            indices_b, static_cast<uint32_t>(channel * sizeof(float)), vl);
        const auto channel_c = __riscv_vadd_vx_u32m8(
            y1_indices, static_cast<uint32_t>(channel * sizeof(float)), vl);
        const auto channel_d = __riscv_vadd_vx_u32m8(
            __riscv_vadd_vx_u32m8(
                indices_b,
                static_cast<uint32_t>(row1_offset - row0_offset), vl),
            static_cast<uint32_t>(channel * sizeof(float)), vl);
        const auto a = __riscv_vluxei32_v_f32m8(src, channel_a, vl);
        const auto b = __riscv_vluxei32_v_f32m8(src, channel_b, vl);
        const auto c = __riscv_vluxei32_v_f32m8(src, channel_c, vl);
        const auto d = __riscv_vluxei32_v_f32m8(src, channel_d, vl);
        const auto line0 = __riscv_vfadd_vv_f32m8(
            __riscv_vfmul_vv_f32m8(nxfrac_v, a, vl),
            __riscv_vfmul_vv_f32m8(xfrac_v, b, vl), vl);
        const auto line1 = __riscv_vfadd_vv_f32m8(
            __riscv_vfmul_vv_f32m8(nxfrac_v, c, vl),
            __riscv_vfmul_vv_f32m8(xfrac_v, d, vl), vl);
        auto value = __riscv_vfmul_vf_f32m8(line0, nyfrac, vl);
        value = __riscv_vfmacc_vf_f32m8(value, yfrac, line1, vl);
        __riscv_vsse32_v_f32m8(dst_row + x * channels + channel,
                               channels * sizeof(float), value, vl);
      }
      x += vl;
    }
  }
  return true;
}

#endif

template <typename T>
kleidicv_error_t resize_generic(
    const T *src, size_t src_stride, size_t src_width, size_t src_height,
    size_t y_begin, size_t y_end, T *dst, size_t dst_stride, size_t dst_width,
    size_t dst_height, size_t channels) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, src_height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, dst_height);
  CHECK_IMAGE_SIZE(src_width, src_height);
  CHECK_IMAGE_SIZE(dst_width, dst_height);
  if (src_width == 0 || src_height == 0 || dst_width == 0 || dst_height == 0) {
    return KLEIDICV_OK;
  }
  if (y_begin > y_end) {
    return KLEIDICV_ERROR_RANGE;
  }
  if (channels == 0 || channels > 3) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

  size_t x_coordinates_size = 0;
  if (__builtin_mul_overflow(dst_width, sizeof(double), &x_coordinates_size)) {
    return KLEIDICV_ERROR_RANGE;
  }
  auto x_coordinates = std::unique_ptr<double[], decltype(&std::free)>(
      static_cast<double *>(std::malloc(x_coordinates_size)), &std::free);
  if (!x_coordinates) {
    return KLEIDICV_ERROR_ALLOCATION;
  }

#if defined(__riscv_vector)
  if constexpr (std::is_same_v<T, uint8_t>) {
    if (resize_generic_u8_rvv(src, src_stride, src_width, src_height,
                              y_begin, y_end, dst, dst_stride, dst_width,
                              dst_height, channels)) {
      return KLEIDICV_OK;
    }
  } else if constexpr (std::is_same_v<T, float>) {
    if (resize_generic_f32_rvv(
            src, src_stride, src_width, src_height, y_begin, y_end, dst,
            dst_stride, dst_width, dst_height, channels)) {
      return KLEIDICV_OK;
    }
  }
#endif

  const double x_scale = static_cast<double>(src_width) / dst_width;
  for (size_t x = 0; x != dst_width; ++x) {
    x_coordinates[x] = std::max(
        0.0, (static_cast<double>(x) + 0.5) * x_scale - 0.5);
  }

  const size_t begin = std::min(y_begin, dst_height);
  const size_t end = std::min(y_end, dst_height);
  for (size_t y = begin; y != end; ++y) {
    T *dst_row = reinterpret_cast<T *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    const double source_y = std::max(
        0.0, (static_cast<double>(y) + 0.5) * src_height / dst_height - 0.5);
    for (size_t x = 0; x != dst_width; ++x) {
      for (size_t c = 0; c != channels; ++c) {
        dst_row[x * channels + c] = linear_sample(
            src, src_stride, src_width, src_height, channels,
            x_coordinates[x], source_y, c);
      }
    }
  }
  return KLEIDICV_OK;
}

#if defined(__riscv_vector)

void resize_to_quarter_u8_rvv_row(const uint8_t *row0, const uint8_t *row1,
                                  uint8_t *dst_row, size_t output_width) {
  for (size_t x = 0; x < output_width;) {
    const size_t vl = __riscv_vsetvl_e8m1(output_width - x);
    const auto top_left = __riscv_vlse8_v_u8m1(row0 + 2 * x, 2, vl);
    const auto top_right = __riscv_vlse8_v_u8m1(row0 + 2 * x + 1, 2, vl);
    const auto bottom_left = __riscv_vlse8_v_u8m1(row1 + 2 * x, 2, vl);
    const auto bottom_right =
        __riscv_vlse8_v_u8m1(row1 + 2 * x + 1, 2, vl);
    auto sum = __riscv_vwaddu_vv_u16m2(top_left, top_right, vl);
    sum = __riscv_vadd_vv_u16m2(
        sum, __riscv_vwaddu_vv_u16m2(bottom_left, bottom_right, vl), vl);
    sum = __riscv_vadd_vx_u16m2(sum, 2, vl);
    __riscv_vse8_v_u8m1(dst_row + x, __riscv_vnsrl_wx_u8m1(sum, 2, vl), vl);
    x += vl;
  }
}

uint8_t resize_2x2_lerp1d_u8(uint8_t near, uint8_t far) {
  return static_cast<uint8_t>((near * 3 + far + 2) >> 2);
}

vuint16m2_t resize_2x2_widen_u8(vuint8m1_t value, size_t vl) {
  return __riscv_vwaddu_vv_u16m2(value,
                                 __riscv_vmv_v_x_u8m1(0, vl), vl);
}

vuint16m2_t resize_2x2_mul3_u16(vuint16m2_t value, size_t vl) {
  return __riscv_vadd_vv_u16m2(
      value, __riscv_vsll_vx_u16m2(value, 1, vl), vl);
}

vuint8m1_t resize_2x2_lerp1d_u8_rvv(vuint8m1_t near, vuint8m1_t far,
                                    size_t vl) {
  auto sum = resize_2x2_mul3_u16(resize_2x2_widen_u8(near, vl), vl);
  sum = __riscv_vadd_vv_u16m2(sum, resize_2x2_widen_u8(far, vl), vl);
  sum = __riscv_vadd_vx_u16m2(sum, 2, vl);
  return __riscv_vnsrl_wx_u8m1(sum, 2, vl);
}

vuint8m1_t resize_2x2_lerp2d_u8_rvv(vuint8m1_t near, vuint8m1_t mid_a,
                                    vuint8m1_t mid_b, vuint8m1_t far,
                                    size_t vl) {
  auto near_wide = resize_2x2_widen_u8(near, vl);
  auto sum = __riscv_vadd_vv_u16m2(
      near_wide, __riscv_vsll_vx_u16m2(near_wide, 3, vl), vl);
  auto mid_sum = __riscv_vadd_vv_u16m2(resize_2x2_widen_u8(mid_a, vl),
                                       resize_2x2_widen_u8(mid_b, vl), vl);
  sum = __riscv_vadd_vv_u16m2(sum, resize_2x2_mul3_u16(mid_sum, vl), vl);
  sum = __riscv_vadd_vv_u16m2(sum, resize_2x2_widen_u8(far, vl), vl);
  sum = __riscv_vadd_vx_u16m2(sum, 8, vl);
  return __riscv_vnsrl_wx_u8m1(sum, 4, vl);
}

void resize_2x2_u8_rvv_edge_row(const uint8_t *src_row, uint8_t *dst_row,
                                size_t src_width) {
  const size_t dst_width = src_width * 2;
  dst_row[0] = src_row[0];
  dst_row[dst_width - 1] = src_row[src_width - 1];

  for (size_t src_x = 0; src_x + 1 < src_width;) {
    const size_t vl = __riscv_vsetvl_e8m1(src_width - 1 - src_x);
    const auto src_left = __riscv_vle8_v_u8m1(src_row + src_x, vl);
    const auto src_right = __riscv_vle8_v_u8m1(src_row + src_x + 1, vl);
    const auto dst_left = resize_2x2_lerp1d_u8_rvv(src_left, src_right, vl);
    const auto dst_right = resize_2x2_lerp1d_u8_rvv(src_right, src_left, vl);
    const size_t dst_x = src_x * 2 + 1;
    __riscv_vsse8_v_u8m1(dst_row + dst_x, 2, dst_left, vl);
    __riscv_vsse8_v_u8m1(dst_row + dst_x + 1, 2, dst_right, vl);
    src_x += vl;
  }
}

void resize_2x2_u8_rvv_row(const uint8_t *src_row0, const uint8_t *src_row1,
                           uint8_t *dst_row0, uint8_t *dst_row1,
                           size_t src_width) {
  const size_t dst_width = src_width * 2;
  dst_row0[0] = resize_2x2_lerp1d_u8(src_row0[0], src_row1[0]);
  dst_row1[0] = resize_2x2_lerp1d_u8(src_row1[0], src_row0[0]);
  dst_row0[dst_width - 1] =
      resize_2x2_lerp1d_u8(src_row0[src_width - 1], src_row1[src_width - 1]);
  dst_row1[dst_width - 1] =
      resize_2x2_lerp1d_u8(src_row1[src_width - 1], src_row0[src_width - 1]);

  for (size_t src_x = 0; src_x + 1 < src_width;) {
    const size_t vl = __riscv_vsetvl_e8m1(src_width - 1 - src_x);
    const auto src_tl = __riscv_vle8_v_u8m1(src_row0 + src_x, vl);
    const auto src_tr = __riscv_vle8_v_u8m1(src_row0 + src_x + 1, vl);
    const auto src_bl = __riscv_vle8_v_u8m1(src_row1 + src_x, vl);
    const auto src_br = __riscv_vle8_v_u8m1(src_row1 + src_x + 1, vl);
    const auto dst_tl =
        resize_2x2_lerp2d_u8_rvv(src_tl, src_tr, src_bl, src_br, vl);
    const auto dst_tr =
        resize_2x2_lerp2d_u8_rvv(src_tr, src_tl, src_br, src_bl, vl);
    const auto dst_bl =
        resize_2x2_lerp2d_u8_rvv(src_bl, src_tl, src_br, src_tr, vl);
    const auto dst_br =
        resize_2x2_lerp2d_u8_rvv(src_br, src_tr, src_bl, src_tl, vl);
    const size_t dst_x = src_x * 2 + 1;
    __riscv_vsse8_v_u8m1(dst_row0 + dst_x, 2, dst_tl, vl);
    __riscv_vsse8_v_u8m1(dst_row0 + dst_x + 1, 2, dst_tr, vl);
    __riscv_vsse8_v_u8m1(dst_row1 + dst_x, 2, dst_bl, vl);
    __riscv_vsse8_v_u8m1(dst_row1 + dst_x + 1, 2, dst_br, vl);
    src_x += vl;
  }
}

kleidicv_error_t resize_2x2_u8_rvv(
    const uint8_t *src, size_t src_stride, size_t src_width,
    size_t src_height, size_t y_begin, size_t y_end, uint8_t *dst,
    size_t dst_stride) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, src_height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, src_height * 2);
  CHECK_IMAGE_SIZE(src_width, src_height);
  CHECK_IMAGE_SIZE(src_width * 2, src_height * 2);
  if (src_width == 0 || src_height == 0) {
    return KLEIDICV_OK;
  }

  if (y_begin == 0) {
    resize_2x2_u8_rvv_edge_row(src, dst, src_width);
  }
  for (size_t src_y = y_begin; src_y + 1 < y_end; ++src_y) {
    const uint8_t *src_row0 = src + src_y * src_stride;
    const uint8_t *src_row1 = src_row0 + src_stride;
    uint8_t *dst_row0 = dst + (src_y * 2 + 1) * dst_stride;
    uint8_t *dst_row1 = dst_row0 + dst_stride;
    resize_2x2_u8_rvv_row(src_row0, src_row1, dst_row0, dst_row1,
                          src_width);
  }
  if (y_end == src_height) {
    resize_2x2_u8_rvv_edge_row(
        src + (src_height - 1) * src_stride,
        dst + (src_height * 2 - 1) * dst_stride, src_width);
  }
  return KLEIDICV_OK;
}

vuint16m2_t resize_4x4_weight_u8_rvv(vuint8m1_t value, uint8_t weight,
                                     size_t vl) {
  return __riscv_vwmulu_vx_u16m2(value, weight, vl);
}

vuint8m1_t resize_4x4_lerp1d_u8_rvv(vuint8m1_t near, vuint8m1_t far,
                                    uint8_t near_weight, uint8_t far_weight,
                                    size_t vl) {
  auto sum = __riscv_vadd_vv_u16m2(
      resize_4x4_weight_u8_rvv(near, near_weight, vl),
      resize_4x4_weight_u8_rvv(far, far_weight, vl), vl);
  sum = __riscv_vadd_vx_u16m2(sum, 4, vl);
  return __riscv_vnsrl_wx_u8m1(sum, 3, vl);
}

vuint8m1_t resize_4x4_lerp2d_u8_rvv(
    vuint8m1_t a, vuint8m1_t b, vuint8m1_t c, vuint8m1_t d,
    uint8_t a_weight, uint8_t b_weight, uint8_t c_weight, uint8_t d_weight,
    size_t vl) {
  auto sum = resize_4x4_weight_u8_rvv(a, a_weight, vl);
  sum = __riscv_vadd_vv_u16m2(
      sum, resize_4x4_weight_u8_rvv(b, b_weight, vl), vl);
  sum = __riscv_vadd_vv_u16m2(
      sum, resize_4x4_weight_u8_rvv(c, c_weight, vl), vl);
  sum = __riscv_vadd_vv_u16m2(
      sum, resize_4x4_weight_u8_rvv(d, d_weight, vl), vl);
  sum = __riscv_vadd_vx_u16m2(sum, 32, vl);
  return __riscv_vnsrl_wx_u8m1(sum, 6, vl);
}

void resize_4x4_u8_rvv_edge_row(const uint8_t *src_row, uint8_t *dst_row,
                                size_t src_width) {
  const size_t dst_width = src_width * 4;
  dst_row[0] = dst_row[1] = src_row[0];
  dst_row[dst_width - 2] = dst_row[dst_width - 1] = src_row[src_width - 1];

  for (size_t src_x = 0; src_x + 1 < src_width;) {
    const size_t vl = __riscv_vsetvl_e8m1(src_width - 1 - src_x);
    const auto near = __riscv_vle8_v_u8m1(src_row + src_x, vl);
    const auto far = __riscv_vle8_v_u8m1(src_row + src_x + 1, vl);
    const auto dst0 = resize_4x4_lerp1d_u8_rvv(near, far, 7, 1, vl);
    const auto dst1 = resize_4x4_lerp1d_u8_rvv(near, far, 5, 3, vl);
    const auto dst2 = resize_4x4_lerp1d_u8_rvv(near, far, 3, 5, vl);
    const auto dst3 = resize_4x4_lerp1d_u8_rvv(near, far, 1, 7, vl);
    const size_t dst_x = src_x * 4 + 2;
    __riscv_vsse8_v_u8m1(dst_row + dst_x, 4, dst0, vl);
    __riscv_vsse8_v_u8m1(dst_row + dst_x + 1, 4, dst1, vl);
    __riscv_vsse8_v_u8m1(dst_row + dst_x + 2, 4, dst2, vl);
    __riscv_vsse8_v_u8m1(dst_row + dst_x + 3, 4, dst3, vl);
    src_x += vl;
  }
}

void resize_4x4_u8_rvv_row(const uint8_t *src_row0, const uint8_t *src_row1,
                           uint8_t *dst_row0, uint8_t *dst_row1,
                           uint8_t *dst_row2, uint8_t *dst_row3,
                           size_t src_width) {
  const size_t dst_width = src_width * 4;
  const auto set_vertical_edges = [src_width, dst_width](
                                      const uint8_t *row0,
                                      const uint8_t *row1, uint8_t *dst0,
                                      uint8_t *dst1, uint8_t *dst2,
                                      uint8_t *dst3) {
    const uint8_t left0 = static_cast<uint8_t>((7 * row0[0] + row1[0] + 4) >> 3);
    const uint8_t left1 = static_cast<uint8_t>((5 * row0[0] + 3 * row1[0] + 4) >> 3);
    const uint8_t left2 = static_cast<uint8_t>((3 * row0[0] + 5 * row1[0] + 4) >> 3);
    const uint8_t left3 = static_cast<uint8_t>((row0[0] + 7 * row1[0] + 4) >> 3);
    const size_t right = src_width - 1;
    const uint8_t right0 = static_cast<uint8_t>((7 * row0[right] + row1[right] + 4) >> 3);
    const uint8_t right1 = static_cast<uint8_t>((5 * row0[right] + 3 * row1[right] + 4) >> 3);
    const uint8_t right2 = static_cast<uint8_t>((3 * row0[right] + 5 * row1[right] + 4) >> 3);
    const uint8_t right3 = static_cast<uint8_t>((row0[right] + 7 * row1[right] + 4) >> 3);
    dst0[0] = dst0[1] = left0;
    dst1[0] = dst1[1] = left1;
    dst2[0] = dst2[1] = left2;
    dst3[0] = dst3[1] = left3;
    dst0[dst_width - 2] = dst0[dst_width - 1] = right0;
    dst1[dst_width - 2] = dst1[dst_width - 1] = right1;
    dst2[dst_width - 2] = dst2[dst_width - 1] = right2;
    dst3[dst_width - 2] = dst3[dst_width - 1] = right3;
  };
  set_vertical_edges(src_row0, src_row1, dst_row0, dst_row1, dst_row2,
                     dst_row3);

  for (size_t src_x = 0; src_x + 1 < src_width;) {
    const size_t vl = __riscv_vsetvl_e8m1(src_width - 1 - src_x);
    const auto a = __riscv_vle8_v_u8m1(src_row0 + src_x, vl);
    const auto b = __riscv_vle8_v_u8m1(src_row0 + src_x + 1, vl);
    const auto c = __riscv_vle8_v_u8m1(src_row1 + src_x, vl);
    const auto d = __riscv_vle8_v_u8m1(src_row1 + src_x + 1, vl);
    const size_t dst_x = src_x * 4 + 2;

    __riscv_vsse8_v_u8m1(
        dst_row0 + dst_x, 4,
        resize_4x4_lerp2d_u8_rvv(a, b, c, d, 49, 7, 7, 1, vl), vl);
    __riscv_vsse8_v_u8m1(
        dst_row0 + dst_x + 1, 4,
        resize_4x4_lerp2d_u8_rvv(a, b, c, d, 35, 21, 5, 3, vl), vl);
    __riscv_vsse8_v_u8m1(
        dst_row0 + dst_x + 2, 4,
        resize_4x4_lerp2d_u8_rvv(a, b, c, d, 21, 35, 3, 5, vl), vl);
    __riscv_vsse8_v_u8m1(
        dst_row0 + dst_x + 3, 4,
        resize_4x4_lerp2d_u8_rvv(a, b, c, d, 7, 49, 1, 7, vl), vl);

    __riscv_vsse8_v_u8m1(
        dst_row1 + dst_x, 4,
        resize_4x4_lerp2d_u8_rvv(a, b, c, d, 35, 5, 21, 3, vl), vl);
    __riscv_vsse8_v_u8m1(
        dst_row1 + dst_x + 1, 4,
        resize_4x4_lerp2d_u8_rvv(a, b, c, d, 25, 15, 15, 9, vl), vl);
    __riscv_vsse8_v_u8m1(
        dst_row1 + dst_x + 2, 4,
        resize_4x4_lerp2d_u8_rvv(a, b, c, d, 15, 25, 9, 15, vl), vl);
    __riscv_vsse8_v_u8m1(
        dst_row1 + dst_x + 3, 4,
        resize_4x4_lerp2d_u8_rvv(a, b, c, d, 5, 35, 3, 21, vl), vl);

    __riscv_vsse8_v_u8m1(
        dst_row2 + dst_x, 4,
        resize_4x4_lerp2d_u8_rvv(a, b, c, d, 21, 3, 35, 5, vl), vl);
    __riscv_vsse8_v_u8m1(
        dst_row2 + dst_x + 1, 4,
        resize_4x4_lerp2d_u8_rvv(a, b, c, d, 15, 9, 25, 15, vl), vl);
    __riscv_vsse8_v_u8m1(
        dst_row2 + dst_x + 2, 4,
        resize_4x4_lerp2d_u8_rvv(a, b, c, d, 9, 15, 15, 25, vl), vl);
    __riscv_vsse8_v_u8m1(
        dst_row2 + dst_x + 3, 4,
        resize_4x4_lerp2d_u8_rvv(a, b, c, d, 3, 21, 5, 35, vl), vl);

    __riscv_vsse8_v_u8m1(
        dst_row3 + dst_x, 4,
        resize_4x4_lerp2d_u8_rvv(a, b, c, d, 7, 1, 49, 7, vl), vl);
    __riscv_vsse8_v_u8m1(
        dst_row3 + dst_x + 1, 4,
        resize_4x4_lerp2d_u8_rvv(a, b, c, d, 5, 3, 35, 21, vl), vl);
    __riscv_vsse8_v_u8m1(
        dst_row3 + dst_x + 2, 4,
        resize_4x4_lerp2d_u8_rvv(a, b, c, d, 3, 5, 21, 35, vl), vl);
    __riscv_vsse8_v_u8m1(
        dst_row3 + dst_x + 3, 4,
        resize_4x4_lerp2d_u8_rvv(a, b, c, d, 1, 7, 7, 49, vl), vl);
    src_x += vl;
  }
}

kleidicv_error_t resize_4x4_u8_rvv(
    const uint8_t *src, size_t src_stride, size_t src_width,
    size_t src_height, size_t y_begin, size_t y_end, uint8_t *dst,
    size_t dst_stride) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, src_height);
  CHECK_IMAGE_SIZE(src_width, src_height);
  if (src_width == 0 || src_height == 0) {
    return KLEIDICV_OK;
  }
  if (y_begin > y_end || y_end > src_height) {
    return KLEIDICV_ERROR_RANGE;
  }
  size_t dst_width = 0;
  size_t dst_height = 0;
  if (__builtin_mul_overflow(src_width, size_t{4}, &dst_width) ||
      __builtin_mul_overflow(src_height, size_t{4}, &dst_height)) {
    return KLEIDICV_ERROR_RANGE;
  }
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, dst_height);
  (void)dst_width;
  if (y_begin == 0) {
    resize_4x4_u8_rvv_edge_row(src, dst, src_width);
    std::memcpy(dst + dst_stride, dst, dst_stride);
  }
  for (size_t src_y = y_begin; src_y + 1 < y_end; ++src_y) {
    const uint8_t *src_row0 = src + src_y * src_stride;
    const uint8_t *src_row1 = src_row0 + src_stride;
    uint8_t *dst_row0 = dst + (src_y * 4 + 2) * dst_stride;
    resize_4x4_u8_rvv_row(src_row0, src_row1, dst_row0,
                          dst_row0 + dst_stride, dst_row0 + 2 * dst_stride,
                          dst_row0 + 3 * dst_stride, src_width);
  }
  if (y_end == src_height) {
    uint8_t *dst_row = dst + (dst_height - 2) * dst_stride;
    resize_4x4_u8_rvv_edge_row(src + (src_height - 1) * src_stride, dst_row,
                               src_width);
    std::memcpy(dst + (dst_height - 1) * dst_stride, dst_row, dst_stride);
  }
  return KLEIDICV_OK;
}

#endif

}  // namespace

kleidicv_error_t resize_to_quarter_u8(const uint8_t *src, size_t src_stride,
                                      size_t src_width, size_t src_height,
                                      uint8_t *dst, size_t dst_stride) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, src_height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, src_height / 2);
  CHECK_IMAGE_SIZE(src_width, src_height);
  if (src_width < 2 || src_height < 2 || src_width % 2 != 0 ||
      src_height % 2 != 0) {
    return KLEIDICV_ERROR_RANGE;
  }
#if defined(__riscv_vector)
  for (size_t y = 0; y != src_height / 2; ++y) {
    const uint8_t *row0 = src + (2 * y) * src_stride;
    const uint8_t *row1 = src + (2 * y + 1) * src_stride;
    resize_to_quarter_u8_rvv_row(row0, row1, dst + y * dst_stride,
                                 src_width / 2);
  }
  return KLEIDICV_OK;
#endif
  for (size_t y = 0; y != src_height / 2; ++y) {
    const uint8_t *row0 = src + (2 * y) * src_stride;
    const uint8_t *row1 = src + (2 * y + 1) * src_stride;
    uint8_t *dst_row = dst + y * dst_stride;
    for (size_t x = 0; x != src_width / 2; ++x) {
      const size_t index = 2 * x;
      const uint16_t sum = static_cast<uint16_t>(row0[index]) + row0[index + 1] +
                           row1[index] + row1[index + 1];
      dst_row[x] = static_cast<uint8_t>((sum + 2) >> 2);
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t kleidicv_resize_2x2_stripe_u8(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    size_t y_begin, size_t y_end, uint8_t *dst, size_t dst_stride) {
#if defined(__riscv_vector)
  return resize_2x2_u8_rvv(src, src_stride, src_width, src_height, y_begin,
                           y_end, dst, dst_stride);
#endif
  const size_t dst_height = src_height * 2;
  if (y_begin > y_end) {
    return KLEIDICV_ERROR_RANGE;
  }
  const size_t dst_begin = std::min(y_begin * 2, dst_height);
  const size_t dst_end = std::min(y_end * 2, dst_height);
  return resize_generic(src, src_stride, src_width, src_height, dst_begin,
                        dst_end, dst, dst_stride, src_width * 2, dst_height, 1);
}

kleidicv_error_t kleidicv_resize_4x4_stripe_u8(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    size_t y_begin, size_t y_end, uint8_t *dst, size_t dst_stride) {
#if defined(__riscv_vector)
  return resize_4x4_u8_rvv(src, src_stride, src_width, src_height, y_begin,
                           y_end, dst, dst_stride);
#endif
  if (y_begin > y_end) {
    return KLEIDICV_ERROR_RANGE;
  }
  const size_t dst_height = src_height * 4;
  const size_t dst_begin = std::min(y_begin * 4, dst_height);
  const size_t dst_end = std::min(y_end * 4, dst_height);
  return resize_generic(src, src_stride, src_width, src_height, dst_begin,
                        dst_end,
                        dst, dst_stride, src_width * 4, dst_height, 1);
}

template <int kRatio, int kChannels>
kleidicv_error_t kleidicv_resize_generic_stripe_u8(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    size_t y_begin, size_t y_end, uint8_t *dst, size_t dst_stride,
    size_t dst_width, size_t dst_height) {
  (void)kRatio;
  return resize_generic(src, src_stride, src_width, src_height, y_begin, y_end,
                        dst, dst_stride, dst_width, dst_height, kChannels);
}

kleidicv_error_t kleidicv_resize_linear_stripe_f32(
    const float *src, size_t src_stride, size_t src_width, size_t src_height,
    size_t y_begin, size_t y_end, float *dst, size_t dst_stride,
    size_t dst_width, size_t dst_height) {
  size_t scale = 1;
  if (src_width * 2 == dst_width && src_height * 2 == dst_height) {
    scale = 2;
  } else if (src_width * 4 == dst_width && src_height * 4 == dst_height) {
    scale = 4;
  } else if (src_width * 8 == dst_width && src_height * 8 == dst_height) {
    scale = 8;
  }
  if (scale != 1) {
    y_begin = std::min(y_begin * scale, dst_height);
    y_end = std::min(y_end * scale, dst_height);
  }
  return resize_generic(src, src_stride, src_width, src_height, y_begin, y_end,
                        dst, dst_stride, dst_width, dst_height, 1);
}

template kleidicv_error_t kleidicv_resize_generic_stripe_u8<2, 1>(
    const uint8_t *, size_t, size_t, size_t, size_t, size_t, uint8_t *, size_t,
    size_t, size_t);
template kleidicv_error_t kleidicv_resize_generic_stripe_u8<3, 1>(
    const uint8_t *, size_t, size_t, size_t, size_t, size_t, uint8_t *, size_t,
    size_t, size_t);
template kleidicv_error_t kleidicv_resize_generic_stripe_u8<2, 2>(
    const uint8_t *, size_t, size_t, size_t, size_t, size_t, uint8_t *, size_t,
    size_t, size_t);
template kleidicv_error_t kleidicv_resize_generic_stripe_u8<3, 2>(
    const uint8_t *, size_t, size_t, size_t, size_t, size_t, uint8_t *, size_t,
    size_t, size_t);
template kleidicv_error_t kleidicv_resize_generic_stripe_u8<2, 3>(
    const uint8_t *, size_t, size_t, size_t, size_t, size_t, uint8_t *, size_t,
    size_t, size_t);
template kleidicv_error_t kleidicv_resize_generic_stripe_u8<3, 3>(
    const uint8_t *, size_t, size_t, size_t, size_t, size_t, uint8_t *, size_t,
    size_t, size_t);

}  // namespace kleidicv::rvv
