// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: 2026 P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "kleidicv/conversions/rgb_to_yuv.h"
#include "kleidicv/conversions/yuv_to_rgb.h"
#include "kleidicv/kleidicv.h"
#include "kleidicv/utils.h"
#include "yuv42x_coefficients.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace kleidicv::rvv {

namespace {

uint8_t clamp_u8(long value) {
  return static_cast<uint8_t>(std::clamp(value, 0L, 255L));
}

void rgb_to_yuv444(uint8_t r, uint8_t g, uint8_t b, uint8_t &y, uint8_t &u,
                   uint8_t &v) {
  const int y_value = 4899 * r + 9617 * g + 1868 * b;
  const int y_rounded = (y_value + (1 << 13)) >> 14;
  y = clamp_u8(y_rounded);
  u = clamp_u8(((static_cast<int>(b) - y_rounded) * 8061 + (128 << 14) +
                (1 << 13)) >>
               14);
  v = clamp_u8(((static_cast<int>(r) - y_rounded) * 14369 + (128 << 14) +
                (1 << 13)) >>
               14);
}

void yuv444_to_rgb(uint8_t y, uint8_t u, uint8_t v, uint8_t &r, uint8_t &g,
                   uint8_t &b) {
  const int u_delta = static_cast<int>(u) - 128;
  const int v_delta = static_cast<int>(v) - 128;
  r = clamp_u8(static_cast<int>(y) +
               ((v_delta * 18678 + (1 << 13)) >> 14));
  g = clamp_u8(static_cast<int>(y) +
               ((u_delta * -6472 + v_delta * -9519 + (1 << 13)) >> 14));
  b = clamp_u8(static_cast<int>(y) +
               ((u_delta * 33292 + (1 << 13)) >> 14));
}

void rgb_to_yuv420(uint8_t r, uint8_t g, uint8_t b, uint8_t &y, uint8_t &u,
                   uint8_t &v) {
  const int y_value = kRYWeight * r + kGYWeight * g + kBYWeight * b;
  const int y_rounded =
      (y_value + (16 << kWeightScale) + (1 << (kWeightScale - 1))) >>
      kWeightScale;
  y = clamp_u8(y_rounded);

  const int uv_bias = (128 << kWeightScale) + (1 << (kWeightScale - 1));
  u = clamp_u8((kRUWeight * r + kGUWeight * g + kBUWeight * b + uv_bias) >>
               kWeightScale);
  v = clamp_u8((kBUWeight * r + kGVWeight * g + kBVWeight * b + uv_bias) >>
               kWeightScale);
}

void yuv420_to_rgb(uint8_t y, uint8_t u, uint8_t v, uint8_t &r, uint8_t &g,
                   uint8_t &b) {
  const int y_limited = std::max(0, static_cast<int>(y) - 16);
  const int u_delta = static_cast<int>(u) - 128;
  const int v_delta = static_cast<int>(v) - 128;
  const int rounding = 1 << (kWeightScale - 1);
  r = clamp_u8((kYWeight * y_limited + kUVWeights[kRVWeightIndex] * v_delta +
                rounding) >>
               kWeightScale);
  g = clamp_u8((kYWeight * y_limited + kUVWeights[kGUWeightIndex] * u_delta +
                kUVWeights[kGVWeightIndex] * v_delta + rounding) >>
               kWeightScale);
  b = clamp_u8((kYWeight * y_limited + kUVWeights[kBUWeightIndex] * u_delta +
                rounding) >>
               kWeightScale);
}

constexpr int k422WeightScale = 14;
constexpr int kKR2Y422Weight = 4211;
constexpr int kKG2Y422Weight = 8258;
constexpr int kKB2Y422Weight = 1606;
constexpr int kKR2U422Weight = -1212;
constexpr int kKG2U422Weight = -2384;
constexpr int kKB2U422Weight = 3596;
constexpr int kKG2V422Weight = -3015;
constexpr int kKB2V422Weight = -582;

void rgb_to_yuv422(uint8_t r0, uint8_t g0, uint8_t b0, uint8_t r1,
                   uint8_t g1, uint8_t b1, uint8_t &y0, uint8_t &y1,
                   uint8_t &u, uint8_t &v) {
  const int y_bias = (16 << k422WeightScale) +
                     (1 << (k422WeightScale - 1));
  y0 = clamp_u8((kKR2Y422Weight * r0 + kKG2Y422Weight * g0 +
                 kKB2Y422Weight * b0 + y_bias) >>
                k422WeightScale);
  y1 = clamp_u8((kKR2Y422Weight * r1 + kKG2Y422Weight * g1 +
                 kKB2Y422Weight * b1 + y_bias) >>
                k422WeightScale);

  const int uv_bias = (1 << (k422WeightScale - 1)) * 257;
  const int r_sum = r0 + r1;
  const int g_sum = g0 + g1;
  const int b_sum = b0 + b1;
  u = clamp_u8((kKR2U422Weight * r_sum + kKG2U422Weight * g_sum +
                kKB2U422Weight * b_sum + uv_bias) >>
               k422WeightScale);
  v = clamp_u8((kKB2U422Weight * r_sum + kKG2V422Weight * g_sum +
                kKB2V422Weight * b_sum + uv_bias) >>
               k422WeightScale);
}

bool has_rgb_flags(kleidicv_color_conversion_t format, size_t base) {
  const size_t flags = static_cast<size_t>(format) & ~size_t(0x0f);
  return (static_cast<size_t>(format) & 0x0f) == base &&
         (flags & ~(size_t(KLEIDICV_COLOR_CONVERSION_FLAG_BGR) |
                    size_t(KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA))) == 0;
}

bool has_yuv420_flags(kleidicv_color_conversion_t format) {
  const size_t flags = static_cast<size_t>(format) & ~size_t(0x0f);
  return (flags & ~(size_t(KLEIDICV_COLOR_CONVERSION_FLAG_VU) |
                    size_t(KLEIDICV_COLOR_CONVERSION_FLAG_BGR) |
                    size_t(KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA))) == 0;
}

bool has_yuv422_flags(kleidicv_color_conversion_t format) {
  const size_t flags = static_cast<size_t>(format) & ~size_t(0x0f);
  return (flags & ~(size_t(KLEIDICV_COLOR_CONVERSION_FLAG_VU) |
                    size_t(KLEIDICV_COLOR_CONVERSION_FLAG_BGR) |
                    size_t(KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA) |
                    size_t(KLEIDICV_COLOR_CONVERSION_FLAG_CHROMA_FIRST))) == 0;
}

size_t chroma_row_offset(size_t row, size_t stride, size_t chroma_width) {
  return (row / 2) * stride + (row & 1U) * chroma_width;
}

template <typename T>
kleidicv_error_t check_rgb_args(const T *src, size_t src_stride, T *dst,
                                size_t dst_stride, size_t width,
                                size_t height) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  return KLEIDICV_OK;
}

template <bool kBGR, bool kAlpha>
void load_rgb(const uint8_t *row, size_t pixel, uint8_t &r, uint8_t &g,
              uint8_t &b) {
  constexpr size_t channels = kAlpha ? 4 : 3;
  const uint8_t *value = row + pixel * channels;
  r = value[kBGR ? 2 : 0];
  g = value[1];
  b = value[kBGR ? 0 : 2];
}

template <bool kBGR, bool kAlpha>
void store_rgb(uint8_t *row, size_t pixel, uint8_t r, uint8_t g, uint8_t b) {
  constexpr size_t channels = kAlpha ? 4 : 3;
  uint8_t *value = row + pixel * channels;
  value[kBGR ? 2 : 0] = r;
  value[1] = g;
  value[kBGR ? 0 : 2] = b;
  if constexpr (kAlpha) {
    value[3] = 255;
  }
}

#if defined(__riscv_vector)

vuint16m2_t widen_u8(vuint8m1_t value, size_t vl) {
  return __riscv_vwaddu_vv_u16m2(value,
                                 __riscv_vmv_v_x_u8m1(0, vl), vl);
}

vuint32m4_t widen_u32(vuint16m2_t value, size_t vl) {
  return __riscv_vwaddu_vv_u32m4(value,
                                 __riscv_vmv_v_x_u16m2(0, vl), vl);
}

vuint8m1_t narrow_u32(vuint32m4_t value, size_t vl) {
  const auto narrowed_16 = __riscv_vnsrl_wx_u16m2(value, 0, vl);
  return __riscv_vnsrl_wx_u8m1(narrowed_16, 0, vl);
}

vuint8m1_t clamp_i32_to_u8(vint32m4_t value, size_t vl) {
  value = __riscv_vmax_vx_i32m4(value, 0, vl);
  value = __riscv_vmin_vx_i32m4(value, 255, vl);
  return narrow_u32(__riscv_vreinterpret_v_i32m4_u32m4(value), vl);
}

void rgb_to_yuv444_rvv(vuint8m1_t r8, vuint8m1_t g8, vuint8m1_t b8,
                       vuint8m1_t &y8, vuint8m1_t &u8, vuint8m1_t &v8,
                       size_t vl) {
  const auto r32 = widen_u32(widen_u8(r8, vl), vl);
  const auto b32 = widen_u32(widen_u8(b8, vl), vl);

  auto y32 = __riscv_vadd_vv_u32m4(
      __riscv_vadd_vv_u32m4(__riscv_vwmulu_vx_u32m4(widen_u8(r8, vl), 4899,
                                                     vl),
                             __riscv_vwmulu_vx_u32m4(widen_u8(g8, vl), 9617,
                                                     vl),
                             vl),
      __riscv_vwmulu_vx_u32m4(widen_u8(b8, vl), 1868, vl), vl);
  const auto y_rounded = __riscv_vsrl_vx_u32m4(
      __riscv_vadd_vx_u32m4(y32, 1 << 13, vl), 14, vl);
  y8 = narrow_u32(y_rounded, vl);
  const auto y_signed = __riscv_vreinterpret_v_u32m4_i32m4(y_rounded);

  auto u = __riscv_vsub_vv_i32m4(
      __riscv_vreinterpret_v_u32m4_i32m4(b32), y_signed, vl);
  u = __riscv_vmul_vx_i32m4(u, 8061, vl);
  u = __riscv_vadd_vx_i32m4(u, (128 << 14) + (1 << 13), vl);
  u = __riscv_vsra_vx_i32m4(u, 14, vl);
  u8 = clamp_i32_to_u8(u, vl);

  auto v = __riscv_vsub_vv_i32m4(
      __riscv_vreinterpret_v_u32m4_i32m4(r32), y_signed, vl);
  v = __riscv_vmul_vx_i32m4(v, 14369, vl);
  v = __riscv_vadd_vx_i32m4(v, (128 << 14) + (1 << 13), vl);
  v = __riscv_vsra_vx_i32m4(v, 14, vl);
  v8 = clamp_i32_to_u8(v, vl);
}

void yuv444_to_rgb_rvv(vuint8m1_t y8, vuint8m1_t u8, vuint8m1_t v8,
                       vuint8m1_t &r8, vuint8m1_t &g8, vuint8m1_t &b8,
                       size_t vl) {
  const auto y = __riscv_vreinterpret_v_u32m4_i32m4(
      widen_u32(widen_u8(y8, vl), vl));
  const auto u_delta = __riscv_vsub_vx_i32m4(
      __riscv_vreinterpret_v_u32m4_i32m4(widen_u32(widen_u8(u8, vl), vl)),
      128, vl);
  const auto v_delta = __riscv_vsub_vx_i32m4(
      __riscv_vreinterpret_v_u32m4_i32m4(widen_u32(widen_u8(v8, vl), vl)),
      128, vl);
  const auto r_delta = __riscv_vsra_vx_i32m4(
      __riscv_vadd_vx_i32m4(__riscv_vmul_vx_i32m4(v_delta, 18678, vl),
                            1 << 13, vl),
      14, vl);
  const auto g_delta = __riscv_vsra_vx_i32m4(
      __riscv_vadd_vx_i32m4(
          __riscv_vadd_vv_i32m4(__riscv_vmul_vx_i32m4(u_delta, -6472, vl),
                                __riscv_vmul_vx_i32m4(v_delta, -9519, vl),
                                vl),
          1 << 13, vl),
      14, vl);
  const auto b_delta = __riscv_vsra_vx_i32m4(
      __riscv_vadd_vx_i32m4(__riscv_vmul_vx_i32m4(u_delta, 33292, vl),
                            1 << 13, vl),
      14, vl);
  r8 = clamp_i32_to_u8(__riscv_vadd_vv_i32m4(y, r_delta, vl), vl);
  g8 = clamp_i32_to_u8(__riscv_vadd_vv_i32m4(y, g_delta, vl), vl);
  b8 = clamp_i32_to_u8(__riscv_vadd_vv_i32m4(y, b_delta, vl), vl);
}

vint32m4_t widen_u8_signed(vuint8m1_t value, size_t vl) {
  return __riscv_vreinterpret_v_u32m4_i32m4(
      widen_u32(widen_u8(value, vl), vl));
}

void rgb_to_yuv420_rvv(vuint8m1_t r8, vuint8m1_t g8, vuint8m1_t b8,
                       vuint8m1_t &y8, vuint8m1_t &u8, vuint8m1_t &v8,
                       size_t vl) {
  const auto r32 = widen_u8_signed(r8, vl);
  const auto g32 = widen_u8_signed(g8, vl);
  const auto b32 = widen_u8_signed(b8, vl);
  const auto y_sum = __riscv_vadd_vv_i32m4(
      __riscv_vadd_vv_i32m4(__riscv_vmul_vx_i32m4(r32, kRYWeight, vl),
                            __riscv_vmul_vx_i32m4(g32, kGYWeight, vl), vl),
      __riscv_vmul_vx_i32m4(b32, kBYWeight, vl), vl);
  const auto y = __riscv_vsra_vx_i32m4(
      __riscv_vadd_vx_i32m4(y_sum,
                            (16 << kWeightScale) +
                                (1 << (kWeightScale - 1)),
                            vl),
      kWeightScale, vl);
  y8 = clamp_i32_to_u8(y, vl);

  const int32_t uv_bias = (128 << kWeightScale) + (1 << (kWeightScale - 1));
  auto u = __riscv_vadd_vv_i32m4(
      __riscv_vadd_vv_i32m4(__riscv_vmul_vx_i32m4(r32, kRUWeight, vl),
                            __riscv_vmul_vx_i32m4(g32, kGUWeight, vl), vl),
      __riscv_vmul_vx_i32m4(b32, kBUWeight, vl), vl);
  u = __riscv_vsra_vx_i32m4(__riscv_vadd_vx_i32m4(u, uv_bias, vl),
                            kWeightScale, vl);
  u8 = clamp_i32_to_u8(u, vl);

  auto v = __riscv_vadd_vv_i32m4(
      __riscv_vadd_vv_i32m4(__riscv_vmul_vx_i32m4(r32, kBUWeight, vl),
                            __riscv_vmul_vx_i32m4(g32, kGVWeight, vl), vl),
      __riscv_vmul_vx_i32m4(b32, kBVWeight, vl), vl);
  v = __riscv_vsra_vx_i32m4(__riscv_vadd_vx_i32m4(v, uv_bias, vl),
                            kWeightScale, vl);
  v8 = clamp_i32_to_u8(v, vl);
}

void yuv420_to_rgb_rvv(vuint8m1_t y8, vuint8m1_t u8, vuint8m1_t v8,
                       vuint8m1_t &r8, vuint8m1_t &g8, vuint8m1_t &b8,
                       size_t vl) {
  auto y = widen_u8_signed(y8, vl);
  y = __riscv_vmax_vx_i32m4(y, 16, vl);
  y = __riscv_vsub_vx_i32m4(y, 16, vl);
  const auto u_delta = __riscv_vsub_vx_i32m4(widen_u8_signed(u8, vl), 128, vl);
  const auto v_delta = __riscv_vsub_vx_i32m4(widen_u8_signed(v8, vl), 128, vl);
  const int32_t rounding = 1 << (kWeightScale - 1);

  auto r = __riscv_vadd_vv_i32m4(
      __riscv_vmul_vx_i32m4(y, kYWeight, vl),
      __riscv_vmul_vx_i32m4(v_delta, kUVWeights[kRVWeightIndex], vl), vl);
  r = __riscv_vsra_vx_i32m4(__riscv_vadd_vx_i32m4(r, rounding, vl),
                            kWeightScale, vl);
  r8 = clamp_i32_to_u8(r, vl);

  auto g = __riscv_vadd_vv_i32m4(
      __riscv_vadd_vv_i32m4(
          __riscv_vmul_vx_i32m4(y, kYWeight, vl),
          __riscv_vmul_vx_i32m4(u_delta, kUVWeights[kGUWeightIndex], vl), vl),
      __riscv_vmul_vx_i32m4(v_delta, kUVWeights[kGVWeightIndex], vl), vl);
  g = __riscv_vsra_vx_i32m4(__riscv_vadd_vx_i32m4(g, rounding, vl),
                            kWeightScale, vl);
  g8 = clamp_i32_to_u8(g, vl);

  auto b = __riscv_vadd_vv_i32m4(
      __riscv_vmul_vx_i32m4(y, kYWeight, vl),
      __riscv_vmul_vx_i32m4(u_delta, kUVWeights[kBUWeightIndex], vl), vl);
  b = __riscv_vsra_vx_i32m4(__riscv_vadd_vx_i32m4(b, rounding, vl),
                            kWeightScale, vl);
  b8 = clamp_i32_to_u8(b, vl);
}

void rgb_to_yuv422_rvv(vuint8m1_t r0, vuint8m1_t g0, vuint8m1_t b0,
                       vuint8m1_t r1, vuint8m1_t g1, vuint8m1_t b1,
                       vuint8m1_t &y0, vuint8m1_t &u, vuint8m1_t &v,
                       vuint8m1_t &y1, size_t vl) {
  const int32_t y_bias = (16 << k422WeightScale) +
                         (1 << (k422WeightScale - 1));
  auto weighted_y = [&](vint32m4_t r, vint32m4_t g, vint32m4_t b) {
    auto sum = __riscv_vadd_vv_i32m4(
        __riscv_vadd_vv_i32m4(
            __riscv_vmul_vx_i32m4(r, kKR2Y422Weight, vl),
            __riscv_vmul_vx_i32m4(g, kKG2Y422Weight, vl), vl),
        __riscv_vmul_vx_i32m4(b, kKB2Y422Weight, vl), vl);
    return __riscv_vsra_vx_i32m4(__riscv_vadd_vx_i32m4(sum, y_bias, vl),
                                 k422WeightScale, vl);
  };
  y0 = clamp_i32_to_u8(weighted_y(widen_u8_signed(r0, vl),
                                   widen_u8_signed(g0, vl),
                                   widen_u8_signed(b0, vl)),
                        vl);
  y1 = clamp_i32_to_u8(weighted_y(widen_u8_signed(r1, vl),
                                   widen_u8_signed(g1, vl),
                                   widen_u8_signed(b1, vl)),
                        vl);

  const auto r_sum = __riscv_vreinterpret_v_u32m4_i32m4(
      widen_u32(__riscv_vadd_vv_u16m2(widen_u8(r0, vl), widen_u8(r1, vl), vl),
                vl));
  const auto g_sum = __riscv_vreinterpret_v_u32m4_i32m4(
      widen_u32(__riscv_vadd_vv_u16m2(widen_u8(g0, vl), widen_u8(g1, vl), vl),
                vl));
  const auto b_sum = __riscv_vreinterpret_v_u32m4_i32m4(
      widen_u32(__riscv_vadd_vv_u16m2(widen_u8(b0, vl), widen_u8(b1, vl), vl),
                vl));
  const int32_t uv_bias = (1 << (k422WeightScale - 1)) * 257;
  auto u_sum = __riscv_vadd_vv_i32m4(
      __riscv_vadd_vv_i32m4(
          __riscv_vmul_vx_i32m4(r_sum, kKR2U422Weight, vl),
          __riscv_vmul_vx_i32m4(g_sum, kKG2U422Weight, vl), vl),
      __riscv_vmul_vx_i32m4(b_sum, kKB2U422Weight, vl), vl);
  u = clamp_i32_to_u8(
      __riscv_vsra_vx_i32m4(__riscv_vadd_vx_i32m4(u_sum, uv_bias, vl),
                            k422WeightScale, vl),
      vl);

  auto v_sum = __riscv_vadd_vv_i32m4(
      __riscv_vadd_vv_i32m4(
          __riscv_vmul_vx_i32m4(r_sum, kKB2U422Weight, vl),
          __riscv_vmul_vx_i32m4(g_sum, kKG2V422Weight, vl), vl),
      __riscv_vmul_vx_i32m4(b_sum, kKB2V422Weight, vl), vl);
  v = clamp_i32_to_u8(
      __riscv_vsra_vx_i32m4(__riscv_vadd_vx_i32m4(v_sum, uv_bias, vl),
                            k422WeightScale, vl),
      vl);
}

template <bool kBGR, bool kAlpha>
void rgb_to_yuv444_rvv_row(const uint8_t *src, uint8_t *dst, size_t width) {
  constexpr ptrdiff_t channels = kAlpha ? 4 : 3;
  for (size_t x = 0; x < width;) {
    const size_t vl = __riscv_vsetvl_e8m1(width - x);
    const auto channel0 = __riscv_vlse8_v_u8m1(src + channels * x, channels,
                                               vl);
    const auto channel1 = __riscv_vlse8_v_u8m1(
        src + channels * x + 1, channels, vl);
    const auto channel2 = __riscv_vlse8_v_u8m1(
        src + channels * x + 2, channels, vl);
    const auto r8 = kBGR ? channel2 : channel0;
    const auto g8 = channel1;
    const auto b8 = kBGR ? channel0 : channel2;
    vuint8m1_t y8, u8, v8;
    rgb_to_yuv444_rvv(r8, g8, b8, y8, u8, v8, vl);

    __riscv_vsse8_v_u8m1(dst + 3 * x, 3, y8, vl);
    __riscv_vsse8_v_u8m1(dst + 3 * x + 1, 3, u8, vl);
    __riscv_vsse8_v_u8m1(dst + 3 * x + 2, 3, v8, vl);
    x += vl;
  }
}

template <bool kBGR, bool kAlpha>
void yuv444_to_rgb_rvv_row(const uint8_t *src, uint8_t *dst, size_t width) {
  constexpr ptrdiff_t channels = kAlpha ? 4 : 3;
  for (size_t x = 0; x < width;) {
    const size_t vl = __riscv_vsetvl_e8m1(width - x);
    const auto y8 = __riscv_vlse8_v_u8m1(src + 3 * x, 3, vl);
    const auto u8 = __riscv_vlse8_v_u8m1(src + 3 * x + 1, 3, vl);
    const auto v8 = __riscv_vlse8_v_u8m1(src + 3 * x + 2, 3, vl);
    vuint8m1_t r8, g8, b8;
    yuv444_to_rgb_rvv(y8, u8, v8, r8, g8, b8, vl);
    const auto first = kBGR ? b8 : r8;
    const auto third = kBGR ? r8 : b8;
    __riscv_vsse8_v_u8m1(dst + channels * x, channels, first, vl);
    __riscv_vsse8_v_u8m1(dst + channels * x + 1, channels, g8, vl);
    __riscv_vsse8_v_u8m1(dst + channels * x + 2, channels, third, vl);
    if constexpr (kAlpha) {
      __riscv_vsse8_v_u8m1(dst + channels * x + 3, channels,
                           __riscv_vmv_v_x_u8m1(0xff, vl), vl);
    }
    x += vl;
  }
}

template <bool kBGR, bool kAlpha>
void load_rgb_rvv(const uint8_t *src, size_t x, ptrdiff_t stride, size_t vl,
                  vuint8m1_t &r8, vuint8m1_t &g8, vuint8m1_t &b8) {
  constexpr ptrdiff_t channels = kAlpha ? 4 : 3;
  const auto channel0 =
      __riscv_vlse8_v_u8m1(src + channels * x, stride, vl);
  const auto channel1 =
      __riscv_vlse8_v_u8m1(src + channels * x + 1, stride, vl);
  const auto channel2 =
      __riscv_vlse8_v_u8m1(src + channels * x + 2, stride, vl);
  r8 = kBGR ? channel2 : channel0;
  g8 = channel1;
  b8 = kBGR ? channel0 : channel2;
}

template <bool kBGR, bool kAlpha>
void rgb_to_y_rvv_row(const uint8_t *src, uint8_t *y_dst, size_t width) {
  constexpr ptrdiff_t channels = kAlpha ? 4 : 3;
  for (size_t x = 0; x < width;) {
    const size_t vl = __riscv_vsetvl_e8m1(width - x);
    vuint8m1_t r8, g8, b8;
    load_rgb_rvv<kBGR, kAlpha>(src, x, channels, vl, r8, g8, b8);
    vuint8m1_t y8, u8, v8;
    rgb_to_yuv420_rvv(r8, g8, b8, y8, u8, v8, vl);
    __riscv_vse8_v_u8m1(y_dst + x, y8, vl);
    x += vl;
  }
}

template <bool kBGR, bool kAlpha>
void rgb_to_yuv420p_chroma_rvv_row(const uint8_t *src, uint8_t *u_dst,
                                   uint8_t *v_dst, size_t width) {
  constexpr ptrdiff_t channels = kAlpha ? 4 : 3;
  const size_t chroma_width = (width + 1) / 2;
  for (size_t x = 0; x < chroma_width;) {
    const size_t vl = __riscv_vsetvl_e8m1(chroma_width - x);
    vuint8m1_t r8, g8, b8;
    load_rgb_rvv<kBGR, kAlpha>(src, 2 * x, channels * 2, vl, r8, g8, b8);
    vuint8m1_t y8, u8, v8;
    rgb_to_yuv420_rvv(r8, g8, b8, y8, u8, v8, vl);
    __riscv_vse8_v_u8m1(u_dst + x, u8, vl);
    __riscv_vse8_v_u8m1(v_dst + x, v8, vl);
    x += vl;
  }
}

template <bool kBGR, bool kAlpha>
void rgb_to_yuv420sp_chroma_rvv_row(const uint8_t *src, uint8_t *uv_dst,
                                    size_t width, bool v_first) {
  constexpr ptrdiff_t channels = kAlpha ? 4 : 3;
  const size_t chroma_width = (width + 1) / 2;
  for (size_t x = 0; x < chroma_width;) {
    const size_t vl = __riscv_vsetvl_e8m1(chroma_width - x);
    vuint8m1_t r8, g8, b8;
    load_rgb_rvv<kBGR, kAlpha>(src, 2 * x, channels * 2, vl, r8, g8, b8);
    vuint8m1_t y8, u8, v8;
    rgb_to_yuv420_rvv(r8, g8, b8, y8, u8, v8, vl);
    const auto first = v_first ? v8 : u8;
    const auto second = v_first ? u8 : v8;
    __riscv_vsse8_v_u8m1(uv_dst + 2 * x, 2, first, vl);
    __riscv_vsse8_v_u8m1(uv_dst + 2 * x + 1, 2, second, vl);
    x += vl;
  }
}

template <bool kBGR, bool kAlpha>
void yuv420p_to_rgb_rvv_row(const uint8_t *y_row, const uint8_t *u_row,
                            const uint8_t *v_row, uint8_t *dst,
                            size_t width) {
  constexpr ptrdiff_t channels = kAlpha ? 4 : 3;
  const size_t pair_count = width / 2;
  for (size_t pair = 0; pair < pair_count;) {
    const size_t vl = __riscv_vsetvl_e8m1(pair_count - pair);
    const auto y0 = __riscv_vlse8_v_u8m1(y_row + 2 * pair, 2, vl);
    const auto y1 = __riscv_vlse8_v_u8m1(y_row + 2 * pair + 1, 2, vl);
    const auto u8 = __riscv_vle8_v_u8m1(u_row + pair, vl);
    const auto v8 = __riscv_vle8_v_u8m1(v_row + pair, vl);
    vuint8m1_t r0, g0, b0, r1, g1, b1;
    yuv420_to_rgb_rvv(y0, u8, v8, r0, g0, b0, vl);
    yuv420_to_rgb_rvv(y1, u8, v8, r1, g1, b1, vl);
    const auto first0 = kBGR ? b0 : r0;
    const auto third0 = kBGR ? r0 : b0;
    const auto first1 = kBGR ? b1 : r1;
    const auto third1 = kBGR ? r1 : b1;
    uint8_t *dst0 = dst + channels * (2 * pair);
    uint8_t *dst1 = dst + channels * (2 * pair + 1);
    const ptrdiff_t dst_stride = channels * 2;
    __riscv_vsse8_v_u8m1(dst0, dst_stride, first0, vl);
    __riscv_vsse8_v_u8m1(dst0 + 1, dst_stride, g0, vl);
    __riscv_vsse8_v_u8m1(dst0 + 2, dst_stride, third0, vl);
    __riscv_vsse8_v_u8m1(dst1, dst_stride, first1, vl);
    __riscv_vsse8_v_u8m1(dst1 + 1, dst_stride, g1, vl);
    __riscv_vsse8_v_u8m1(dst1 + 2, dst_stride, third1, vl);
    if constexpr (kAlpha) {
      const auto alpha = __riscv_vmv_v_x_u8m1(0xff, vl);
      __riscv_vsse8_v_u8m1(dst0 + 3, dst_stride, alpha, vl);
      __riscv_vsse8_v_u8m1(dst1 + 3, dst_stride, alpha, vl);
    }
    pair += vl;
  }

  if ((width & 1U) != 0) {
    const size_t x = width - 1;
    uint8_t r, g, b;
    yuv420_to_rgb(y_row[x], u_row[x / 2], v_row[x / 2], r, g, b);
    store_rgb<kBGR, kAlpha>(dst, x, r, g, b);
  }
}

template <bool kBGR, bool kAlpha>
void yuv420sp_to_rgb_rvv_row(const uint8_t *y_row, const uint8_t *uv_row,
                             uint8_t *dst, size_t width, bool v_first) {
  constexpr ptrdiff_t channels = kAlpha ? 4 : 3;
  const size_t pair_count = width / 2;
  for (size_t pair = 0; pair < pair_count;) {
    const size_t vl = __riscv_vsetvl_e8m1(pair_count - pair);
    const auto y0 = __riscv_vlse8_v_u8m1(y_row + 2 * pair, 2, vl);
    const auto y1 = __riscv_vlse8_v_u8m1(y_row + 2 * pair + 1, 2, vl);
    const auto first = __riscv_vlse8_v_u8m1(uv_row + 2 * pair, 2, vl);
    const auto second =
        __riscv_vlse8_v_u8m1(uv_row + 2 * pair + 1, 2, vl);
    const auto u8 = v_first ? second : first;
    const auto v8 = v_first ? first : second;
    vuint8m1_t r0, g0, b0, r1, g1, b1;
    yuv420_to_rgb_rvv(y0, u8, v8, r0, g0, b0, vl);
    yuv420_to_rgb_rvv(y1, u8, v8, r1, g1, b1, vl);
    const auto first0 = kBGR ? b0 : r0;
    const auto third0 = kBGR ? r0 : b0;
    const auto first1 = kBGR ? b1 : r1;
    const auto third1 = kBGR ? r1 : b1;
    uint8_t *dst0 = dst + channels * (2 * pair);
    uint8_t *dst1 = dst + channels * (2 * pair + 1);
    const ptrdiff_t dst_stride = channels * 2;
    __riscv_vsse8_v_u8m1(dst0, dst_stride, first0, vl);
    __riscv_vsse8_v_u8m1(dst0 + 1, dst_stride, g0, vl);
    __riscv_vsse8_v_u8m1(dst0 + 2, dst_stride, third0, vl);
    __riscv_vsse8_v_u8m1(dst1, dst_stride, first1, vl);
    __riscv_vsse8_v_u8m1(dst1 + 1, dst_stride, g1, vl);
    __riscv_vsse8_v_u8m1(dst1 + 2, dst_stride, third1, vl);
    if constexpr (kAlpha) {
      const auto alpha = __riscv_vmv_v_x_u8m1(0xff, vl);
      __riscv_vsse8_v_u8m1(dst0 + 3, dst_stride, alpha, vl);
      __riscv_vsse8_v_u8m1(dst1 + 3, dst_stride, alpha, vl);
    }
    pair += vl;
  }

  if ((width & 1U) != 0) {
    const size_t x = width - 1;
    const size_t uv_index = x & ~size_t(1);
    const uint8_t first = uv_row[uv_index];
    const uint8_t second = uv_row[uv_index + 1];
    const uint8_t u = v_first ? second : first;
    const uint8_t v = v_first ? first : second;
    uint8_t r, g, b;
    yuv420_to_rgb(y_row[x], u, v, r, g, b);
    store_rgb<kBGR, kAlpha>(dst, x, r, g, b);
  }
}

template <bool kBGR, bool kAlpha>
void rgb_to_yuv422_rvv_row(const uint8_t *src, uint8_t *dst, size_t width,
                           bool v_first, bool chroma_first) {
  constexpr ptrdiff_t channels = kAlpha ? 4 : 3;
  const ptrdiff_t src_stride = channels * 2;
  for (size_t x = 0; x < width;) {
    const size_t vl = __riscv_vsetvl_e8m1((width - x) / 2);
    const auto channel0 = __riscv_vlse8_v_u8m1(
        src + channels * x, src_stride, vl);
    const auto channel1 = __riscv_vlse8_v_u8m1(
        src + channels * x + 1, src_stride, vl);
    const auto channel2 = __riscv_vlse8_v_u8m1(
        src + channels * x + 2, src_stride, vl);
    const auto channel0_next = __riscv_vlse8_v_u8m1(
        src + channels * (x + 1), src_stride, vl);
    const auto channel1_next = __riscv_vlse8_v_u8m1(
        src + channels * (x + 1) + 1, src_stride, vl);
    const auto channel2_next = __riscv_vlse8_v_u8m1(
        src + channels * (x + 1) + 2, src_stride, vl);
    const auto r0 = kBGR ? channel2 : channel0;
    const auto g0 = channel1;
    const auto b0 = kBGR ? channel0 : channel2;
    const auto r1 = kBGR ? channel2_next : channel0_next;
    const auto g1 = channel1_next;
    const auto b1 = kBGR ? channel0_next : channel2_next;
    vuint8m1_t y0, u, v, y1;
    rgb_to_yuv422_rvv(r0, g0, b0, r1, g1, b1, y0, u, v, y1, vl);
    const auto first_chroma = v_first ? v : u;
    const auto second_chroma = v_first ? u : v;
    uint8_t *dst_pair = dst + 2 * x;
    if (chroma_first) {
      __riscv_vsse8_v_u8m1(dst_pair, 4, first_chroma, vl);
      __riscv_vsse8_v_u8m1(dst_pair + 1, 4, y0, vl);
      __riscv_vsse8_v_u8m1(dst_pair + 2, 4, second_chroma, vl);
      __riscv_vsse8_v_u8m1(dst_pair + 3, 4, y1, vl);
    } else {
      __riscv_vsse8_v_u8m1(dst_pair, 4, y0, vl);
      __riscv_vsse8_v_u8m1(dst_pair + 1, 4, first_chroma, vl);
      __riscv_vsse8_v_u8m1(dst_pair + 2, 4, y1, vl);
      __riscv_vsse8_v_u8m1(dst_pair + 3, 4, second_chroma, vl);
    }
    x += 2 * vl;
  }
}

template <bool kBGR, bool kAlpha>
void yuv422_to_rgb_rvv_row(const uint8_t *src, uint8_t *dst, size_t width,
                           bool v_first, bool chroma_first) {
  constexpr ptrdiff_t channels = kAlpha ? 4 : 3;
  const ptrdiff_t src_stride = 4;
  const ptrdiff_t dst_stride = channels * 2;
  for (size_t x = 0; x < width;) {
    const size_t vl = __riscv_vsetvl_e8m1((width - x) / 2);
    const auto first = __riscv_vlse8_v_u8m1(src + 2 * x, src_stride, vl);
    const auto second =
        __riscv_vlse8_v_u8m1(src + 2 * x + 1, src_stride, vl);
    const auto third =
        __riscv_vlse8_v_u8m1(src + 2 * x + 2, src_stride, vl);
    const auto fourth =
        __riscv_vlse8_v_u8m1(src + 2 * x + 3, src_stride, vl);
    const auto y0 = chroma_first ? second : first;
    const auto y1 = chroma_first ? fourth : third;
    const auto first_chroma = chroma_first ? first : second;
    const auto second_chroma = chroma_first ? third : fourth;
    const auto u = v_first ? second_chroma : first_chroma;
    const auto v = v_first ? first_chroma : second_chroma;
    vuint8m1_t r0, g0, b0, r1, g1, b1;
    yuv420_to_rgb_rvv(y0, u, v, r0, g0, b0, vl);
    yuv420_to_rgb_rvv(y1, u, v, r1, g1, b1, vl);
    const auto first0 = kBGR ? b0 : r0;
    const auto third0 = kBGR ? r0 : b0;
    const auto first1 = kBGR ? b1 : r1;
    const auto third1 = kBGR ? r1 : b1;
    uint8_t *dst_pixel0 = dst + channels * x;
    uint8_t *dst_pixel1 = dst + channels * (x + 1);
    __riscv_vsse8_v_u8m1(dst_pixel0, dst_stride, first0, vl);
    __riscv_vsse8_v_u8m1(dst_pixel0 + 1, dst_stride, g0, vl);
    __riscv_vsse8_v_u8m1(dst_pixel0 + 2, dst_stride, third0, vl);
    __riscv_vsse8_v_u8m1(dst_pixel1, dst_stride, first1, vl);
    __riscv_vsse8_v_u8m1(dst_pixel1 + 1, dst_stride, g1, vl);
    __riscv_vsse8_v_u8m1(dst_pixel1 + 2, dst_stride, third1, vl);
    if constexpr (kAlpha) {
      const auto alpha = __riscv_vmv_v_x_u8m1(0xff, vl);
      __riscv_vsse8_v_u8m1(dst_pixel0 + 3, dst_stride, alpha, vl);
      __riscv_vsse8_v_u8m1(dst_pixel1 + 3, dst_stride, alpha, vl);
    }
    x += 2 * vl;
  }
}

#endif

template <bool kBGR, bool kAlpha>
kleidicv_error_t rgb_to_yuv444_impl(const uint8_t *src, size_t src_stride,
                                    uint8_t *dst, size_t dst_stride,
                                    size_t width, size_t height) {
  if (auto error = check_rgb_args(src, src_stride, dst, dst_stride, width,
                                  height);
      error != KLEIDICV_OK) {
    return error;
  }
#if defined(__riscv_vector)
  for (size_t y = 0; y != height; ++y) {
    rgb_to_yuv444_rvv_row<kBGR, kAlpha>(src + y * src_stride,
                                        dst + y * dst_stride, width);
  }
  return KLEIDICV_OK;
#endif
  for (size_t y = 0; y < height; ++y) {
    const auto *src_row = src + y * src_stride;
    auto *dst_row = dst + y * dst_stride;
    for (size_t x = 0; x < width; ++x) {
      uint8_t r, g, b, yy, u, v;
      load_rgb<kBGR, kAlpha>(src_row, x, r, g, b);
      rgb_to_yuv444(r, g, b, yy, u, v);
      dst_row[3 * x] = yy;
      dst_row[3 * x + 1] = u;
      dst_row[3 * x + 2] = v;
    }
  }
  return KLEIDICV_OK;
}

template <bool kBGR, bool kAlpha>
kleidicv_error_t yuv444_to_rgb_impl(const uint8_t *src, size_t src_stride,
                                    uint8_t *dst, size_t dst_stride,
                                    size_t width, size_t height) {
  if (auto error = check_rgb_args(src, src_stride, dst, dst_stride, width,
                                  height);
      error != KLEIDICV_OK) {
    return error;
  }
#if defined(__riscv_vector)
  for (size_t y = 0; y != height; ++y) {
    yuv444_to_rgb_rvv_row<kBGR, kAlpha>(src + y * src_stride,
                                        dst + y * dst_stride, width);
  }
  return KLEIDICV_OK;
#endif
  for (size_t y = 0; y < height; ++y) {
    const auto *src_row = src + y * src_stride;
    auto *dst_row = dst + y * dst_stride;
    for (size_t x = 0; x < width; ++x) {
      uint8_t r, g, b;
      yuv444_to_rgb(src_row[3 * x], src_row[3 * x + 1], src_row[3 * x + 2], r,
                    g, b);
      store_rgb<kBGR, kAlpha>(dst_row, x, r, g, b);
    }
  }
  return KLEIDICV_OK;
}

template <bool kBGR, bool kAlpha>
kleidicv_error_t rgb_to_yuv420p_impl(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t begin, size_t end, bool v_first) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, (height * 3 + 1) / 2);
  CHECK_IMAGE_SIZE(width, height);
  if (width == 0 || height == 0 || begin > end || begin > height) {
    return width == 0 || height == 0 ? KLEIDICV_OK
                                     : KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  const size_t chroma_width = (width + 1) / 2;
  const size_t chroma_height = (height + 1) / 2;
  const size_t min_chroma_stride = chroma_width * 2;
  if (dst_stride < width || dst_stride < min_chroma_stride) {
    return KLEIDICV_ERROR_RANGE;
  }
  uint8_t *u_plane = dst + dst_stride * height;
  uint8_t *v_plane = u_plane + dst_stride * (chroma_height / 2) +
                     chroma_width * (chroma_height & 1U);
  if (v_first) {
    std::swap(u_plane, v_plane);
  }
  const size_t row_begin = std::min(begin * 2, height);
  const size_t row_end = std::min(end * 2, height);
#if defined(__riscv_vector)
  for (size_t y = row_begin; y < row_end; ++y) {
    const auto *src_row = src + y * src_stride;
    auto *y_row = dst + y * dst_stride;
    if ((y & 1U) == 0) {
      const size_t chroma_y = y / 2;
      rgb_to_yuv420p_chroma_rvv_row<kBGR, kAlpha>(
          src_row, u_plane + chroma_row_offset(chroma_y, dst_stride,
                                                chroma_width),
          v_plane + chroma_row_offset(chroma_y, dst_stride, chroma_width),
          width);
    }
    rgb_to_y_rvv_row<kBGR, kAlpha>(src_row, y_row, width);
  }
  return KLEIDICV_OK;
#endif
  for (size_t y = row_begin; y < row_end; ++y) {
    const auto *src_row = src + y * src_stride;
    auto *y_row = dst + y * dst_stride;
    for (size_t x = 0; x < width; ++x) {
      uint8_t r, g, b, yy, u, v;
      load_rgb<kBGR, kAlpha>(src_row, x, r, g, b);
      rgb_to_yuv420(r, g, b, yy, u, v);
      y_row[x] = yy;
      if ((y & 1U) == 0 && (x & 1U) == 0) {
        const size_t chroma_y = y / 2;
        const size_t chroma_x = x / 2;
        if (chroma_y < chroma_height && chroma_x < chroma_width) {
          u_plane[chroma_row_offset(chroma_y, dst_stride, chroma_width) +
                  chroma_x] = u;
          v_plane[chroma_row_offset(chroma_y, dst_stride, chroma_width) +
                  chroma_x] = v;
        }
      }
    }
  }
  return KLEIDICV_OK;
}

template <bool kBGR, bool kAlpha>
kleidicv_error_t rgb_to_yuv420sp_impl(
    const uint8_t *src, size_t src_stride, uint8_t *y_dst, size_t y_stride,
    uint8_t *uv_dst, size_t uv_stride, size_t width, size_t height,
    size_t begin, size_t end, bool v_first) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(y_dst, y_stride, height);
  CHECK_POINTER_AND_STRIDE(uv_dst, uv_stride, (height + 1) / 2);
  CHECK_IMAGE_SIZE(width, height);
  if (width == 0 || height == 0 || begin > end || begin > height) {
    return width == 0 || height == 0 ? KLEIDICV_OK
                                     : KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  if (y_stride < width || uv_stride < ((width + 1) & ~size_t(1))) {
    return KLEIDICV_ERROR_RANGE;
  }
  const size_t row_begin = std::min(begin * 2, height);
  const size_t row_end = std::min(end * 2, height);
#if defined(__riscv_vector)
  for (size_t y = row_begin; y < row_end; ++y) {
    const auto *src_row = src + y * src_stride;
    auto *y_row = y_dst + y * y_stride;
    if ((y & 1U) == 0) {
      rgb_to_yuv420sp_chroma_rvv_row<kBGR, kAlpha>(
          src_row, uv_dst + (y / 2) * uv_stride, width, v_first);
    }
    rgb_to_y_rvv_row<kBGR, kAlpha>(src_row, y_row, width);
  }
  return KLEIDICV_OK;
#endif
  for (size_t y = row_begin; y < row_end; ++y) {
    const auto *src_row = src + y * src_stride;
    auto *y_row = y_dst + y * y_stride;
    for (size_t x = 0; x < width; ++x) {
      uint8_t r, g, b, yy, u, v;
      load_rgb<kBGR, kAlpha>(src_row, x, r, g, b);
      rgb_to_yuv420(r, g, b, yy, u, v);
      y_row[x] = yy;
      if ((y & 1U) == 0 && (x & 1U) == 0) {
        auto *uv_row = uv_dst + (y / 2) * uv_stride;
        const size_t index = x;
        if (v_first) {
          uv_row[index] = v;
          uv_row[index + 1] = u;
        } else {
          uv_row[index] = u;
          uv_row[index + 1] = v;
        }
      }
    }
  }
  return KLEIDICV_OK;
}

template <bool kBGR, bool kAlpha>
kleidicv_error_t rgb_to_yuv422_impl(const uint8_t *src, size_t src_stride,
                                    uint8_t *dst, size_t dst_stride,
                                    size_t width, size_t height, bool v_first,
                                    bool chroma_first) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  if (width < 2 || (width & 1U) != 0) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
#if defined(__riscv_vector)
  for (size_t y = 0; y != height; ++y) {
    rgb_to_yuv422_rvv_row<kBGR, kAlpha>(
        src + y * src_stride, dst + y * dst_stride, width, v_first,
        chroma_first);
  }
  return KLEIDICV_OK;
#endif
  for (size_t y = 0; y < height; ++y) {
    const auto *src_row = src + y * src_stride;
    auto *dst_row = dst + y * dst_stride;
    for (size_t x = 0; x < width; x += 2) {
      uint8_t r0, g0, b0, y0, u, v;
      uint8_t r1, g1, b1, y1;
      load_rgb<kBGR, kAlpha>(src_row, x, r0, g0, b0);
      load_rgb<kBGR, kAlpha>(src_row, x + 1, r1, g1, b1);
      rgb_to_yuv422(r0, g0, b0, r1, g1, b1, y0, y1, u, v);
      uint8_t *out = dst_row + x * 2;
      if (chroma_first) {
        out[0] = v_first ? v : u;
        out[1] = y0;
        out[2] = v_first ? u : v;
        out[3] = y1;
      } else {
        out[0] = y0;
        out[1] = v_first ? v : u;
        out[2] = y1;
        out[3] = v_first ? u : v;
      }
    }
  }
  return KLEIDICV_OK;
}

template <bool kBGR, bool kAlpha>
kleidicv_error_t yuv420p_to_rgb_impl(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t begin, size_t end, bool v_first) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, (height * 3 + 1) / 2);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  if (width == 0 || height == 0 || begin > end || begin > height) {
    return width == 0 || height == 0 ? KLEIDICV_OK
                                     : KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  const size_t chroma_width = (width + 1) / 2;
  const size_t chroma_height = (height + 1) / 2;
  const uint8_t *u_plane = src + src_stride * height;
  if (src_stride < width) {
    return KLEIDICV_ERROR_RANGE;
  }
  const uint8_t *v_plane =
      u_plane + src_stride * (chroma_height / 2) +
      chroma_width * (chroma_height & 1U);
  if (v_first) {
    std::swap(u_plane, v_plane);
  }
  const size_t row_begin = std::min(begin * 2, height);
  const size_t row_end = std::min(end * 2, height);
#if defined(__riscv_vector)
  for (size_t y = row_begin; y < row_end; ++y) {
    const auto *y_row = src + y * src_stride;
    auto *dst_row = dst + y * dst_stride;
    const size_t chroma_y = y / 2;
    yuv420p_to_rgb_rvv_row<kBGR, kAlpha>(
        y_row, u_plane + chroma_row_offset(chroma_y, src_stride,
                                            chroma_width),
        v_plane + chroma_row_offset(chroma_y, src_stride, chroma_width),
        dst_row, width);
  }
  return KLEIDICV_OK;
#endif
  for (size_t y = row_begin; y < row_end; ++y) {
    const auto *y_row = src + y * src_stride;
    auto *dst_row = dst + y * dst_stride;
    const size_t chroma_y = y / 2;
    for (size_t x = 0; x < width; ++x) {
      const size_t chroma_x = x / 2;
      const size_t offset = chroma_row_offset(chroma_y, src_stride,
                                              chroma_width) + chroma_x;
      uint8_t r, g, b;
      yuv420_to_rgb(y_row[x], u_plane[offset], v_plane[offset], r, g, b);
      store_rgb<kBGR, kAlpha>(dst_row, x, r, g, b);
    }
  }
  return KLEIDICV_OK;
}

template <bool kBGR, bool kAlpha>
kleidicv_error_t yuv420sp_to_rgb_impl(
    const uint8_t *src_y, size_t src_y_stride, const uint8_t *src_uv,
    size_t src_uv_stride, uint8_t *dst, size_t dst_stride, size_t width,
    size_t height, bool v_first) {
  CHECK_POINTER_AND_STRIDE(src_y, src_y_stride, height);
  CHECK_POINTER_AND_STRIDE(src_uv, src_uv_stride, (height + 1) / 2);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  if (width == 0 || height == 0) {
    return KLEIDICV_OK;
  }
  if (src_y_stride < width ||
      src_uv_stride < ((width + 1) & ~size_t(1))) {
    return KLEIDICV_ERROR_RANGE;
  }
#if defined(__riscv_vector)
  for (size_t y = 0; y < height; ++y) {
    const auto *y_row = src_y + y * src_y_stride;
    const auto *uv_row = src_uv + (y / 2) * src_uv_stride;
    auto *dst_row = dst + y * dst_stride;
    yuv420sp_to_rgb_rvv_row<kBGR, kAlpha>(y_row, uv_row, dst_row, width,
                                          v_first);
  }
  return KLEIDICV_OK;
#endif
  for (size_t y = 0; y < height; ++y) {
    const auto *y_row = src_y + y * src_y_stride;
    const auto *uv_row = src_uv + (y / 2) * src_uv_stride;
    auto *dst_row = dst + y * dst_stride;
    for (size_t x = 0; x < width; ++x) {
      const uint8_t first = uv_row[x & ~size_t(1)];
      const uint8_t second = uv_row[(x & ~size_t(1)) + 1];
      const uint8_t u = v_first ? second : first;
      const uint8_t v = v_first ? first : second;
      uint8_t r, g, b;
      yuv420_to_rgb(y_row[x], u, v, r, g, b);
      store_rgb<kBGR, kAlpha>(dst_row, x, r, g, b);
    }
  }
  return KLEIDICV_OK;
}

template <bool kBGR, bool kAlpha>
kleidicv_error_t yuv422_to_rgb_impl(const uint8_t *src, size_t src_stride,
                                    uint8_t *dst, size_t dst_stride,
                                    size_t width, size_t height, bool v_first,
                                    bool chroma_first) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  if (width < 2 || (width & 1U) != 0) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
#if defined(__riscv_vector)
  for (size_t y = 0; y != height; ++y) {
    yuv422_to_rgb_rvv_row<kBGR, kAlpha>(
        src + y * src_stride, dst + y * dst_stride, width, v_first,
        chroma_first);
  }
  return KLEIDICV_OK;
#endif
  for (size_t y = 0; y < height; ++y) {
    const auto *src_row = src + y * src_stride;
    auto *dst_row = dst + y * dst_stride;
    for (size_t x = 0; x < width; x += 2) {
      const auto *in = src_row + x * 2;
      uint8_t y0, y1, u, v;
      if (chroma_first) {
        u = v_first ? in[2] : in[0];
        v = v_first ? in[0] : in[2];
        y0 = in[1];
        y1 = in[3];
      } else {
        y0 = in[0];
        y1 = in[2];
        u = v_first ? in[3] : in[1];
        v = v_first ? in[1] : in[3];
      }
      uint8_t r, g, b;
      yuv420_to_rgb(y0, u, v, r, g, b);
      store_rgb<kBGR, kAlpha>(dst_row, x, r, g, b);
      yuv420_to_rgb(y1, u, v, r, g, b);
      store_rgb<kBGR, kAlpha>(dst_row, x + 1, r, g, b);
    }
  }
  return KLEIDICV_OK;
}

}  // namespace

kleidicv_error_t rgb_to_yuv444_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, kleidicv_color_conversion_t format) {
  if (!has_rgb_flags(format, KLEIDICV_COLOR_CONVERSION_FMT_YUV444)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  const bool bgr = (format & KLEIDICV_COLOR_CONVERSION_FLAG_BGR) != 0;
  const bool alpha = (format & KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA) != 0;
  if (bgr && alpha) {
    return rgb_to_yuv444_impl<true, true>(src, src_stride, dst, dst_stride,
                                          width, height);
  }
  if (bgr) {
    return rgb_to_yuv444_impl<true, false>(src, src_stride, dst, dst_stride,
                                           width, height);
  }
  if (alpha) {
    return rgb_to_yuv444_impl<false, true>(src, src_stride, dst, dst_stride,
                                           width, height);
  }
  return rgb_to_yuv444_impl<false, false>(src, src_stride, dst, dst_stride,
                                          width, height);
}

kleidicv_error_t rgb_to_yuv420p_stripe_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, kleidicv_color_conversion_t format,
    size_t begin, size_t end) {
  if (!has_yuv420_flags(format) ||
      (format & 0x0f) != KLEIDICV_COLOR_CONVERSION_FMT_YUV420P) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  const bool bgr = (format & KLEIDICV_COLOR_CONVERSION_FLAG_BGR) != 0;
  const bool alpha = (format & KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA) != 0;
  const bool vu = (format & KLEIDICV_COLOR_CONVERSION_FLAG_VU) != 0;
  if (bgr && alpha) {
    return rgb_to_yuv420p_impl<true, true>(src, src_stride, dst, dst_stride,
                                           width, height, begin, end, vu);
  }
  if (bgr) {
    return rgb_to_yuv420p_impl<true, false>(src, src_stride, dst, dst_stride,
                                            width, height, begin, end, vu);
  }
  if (alpha) {
    return rgb_to_yuv420p_impl<false, true>(src, src_stride, dst, dst_stride,
                                            width, height, begin, end, vu);
  }
  return rgb_to_yuv420p_impl<false, false>(src, src_stride, dst, dst_stride,
                                           width, height, begin, end, vu);
}

kleidicv_error_t rgb_to_yuv420sp_stripe_u8(
    const uint8_t *src, size_t src_stride, uint8_t *y_dst, size_t y_stride,
    uint8_t *uv_dst, size_t uv_stride, size_t width, size_t height,
    kleidicv_color_conversion_t format, size_t begin, size_t end) {
  if (!has_yuv420_flags(format) ||
      (format & 0x0f) != KLEIDICV_COLOR_CONVERSION_FMT_YUV420SP) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  const bool bgr = (format & KLEIDICV_COLOR_CONVERSION_FLAG_BGR) != 0;
  const bool alpha = (format & KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA) != 0;
  const bool vu = (format & KLEIDICV_COLOR_CONVERSION_FLAG_VU) != 0;
  if (bgr && alpha) {
    return rgb_to_yuv420sp_impl<true, true>(src, src_stride, y_dst, y_stride,
                                            uv_dst, uv_stride, width, height,
                                            begin, end, vu);
  }
  if (bgr) {
    return rgb_to_yuv420sp_impl<true, false>(src, src_stride, y_dst, y_stride,
                                             uv_dst, uv_stride, width, height,
                                             begin, end, vu);
  }
  if (alpha) {
    return rgb_to_yuv420sp_impl<false, true>(
        src, src_stride, y_dst, y_stride, uv_dst, uv_stride, width, height,
        begin, end, vu);
  }
  return rgb_to_yuv420sp_impl<false, false>(
      src, src_stride, y_dst, y_stride, uv_dst, uv_stride, width, height,
      begin, end, vu);
}

kleidicv_error_t rgb_to_yuv422_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, kleidicv_color_conversion_t format) {
  if (!has_yuv422_flags(format) ||
      (format & 0x0f) != KLEIDICV_COLOR_CONVERSION_FMT_YUV422) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  const bool bgr = (format & KLEIDICV_COLOR_CONVERSION_FLAG_BGR) != 0;
  const bool alpha = (format & KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA) != 0;
  const bool vu = (format & KLEIDICV_COLOR_CONVERSION_FLAG_VU) != 0;
  const bool chroma_first =
      (format & KLEIDICV_COLOR_CONVERSION_FLAG_CHROMA_FIRST) != 0;
  if (vu && chroma_first) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  if (bgr && alpha) {
    return rgb_to_yuv422_impl<true, true>(src, src_stride, dst, dst_stride,
                                          width, height, vu, chroma_first);
  }
  if (bgr) {
    return rgb_to_yuv422_impl<true, false>(src, src_stride, dst, dst_stride,
                                           width, height, vu, chroma_first);
  }
  if (alpha) {
    return rgb_to_yuv422_impl<false, true>(src, src_stride, dst, dst_stride,
                                           width, height, vu, chroma_first);
  }
  return rgb_to_yuv422_impl<false, false>(src, src_stride, dst, dst_stride,
                                          width, height, vu, chroma_first);
}

kleidicv_error_t yuv444_to_rgb_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, kleidicv_color_conversion_t format) {
  if (!has_rgb_flags(format, KLEIDICV_COLOR_CONVERSION_FMT_YUV444)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  const bool bgr = (format & KLEIDICV_COLOR_CONVERSION_FLAG_BGR) != 0;
  const bool alpha = (format & KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA) != 0;
  if (bgr && alpha) {
    return yuv444_to_rgb_impl<true, true>(src, src_stride, dst, dst_stride,
                                          width, height);
  }
  if (bgr) {
    return yuv444_to_rgb_impl<true, false>(src, src_stride, dst, dst_stride,
                                           width, height);
  }
  if (alpha) {
    return yuv444_to_rgb_impl<false, true>(src, src_stride, dst, dst_stride,
                                           width, height);
  }
  return yuv444_to_rgb_impl<false, false>(src, src_stride, dst, dst_stride,
                                          width, height);
}

kleidicv_error_t yuv420p_to_rgb_stripe_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, kleidicv_color_conversion_t format,
    size_t begin, size_t end) {
  if (!has_yuv420_flags(format) ||
      (format & 0x0f) != KLEIDICV_COLOR_CONVERSION_FMT_YUV420P) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  const bool bgr = (format & KLEIDICV_COLOR_CONVERSION_FLAG_BGR) != 0;
  const bool alpha = (format & KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA) != 0;
  const bool vu = (format & KLEIDICV_COLOR_CONVERSION_FLAG_VU) != 0;
  if (bgr && alpha) {
    return yuv420p_to_rgb_impl<true, true>(src, src_stride, dst, dst_stride,
                                           width, height, begin, end, vu);
  }
  if (bgr) {
    return yuv420p_to_rgb_impl<true, false>(src, src_stride, dst, dst_stride,
                                            width, height, begin, end, vu);
  }
  if (alpha) {
    return yuv420p_to_rgb_impl<false, true>(src, src_stride, dst, dst_stride,
                                            width, height, begin, end, vu);
  }
  return yuv420p_to_rgb_impl<false, false>(src, src_stride, dst, dst_stride,
                                           width, height, begin, end, vu);
}

kleidicv_error_t yuv420sp_to_rgb_u8(
    const uint8_t *src_y, size_t src_y_stride, const uint8_t *src_uv,
    size_t src_uv_stride, uint8_t *dst, size_t dst_stride, size_t width,
    size_t height, kleidicv_color_conversion_t format) {
  if (!has_yuv420_flags(format) ||
      (format & 0x0f) != KLEIDICV_COLOR_CONVERSION_FMT_YUV420SP) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  const bool bgr = (format & KLEIDICV_COLOR_CONVERSION_FLAG_BGR) != 0;
  const bool alpha = (format & KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA) != 0;
  const bool vu = (format & KLEIDICV_COLOR_CONVERSION_FLAG_VU) != 0;
  if (bgr && alpha) {
    return yuv420sp_to_rgb_impl<true, true>(
        src_y, src_y_stride, src_uv, src_uv_stride, dst, dst_stride, width,
        height, vu);
  }
  if (bgr) {
    return yuv420sp_to_rgb_impl<true, false>(
        src_y, src_y_stride, src_uv, src_uv_stride, dst, dst_stride, width,
        height, vu);
  }
  if (alpha) {
    return yuv420sp_to_rgb_impl<false, true>(
        src_y, src_y_stride, src_uv, src_uv_stride, dst, dst_stride, width,
        height, vu);
  }
  return yuv420sp_to_rgb_impl<false, false>(
      src_y, src_y_stride, src_uv, src_uv_stride, dst, dst_stride, width,
      height, vu);
}

kleidicv_error_t yuv422_to_rgb_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, kleidicv_color_conversion_t format) {
  if (!has_yuv422_flags(format) ||
      (format & 0x0f) != KLEIDICV_COLOR_CONVERSION_FMT_YUV422) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  const bool bgr = (format & KLEIDICV_COLOR_CONVERSION_FLAG_BGR) != 0;
  const bool alpha = (format & KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA) != 0;
  const bool vu = (format & KLEIDICV_COLOR_CONVERSION_FLAG_VU) != 0;
  const bool chroma_first =
      (format & KLEIDICV_COLOR_CONVERSION_FLAG_CHROMA_FIRST) != 0;
  if (vu && chroma_first) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  if (bgr && alpha) {
    return yuv422_to_rgb_impl<true, true>(src, src_stride, dst, dst_stride,
                                          width, height, vu, chroma_first);
  }
  if (bgr) {
    return yuv422_to_rgb_impl<true, false>(src, src_stride, dst, dst_stride,
                                           width, height, vu, chroma_first);
  }
  if (alpha) {
    return yuv422_to_rgb_impl<false, true>(src, src_stride, dst, dst_stride,
                                           width, height, vu, chroma_first);
  }
  return yuv422_to_rgb_impl<false, false>(src, src_stride, dst, dst_stride,
                                          width, height, vu, chroma_first);
}

}  // namespace kleidicv::rvv
