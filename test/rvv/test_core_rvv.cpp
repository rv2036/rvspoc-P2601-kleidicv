// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

#include "kleidicv/kleidicv.h"
#include "kleidicv/resize/resize_linear.h"

namespace {

template <typename T, size_t N>
bool equal(const std::array<T, N> &actual, const std::array<T, N> &expected,
           const char *name) {
  for (size_t i = 0; i < N; ++i) {
    if (actual[i] != expected[i]) {
      std::fprintf(stderr, "%s failed at %zu: got %g, expected %g\n", name, i,
                   static_cast<double>(actual[i]),
                   static_cast<double>(expected[i]));
      return false;
    }
  }
  return true;
}

bool test_saturating_arithmetic() {
  constexpr size_t kWidth = 19;
  std::array<int8_t, kWidth> a{};
  std::array<int8_t, kWidth> b{};
  std::array<int8_t, kWidth> actual{};
  std::array<int8_t, kWidth> expected{};
  for (size_t i = 0; i < kWidth; ++i) {
    a[i] = static_cast<int8_t>(i % 2 == 0 ? 120 : -120);
    b[i] = static_cast<int8_t>(i % 3 == 0 ? 20 : -20);
    const int value = static_cast<int>(a[i]) + static_cast<int>(b[i]);
    expected[i] = static_cast<int8_t>(
        value > 127 ? 127 : (value < -128 ? -128 : value));
  }
  if (kleidicv_saturating_add_s8(a.data(), kWidth, b.data(), kWidth,
                                 actual.data(), kWidth, kWidth, 1) !=
          KLEIDICV_OK ||
      !equal(actual, expected, "saturating_add_s8")) {
    return false;
  }

  std::array<uint8_t, kWidth> ua{};
  std::array<uint8_t, kWidth> ub{};
  std::array<uint8_t, kWidth> uactual{};
  std::array<uint8_t, kWidth> uexpected{};
  for (size_t i = 0; i < kWidth; ++i) {
    ua[i] = static_cast<uint8_t>(i * 7);
    ub[i] = static_cast<uint8_t>(i * 11);
    uexpected[i] = ua[i] < ub[i] ? 0 : static_cast<uint8_t>(ua[i] - ub[i]);
  }
  if (kleidicv_saturating_sub_u8(ua.data(), kWidth, ub.data(), kWidth,
                                 uactual.data(), kWidth, kWidth, 1) !=
          KLEIDICV_OK ||
      !equal(uactual, uexpected, "saturating_sub_u8")) {
    return false;
  }

  const std::array<int32_t, 5> da = {
      std::numeric_limits<int32_t>::lowest(), -8, 10, 90,
      std::numeric_limits<int32_t>::max()};
  const std::array<int32_t, 5> db = {std::numeric_limits<int32_t>::max(), 7,
                                     -20, 10,
                                     std::numeric_limits<int32_t>::lowest()};
  std::array<int32_t, 5> dactual{};
  const std::array<int32_t, 5> dexpected = {
      std::numeric_limits<int32_t>::max(), 15, 30, 80,
      std::numeric_limits<int32_t>::max()};
  return kleidicv_saturating_absdiff_s32(
             da.data(), sizeof(da), db.data(), sizeof(db), dactual.data(),
             sizeof(dactual), da.size(), 1) == KLEIDICV_OK &&
         equal(dactual, dexpected, "saturating_absdiff_s32");
}

bool test_u8_operations() {
  constexpr size_t kWidth = 19;
  std::array<uint8_t, kWidth> a{};
  std::array<uint8_t, kWidth> b{};
  for (size_t i = 0; i < kWidth; ++i) {
    a[i] = static_cast<uint8_t>(i * 13);
    b[i] = static_cast<uint8_t>(255 - i * 9);
  }

  std::array<uint8_t, kWidth> actual{};
  std::array<uint8_t, kWidth> expected{};
  for (size_t i = 0; i < kWidth; ++i) {
    expected[i] = static_cast<uint8_t>(a[i] & b[i]);
  }
  if (kleidicv_bitwise_and(a.data(), kWidth, b.data(), kWidth, actual.data(),
                           kWidth, kWidth, 1) != KLEIDICV_OK ||
      !equal(actual, expected, "bitwise_and")) {
    return false;
  }

  for (size_t i = 0; i < kWidth; ++i) {
    expected[i] = a[i] > 100 ? 37 : 0;
  }
  if (kleidicv_threshold_binary_u8(a.data(), kWidth, actual.data(), kWidth,
                                   kWidth, 1, 100, 37) != KLEIDICV_OK ||
      !equal(actual, expected, "threshold_binary_u8")) {
    return false;
  }

  for (size_t i = 0; i < kWidth; ++i) {
    expected[i] = a[i] == b[i] ? 0xFF : 0;
  }
  if (kleidicv_compare_equal_u8(a.data(), kWidth, b.data(), kWidth,
                                actual.data(), kWidth, kWidth, 1) !=
          KLEIDICV_OK ||
      !equal(actual, expected, "compare_equal_u8")) {
    return false;
  }

  for (size_t i = 0; i < kWidth; ++i) {
    expected[i] = a[i] > b[i] ? 0xFF : 0;
  }
  if (kleidicv_compare_greater_u8(a.data(), kWidth, b.data(), kWidth,
                                  actual.data(), kWidth, kWidth, 1) !=
          KLEIDICV_OK ||
      !equal(actual, expected, "compare_greater_u8")) {
    return false;
  }

  for (size_t i = 0; i < kWidth; ++i) {
    expected[i] = a[i] >= 50 && a[i] <= 170 ? 0xFF : 0;
  }
  return kleidicv_in_range_u8(a.data(), kWidth, actual.data(), kWidth, kWidth,
                              1, 50, 170) == KLEIDICV_OK &&
         equal(actual, expected, "in_range_u8");
}

bool test_float_range_and_stride() {
  constexpr size_t kWidth = 5;
  constexpr size_t kStrideElements = 8;
  constexpr size_t kHeight = 2;
  const std::array<float, kStrideElements * kHeight> src = {
      -2.0F, -1.0F, 0.0F, 1.0F, 2.0F, 99.0F, 99.0F, 99.0F,
      0.5F,  1.5F,  2.5F, 3.5F, 4.5F, 99.0F, 99.0F, 99.0F};
  std::array<uint8_t, kStrideElements * kHeight> actual{};
  const std::array<uint8_t, kStrideElements * kHeight> expected = {
      0, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0,
      0xFF, 0xFF, 0, 0, 0, 0, 0, 0};
  return kleidicv_in_range_f32(
             src.data(), kStrideElements * sizeof(float), actual.data(),
             kStrideElements, kWidth, kHeight, -1.0F, 2.0F) == KLEIDICV_OK &&
         equal(actual, expected, "in_range_f32_stride");
}

bool test_add_abs_threshold() {
  const std::array<int16_t, 7> a = {
      std::numeric_limits<int16_t>::lowest(), -100, 20, 400, -10, 0, 30000};
  const std::array<int16_t, 7> b = {1, -50, 30, -400, -20, 0, 30000};
  std::array<int16_t, 7> actual{};
  const std::array<int16_t, 7> expected = {32767, 150, 0, 800, 0, 0, 32767};
  return kleidicv_saturating_add_abs_with_threshold_s16(
             a.data(), sizeof(a), b.data(), sizeof(b), actual.data(),
             sizeof(actual), a.size(), 1, 100) == KLEIDICV_OK &&
         equal(actual, expected, "add_abs_with_threshold_s16");
}

bool test_statistics() {
  constexpr size_t kWidth = 7;
  constexpr size_t kStride = 10;
  const std::array<uint8_t, kStride * 2> src = {
      4, 0, 9, 2, 0, 8, 7, 99, 99, 99,
      3, 1, 0, 6, 5, 0, 9, 99, 99, 99};
  size_t count = 0;
  if (kleidicv_count_nonzeros_u8(src.data(), kStride, kWidth, 2, &count) !=
          KLEIDICV_OK ||
      count != 10) {
    std::fprintf(stderr, "count_nonzeros_u8 failed: got %zu\n", count);
    return false;
  }

  uint8_t minimum = 0;
  uint8_t maximum = 0;
  if (kleidicv_min_max_u8(src.data(), kStride, kWidth, 2, &minimum, &maximum) !=
          KLEIDICV_OK ||
      minimum != 0 || maximum != 9) {
    std::fprintf(stderr, "min_max_u8 failed: got %u/%u\n",
                 static_cast<unsigned>(minimum),
                 static_cast<unsigned>(maximum));
    return false;
  }

  size_t min_offset = 0;
  size_t max_offset = 0;
  if (kleidicv_min_max_loc_u8(src.data(), kStride, kWidth, 2, &min_offset,
                              &max_offset) != KLEIDICV_OK ||
      min_offset != 1 || max_offset != 2) {
    std::fprintf(stderr, "min_max_loc_u8 failed: got %zu/%zu\n", min_offset,
                 max_offset);
    return false;
  }

  const std::array<float, 5> floats = {1.25F, -2.5F, 4.0F, 0.25F, 2.0F};
  float sum = 0.0F;
  if (kleidicv_sum_f32(floats.data(), sizeof(floats), floats.size(), 1,
                       &sum) != KLEIDICV_OK ||
      sum != 5.0F) {
    return false;
  }

  std::array<int16_t, 269> signed_values{};
  for (size_t i = 0; i < signed_values.size(); ++i) {
    signed_values[i] = static_cast<int16_t>(static_cast<int>(i) - 130);
  }
  signed_values[173] = std::numeric_limits<int16_t>::lowest();
  signed_values[211] = std::numeric_limits<int16_t>::max();
  int16_t signed_minimum = 0;
  int16_t signed_maximum = 0;
  if (kleidicv_min_max_s16(signed_values.data(), sizeof(signed_values),
                           signed_values.size(), 1, &signed_minimum,
                           &signed_maximum) != KLEIDICV_OK ||
      signed_minimum != std::numeric_limits<int16_t>::lowest() ||
      signed_maximum != std::numeric_limits<int16_t>::max()) {
    return false;
  }

  std::array<float, 269> many_floats{};
  double expected_sum = 0.0;
  for (size_t i = 0; i < many_floats.size(); ++i) {
    many_floats[i] = static_cast<float>(static_cast<int>(i % 17) - 8) + 0.25F;
    expected_sum += static_cast<double>(many_floats[i]);
  }
  return kleidicv_sum_f32(many_floats.data(), sizeof(many_floats),
                          many_floats.size(), 1, &sum) == KLEIDICV_OK &&
         sum == static_cast<float>(expected_sum);
}

bool test_channel_conversions() {
  constexpr size_t kWidth = 19;
  std::array<uint8_t, kWidth> gray{};
  std::array<uint8_t, kWidth * 4> rgba{};
  std::array<uint8_t, kWidth * 4> rgba_expected{};
  for (size_t i = 0; i < kWidth; ++i) {
    gray[i] = static_cast<uint8_t>(i * 9);
    rgba_expected[4 * i] = gray[i];
    rgba_expected[4 * i + 1] = gray[i];
    rgba_expected[4 * i + 2] = gray[i];
    rgba_expected[4 * i + 3] = 0xFF;
  }
  if (kleidicv_gray_to_rgba_u8(gray.data(), kWidth, rgba.data(),
                                kWidth * 4, kWidth, 1) != KLEIDICV_OK ||
      !equal(rgba, rgba_expected, "gray_to_rgba_u8")) {
    return false;
  }

  std::array<uint8_t, kWidth * 4> inplace{};
  for (size_t i = 0; i < kWidth; ++i) {
    inplace[i] = gray[i];
  }
  if (kleidicv_gray_to_rgba_u8(inplace.data(), kWidth, inplace.data(),
                                kWidth * 4, kWidth, 1) != KLEIDICV_OK ||
      !equal(inplace, rgba_expected, "gray_to_rgba_u8_inplace")) {
    return false;
  }

  const std::array<uint8_t, 12> rgba_src = {
      10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
  std::array<uint8_t, 9> bgr{};
  const std::array<uint8_t, 9> bgr_expected = {30, 20, 10, 70, 60,
                                                50, 110, 100, 90};
  return kleidicv_rgba_to_bgr_u8(rgba_src.data(), rgba_src.size(), bgr.data(),
                                 bgr.size(), 3, 1) == KLEIDICV_OK &&
         equal(bgr, bgr_expected, "rgba_to_bgr_u8");
}

bool test_split_merge() {
  constexpr size_t kWidth = 7;
  constexpr size_t kChannels = 3;
  std::array<uint8_t, kWidth * kChannels> interleaved{};
  for (size_t i = 0; i < interleaved.size(); ++i) {
    interleaved[i] = static_cast<uint8_t>(i * 5 + 1);
  }
  std::array<uint8_t, kWidth> channel0{};
  std::array<uint8_t, kWidth> channel1{};
  std::array<uint8_t, kWidth> channel2{};
  void *outputs[kChannels] = {channel0.data(), channel1.data(),
                              channel2.data()};
  const size_t strides[kChannels] = {kWidth, kWidth, kWidth};
  if (kleidicv_split(interleaved.data(), interleaved.size(), outputs, strides,
                     kWidth, 1, kChannels, 1) != KLEIDICV_OK) {
    return false;
  }
  for (size_t i = 0; i < kWidth; ++i) {
    if (channel0[i] != interleaved[3 * i] ||
        channel1[i] != interleaved[3 * i + 1] ||
        channel2[i] != interleaved[3 * i + 2]) {
      std::fprintf(stderr, "split_u8 failed at %zu\n", i);
      return false;
    }
  }

  std::array<uint8_t, kWidth * kChannels> merged{};
  const void *inputs[kChannels] = {channel0.data(), channel1.data(),
                                   channel2.data()};
  return kleidicv_merge(inputs, strides, merged.data(), merged.size(), kWidth,
                         1, kChannels, 1) == KLEIDICV_OK &&
         equal(merged, interleaved, "merge_u8");
}

bool test_float_conversions() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const std::array<float, 19> input = {
      nan, inf, -inf, 0.0F, -0.0F, 11.5F, 12.5F, -11.5F, -12.5F, 127.1F,
      128.6F, -129.0F, 254.6F, 255.1F, -1.0F, 1.4F, 1.6F, 42.0F, -42.0F};
  std::array<int8_t, input.size()> signed_actual{};
  const std::array<int8_t, input.size()> signed_expected = {
      0, 127, -128, 0, 0, 12, 12, -12, -12, 127,
      127, -128, 127, 127, -1, 1, 2, 42, -42};
  if (kleidicv_f32_to_s8(input.data(), sizeof(input), signed_actual.data(),
                          signed_actual.size(), input.size(), 1) !=
          KLEIDICV_OK ||
      !equal(signed_actual, signed_expected, "f32_to_s8")) {
    return false;
  }

  std::array<uint8_t, input.size()> unsigned_actual{};
  const std::array<uint8_t, input.size()> unsigned_expected = {
      0, 255, 0, 0, 0, 12, 12, 0, 0, 127,
      129, 0, 255, 255, 0, 1, 2, 42, 0};
  if (kleidicv_f32_to_u8(input.data(), sizeof(input), unsigned_actual.data(),
                          unsigned_actual.size(), input.size(), 1) !=
          KLEIDICV_OK ||
      !equal(unsigned_actual, unsigned_expected, "f32_to_u8")) {
    return false;
  }

  const std::array<int8_t, 7> signed_input = {-128, -127, -1, 0, 1, 126, 127};
  std::array<float, signed_input.size()> float_actual{};
  const std::array<float, signed_input.size()> float_expected = {
      -128.0F, -127.0F, -1.0F, 0.0F, 1.0F, 126.0F, 127.0F};
  return kleidicv_s8_to_f32(signed_input.data(), signed_input.size(),
                             float_actual.data(), sizeof(float_actual),
                             signed_input.size(), 1) == KLEIDICV_OK &&
         equal(float_actual, float_expected, "s8_to_f32");
}

bool test_rotate_transpose() {
  const std::array<uint16_t, 6> src = {0, 1, 2, 3, 4, 5};
  std::array<uint16_t, 6> actual{};
  const std::array<uint16_t, 6> transpose_expected = {0, 3, 1, 4, 2, 5};
  if (kleidicv_transpose(src.data(), 3 * sizeof(uint16_t), actual.data(),
                         2 * sizeof(uint16_t), 3, 2, sizeof(uint16_t)) !=
          KLEIDICV_OK ||
      !equal(actual, transpose_expected, "transpose_u16")) {
    return false;
  }

  const std::array<uint16_t, 6> clockwise_expected = {3, 0, 4, 1, 5, 2};
  if (kleidicv_rotate(src.data(), 3 * sizeof(uint16_t), 3, 2, actual.data(),
                      2 * sizeof(uint16_t), 90, sizeof(uint16_t)) !=
          KLEIDICV_OK ||
      !equal(actual, clockwise_expected, "rotate_cw_u16")) {
    return false;
  }

  const std::array<uint16_t, 6> counterclockwise_expected = {2, 5, 1,
                                                              4, 0, 3};
  if (kleidicv_rotate(src.data(), 3 * sizeof(uint16_t), 3, 2, actual.data(),
                      2 * sizeof(uint16_t), -90, sizeof(uint16_t)) !=
          KLEIDICV_OK ||
      !equal(actual, counterclockwise_expected, "rotate_ccw_u16")) {
    return false;
  }

  std::array<uint8_t, 9> inplace = {0, 1, 2, 3, 4, 5, 6, 7, 8};
  const std::array<uint8_t, 9> inplace_expected = {0, 3, 6, 1, 4, 7, 2, 5, 8};
  return kleidicv_transpose(inplace.data(), 3, inplace.data(), 3, 3, 3, 1) ==
             KLEIDICV_OK &&
         equal(inplace, inplace_expected, "transpose_u8_inplace");
}

bool test_saturating_multiply() {
  const std::array<int16_t, 9> a = {-32768, -300, -20, -3, 0,
                                     3,      20,   300, 32767};
  const std::array<int16_t, 9> b = {2, 200, -2000, -4, 100,
                                     4, 2000, 200, 2};
  std::array<int16_t, 9> actual{};
  const std::array<int16_t, 9> expected = {-32768, -32768, 32767, 12, 0,
                                            12, 32767, 32767, 32767};
  return kleidicv_saturating_multiply_s16(
             a.data(), sizeof(a), b.data(), sizeof(b), actual.data(),
             sizeof(actual), a.size(), 1, 1.0) == KLEIDICV_OK &&
         equal(actual, expected, "saturating_multiply_s16");
}

bool test_scale() {
  constexpr size_t kWidth = 269;
  constexpr size_t kStride = 277;
  std::array<uint8_t, kStride * 2> input{};
  std::array<uint8_t, kStride * 2> actual{};
  std::array<uint8_t, kStride * 2> expected{};
  for (size_t y = 0; y < 2; ++y) {
    for (size_t x = 0; x < kWidth; ++x) {
      input[y * kStride + x] = static_cast<uint8_t>(x * 14 + y);
      const float value =
          static_cast<float>(input[y * kStride + x] * 1.25 - 7.5);
      expected[y * kStride + x] = static_cast<uint8_t>(
          value < 0.0F ? 0.0F : (value > 255.0F ? 255.0F : std::lrintf(value)));
    }
  }
  if (kleidicv_scale_u8(input.data(), kStride, actual.data(), kStride, kWidth,
                        2, 1.25, -7.5) != KLEIDICV_OK ||
      !equal(actual, expected, "scale_u8")) {
    return false;
  }

  const std::array<uint8_t, 7> half_input = {0, 1, 2, 3, 8, 16, 255};
  std::array<float16_t, half_input.size()> half_actual{};
  std::array<float16_t, half_input.size()> half_expected{};
  for (size_t i = 0; i < half_input.size(); ++i) {
    half_expected[i] = static_cast<float16_t>(half_input[i] * 0.5F + 2.0F);
  }
  if (kleidicv_scale_u8_f16(
          half_input.data(), half_input.size(), half_actual.data(),
          sizeof(half_actual), half_input.size(), 1, 0.5, 2.0) !=
          KLEIDICV_OK ||
      !equal(half_actual, half_expected, "scale_u8_f16")) {
    return false;
  }

  const std::array<float, 7> float_input = {-4.0F, -1.25F, 0.0F, 0.5F,
                                             2.0F, 10.0F, 100.0F};
  std::array<float, float_input.size()> float_actual{};
  std::array<float, float_input.size()> float_expected{};
  for (size_t i = 0; i < float_input.size(); ++i) {
    float_expected[i] = std::fma(float_input[i], 1.125F, -3.5F);
  }
  return kleidicv_scale_f32(
             float_input.data(), sizeof(float_input), float_actual.data(),
             sizeof(float_actual), float_input.size(), 1, 1.125, -3.5) ==
             KLEIDICV_OK &&
         equal(float_actual, float_expected, "scale_f32");
}

bool test_morphology() {
  constexpr size_t kWidth = 19;
  constexpr size_t kHeight = 5;
  constexpr size_t kChannels = 3;
  constexpr size_t kElements = kWidth * kHeight * kChannels;
  std::array<uint8_t, kElements> input{};
  std::array<uint8_t, kElements> actual{};
  std::array<uint8_t, kElements> expected{};
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<uint8_t>(i * 37 + 11);
  }

  auto calculate_dilate = [&](const auto &source, auto &destination) {
    for (size_t y = 0; y < kHeight; ++y) {
      for (size_t x = 0; x < kWidth; ++x) {
        for (size_t c = 0; c < kChannels; ++c) {
          uint8_t value = 0;
          for (int ky = -1; ky <= 1; ++ky) {
            const size_t sy = static_cast<size_t>(std::max(
                0, std::min(static_cast<int>(kHeight) - 1,
                            static_cast<int>(y) + ky)));
            for (int kx = -1; kx <= 1; ++kx) {
              const size_t sx = static_cast<size_t>(std::max(
                  0, std::min(static_cast<int>(kWidth) - 1,
                              static_cast<int>(x) + kx)));
              value = std::max(
                  value, source[(sy * kWidth + sx) * kChannels + c]);
            }
          }
          destination[(y * kWidth + x) * kChannels + c] = value;
        }
      }
    }
  };
  calculate_dilate(input, expected);
  if (kleidicv_dilate_u8(
          input.data(), kWidth * kChannels, actual.data(), kWidth * kChannels,
          kWidth, kHeight, kChannels, 3, 3, 1, 1,
          KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, 1) != KLEIDICV_OK ||
      !equal(actual, expected, "dilate_u8")) {
    return false;
  }

  std::array<uint8_t, kElements> twice_expected{};
  calculate_dilate(expected, twice_expected);
  if (kleidicv_dilate_u8(
          input.data(), kWidth * kChannels, actual.data(), kWidth * kChannels,
          kWidth, kHeight, kChannels, 3, 3, 1, 1,
          KLEIDICV_BORDER_TYPE_REPLICATE, nullptr, 2) != KLEIDICV_OK ||
      !equal(actual, twice_expected, "dilate_u8_iterations")) {
    return false;
  }

  const std::array<uint8_t, kChannels> border = {17, 29, 43};
  expected.fill(0);
  for (size_t y = 0; y < kHeight; ++y) {
    for (size_t x = 0; x < kWidth; ++x) {
      for (size_t c = 0; c < kChannels; ++c) {
        uint8_t value = 255;
        for (size_t ky = 0; ky < 3; ++ky) {
          const int sy = static_cast<int>(y) + static_cast<int>(ky) - 2;
          for (size_t kx = 0; kx < 3; ++kx) {
            const int sx = static_cast<int>(x) + static_cast<int>(kx);
            const uint8_t sample =
                sy < 0 || sy >= static_cast<int>(kHeight) || sx < 0 ||
                        sx >= static_cast<int>(kWidth)
                    ? border[c]
                    : input[(static_cast<size_t>(sy) * kWidth +
                             static_cast<size_t>(sx)) *
                                kChannels +
                            c];
            value = std::min(value, sample);
          }
        }
        expected[(y * kWidth + x) * kChannels + c] = value;
      }
    }
  }
  return kleidicv_erode_u8(
             input.data(), kWidth * kChannels, actual.data(),
             kWidth * kChannels, kWidth, kHeight, kChannels, 3, 3, 0, 2,
             KLEIDICV_BORDER_TYPE_CONSTANT, border.data(), 1) == KLEIDICV_OK &&
         equal(actual, expected, "erode_u8");
}

bool test_sobel() {
  constexpr size_t kWidth = 19;
  constexpr size_t kHeight = 5;
  constexpr size_t kChannels = 3;
  constexpr size_t kElements = kWidth * kHeight * kChannels;
  std::array<uint8_t, kElements> input{};
  std::array<int16_t, kElements> horizontal{};
  std::array<int16_t, kElements> vertical{};
  std::array<int16_t, kElements> horizontal_expected{};
  std::array<int16_t, kElements> vertical_expected{};
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<uint8_t>(i * 29 + 7);
  }
  auto sample = [&](int y, int x, size_t c) {
    y = std::max(0, std::min(static_cast<int>(kHeight) - 1, y));
    x = std::max(0, std::min(static_cast<int>(kWidth) - 1, x));
    return static_cast<int>(
        input[(static_cast<size_t>(y) * kWidth + static_cast<size_t>(x)) *
                  kChannels +
              c]);
  };
  for (size_t y = 0; y < kHeight; ++y) {
    for (size_t x = 0; x < kWidth; ++x) {
      for (size_t c = 0; c < kChannels; ++c) {
        const int iy = static_cast<int>(y);
        const int ix = static_cast<int>(x);
        const size_t index = (y * kWidth + x) * kChannels + c;
        horizontal_expected[index] = static_cast<int16_t>(
            sample(iy - 1, ix + 1, c) + 2 * sample(iy, ix + 1, c) +
            sample(iy + 1, ix + 1, c) - sample(iy - 1, ix - 1, c) -
            2 * sample(iy, ix - 1, c) - sample(iy + 1, ix - 1, c));
        vertical_expected[index] = static_cast<int16_t>(
            sample(iy + 1, ix - 1, c) + 2 * sample(iy + 1, ix, c) +
            sample(iy + 1, ix + 1, c) - sample(iy - 1, ix - 1, c) -
            2 * sample(iy - 1, ix, c) - sample(iy - 1, ix + 1, c));
      }
    }
  }
  if (kleidicv_sobel_3x3_horizontal_s16_u8(
          input.data(), kWidth * kChannels, horizontal.data(),
          kWidth * kChannels * sizeof(int16_t), kWidth, kHeight, kChannels) !=
          KLEIDICV_OK ||
      !equal(horizontal, horizontal_expected, "sobel_horizontal")) {
    return false;
  }
  return kleidicv_sobel_3x3_vertical_s16_u8(
             input.data(), kWidth * kChannels, vertical.data(),
             kWidth * kChannels * sizeof(int16_t), kWidth, kHeight,
             kChannels) == KLEIDICV_OK &&
         equal(vertical, vertical_expected, "sobel_vertical");
}

bool test_scharr() {
  constexpr size_t kWidth = 19;
  constexpr size_t kHeight = 5;
  constexpr size_t kChannels = 3;
  constexpr size_t kOutputWidth = kWidth - 2;
  constexpr size_t kOutputHeight = kHeight - 2;
  constexpr size_t kOutputChannels = kChannels * 2;
  std::array<uint8_t, kWidth * kHeight * kChannels> input{};
  std::array<int16_t, kOutputWidth * kOutputHeight * kOutputChannels> actual{};
  std::array<int16_t, actual.size()> expected{};
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<uint8_t>(i * 31 + 5);
  }
  auto sample = [&](size_t y, size_t x, size_t c) {
    return static_cast<int>(input[(y * kWidth + x) * kChannels + c]);
  };
  for (size_t y = 0; y < kOutputHeight; ++y) {
    for (size_t x = 0; x < kOutputWidth; ++x) {
      for (size_t c = 0; c < kChannels; ++c) {
        const size_t index =
            (y * kOutputWidth + x) * kOutputChannels + 2 * c;
        expected[index] = static_cast<int16_t>(
            3 * (sample(y, x + 2, c) - sample(y, x, c) +
                 sample(y + 2, x + 2, c) - sample(y + 2, x, c)) +
            10 * (sample(y + 1, x + 2, c) - sample(y + 1, x, c)));
        expected[index + 1] = static_cast<int16_t>(
            3 * (sample(y + 2, x, c) - sample(y, x, c) +
                 sample(y + 2, x + 2, c) - sample(y, x + 2, c)) +
            10 * (sample(y + 2, x + 1, c) - sample(y, x + 1, c)));
      }
    }
  }
  return kleidicv_scharr_interleaved_s16_u8(
             input.data(), kWidth * kChannels, kWidth, kHeight, kChannels,
             actual.data(), kOutputWidth * kOutputChannels * sizeof(int16_t)) ==
             KLEIDICV_OK &&
         equal(actual, expected, "scharr_interleaved");
}

bool test_resize_to_quarter() {
  constexpr size_t kSrcWidth = 38;
  constexpr size_t kSrcHeight = 10;
  constexpr size_t kSrcStride = 43;
  constexpr size_t kDstWidth = kSrcWidth / 2;
  constexpr size_t kDstHeight = kSrcHeight / 2;
  constexpr size_t kDstStride = 23;
  std::array<uint8_t, kSrcStride * kSrcHeight> input{};
  std::array<uint8_t, kDstStride * kDstHeight> actual{};
  std::array<uint8_t, kDstStride * kDstHeight> expected{};
  for (size_t y = 0; y < kSrcHeight; ++y) {
    for (size_t x = 0; x < kSrcWidth; ++x) {
      input[y * kSrcStride + x] = static_cast<uint8_t>(y * 41 + x * 23 + 3);
    }
  }
  for (size_t y = 0; y < kDstHeight; ++y) {
    for (size_t x = 0; x < kDstWidth; ++x) {
      const size_t source = 2 * y * kSrcStride + 2 * x;
      const uint16_t sum = static_cast<uint16_t>(input[source]) +
                           input[source + 1] + input[source + kSrcStride] +
                           input[source + kSrcStride + 1];
      expected[y * kDstStride + x] = static_cast<uint8_t>((sum + 2) >> 2);
    }
  }
  if (kleidicv_resize_linear_u8(
             input.data(), kSrcStride, kSrcWidth, kSrcHeight, actual.data(),
             kDstStride, kDstWidth, kDstHeight, 1) != KLEIDICV_OK ||
      !equal(actual, expected, "resize_to_quarter")) {
    return false;
  }

  const std::array<uint8_t, 6> upscale_input = {0, 40, 100, 160, 220, 255};
  std::array<uint8_t, 24> upscale_actual{};
  const std::array<uint8_t, 24> upscale_expected = {
      0,   10,  30,  55,  85,  100, 40,  51,  74,  98,  125, 139,
      120, 134, 161, 185, 206, 216, 160, 175, 205, 229, 246, 255};
  if (kleidicv_resize_linear_u8(upscale_input.data(), 3, 3, 2,
                                upscale_actual.data(), 6, 6, 4, 1) !=
          KLEIDICV_OK ||
      !equal(upscale_actual, upscale_expected, "resize_upscale_2x")) {
    return false;
  }

  constexpr size_t kDownSrcWidth = 11;
  constexpr size_t kDownSrcHeight = 7;
  constexpr size_t kDownDstWidth = 5;
  constexpr size_t kDownDstHeight = 4;
  constexpr size_t kChannels = 3;
  std::array<uint8_t, kDownSrcWidth * kDownSrcHeight * kChannels> down_input{};
  std::array<uint8_t, kDownDstWidth * kDownDstHeight * kChannels> down_actual{};
  for (size_t i = 0; i < down_input.size(); ++i) {
    down_input[i] = static_cast<uint8_t>(i * 17 + 9);
  }
  if (kleidicv_resize_linear_u8(
          down_input.data(), kDownSrcWidth * kChannels, kDownSrcWidth,
          kDownSrcHeight, down_actual.data(), kDownDstWidth * kChannels,
          kDownDstWidth, kDownDstHeight, kChannels) != KLEIDICV_OK) {
    return false;
  }
  const double inverse_x =
      static_cast<double>(kDownSrcWidth) / kDownDstWidth;
  const double inverse_y =
      static_cast<double>(kDownSrcHeight) / kDownDstHeight;
  for (size_t y = 0; y < kDownDstHeight; ++y) {
    const double sy = (static_cast<double>(y) + 0.5) * inverse_y - 0.5;
    const size_t y0 = static_cast<size_t>(sy);
    const double fy = sy - static_cast<double>(y0);
    for (size_t x = 0; x < kDownDstWidth; ++x) {
      const double sx = (static_cast<double>(x) + 0.5) * inverse_x - 0.5;
      const size_t x0 = static_cast<size_t>(sx);
      const double fx = sx - std::floor(sx);
      for (size_t c = 0; c < kChannels; ++c) {
        const size_t top = (y0 * kDownSrcWidth + x0) * kChannels + c;
        const size_t bottom = top + kDownSrcWidth * kChannels;
        const double value =
            (1.0 - fy) * ((1.0 - fx) * down_input[top] +
                          fx * down_input[top + kChannels]) +
            fy * ((1.0 - fx) * down_input[bottom] +
                  fx * down_input[bottom + kChannels]);
        const int expected_value = std::lroundf(static_cast<float>(value));
        const int actual_value =
            down_actual[(y * kDownDstWidth + x) * kChannels + c];
        if (std::abs(actual_value - expected_value) > 2) {
          std::fprintf(stderr, "resize_downscale failed at %zu/%zu/%zu\n", y,
                       x, c);
          return false;
        }
      }
    }
  }
  return true;
}

}  // namespace

int main() {
  if (!test_saturating_arithmetic() || !test_u8_operations() ||
      !test_float_range_and_stride() || !test_add_abs_threshold() ||
      !test_statistics() || !test_channel_conversions() ||
      !test_split_merge() || !test_float_conversions() ||
      !test_rotate_transpose() || !test_saturating_multiply() ||
      !test_scale() || !test_morphology() || !test_sobel() ||
      !test_scharr() || !test_resize_to_quarter()) {
    return 1;
  }
  std::puts("KleidiCV RVV smoke tests passed");
  return 0;
}
