// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: 2026 P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "kleidicv/kleidicv.h"

int main() {
  uint8_t a[4] = {0, 10, 200, 255};
  uint8_t b[4] = {1, 20, 100, 1};
  uint8_t dst[4]{};

  assert(kleidicv_saturating_sub_u8(a, 4, b, 4, dst, 4, 4, 1) ==
         KLEIDICV_OK);
  assert(dst[0] == 0 && dst[1] == 0 && dst[2] == 100 && dst[3] == 254);

  assert(kleidicv_bitwise_and(a, 4, b, 4, dst, 4, 4, 1) == KLEIDICV_OK);
  assert(dst[0] == 0 && dst[1] == 0 && dst[2] == 64 && dst[3] == 1);

  int16_t signed_sub_a[4] = {-32768, 32767, 100, -100};
  int16_t signed_sub_b[4] = {1, -1, -200, 200};
  int16_t signed_sub_dst[4]{};
  assert(kleidicv_saturating_sub_s16(
             signed_sub_a, sizeof(signed_sub_a), signed_sub_b,
             sizeof(signed_sub_b), signed_sub_dst, sizeof(signed_sub_dst), 4,
             1) == KLEIDICV_OK);
  assert(signed_sub_dst[0] == -32768 && signed_sub_dst[1] == 32767 &&
         signed_sub_dst[2] == 300 && signed_sub_dst[3] == -300);

  uint16_t unsigned_sub_a[4] = {0, 65535, 400, 10};
  uint16_t unsigned_sub_b[4] = {1, 1, 200, 20};
  uint16_t unsigned_sub_dst[4]{};
  assert(kleidicv_saturating_sub_u16(
             unsigned_sub_a, sizeof(unsigned_sub_a), unsigned_sub_b,
             sizeof(unsigned_sub_b), unsigned_sub_dst, sizeof(unsigned_sub_dst),
             4, 1) == KLEIDICV_OK);
  assert(unsigned_sub_dst[0] == 0 && unsigned_sub_dst[1] == 65534 &&
         unsigned_sub_dst[2] == 200 && unsigned_sub_dst[3] == 0);

  assert(kleidicv_saturating_absdiff_u8(a, 4, b, 4, dst, 4, 4, 1) ==
         KLEIDICV_OK);
  assert(dst[0] == 1 && dst[1] == 10 && dst[2] == 100 && dst[3] == 254);

  constexpr size_t kTailWidth = 17;
  constexpr size_t kPaddedWidth = kTailWidth + 1;
  const auto assert_prefix = [](const auto *actual, const auto *expected,
                                size_t length) {
    for (size_t i = 0; i != length; ++i) {
      assert(actual[i] == expected[i]);
    }
  };

  const uint16_t absdiff_u16_a[kPaddedWidth] = {
      0, 65535, 0, 100, 7, 40000, 123, 1, 500, 600, 0, 32768, 42, 65535,
      5, 9, 1};
  const uint16_t absdiff_u16_b[kPaddedWidth] = {
      65535, 0, 100, 0, 7, 1, 456, 2, 1000, 0, 0, 1000, 42, 0, 9, 4,
      65535};
  const uint16_t absdiff_u16_expected[kTailWidth] = {
      65535, 65535, 100, 100, 0, 39999, 333, 1, 500, 600, 0, 31768, 0,
      65535, 4, 5, 65534};
  uint16_t absdiff_u16_dst[kPaddedWidth]{};
  absdiff_u16_dst[kTailWidth] = 0xA55A;
  assert(kleidicv_saturating_absdiff_u16(
             absdiff_u16_a, sizeof(absdiff_u16_a), absdiff_u16_b,
             sizeof(absdiff_u16_b), absdiff_u16_dst, sizeof(absdiff_u16_dst),
             kTailWidth, 1) == KLEIDICV_OK);
  assert_prefix(absdiff_u16_dst, absdiff_u16_expected, kTailWidth);
  assert(absdiff_u16_dst[kTailWidth] == 0xA55A);

  const int8_t absdiff_s8_a[kPaddedWidth] = {
      -128, 127, -100, 100, -5, 5, -64, 64, 0, -1, 1, -127, 126, -30,
      30, -8, 8};
  const int8_t absdiff_s8_b[kPaddedWidth] = {
      1, -1, 27, -27, 5, -5, 64, -64, 0, 1, -1, 1, -126, 30, -30, -8,
      7};
  const int8_t absdiff_s8_expected[kTailWidth] = {
      127, 127, 127, 127, 10, 10, 127, 127, 0, 2, 2, 127, 127, 60, 60,
      0, 1};
  int8_t absdiff_s8_dst[kPaddedWidth]{};
  absdiff_s8_dst[kTailWidth] = 0x5A;
  assert(kleidicv_saturating_absdiff_s8(
             absdiff_s8_a, sizeof(absdiff_s8_a), absdiff_s8_b,
             sizeof(absdiff_s8_b), absdiff_s8_dst, sizeof(absdiff_s8_dst),
             kTailWidth, 1) == KLEIDICV_OK);
  assert_prefix(absdiff_s8_dst, absdiff_s8_expected, kTailWidth);
  assert(absdiff_s8_dst[kTailWidth] == 0x5A);

  const int16_t absdiff_s16_a[kPaddedWidth] = {
      std::numeric_limits<int16_t>::lowest(),
      std::numeric_limits<int16_t>::max(), -100, 100, -1, 1, 0, 30000,
      -30000, 32767, -32768, 42, -42, 7000, -7000, 5, -5};
  const int16_t absdiff_s16_b[kPaddedWidth] = {
      1, -1, 200, -200, 1, -1, 0, -30000, 30000, -1, 1, -42, 42, -7000,
      7000, -5, 5};
  const int16_t absdiff_s16_expected[kTailWidth] = {
      std::numeric_limits<int16_t>::max(),
      std::numeric_limits<int16_t>::max(), 300, 300, 2, 2, 0,
      std::numeric_limits<int16_t>::max(),
      std::numeric_limits<int16_t>::max(),
      std::numeric_limits<int16_t>::max(),
      std::numeric_limits<int16_t>::max(), 84, 84, 14000, 14000, 10, 10};
  int16_t absdiff_s16_dst[kPaddedWidth]{};
  absdiff_s16_dst[kTailWidth] = -1234;
  assert(kleidicv_saturating_absdiff_s16(
             absdiff_s16_a, sizeof(absdiff_s16_a), absdiff_s16_b,
             sizeof(absdiff_s16_b), absdiff_s16_dst, sizeof(absdiff_s16_dst),
             kTailWidth, 1) == KLEIDICV_OK);
  assert_prefix(absdiff_s16_dst, absdiff_s16_expected, kTailWidth);
  assert(absdiff_s16_dst[kTailWidth] == -1234);

  const int32_t absdiff_s32_a[kPaddedWidth] = {
      std::numeric_limits<int32_t>::lowest(),
      std::numeric_limits<int32_t>::max(), -100, 100, -1, 1, 0, 123456,
      -123456, std::numeric_limits<int32_t>::max(),
      std::numeric_limits<int32_t>::lowest(), 42, -42, 70000, -70000, 5,
      -5};
  const int32_t absdiff_s32_b[kPaddedWidth] = {
      1, -1, 200, -200, 1, -1, 0, -123456, 123456,
      std::numeric_limits<int32_t>::lowest(),
      std::numeric_limits<int32_t>::max(), -42, 42, -70000, 70000, -5, 5};
  const int32_t absdiff_s32_expected[kTailWidth] = {
      std::numeric_limits<int32_t>::max(),
      std::numeric_limits<int32_t>::max(), 300, 300, 2, 2, 0, 246912, 246912,
      std::numeric_limits<int32_t>::max(),
      std::numeric_limits<int32_t>::max(), 84, 84, 140000, 140000, 10, 10};
  int32_t absdiff_s32_dst[kPaddedWidth]{};
  absdiff_s32_dst[kTailWidth] = -123456789;
  assert(kleidicv_saturating_absdiff_s32(
             absdiff_s32_a, sizeof(absdiff_s32_a), absdiff_s32_b,
             sizeof(absdiff_s32_b), absdiff_s32_dst, sizeof(absdiff_s32_dst),
             kTailWidth, 1) == KLEIDICV_OK);
  assert_prefix(absdiff_s32_dst, absdiff_s32_expected, kTailWidth);
  assert(absdiff_s32_dst[kTailWidth] == -123456789);

  assert(kleidicv_compare_equal_u8(a, 4, b, 4, dst, 4, 4, 1) ==
         KLEIDICV_OK);
  assert(dst[0] == 0 && dst[1] == 0 && dst[2] == 0 && dst[3] == 0);
  assert(kleidicv_compare_greater_u8(a, 4, b, 4, dst, 4, 4, 1) ==
         KLEIDICV_OK);
  assert(dst[0] == 0 && dst[1] == 0 && dst[2] == 255 && dst[3] == 255);

  assert(kleidicv_threshold_binary_u8(a, 4, dst, 4, 4, 1, 100, 7) ==
         KLEIDICV_OK);
  assert(dst[0] == 0 && dst[1] == 0 && dst[2] == 7 && dst[3] == 7);

  assert(kleidicv_in_range_u8(a, 4, dst, 4, 4, 1, 10, 200) == KLEIDICV_OK);
  assert(dst[0] == 0 && dst[1] == 255 && dst[2] == 255 && dst[3] == 0);

  float range_src[17]{};
  uint8_t range_dst[17]{};
  for (size_t i = 0; i != 17; ++i) {
    range_src[i] = static_cast<float>(static_cast<int>(i) - 8) * 0.5F;
  }
  assert(kleidicv_in_range_f32(range_src, sizeof(range_src), range_dst,
                               sizeof(range_dst), 17, 1, -2.0F, 2.0F) ==
         KLEIDICV_OK);
  for (size_t i = 0; i != 17; ++i) {
    const bool expected = range_src[i] >= -2.0F && range_src[i] <= 2.0F;
    assert(range_dst[i] == (expected ? 255 : 0));
  }

  assert(kleidicv_saturating_multiply_u8(a, 4, b, 4, dst, 4, 4, 1, 1.0) ==
         KLEIDICV_OK);
  assert(dst[0] == 0 && dst[1] == 200 && dst[2] == 255 && dst[3] == 255);

  int16_t signed_a[2] = {-32768, 100};
  int16_t signed_b[2] = {-1, 100};
  int16_t signed_dst[2]{};
  assert(kleidicv_saturating_add_abs_with_threshold_s16(
             signed_a, sizeof(signed_a), signed_b, sizeof(signed_b),
             signed_dst, sizeof(signed_dst), 2, 1, 10) == KLEIDICV_OK);
  assert(signed_dst[0] == 32767 && signed_dst[1] == 200);

  const int16_t threshold_a[kPaddedWidth] = {
      std::numeric_limits<int16_t>::lowest(), -5, 100, -100, 0, 5, -5, 30000,
      -32767, 32767, 10, -10, 1, -1, 123, -123,
      std::numeric_limits<int16_t>::lowest()};
  const int16_t threshold_b[kPaddedWidth] = {
      -1, -5, 100, -100, 0, 5, -5, 30000, 1, -1, 0, 0, 9, -9, -123, 123,
      -1};
  const int16_t threshold_expected[kTailWidth] = {
      std::numeric_limits<int16_t>::max(), 0, 200, 200, 0, 0, 0,
      std::numeric_limits<int16_t>::max(),
      std::numeric_limits<int16_t>::max(),
      std::numeric_limits<int16_t>::max(), 0, 0, 0, 0, 246, 246,
      std::numeric_limits<int16_t>::max()};
  int16_t threshold_dst[kPaddedWidth]{};
  threshold_dst[kTailWidth] = -2345;
  assert(kleidicv_saturating_add_abs_with_threshold_s16(
             threshold_a, sizeof(threshold_a), threshold_b, sizeof(threshold_b),
             threshold_dst, sizeof(threshold_dst), kTailWidth, 1, 10) ==
         KLEIDICV_OK);
  assert_prefix(threshold_dst, threshold_expected, kTailWidth);
  assert(threshold_dst[kTailWidth] == -2345);

  uint8_t scale_src[2] = {2, 200};
  uint8_t scale_dst[2]{};
  assert(kleidicv_scale_u8(scale_src, 2, scale_dst, 2, 2, 1, 2.0, 1.0) ==
         KLEIDICV_OK);
  assert(scale_dst[0] == 5 && scale_dst[1] == 255);

  float exp_src[2] = {0.0F, 1.0F};
  float exp_dst[2]{};
  assert(kleidicv_exp_f32(exp_src, sizeof(exp_src), exp_dst, sizeof(exp_dst),
                          2, 1) == KLEIDICV_OK);
  assert(std::abs(exp_dst[0] - 1.0F) < 1e-6F);
  assert(std::abs(exp_dst[1] - std::exp(1.0F)) < 1e-6F);

  return 0;
}
