// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: 2026 P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "kleidicv/kleidicv.h"

int main() {
  float float_src[4] = {0.4F, 1.6F, 300.0F, -1.0F};
  uint8_t u8_dst[4]{};
  assert(kleidicv_f32_to_u8(float_src, sizeof(float_src), u8_dst,
                            sizeof(u8_dst), 4, 1) == KLEIDICV_OK);
  assert(u8_dst[0] == 0 && u8_dst[1] == 2 && u8_dst[2] == 255 &&
         u8_dst[3] == 0);

  const float conversion_wide[17] = {
      -200.0F, -127.6F, -127.4F, -1.6F, -0.4F, 0.0F, 0.6F, 1.4F, 1.6F,
      127.4F, 127.6F, 200.0F, 0.4F, 2.6F, 254.4F, 255.6F, 300.0F};
  int8_t signed_conversion_wide[17]{};
  uint8_t unsigned_conversion_wide[17]{};
  assert(kleidicv_f32_to_s8(
             conversion_wide, sizeof(conversion_wide), signed_conversion_wide,
             sizeof(signed_conversion_wide), 17, 1) == KLEIDICV_OK);
  assert(kleidicv_f32_to_u8(
             conversion_wide, sizeof(conversion_wide), unsigned_conversion_wide,
             sizeof(unsigned_conversion_wide), 17, 1) == KLEIDICV_OK);
  const int8_t expected_signed[17] = {
      -128, -128, -127, -2, 0, 0, 1, 1, 2, 127, 127, 127, 0, 3, 127, 127,
      127};
  const uint8_t expected_unsigned[17] = {
      0, 0, 0, 0, 0, 0, 1, 1, 2, 127, 128, 200, 0, 3, 254, 255, 255};
  for (size_t i = 0; i != 17; ++i) {
    assert(signed_conversion_wide[i] == expected_signed[i]);
    assert(unsigned_conversion_wide[i] == expected_unsigned[i]);
  }

  float float_dst[4]{};
  assert(kleidicv_u8_to_f32(u8_dst, sizeof(u8_dst), float_dst,
                            sizeof(float_dst), 4, 1) == KLEIDICV_OK);
  assert(float_dst[1] == 2.0F && float_dst[2] == 255.0F);

  uint8_t gray[2] = {5, 9};
  uint8_t rgb[6]{};
  uint8_t rgba[8]{};
  assert(kleidicv_gray_to_rgb_u8(gray, 2, rgb, 6, 2, 1) == KLEIDICV_OK);
  assert(kleidicv_gray_to_rgba_u8(gray, 2, rgba, 8, 2, 1) == KLEIDICV_OK);
  assert(rgb[0] == 5 && rgb[1] == 5 && rgb[2] == 5 && rgb[3] == 9 &&
         rgba[3] == 255 && rgba[7] == 255);

  uint8_t source_rgb[6] = {1, 2, 3, 4, 5, 6};
  uint8_t bgr[6]{};
  uint8_t bgra[8]{};
  uint8_t rgba_out[8]{};
  assert(kleidicv_rgb_to_bgr_u8(source_rgb, 6, bgr, 6, 2, 1) == KLEIDICV_OK);
  assert(kleidicv_rgb_to_bgra_u8(source_rgb, 6, bgra, 8, 2, 1) ==
         KLEIDICV_OK);
  assert(kleidicv_rgb_to_rgba_u8(source_rgb, 6, rgba_out, 8, 2, 1) ==
         KLEIDICV_OK);
  assert(bgr[0] == 3 && bgr[1] == 2 && bgr[2] == 1 && bgra[3] == 255 &&
         rgba_out[0] == 1 && rgba_out[3] == 255);

  uint8_t planes0[2]{};
  uint8_t planes1[2]{};
  uint8_t planes2[2]{};
  void *planes[3] = {planes0, planes1, planes2};
  size_t plane_strides[3] = {2, 2, 2};
  assert(kleidicv_split(source_rgb, 6, planes, plane_strides, 2, 1, 3,
                        sizeof(uint8_t)) == KLEIDICV_OK);
  assert(planes0[0] == 1 && planes0[1] == 4 && planes1[0] == 2 &&
         planes1[1] == 5 && planes2[0] == 3 && planes2[1] == 6);

  const void *const_planes[3] = {planes0, planes1, planes2};
  uint8_t merged[6]{};
  assert(kleidicv_merge(const_planes, plane_strides, merged, 6, 2, 1, 3,
                        sizeof(uint8_t)) == KLEIDICV_OK);
  for (size_t i = 0; i != 6; ++i) {
    assert(merged[i] == source_rgb[i]);
  }

  uint16_t source_u16[6] = {100, 200, 300, 400, 500, 600};
  uint16_t plane_u16_0[3]{};
  uint16_t plane_u16_1[3]{};
  void *planes_u16[2] = {plane_u16_0, plane_u16_1};
  size_t plane_u16_strides[2] = {sizeof(plane_u16_0), sizeof(plane_u16_1)};
  assert(kleidicv_split(source_u16, sizeof(source_u16), planes_u16,
                        plane_u16_strides, 3, 1, 2, sizeof(uint16_t)) ==
         KLEIDICV_OK);
  assert(plane_u16_0[0] == 100 && plane_u16_0[1] == 300 &&
         plane_u16_0[2] == 500 && plane_u16_1[0] == 200 &&
         plane_u16_1[1] == 400 && plane_u16_1[2] == 600);
  const void *const_planes_u16[2] = {plane_u16_0, plane_u16_1};
  uint16_t merged_u16[6]{};
  assert(kleidicv_merge(const_planes_u16, plane_u16_strides, merged_u16,
                        sizeof(merged_u16), 3, 1, 2, sizeof(uint16_t)) ==
         KLEIDICV_OK);
  for (size_t i = 0; i != 6; ++i) {
    assert(merged_u16[i] == source_u16[i]);
  }

  int8_t signed_src[2] = {-3, 4};
  float signed_dst[2]{};
  assert(kleidicv_s8_to_f32(signed_src, sizeof(signed_src), signed_dst,
                            sizeof(signed_dst), 2, 1) == KLEIDICV_OK);
  assert(signed_dst[0] == -3.0F && signed_dst[1] == 4.0F);

  int8_t signed_wide_src[17]{};
  uint8_t unsigned_wide_src[17]{};
  float signed_wide_dst[17]{};
  float unsigned_wide_dst[17]{};
  for (size_t i = 0; i != 17; ++i) {
    signed_wide_src[i] = static_cast<int8_t>(static_cast<int>(i) - 8);
    unsigned_wide_src[i] = static_cast<uint8_t>(i * 13);
  }
  assert(kleidicv_s8_to_f32(signed_wide_src, sizeof(signed_wide_src),
                            signed_wide_dst, sizeof(signed_wide_dst), 17,
                            1) == KLEIDICV_OK);
  assert(kleidicv_u8_to_f32(unsigned_wide_src, sizeof(unsigned_wide_src),
                            unsigned_wide_dst, sizeof(unsigned_wide_dst), 17,
                            1) == KLEIDICV_OK);
  for (size_t i = 0; i != 17; ++i) {
    assert(signed_wide_dst[i] == static_cast<float>(signed_wide_src[i]));
    assert(unsigned_wide_dst[i] ==
           static_cast<float>(unsigned_wide_src[i]));
  }
  assert(std::isfinite(float_dst[0]));
  return 0;
}
