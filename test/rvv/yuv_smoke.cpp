// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: 2026 P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <cassert>
#include <cstdint>

#include "kleidicv/kleidicv.h"

namespace {

void check_rgb_close(const uint8_t *expected, const uint8_t *actual,
                     size_t count) {
  for (size_t i = 0; i < count; ++i) {
    assert(actual[i] >= expected[i] - 3 && actual[i] <= expected[i] + 3);
  }
}

}  // namespace

int main() {
  uint8_t rgb[4 * 4 * 3]{};
  const uint8_t colors[4][3] = {{32, 64, 96}, {128, 64, 32},
                                {16, 200, 80}, {220, 100, 40}};
  for (size_t y = 0; y != 4; ++y) {
    for (size_t x = 0; x != 4; ++x) {
      const auto *color = colors[(y / 2) * 2 + x / 2];
      const size_t index = (y * 4 + x) * 3;
      rgb[index] = color[0];
      rgb[index + 1] = color[1];
      rgb[index + 2] = color[2];
    }
  }

  uint8_t yuv444[4 * 4 * 3]{};
  uint8_t rgb444[4 * 4 * 3]{};
  assert(kleidicv_rgb_to_yuv_u8(rgb, 12, yuv444, 12, 4, 4,
                                KLEIDICV_RGB_TO_YUV444) ==
         KLEIDICV_OK);
  assert(kleidicv_yuv_to_rgb_u8(yuv444, 12, rgb444, 12, 4, 4,
                                KLEIDICV_YUV444_TO_RGB) ==
         KLEIDICV_OK);
  check_rgb_close(rgb, rgb444, sizeof(rgb));

  uint8_t yuv420p[24]{};
  uint8_t rgb420p[4 * 4 * 3]{};
  assert(kleidicv_rgb_to_yuv_u8(rgb, 12, yuv420p, 4, 4, 4,
                                KLEIDICV_RGB_TO_IYUV) == KLEIDICV_OK);
  assert(kleidicv_yuv_to_rgb_u8(yuv420p, 4, rgb420p, 12, 4, 4,
                                KLEIDICV_IYUV_TO_RGB) == KLEIDICV_OK);
  check_rgb_close(rgb, rgb420p, sizeof(rgb));

  uint8_t y_plane[16]{};
  uint8_t uv_plane[8]{};
  uint8_t rgb420sp[4 * 4 * 3]{};
  assert(kleidicv_rgb_to_yuv_semiplanar_u8(
             rgb, 12, y_plane, 4, uv_plane, 4, 4, 4,
             KLEIDICV_RGB_TO_NV12) == KLEIDICV_OK);
  assert(kleidicv_yuv_semiplanar_to_rgb_u8(
             y_plane, 4, uv_plane, 4, rgb420sp, 12, 4, 4,
             KLEIDICV_NV12_TO_RGB) == KLEIDICV_OK);
  check_rgb_close(rgb, rgb420sp, sizeof(rgb));

  constexpr size_t odd_width = 5;
  constexpr size_t odd_height = 3;
  constexpr size_t odd_rgb_stride = odd_width * 3 + 2;
  constexpr size_t odd_yuv_stride = 8;
  constexpr size_t odd_dst_stride = odd_width * 3 + 4;
  uint8_t odd_rgb[odd_rgb_stride * odd_height]{};
  const uint8_t odd_colors[6][3] = {
      {12, 34, 56},   {78, 90, 102},  {124, 136, 148},
      {160, 172, 184}, {196, 208, 220}, {232, 44, 88},
  };
  for (size_t y = 0; y != odd_height; ++y) {
    for (size_t x = 0; x != odd_width; ++x) {
      const auto *color = odd_colors[(y / 2) * 3 + x / 2];
      auto *pixel = odd_rgb + y * odd_rgb_stride + x * 3;
      pixel[0] = color[0];
      pixel[1] = color[1];
      pixel[2] = color[2];
    }
  }

  uint8_t odd_i420[odd_yuv_stride * 5]{};
  uint8_t odd_i420_rgb[odd_dst_stride * odd_height]{};
  assert(kleidicv_rgb_to_yuv_u8(
             odd_rgb, odd_rgb_stride, odd_i420, odd_yuv_stride, odd_width,
             odd_height, KLEIDICV_RGB_TO_IYUV) == KLEIDICV_OK);
  assert(kleidicv_yuv_to_rgb_u8(
             odd_i420, odd_yuv_stride, odd_i420_rgb, odd_dst_stride, odd_width,
             odd_height, KLEIDICV_IYUV_TO_RGB) == KLEIDICV_OK);
  for (size_t y = 0; y != odd_height; ++y) {
    check_rgb_close(odd_rgb + y * odd_rgb_stride,
                    odd_i420_rgb + y * odd_dst_stride, odd_width * 3);
  }

  uint8_t odd_yv12[odd_yuv_stride * 5]{};
  uint8_t odd_yv12_rgb[odd_dst_stride * odd_height]{};
  assert(kleidicv_rgb_to_yuv_u8(
             odd_rgb, odd_rgb_stride, odd_yv12, odd_yuv_stride, odd_width,
             odd_height, KLEIDICV_RGB_TO_YV12) == KLEIDICV_OK);
  assert(kleidicv_yuv_to_rgb_u8(
             odd_yv12, odd_yuv_stride, odd_yv12_rgb, odd_dst_stride, odd_width,
             odd_height, KLEIDICV_YV12_TO_RGB) == KLEIDICV_OK);
  for (size_t y = 0; y != odd_height; ++y) {
    check_rgb_close(odd_rgb + y * odd_rgb_stride,
                    odd_yv12_rgb + y * odd_dst_stride, odd_width * 3);
  }

  uint8_t odd_y[odd_yuv_stride * odd_height]{};
  uint8_t odd_nv12[odd_yuv_stride * 2]{};
  uint8_t odd_nv12_rgb[odd_dst_stride * odd_height]{};
  assert(kleidicv_rgb_to_yuv_semiplanar_u8(
             odd_rgb, odd_rgb_stride, odd_y, odd_yuv_stride, odd_nv12,
             odd_yuv_stride, odd_width, odd_height,
             KLEIDICV_RGB_TO_NV12) == KLEIDICV_OK);
  assert(kleidicv_yuv_semiplanar_to_rgb_u8(
             odd_y, odd_yuv_stride, odd_nv12, odd_yuv_stride, odd_nv12_rgb,
             odd_dst_stride, odd_width, odd_height,
             KLEIDICV_NV12_TO_RGB) == KLEIDICV_OK);
  for (size_t y = 0; y != odd_height; ++y) {
    check_rgb_close(odd_rgb + y * odd_rgb_stride,
                    odd_nv12_rgb + y * odd_dst_stride, odd_width * 3);
  }

  uint8_t odd_nv21[odd_yuv_stride * 2]{};
  uint8_t odd_nv21_rgb[odd_dst_stride * odd_height]{};
  assert(kleidicv_rgb_to_yuv_semiplanar_u8(
             odd_rgb, odd_rgb_stride, odd_y, odd_yuv_stride, odd_nv21,
             odd_yuv_stride, odd_width, odd_height,
             KLEIDICV_RGB_TO_NV21) == KLEIDICV_OK);
  assert(kleidicv_yuv_semiplanar_to_rgb_u8(
             odd_y, odd_yuv_stride, odd_nv21, odd_yuv_stride, odd_nv21_rgb,
             odd_dst_stride, odd_width, odd_height,
             KLEIDICV_NV21_TO_RGB) == KLEIDICV_OK);
  for (size_t y = 0; y != odd_height; ++y) {
    check_rgb_close(odd_rgb + y * odd_rgb_stride,
                    odd_nv21_rgb + y * odd_dst_stride, odd_width * 3);
  }

  uint8_t black_rgb[6]{};
  uint8_t black_i420[4]{};
  uint8_t black_i420_rgb[3]{};
  assert(kleidicv_rgb_to_yuv_u8(black_rgb, 3, black_i420, 2, 1, 1,
                                KLEIDICV_RGB_TO_IYUV) == KLEIDICV_OK);
  assert(black_i420[0] == 16 && black_i420[2] == 128 &&
         black_i420[3] == 128);
  assert(kleidicv_yuv_to_rgb_u8(black_i420, 2, black_i420_rgb, 3, 1, 1,
                                KLEIDICV_IYUV_TO_RGB) == KLEIDICV_OK);
  assert(black_i420_rgb[0] == 0 && black_i420_rgb[1] == 0 &&
         black_i420_rgb[2] == 0);

  uint8_t black_yuyv[4]{};
  uint8_t black_yuyv_rgb[6]{};
  assert(kleidicv_rgb_to_yuv_u8(black_rgb, 6, black_yuyv, 4, 2, 1,
                                KLEIDICV_RGB_TO_YUYV) == KLEIDICV_OK);
  assert(black_yuyv[0] == 16 && black_yuyv[1] == 128 &&
         black_yuyv[2] == 16 && black_yuyv[3] == 128);
  assert(kleidicv_yuv_to_rgb_u8(black_yuyv, 4, black_yuyv_rgb, 6, 2, 1,
                                KLEIDICV_YUYV_TO_RGB) == KLEIDICV_OK);
  for (const auto value : black_yuyv_rgb) {
    assert(value == 0);
  }

  uint8_t yuv422[16]{};
  uint8_t rgb422[4 * 4 * 3]{};
  assert(kleidicv_rgb_to_yuv_u8(rgb, 12, yuv422, 8, 4, 4,
                                KLEIDICV_RGB_TO_YUYV) == KLEIDICV_OK);
  assert(kleidicv_yuv_to_rgb_u8(yuv422, 8, rgb422, 12, 4, 4,
                                KLEIDICV_YUYV_TO_RGB) == KLEIDICV_OK);
  check_rgb_close(rgb, rgb422, sizeof(rgb));

  constexpr size_t padded_width = 18;
  constexpr size_t padded_height = 3;
  constexpr size_t padded_rgb_stride = padded_width * 3 + 5;
  constexpr size_t padded_yuv_stride = padded_width * 2 + 3;
  constexpr size_t padded_dst_stride = padded_width * 3 + 7;
  uint8_t padded_rgb[padded_rgb_stride * padded_height]{};
  const uint8_t padded_colors[9][3] = {
      {32, 64, 96},   {128, 64, 32},  {16, 200, 80}, {220, 100, 40},
      {48, 144, 192}, {176, 48, 112}, {80, 176, 48}, {208, 80, 160},
      {96, 112, 208},
  };
  for (size_t y = 0; y != padded_height; ++y) {
    for (size_t x = 0; x != padded_width; ++x) {
      const auto *color = padded_colors[(y * (padded_width / 2) + x / 2) %
                                         9];
      auto *pixel = padded_rgb + y * padded_rgb_stride + x * 3;
      pixel[0] = color[0];
      pixel[1] = color[1];
      pixel[2] = color[2];
    }
  }
  uint8_t padded_yuv[padded_yuv_stride * padded_height]{};
  uint8_t padded_rgb_roundtrip[padded_dst_stride * padded_height]{};
  assert(kleidicv_rgb_to_yuv_u8(
             padded_rgb, padded_rgb_stride, padded_yuv, padded_yuv_stride,
             padded_width, padded_height, KLEIDICV_RGB_TO_YUYV) == KLEIDICV_OK);
  assert(kleidicv_yuv_to_rgb_u8(padded_yuv, padded_yuv_stride,
                                padded_rgb_roundtrip, padded_dst_stride,
                                padded_width, padded_height,
                                KLEIDICV_YUYV_TO_RGB) == KLEIDICV_OK);
  for (size_t y = 0; y != padded_height; ++y) {
    check_rgb_close(padded_rgb + y * padded_rgb_stride,
                    padded_rgb_roundtrip + y * padded_dst_stride,
                    padded_width * 3);
    for (size_t x = padded_width * 2; x != padded_yuv_stride; ++x) {
      assert(padded_yuv[y * padded_yuv_stride + x] == 0);
    }
    for (size_t x = padded_width * 3; x != padded_dst_stride; ++x) {
      assert(padded_rgb_roundtrip[y * padded_dst_stride + x] == 0);
    }
  }

  constexpr size_t edge_width = 2;
  uint8_t edge_bgra[11] = {40, 80, 120, 7, 40, 80, 120, 9, 0, 0, 0};
  uint8_t edge_uyvy[9]{};
  uint8_t edge_bgra_roundtrip[13]{};
  assert(kleidicv_rgb_to_yuv_u8(edge_bgra, 11, edge_uyvy, 9, edge_width, 1,
                                KLEIDICV_BGRA_TO_UYVY) == KLEIDICV_OK);
  assert(kleidicv_yuv_to_rgb_u8(edge_uyvy, 9, edge_bgra_roundtrip, 13,
                                edge_width, 1,
                                KLEIDICV_UYVY_TO_BGRA) == KLEIDICV_OK);
  for (size_t x = 0; x != edge_width; ++x) {
    for (size_t channel = 0; channel != 3; ++channel) {
      const uint8_t expected = edge_bgra[x * 4 + channel];
      const uint8_t actual = edge_bgra_roundtrip[x * 4 + channel];
      assert(actual >= expected - 3 && actual <= expected + 3);
    }
    assert(edge_bgra_roundtrip[x * 4 + 3] == 255);
  }
  for (size_t x = edge_width * 2; x != 9; ++x) {
    assert(edge_uyvy[x] == 0);
  }
  for (size_t x = edge_width * 4; x != 13; ++x) {
    assert(edge_bgra_roundtrip[x] == 0);
  }
  return 0;
}
