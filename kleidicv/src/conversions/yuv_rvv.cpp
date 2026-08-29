// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>

#include "kleidicv/conversions/rgb_to_yuv.h"
#include "kleidicv/conversions/yuv_to_rgb.h"
#include "kleidicv/kleidicv.h"
#include "kleidicv/utils.h"

namespace kleidicv::rvv {
namespace {

constexpr int kScale444 = 14;
constexpr int kRY444 = 4899;
constexpr int kGY444 = 9617;
constexpr int kBY444 = 1868;
constexpr int kRV444 = 14369;
constexpr int kBU444 = 8061;
constexpr int kVRInverse444 = 18678;

constexpr int kScale42x = 20;
constexpr int kRY42x = 269484;
constexpr int kGY42x = 528482;
constexpr int kBY42x = 102760;
constexpr int kRU42x = -155188;
constexpr int kGU42x = -305135;
constexpr int kBU42x = 460324;
constexpr int kGV42x = -385875;
constexpr int kBV42x = -74448;
constexpr int kY42x = 1220542;
constexpr int kRV42x = 1673527;
constexpr int kGUInverse42x = -409993;
constexpr int kGVInverse42x = -852492;
constexpr int kBUInverse42x = 2116026;

uint8_t clamp_u8(int value) {
  return static_cast<uint8_t>(std::clamp(value, 0, 255));
}

int rounded_shift(int64_t value, int scale) {
  return static_cast<int>((value + (INT64_C(1) << (scale - 1))) >> scale);
}

void load_rgb(const uint8_t *pixel, bool bgr, int &r, int &g, int &b) {
  r = pixel[bgr ? 2 : 0];
  g = pixel[1];
  b = pixel[bgr ? 0 : 2];
}

void rgb_to_yuv444_pixel(int r, int g, int b, uint8_t *dst) {
  const int y = rounded_shift(static_cast<int64_t>(r) * kRY444 +
                                  static_cast<int64_t>(g) * kGY444 +
                                  static_cast<int64_t>(b) * kBY444,
                              kScale444);
  const int u = rounded_shift(static_cast<int64_t>(b - y) * kBU444 +
                                  (INT64_C(128) << kScale444),
                              kScale444);
  const int v = rounded_shift(static_cast<int64_t>(r - y) * kRV444 +
                                  (INT64_C(128) << kScale444),
                              kScale444);
  dst[0] = clamp_u8(y);
  dst[1] = clamp_u8(u);
  dst[2] = clamp_u8(v);
}

void rgb_to_yuv42x_pixel(int r, int g, int b, uint8_t &y, uint8_t &u,
                         uint8_t &v) {
  y = clamp_u8(rounded_shift(static_cast<int64_t>(r) * kRY42x +
                                 static_cast<int64_t>(g) * kGY42x +
                                 static_cast<int64_t>(b) * kBY42x +
                                 (INT64_C(16) << kScale42x),
                             kScale42x));
  u = clamp_u8(rounded_shift(static_cast<int64_t>(r) * kRU42x +
                                 static_cast<int64_t>(g) * kGU42x +
                                 static_cast<int64_t>(b) * kBU42x +
                                 (INT64_C(128) << kScale42x),
                             kScale42x));
  v = clamp_u8(rounded_shift(static_cast<int64_t>(r) * kBU42x +
                                 static_cast<int64_t>(g) * kGV42x +
                                 static_cast<int64_t>(b) * kBV42x +
                                 (INT64_C(128) << kScale42x),
                             kScale42x));
}

uint8_t rgb_to_y422(int r, int g, int b) {
  return clamp_u8(rounded_shift(static_cast<int64_t>(r) * 4211 +
                                    static_cast<int64_t>(g) * 8258 +
                                    static_cast<int64_t>(b) * 1606 +
                                    (INT64_C(16) << 14),
                                14));
}

void rgb_pair_to_uv422(int r0, int g0, int b0, int r1, int g1, int b1,
                       uint8_t &u, uint8_t &v) {
  const int sr = r0 + r1;
  const int sg = g0 + g1;
  const int sb = b0 + b1;
  u = clamp_u8(rounded_shift(static_cast<int64_t>(sr) * -1212 +
                                 static_cast<int64_t>(sg) * -2384 +
                                 static_cast<int64_t>(sb) * 3596 +
                                 (INT64_C(256) << 13),
                             14));
  v = clamp_u8(rounded_shift(static_cast<int64_t>(sr) * 3596 +
                                 static_cast<int64_t>(sg) * -3015 +
                                 static_cast<int64_t>(sb) * -582 +
                                 (INT64_C(256) << 13),
                             14));
}

void yuv444_to_rgb_pixel(int y, int u, int v, bool bgr, bool alpha,
                         uint8_t *dst) {
  const int r = y + rounded_shift(static_cast<int64_t>(v - 128) *
                                      kVRInverse444,
                                  kScale444);
  const int g = y + rounded_shift(static_cast<int64_t>(u - 128) * -6472 +
                                      static_cast<int64_t>(v - 128) * -9519,
                                  kScale444);
  const int b = y + rounded_shift(static_cast<int64_t>(u - 128) * 33292,
                                  kScale444);
  dst[bgr ? 2 : 0] = clamp_u8(r);
  dst[1] = clamp_u8(g);
  dst[bgr ? 0 : 2] = clamp_u8(b);
  if (alpha) {
    dst[3] = 255;
  }
}

void yuv42x_to_rgb_pixel(int y, int u, int v, bool bgr, bool alpha,
                         uint8_t *dst) {
  const int yy = kY42x * std::max(y - 16, 0);
  const int uu = u - 128;
  const int vv = v - 128;
  const int r = rounded_shift(static_cast<int64_t>(yy) +
                                  static_cast<int64_t>(kRV42x) * vv,
                              kScale42x);
  const int g = rounded_shift(static_cast<int64_t>(yy) +
                                  static_cast<int64_t>(kGUInverse42x) * uu +
                                  static_cast<int64_t>(kGVInverse42x) * vv,
                              kScale42x);
  const int b = rounded_shift(static_cast<int64_t>(yy) +
                                  static_cast<int64_t>(kBUInverse42x) * uu,
                              kScale42x);
  dst[bgr ? 2 : 0] = clamp_u8(r);
  dst[1] = clamp_u8(g);
  dst[bgr ? 0 : 2] = clamp_u8(b);
  if (alpha) {
    dst[3] = 255;
  }
}

bool has_flag(kleidicv_color_conversion_t format, int flag) {
  return (static_cast<int>(format) & flag) != 0;
}

bool has_only_flags(kleidicv_color_conversion_t format, int allowed) {
  return (static_cast<int>(format) & ~(KLEIDICV_COLOR_CONVERSION_YUV_FMT_MASK |
                                      allowed)) == 0;
}

size_t packed_chroma_offset(size_t row, size_t stride, size_t chroma_width) {
  return (row / 2) * stride + (row % 2) * chroma_width;
}

size_t packed_plane_size(size_t rows, size_t stride, size_t chroma_width) {
  return (rows / 2) * stride + (rows % 2) * chroma_width;
}

}  // namespace

kleidicv_error_t rgb_to_yuv444_u8(const uint8_t *src, size_t src_stride,
                                  uint8_t *dst, size_t dst_stride, size_t width,
                                  size_t height,
                                  kleidicv_color_conversion_t color_format) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  if ((static_cast<int>(color_format) & KLEIDICV_COLOR_CONVERSION_YUV_FMT_MASK) !=
          KLEIDICV_COLOR_CONVERSION_FMT_YUV444 ||
      !has_only_flags(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_BGR |
                                        KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  const bool bgr = has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_BGR);
  const size_t channels =
      has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA) ? 4 : 3;
  for (size_t y = 0; y < height; ++y) {
    const uint8_t *in = src + y * src_stride;
    uint8_t *out = dst + y * dst_stride;
    for (size_t x = 0; x < width; ++x) {
      int r, g, b;
      load_rgb(in + x * channels, bgr, r, g, b);
      rgb_to_yuv444_pixel(r, g, b, out + x * 3);
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t yuv444_to_rgb_u8(const uint8_t *src, size_t src_stride,
                                  uint8_t *dst, size_t dst_stride, size_t width,
                                  size_t height,
                                  kleidicv_color_conversion_t color_format) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  if ((static_cast<int>(color_format) & KLEIDICV_COLOR_CONVERSION_YUV_FMT_MASK) !=
          KLEIDICV_COLOR_CONVERSION_FMT_YUV444 ||
      !has_only_flags(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_BGR |
                                        KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  const bool bgr = has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_BGR);
  const bool alpha =
      has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA);
  const size_t channels = alpha ? 4 : 3;
  for (size_t y = 0; y < height; ++y) {
    const uint8_t *in = src + y * src_stride;
    uint8_t *out = dst + y * dst_stride;
    for (size_t x = 0; x < width; ++x) {
      yuv444_to_rgb_pixel(in[x * 3], in[x * 3 + 1], in[x * 3 + 2], bgr,
                          alpha, out + x * channels);
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t rgb_to_yuv422_u8(const uint8_t *src, size_t src_stride,
                                  uint8_t *dst, size_t dst_stride, size_t width,
                                  size_t height,
                                  kleidicv_color_conversion_t color_format) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  if (width < 2 || width % 2 != 0 ||
      (static_cast<int>(color_format) & KLEIDICV_COLOR_CONVERSION_YUV_FMT_MASK) !=
          KLEIDICV_COLOR_CONVERSION_FMT_YUV422 ||
      !has_only_flags(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_BGR |
                                        KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA |
                                        KLEIDICV_COLOR_CONVERSION_FLAG_VU |
                                        KLEIDICV_COLOR_CONVERSION_FLAG_CHROMA_FIRST) ||
      (has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_VU) &&
       has_flag(color_format,
                KLEIDICV_COLOR_CONVERSION_FLAG_CHROMA_FIRST))) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  const bool bgr = has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_BGR);
  const bool alpha =
      has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA);
  const bool vu = has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_VU);
  const bool chroma_first =
      has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_CHROMA_FIRST);
  const size_t channels = alpha ? 4 : 3;
  for (size_t y = 0; y < height; ++y) {
    const uint8_t *in = src + y * src_stride;
    uint8_t *out = dst + y * dst_stride;
    for (size_t x = 0; x < width; x += 2) {
      int r0, g0, b0, r1, g1, b1;
      load_rgb(in + x * channels, bgr, r0, g0, b0);
      load_rgb(in + (x + 1) * channels, bgr, r1, g1, b1);
      const uint8_t y0 = rgb_to_y422(r0, g0, b0);
      const uint8_t y1 = rgb_to_y422(r1, g1, b1);
      uint8_t u, v;
      rgb_pair_to_uv422(r0, g0, b0, r1, g1, b1, u, v);
      uint8_t *pair = out + x * 2;
      const size_t y_index = chroma_first ? 1 : 0;
      const size_t u_index = chroma_first ? 0 : (vu ? 3 : 1);
      pair[y_index] = y0;
      pair[y_index + 2] = y1;
      pair[u_index] = u;
      pair[(u_index + 2) % 4] = v;
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t yuv422_to_rgb_u8(const uint8_t *src, size_t src_stride,
                                  uint8_t *dst, size_t dst_stride, size_t width,
                                  size_t height,
                                  kleidicv_color_conversion_t color_format) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  if (width < 2 || width % 2 != 0 ||
      (static_cast<int>(color_format) & KLEIDICV_COLOR_CONVERSION_YUV_FMT_MASK) !=
          KLEIDICV_COLOR_CONVERSION_FMT_YUV422 ||
      !has_only_flags(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_BGR |
                                        KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA |
                                        KLEIDICV_COLOR_CONVERSION_FLAG_VU |
                                        KLEIDICV_COLOR_CONVERSION_FLAG_CHROMA_FIRST) ||
      (has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_VU) &&
       has_flag(color_format,
                KLEIDICV_COLOR_CONVERSION_FLAG_CHROMA_FIRST))) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  const bool bgr = has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_BGR);
  const bool alpha =
      has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA);
  const bool vu = has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_VU);
  const bool chroma_first =
      has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_CHROMA_FIRST);
  const size_t channels = alpha ? 4 : 3;
  for (size_t y = 0; y < height; ++y) {
    const uint8_t *in = src + y * src_stride;
    uint8_t *out = dst + y * dst_stride;
    for (size_t x = 0; x < width; x += 2) {
      const uint8_t *pair = in + x * 2;
      const size_t y_index = chroma_first ? 1 : 0;
      const size_t u_index = chroma_first ? 0 : (vu ? 3 : 1);
      const int u = pair[u_index];
      const int v = pair[(u_index + 2) % 4];
      yuv42x_to_rgb_pixel(pair[y_index], u, v, bgr, alpha,
                          out + x * channels);
      yuv42x_to_rgb_pixel(pair[y_index + 2], u, v, bgr, alpha,
                          out + (x + 1) * channels);
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t rgb_to_yuv420sp_stripe_u8(
    const uint8_t *src, size_t src_stride, uint8_t *y_dst, size_t y_stride,
    uint8_t *uv_dst, size_t uv_stride, size_t width, size_t height,
    kleidicv_color_conversion_t color_format, size_t begin, size_t end) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(y_dst, y_stride, height);
  CHECK_POINTER_AND_STRIDE(uv_dst, uv_stride, (height + 1) / 2);
  CHECK_IMAGE_SIZE(width, height);
  if ((static_cast<int>(color_format) & KLEIDICV_COLOR_CONVERSION_YUV_FMT_MASK) !=
          KLEIDICV_COLOR_CONVERSION_FMT_YUV420SP ||
      !has_only_flags(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_BGR |
                                        KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA |
                                        KLEIDICV_COLOR_CONVERSION_FLAG_VU)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  const bool bgr = has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_BGR);
  const bool alpha =
      has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA);
  const bool vu = has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_VU);
  const size_t channels = alpha ? 4 : 3;
  const size_t row_begin = begin * 2;
  const size_t row_end = std::min(height, end * 2);
  for (size_t y = row_begin; y < row_end; ++y) {
    const uint8_t *in = src + y * src_stride;
    uint8_t *y_out = y_dst + y * y_stride;
    uint8_t *uv_out = uv_dst + (y / 2) * uv_stride;
    for (size_t x = 0; x < width; ++x) {
      int r, g, b;
      load_rgb(in + x * channels, bgr, r, g, b);
      uint8_t yy, u, v;
      rgb_to_yuv42x_pixel(r, g, b, yy, u, v);
      y_out[x] = yy;
      if (y % 2 == 0 && x % 2 == 0) {
        uv_out[x] = vu ? v : u;
        uv_out[x + 1] = vu ? u : v;
      }
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t rgb_to_yuv420p_stripe_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, kleidicv_color_conversion_t color_format,
    size_t begin, size_t end) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, (height * 3 + 1) / 2);
  CHECK_IMAGE_SIZE(width, height);
  if ((static_cast<int>(color_format) & KLEIDICV_COLOR_CONVERSION_YUV_FMT_MASK) !=
          KLEIDICV_COLOR_CONVERSION_FMT_YUV420P ||
      !has_only_flags(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_BGR |
                                        KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA |
                                        KLEIDICV_COLOR_CONVERSION_FLAG_VU)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  const bool bgr = has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_BGR);
  const bool alpha =
      has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA);
  const bool vu = has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_VU);
  const size_t channels = alpha ? 4 : 3;
  const size_t chroma_width = (width + 1) / 2;
  const size_t chroma_height = (height + 1) / 2;
  uint8_t *first_plane = dst + dst_stride * height;
  uint8_t *second_plane =
      first_plane + packed_plane_size(chroma_height, dst_stride, chroma_width);
  const size_t row_begin = begin * 2;
  const size_t row_end = std::min(height, end * 2);
  for (size_t y = row_begin; y < row_end; ++y) {
    const uint8_t *in = src + y * src_stride;
    uint8_t *y_out = dst + y * dst_stride;
    uint8_t *first = first_plane +
                     packed_chroma_offset(y / 2, dst_stride, chroma_width);
    uint8_t *second = second_plane +
                      packed_chroma_offset(y / 2, dst_stride, chroma_width);
    for (size_t x = 0; x < width; ++x) {
      int r, g, b;
      load_rgb(in + x * channels, bgr, r, g, b);
      uint8_t yy, u, v;
      rgb_to_yuv42x_pixel(r, g, b, yy, u, v);
      y_out[x] = yy;
      if (y % 2 == 0 && x % 2 == 0) {
        first[x / 2] = vu ? v : u;
        second[x / 2] = vu ? u : v;
      }
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t yuv420sp_to_rgb_u8(const uint8_t *src_y, size_t src_y_stride,
                                    const uint8_t *src_uv, size_t src_uv_stride,
                                    uint8_t *dst, size_t dst_stride,
                                    size_t width, size_t height,
                                    kleidicv_color_conversion_t color_format) {
  CHECK_POINTER_AND_STRIDE(src_y, src_y_stride, height);
  CHECK_POINTER_AND_STRIDE(src_uv, src_uv_stride, (height + 1) / 2);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  if ((static_cast<int>(color_format) & KLEIDICV_COLOR_CONVERSION_YUV_FMT_MASK) !=
          KLEIDICV_COLOR_CONVERSION_FMT_YUV420SP ||
      !has_only_flags(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_BGR |
                                        KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA |
                                        KLEIDICV_COLOR_CONVERSION_FLAG_VU)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  const bool bgr = has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_BGR);
  const bool alpha =
      has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA);
  const bool vu = has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_VU);
  const size_t channels = alpha ? 4 : 3;
  for (size_t y = 0; y < height; ++y) {
    const uint8_t *y_row = src_y + y * src_y_stride;
    const uint8_t *uv_row = src_uv + (y / 2) * src_uv_stride;
    uint8_t *out = dst + y * dst_stride;
    for (size_t x = 0; x < width; ++x) {
      const int first = uv_row[(x / 2) * 2];
      const int second = uv_row[(x / 2) * 2 + 1];
      yuv42x_to_rgb_pixel(y_row[x], vu ? second : first,
                          vu ? first : second, bgr, alpha,
                          out + x * channels);
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t yuv420p_to_rgb_stripe_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, kleidicv_color_conversion_t color_format,
    size_t begin, size_t end) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, (height * 3 + 1) / 2);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  if ((static_cast<int>(color_format) & KLEIDICV_COLOR_CONVERSION_YUV_FMT_MASK) !=
          KLEIDICV_COLOR_CONVERSION_FMT_YUV420P ||
      !has_only_flags(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_BGR |
                                        KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA |
                                        KLEIDICV_COLOR_CONVERSION_FLAG_VU)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  const bool bgr = has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_BGR);
  const bool alpha =
      has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_ALPHA);
  const bool vu = has_flag(color_format, KLEIDICV_COLOR_CONVERSION_FLAG_VU);
  const size_t channels = alpha ? 4 : 3;
  const size_t chroma_width = width / 2;
  const uint8_t *first = src + src_stride * height;
  const uint8_t *second = src + src_stride * (height + height / 4) +
                          chroma_width * ((height % 4) / 2);
  const size_t uv_steps[2] = {chroma_width, src_stride - chroma_width};
  size_t first_step = 0;
  size_t second_step = height % 4 == 2 ? 1 : 0;
  for (size_t row = 0; row < begin; ++row) {
    first += uv_steps[(first_step++) & 1];
    second += uv_steps[(second_step++) & 1];
  }
  const size_t row_begin = begin * 2;
  const size_t row_end = std::min(height, end * 2);
  for (size_t y = row_begin; y < row_end; ++y) {
    const uint8_t *y_row = src + y * src_stride;
    uint8_t *out = dst + y * dst_stride;
    for (size_t x = 0; x < width; ++x) {
      yuv42x_to_rgb_pixel(y_row[x], vu ? second[x / 2] : first[x / 2],
                          vu ? first[x / 2] : second[x / 2], bgr, alpha,
                          out + x * channels);
    }
    if (y % 2 == 1) {
      first += uv_steps[(first_step++) & 1];
      second += uv_steps[(second_step++) & 1];
    }
  }
  return KLEIDICV_OK;
}

}  // namespace kleidicv::rvv
