// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>

#include "kleidicv/kleidicv.h"
#include "kleidicv/resize/resize_linear.h"
#include "kleidicv/utils.h"

namespace kleidicv::rvv {

template <typename T>
static const T *row_at(const T *base, size_t stride, size_t y) {
  return reinterpret_cast<const T *>(
      reinterpret_cast<const uint8_t *>(base) + y * stride);
}

template <typename T>
static T *row_at(T *base, size_t stride, size_t y) {
  return reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(base) + y * stride);
}

struct AxisWeights {
  size_t first;
  size_t second;
  int first_weight;
  int second_weight;
};

static AxisWeights upscale_weights(size_t destination, size_t source_size,
                                   size_t scale) {
  if (destination < scale / 2) {
    return {0, 0, 2 * static_cast<int>(scale), 0};
  }
  const size_t destination_size = source_size * scale;
  if (destination >= destination_size - scale / 2) {
    return {source_size - 1, source_size - 1,
            2 * static_cast<int>(scale), 0};
  }
  const size_t shifted = destination - scale / 2;
  const size_t first = shifted / scale;
  const size_t fraction = shifted % scale;
  return {first, first + 1,
          static_cast<int>((scale - fraction) * 2 - 1),
          static_cast<int>(fraction * 2 + 1)};
}

template <typename T>
static kleidicv_error_t upscale_integer_ratio(
    const T *src, size_t src_stride, size_t src_width, size_t src_height,
    size_t y_begin, size_t y_end, T *dst, size_t dst_stride, size_t scale) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, src_height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, src_height * scale);
  CHECK_IMAGE_SIZE(src_width, src_height);

  const size_t dst_width = src_width * scale;
  const size_t dst_y_begin = y_begin * scale;
  const size_t dst_y_end = std::min(src_height, y_end) * scale;
  const int denominator = static_cast<int>(4 * scale * scale);
  const int bias = denominator / 2;
  for (size_t dy = dst_y_begin; dy < dst_y_end; ++dy) {
    const AxisWeights yw = upscale_weights(dy, src_height, scale);
    const T *row0 = row_at(src, src_stride, yw.first);
    const T *row1 = row_at(src, src_stride, yw.second);
    T *out = row_at(dst, dst_stride, dy);
    for (size_t dx = 0; dx < dst_width; ++dx) {
      const AxisWeights xw = upscale_weights(dx, src_width, scale);
      const int value =
          xw.first_weight * yw.first_weight * row0[xw.first] +
          xw.second_weight * yw.first_weight * row0[xw.second] +
          xw.first_weight * yw.second_weight * row1[xw.first] +
          xw.second_weight * yw.second_weight * row1[xw.second];
      out[dx] = static_cast<T>((value + bias) / denominator);
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t kleidicv_resize_2x2_stripe_u8(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    size_t y_begin, size_t y_end, uint8_t *dst, size_t dst_stride) {
  return upscale_integer_ratio(src, src_stride, src_width, src_height, y_begin,
                               y_end, dst, dst_stride, 2);
}

kleidicv_error_t kleidicv_resize_4x4_stripe_u8(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    size_t y_begin, size_t y_end, uint8_t *dst, size_t dst_stride) {
  return upscale_integer_ratio(src, src_stride, src_width, src_height, y_begin,
                               y_end, dst, dst_stride, 4);
}

template <int kRatio, int kChannels>
kleidicv_error_t kleidicv_resize_generic_stripe_u8(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    size_t y_begin, size_t y_end, uint8_t *dst, size_t dst_stride,
    size_t dst_width, size_t dst_height) {
  (void)kRatio;
  CHECK_POINTER_AND_STRIDE(src, src_stride, src_height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, dst_height);
  CHECK_IMAGE_SIZE(src_width, src_height);

  const double inverse_x =
      static_cast<double>(src_width) / static_cast<double>(dst_width);
  const double inverse_y =
      static_cast<double>(src_height) / static_cast<double>(dst_height);
  struct HorizontalSample {
    size_t first;
    size_t second;
    double fraction;
  };
  auto *horizontal = static_cast<HorizontalSample *>(
      std::malloc(dst_width * sizeof(HorizontalSample)));
  if (horizontal == nullptr) {
    return KLEIDICV_ERROR_ALLOCATION;
  }
  for (size_t dx = 0; dx < dst_width; ++dx) {
    const double source_x =
        (static_cast<double>(dx) + 0.5) * inverse_x - 0.5;
    const ptrdiff_t signed_x0 = static_cast<ptrdiff_t>(source_x);
    const size_t x0 = static_cast<size_t>(std::max<ptrdiff_t>(0, signed_x0));
    horizontal[dx] = {x0, std::min(x0 + 1, src_width - 1),
                      source_x - std::floor(source_x)};
  }
  for (size_t dy = y_begin; dy < std::min(y_end, dst_height); ++dy) {
    const double source_y = (static_cast<double>(dy) + 0.5) * inverse_y - 0.5;
    const size_t y0 = static_cast<size_t>(source_y);
    const size_t y1 = std::min(y0 + 1, src_height - 1);
    const double fy = source_y - static_cast<double>(y0);
    const uint8_t *row0 = row_at(src, src_stride, y0);
    const uint8_t *row1 = row_at(src, src_stride, y1);
    uint8_t *out = row_at(dst, dst_stride, dy);
    for (size_t dx = 0; dx < dst_width; ++dx) {
      const size_t x0 = horizontal[dx].first;
      const size_t x1 = horizontal[dx].second;
      const double fx = horizontal[dx].fraction;
      for (size_t channel = 0; channel < kChannels; ++channel) {
        const double top =
            (1.0 - fx) * row0[x0 * kChannels + channel] +
            fx * row0[x1 * kChannels + channel];
        const double bottom =
            (1.0 - fx) * row1[x0 * kChannels + channel] +
            fx * row1[x1 * kChannels + channel];
        out[dx * kChannels + channel] = static_cast<uint8_t>(
            std::lroundf(static_cast<float>((1.0 - fy) * top + fy * bottom)));
      }
    }
  }
  std::free(horizontal);
  return KLEIDICV_OK;
}

kleidicv_error_t kleidicv_resize_linear_stripe_f32(
    const float *src, size_t src_stride, size_t src_width, size_t src_height,
    size_t y_begin, size_t y_end, float *dst, size_t dst_stride,
    size_t dst_width, size_t dst_height) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, src_height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, dst_height);
  CHECK_IMAGE_SIZE(src_width, src_height);
  const size_t scale_x = dst_width / src_width;
  const size_t scale_y = dst_height / src_height;
  const size_t dst_y_begin = y_begin * scale_y;
  const size_t dst_y_end = std::min(src_height, y_end) * scale_y;
  const float denominator = static_cast<float>(4 * scale_x * scale_y);
  for (size_t dy = dst_y_begin; dy < dst_y_end; ++dy) {
    const AxisWeights yw = upscale_weights(dy, src_height, scale_y);
    const float *row0 = row_at(src, src_stride, yw.first);
    const float *row1 = row_at(src, src_stride, yw.second);
    float *out = row_at(dst, dst_stride, dy);
    for (size_t dx = 0; dx < dst_width; ++dx) {
      const AxisWeights xw = upscale_weights(dx, src_width, scale_x);
      out[dx] =
          static_cast<float>(xw.first_weight * yw.first_weight) / denominator *
              row0[xw.first] +
          static_cast<float>(xw.second_weight * yw.first_weight) /
              denominator * row0[xw.second] +
          static_cast<float>(xw.first_weight * yw.second_weight) /
              denominator * row1[xw.first] +
          static_cast<float>(xw.second_weight * yw.second_weight) /
              denominator * row1[xw.second];
    }
  }
  return KLEIDICV_OK;
}

#define KLEIDICV_INSTANTIATE_GENERIC(ratio, channels)                    \
  template kleidicv_error_t                                              \
  kleidicv_resize_generic_stripe_u8<ratio, channels>(                    \
      const uint8_t *, size_t, size_t, size_t, size_t, size_t, uint8_t *, \
      size_t, size_t, size_t)

KLEIDICV_INSTANTIATE_GENERIC(2, 1);
KLEIDICV_INSTANTIATE_GENERIC(3, 1);
KLEIDICV_INSTANTIATE_GENERIC(2, 2);
KLEIDICV_INSTANTIATE_GENERIC(3, 2);
KLEIDICV_INSTANTIATE_GENERIC(2, 3);
KLEIDICV_INSTANTIATE_GENERIC(3, 3);

#undef KLEIDICV_INSTANTIATE_GENERIC

}  // namespace kleidicv::rvv
