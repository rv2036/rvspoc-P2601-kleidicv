// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "kleidicv/kleidicv.h"
#include "kleidicv/transform/warp_perspective.h"
#include "kleidicv/utils.h"

namespace kleidicv::rvv {
namespace {

template <typename T>
const T *row_at(const T *base, size_t stride, size_t row) {
  return reinterpret_cast<const T *>(
      reinterpret_cast<const uint8_t *>(base) + row * stride);
}

template <typename T>
T *row_at(T *base, size_t stride, size_t row) {
  return reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(base) +
                               row * stride);
}

template <typename T>
T sample(const T *src, size_t src_stride, size_t src_width, size_t src_height,
         ptrdiff_t x, ptrdiff_t y, kleidicv_border_type_t border_type,
         const T *border_value) {
  if (border_type == KLEIDICV_BORDER_TYPE_CONSTANT &&
      (x < 0 || y < 0 || x >= static_cast<ptrdiff_t>(src_width) ||
       y >= static_cast<ptrdiff_t>(src_height))) {
    return border_value[0];
  }
  x = std::clamp<ptrdiff_t>(x, 0, static_cast<ptrdiff_t>(src_width) - 1);
  y = std::clamp<ptrdiff_t>(y, 0, static_cast<ptrdiff_t>(src_height) - 1);
  return row_at(src, src_stride, static_cast<size_t>(y))[x];
}

ptrdiff_t bounded_coordinate(double value) {
  if (std::isnan(value) || (value < 0.0 && std::isinf(value))) {
    return std::numeric_limits<int>::min();
  }
  if (std::isinf(value)) {
    return KLEIDICV_MAX_IMAGE_PIXELS;
  }
  return static_cast<ptrdiff_t>(std::clamp(
      value, static_cast<double>(std::numeric_limits<int>::min()),
      static_cast<double>(KLEIDICV_MAX_IMAGE_PIXELS)));
}

}  // namespace

template <typename T>
kleidicv_error_t warp_perspective_stripe(
    const T *src, size_t src_stride, size_t src_width, size_t src_height,
    T *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    size_t y_begin, size_t y_end, const float transformation[9],
    size_t channels, kleidicv_interpolation_type_t interpolation,
    kleidicv_border_type_t border_type, const T *border_value) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, src_height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, dst_height);
  CHECK_POINTERS(transformation);
  CHECK_IMAGE_SIZE(src_width, src_height);
  CHECK_IMAGE_SIZE(dst_width, dst_height);
  if (border_type == KLEIDICV_BORDER_TYPE_CONSTANT && border_value == nullptr) {
    return KLEIDICV_ERROR_NULL_POINTER;
  }
  if (!warp_perspective_is_implemented<T>(dst_width, channels, interpolation,
                                          border_type)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  if (src_width >= (1ULL << 24) || src_height >= (1ULL << 24) ||
      dst_width >= (1ULL << 24) || dst_height >= (1ULL << 24) ||
      src_stride >= (1ULL << 32) || src_width == 0 || src_height == 0) {
    return KLEIDICV_ERROR_RANGE;
  }

  for (size_t y = y_begin; y < std::min(y_end, dst_height); ++y) {
    T *out = row_at(dst, dst_stride, y);
    for (size_t x = 0; x < dst_width; ++x) {
      if (interpolation == KLEIDICV_INTERPOLATION_NEAREST) {
        const float dx = static_cast<float>(x);
        const float dy = static_cast<float>(y);
        const float denominator = transformation[6] * dx +
                                  transformation[7] * dy + transformation[8];
        const float inverse = 1.0F / denominator;
        const float source_x =
            inverse * (transformation[0] * dx + transformation[1] * dy +
                       transformation[2]);
        const float source_y =
            inverse * (transformation[3] * dx + transformation[4] * dy +
                       transformation[5]);
        out[x] = sample(src, src_stride, src_width, src_height,
                        bounded_coordinate(std::round(source_x)),
                        bounded_coordinate(std::round(source_y)), border_type,
                        border_value);
      } else {
        const double dx = static_cast<double>(x);
        const double dy = static_cast<double>(y);
        const double denominator = transformation[6] * dx +
                                   transformation[7] * dy + transformation[8];
        const double inverse = 1.0 / denominator;
        const double source_x =
            inverse * (transformation[0] * dx + transformation[1] * dy +
                       transformation[2]);
        const double source_y =
            inverse * (transformation[3] * dx + transformation[4] * dy +
                       transformation[5]);
        const double floor_x = std::floor(source_x);
        const double floor_y = std::floor(source_y);
        const ptrdiff_t x0 = bounded_coordinate(floor_x);
        const ptrdiff_t y0 = bounded_coordinate(floor_y);
        const double fx = source_x - floor_x;
        const double fy = source_y - floor_y;
        const double a = sample(src, src_stride, src_width, src_height, x0, y0,
                                border_type, border_value);
        const double b = sample(src, src_stride, src_width, src_height, x0 + 1,
                                y0, border_type, border_value);
        const double c = sample(src, src_stride, src_width, src_height, x0,
                                y0 + 1, border_type, border_value);
        const double d = sample(src, src_stride, src_width, src_height, x0 + 1,
                                y0 + 1, border_type, border_value);
        const double top = a + fx * (b - a);
        const double bottom = c + fx * (d - c);
        const double result = top + fy * (bottom - top);
        out[x] = std::isfinite(result) ? static_cast<T>(std::lround(result))
                                       : sample(src, src_stride, src_width,
                                                src_height, x0, y0, border_type,
                                                border_value);
      }
    }
  }
  return KLEIDICV_OK;
}

template kleidicv_error_t warp_perspective_stripe<uint8_t>(
    const uint8_t *, size_t, size_t, size_t, uint8_t *, size_t, size_t, size_t,
    size_t, size_t, const float[9], size_t, kleidicv_interpolation_type_t,
    kleidicv_border_type_t, const uint8_t *);

}  // namespace kleidicv::rvv
