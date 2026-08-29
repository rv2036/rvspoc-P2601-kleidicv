// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>

#include "kleidicv/config.h"
#include "kleidicv/kleidicv.h"
#include "kleidicv/utils.h"

#if KLEIDICV_EXPERIMENTAL_FEATURE_CANNY

namespace kleidicv::rvv {
namespace {

template <typename T>
T *row_at(T *base, size_t stride, size_t row) {
  return reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(base) +
                               row * stride);
}

template <typename T>
const T *row_at(const T *base, size_t stride, size_t row) {
  return reinterpret_cast<const T *>(reinterpret_cast<const uint8_t *>(base) +
                                     row * stride);
}

int direction_category(int16_t gx, int16_t gy) {
  constexpr int32_t kScale = 15;
  constexpr int32_t k22p5 = 13573;
  const int32_t abs_gx = std::abs(static_cast<int32_t>(gx));
  const int32_t abs_gy = std::abs(static_cast<int32_t>(gy));
  const int32_t scaled_gy = abs_gy << kScale;
  const bool above_22p5 = scaled_gy >= abs_gx * k22p5;
  const bool above_67p5 = scaled_gy > abs_gx * (k22p5 + (1 << (kScale + 1)));
  const bool negative_slope = (gx < 0) != (gy < 0);
  return 2 * static_cast<int>(above_22p5) + 2 * static_cast<int>(above_67p5) +
         static_cast<int>(negative_slope);
}

int16_t magnitude_at(const int16_t *magnitudes, size_t width, size_t height,
                     ptrdiff_t x, ptrdiff_t y) {
  if (x < 0 || y < 0 || x >= static_cast<ptrdiff_t>(width) ||
      y >= static_cast<ptrdiff_t>(height)) {
    return 0;
  }
  return magnitudes[static_cast<size_t>(y) * width + static_cast<size_t>(x)];
}

}  // namespace

kleidicv_error_t canny_u8(const uint8_t *src, size_t src_stride, uint8_t *dst,
                          size_t dst_stride, size_t width, size_t height,
                          double low_threshold, double high_threshold) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  if (width == 0 || height == 0) {
    return KLEIDICV_OK;
  }

  size_t pixel_count = 0;
  if (__builtin_mul_overflow(width, height, &pixel_count) ||
      pixel_count > std::numeric_limits<size_t>::max() / sizeof(int16_t)) {
    return KLEIDICV_ERROR_RANGE;
  }
  auto *horizontal =
      static_cast<int16_t *>(std::malloc(pixel_count * sizeof(int16_t)));
  auto *vertical =
      static_cast<int16_t *>(std::malloc(pixel_count * sizeof(int16_t)));
  auto *magnitudes =
      static_cast<int16_t *>(std::malloc(pixel_count * sizeof(int16_t)));
  auto *states = static_cast<uint8_t *>(std::calloc(pixel_count, 1));
  auto *strong_edges =
      static_cast<size_t *>(std::malloc(pixel_count * sizeof(size_t)));
  if (horizontal == nullptr || vertical == nullptr || magnitudes == nullptr ||
      states == nullptr || strong_edges == nullptr) {
    std::free(horizontal);
    std::free(vertical);
    std::free(magnitudes);
    std::free(states);
    std::free(strong_edges);
    return KLEIDICV_ERROR_ALLOCATION;
  }

  const size_t gradient_stride = width * sizeof(int16_t);
  kleidicv_error_t status = kleidicv_sobel_3x3_horizontal_s16_u8(
      src, src_stride, horizontal, gradient_stride, width, height, 1);
  if (status == KLEIDICV_OK) {
    status = kleidicv_sobel_3x3_vertical_s16_u8(
        src, src_stride, vertical, gradient_stride, width, height, 1);
  }
  if (status == KLEIDICV_OK) {
    status = kleidicv_saturating_add_abs_with_threshold_s16(
        horizontal, gradient_stride, vertical, gradient_stride, magnitudes,
        gradient_stride, width, height, static_cast<int16_t>(low_threshold));
  }

  size_t strong_count = 0;
  if (status == KLEIDICV_OK) {
    const int16_t high = static_cast<int16_t>(high_threshold);
    for (size_t y = 0; y < height; ++y) {
      for (size_t x = 0; x < width; ++x) {
        const size_t index = y * width + x;
        const int16_t magnitude = magnitudes[index];
        if (magnitude == 0) {
          continue;
        }
        const int direction =
            direction_category(horizontal[index], vertical[index]);
        ptrdiff_t previous_x = static_cast<ptrdiff_t>(x);
        ptrdiff_t previous_y = static_cast<ptrdiff_t>(y);
        ptrdiff_t next_x = previous_x;
        ptrdiff_t next_y = previous_y;
        if (direction <= 1) {
          --previous_x;
          ++next_x;
        } else if (direction == 2) {
          --previous_x;
          --previous_y;
          ++next_x;
          ++next_y;
        } else if (direction == 3) {
          ++previous_x;
          --previous_y;
          --next_x;
          ++next_y;
        } else {
          --previous_y;
          ++next_y;
        }
        const int16_t previous =
            magnitude_at(magnitudes, width, height, previous_x, previous_y);
        const int16_t next =
            magnitude_at(magnitudes, width, height, next_x, next_y);
        const bool diagonal = direction == 2 || direction == 3;
        if (magnitude > previous &&
            (diagonal ? magnitude > next : magnitude >= next)) {
          if (magnitude > high) {
            states[index] = 0xFF;
            strong_edges[strong_count++] = index;
          } else {
            states[index] = 1;
          }
        }
      }
    }
  }

  while (status == KLEIDICV_OK && strong_count != 0) {
    const size_t index = strong_edges[--strong_count];
    const size_t x = index % width;
    const size_t y = index / width;
    const size_t y0 = y == 0 ? 0 : y - 1;
    const size_t y1 = std::min(y + 1, height - 1);
    const size_t x0 = x == 0 ? 0 : x - 1;
    const size_t x1 = std::min(x + 1, width - 1);
    for (size_t neighbour_y = y0; neighbour_y <= y1; ++neighbour_y) {
      for (size_t neighbour_x = x0; neighbour_x <= x1; ++neighbour_x) {
        const size_t neighbour = neighbour_y * width + neighbour_x;
        if (states[neighbour] == 1) {
          states[neighbour] = 0xFF;
          strong_edges[strong_count++] = neighbour;
        }
      }
    }
  }

  if (status == KLEIDICV_OK) {
    for (size_t y = 0; y < height; ++y) {
      const uint8_t *state_row = states + y * width;
      uint8_t *output_row = row_at(dst, dst_stride, y);
      for (size_t x = 0; x < width; ++x) {
        output_row[x] = state_row[x] > 0x80 ? 0xFF : 0;
      }
    }
  }

  std::free(horizontal);
  std::free(vertical);
  std::free(magnitudes);
  std::free(states);
  std::free(strong_edges);
  return status;
}

}  // namespace kleidicv::rvv

extern "C" {

decltype(kleidicv::rvv::canny_u8) *kleidicv_canny_u8 = kleidicv::rvv::canny_u8;

}  // extern "C"

#endif  // KLEIDICV_EXPERIMENTAL_FEATURE_CANNY
