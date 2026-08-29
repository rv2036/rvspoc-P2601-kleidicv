// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>

#include "kleidicv/kleidicv.h"
#include "kleidicv/transform/rotate.h"
#include "kleidicv/transform/transpose.h"
#include "kleidicv/utils.h"

namespace kleidicv::rvv {

enum class Transform { Transpose, RotateClockwise, RotateCounterClockwise };

template <Transform Operation, typename T>
static kleidicv_error_t transform_to_dst(const T *src, size_t src_stride,
                                         size_t width, size_t height, T *dst,
                                         size_t dst_stride) {
  constexpr size_t kTileSize = 32;
  for (size_t tile_y = 0; tile_y < height; tile_y += kTileSize) {
    const size_t end_y = std::min(tile_y + kTileSize, height);
    for (size_t tile_x = 0; tile_x < width; tile_x += kTileSize) {
      const size_t end_x = std::min(tile_x + kTileSize, width);
      for (size_t y = tile_y; y < end_y; ++y) {
        const T *in = reinterpret_cast<const T *>(
            reinterpret_cast<const uint8_t *>(src) + y * src_stride);
        for (size_t x = tile_x; x < end_x; ++x) {
          if constexpr (Operation == Transform::Transpose) {
            auto *out = reinterpret_cast<T *>(
                reinterpret_cast<uint8_t *>(dst) + x * dst_stride);
            out[y] = in[x];
          } else if constexpr (Operation == Transform::RotateClockwise) {
            auto *out = reinterpret_cast<T *>(
                reinterpret_cast<uint8_t *>(dst) + x * dst_stride);
            out[height - y - 1] = in[x];
          } else {
            auto *out = reinterpret_cast<T *>(
                reinterpret_cast<uint8_t *>(dst) +
                (width - x - 1) * dst_stride);
            out[y] = in[x];
          }
        }
      }
    }
  }
  return KLEIDICV_OK;
}

template <typename T>
static kleidicv_error_t transpose_typed(const void *src_void,
                                        size_t src_stride, void *dst_void,
                                        size_t dst_stride, size_t width,
                                        size_t height) {
  MAKE_POINTER_CHECK_ALIGNMENT(const T, src, src_void);
  MAKE_POINTER_CHECK_ALIGNMENT(T, dst, dst_void);
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, width);
  CHECK_IMAGE_SIZE(width, height);

  if (src == dst) {
    if (width != height) {
      return KLEIDICV_ERROR_NOT_IMPLEMENTED;
    }
    for (size_t y = 0; y < height; ++y) {
      T *row_y = reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(dst) +
                                       y * dst_stride);
      for (size_t x = y + 1; x < width; ++x) {
        T *row_x = reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(dst) +
                                         x * dst_stride);
        std::swap(row_y[x], row_x[y]);
      }
    }
    return KLEIDICV_OK;
  }
  return transform_to_dst<Transform::Transpose>(src, src_stride, width, height,
                                                 dst, dst_stride);
}

kleidicv_error_t transpose(const void *src, size_t src_stride, void *dst,
                           size_t dst_stride, size_t width, size_t height,
                           size_t pixel_size) {
  switch (pixel_size) {
    case sizeof(uint8_t):
      return transpose_typed<uint8_t>(src, src_stride, dst, dst_stride, width,
                                      height);
    case sizeof(uint16_t):
      return transpose_typed<uint16_t>(src, src_stride, dst, dst_stride, width,
                                       height);
    case sizeof(uint32_t):
      return transpose_typed<uint32_t>(src, src_stride, dst, dst_stride, width,
                                       height);
    case sizeof(uint64_t):
      return transpose_typed<uint64_t>(src, src_stride, dst, dst_stride, width,
                                       height);
    default:
      return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
}

template <typename T>
static kleidicv_error_t rotate_typed(const void *src_void, size_t src_stride,
                                     size_t width, size_t height,
                                     void *dst_void, size_t dst_stride,
                                     int angle) {
  MAKE_POINTER_CHECK_ALIGNMENT(const T, src, src_void);
  MAKE_POINTER_CHECK_ALIGNMENT(T, dst, dst_void);
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, width);
  CHECK_IMAGE_SIZE(width, height);
  if (angle == 90) {
    return transform_to_dst<Transform::RotateClockwise>(
        src, src_stride, width, height, dst, dst_stride);
  }
  return transform_to_dst<Transform::RotateCounterClockwise>(
      src, src_stride, width, height, dst, dst_stride);
}

kleidicv_error_t rotate(const void *src, size_t src_stride, size_t width,
                        size_t height, void *dst, size_t dst_stride, int angle,
                        size_t pixel_size) {
  if (!rotate_is_implemented(src, dst, angle, pixel_size)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  switch (pixel_size) {
    case sizeof(uint8_t):
      return rotate_typed<uint8_t>(src, src_stride, width, height, dst,
                                   dst_stride, angle);
    case sizeof(uint16_t):
      return rotate_typed<uint16_t>(src, src_stride, width, height, dst,
                                    dst_stride, angle);
    case sizeof(uint32_t):
      return rotate_typed<uint32_t>(src, src_stride, width, height, dst,
                                    dst_stride, angle);
    case sizeof(uint64_t):
      return rotate_typed<uint64_t>(src, src_stride, width, height, dst,
                                    dst_stride, angle);
    default:
      return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
}

}  // namespace kleidicv::rvv
