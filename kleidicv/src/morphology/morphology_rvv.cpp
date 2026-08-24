// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: 2026 P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>

#include "kleidicv/kleidicv.h"
#include "kleidicv/morphology/morphology.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace kleidicv::rvv {

namespace {

template <bool kDilate>
uint8_t morphology_3x3_pixel(const uint8_t *src, size_t width, size_t height,
                             size_t x, size_t y,
                             kleidicv_border_type_t border_type,
                             uint8_t border_value) {
  uint8_t result = kDilate ? 0 : std::numeric_limits<uint8_t>::max();
  for (int ky = -1; ky <= 1; ++ky) {
    for (int kx = -1; kx <= 1; ++kx) {
      const ptrdiff_t sx = static_cast<ptrdiff_t>(x) + kx;
      const ptrdiff_t sy = static_cast<ptrdiff_t>(y) + ky;
      uint8_t value = border_value;
      if (sx >= 0 && sy >= 0 && sx < static_cast<ptrdiff_t>(width) &&
          sy < static_cast<ptrdiff_t>(height)) {
        value = src[static_cast<size_t>(sy) * width +
                    static_cast<size_t>(sx)];
      } else if (border_type == KLEIDICV_BORDER_TYPE_REPLICATE) {
        const size_t clamped_x = static_cast<size_t>(std::clamp<ptrdiff_t>(
            sx, 0, static_cast<ptrdiff_t>(width - 1)));
        const size_t clamped_y = static_cast<size_t>(std::clamp<ptrdiff_t>(
            sy, 0, static_cast<ptrdiff_t>(height - 1)));
        value = src[clamped_y * width + clamped_x];
      }
      if constexpr (kDilate) {
        result = std::max(result, value);
      } else {
        result = std::min(result, value);
      }
    }
  }
  return result;
}

#if defined(__riscv_vector)

template <bool kDilate>
void morphology_3x3_u8_rvv(const uint8_t *src, size_t width, size_t height,
                           uint8_t *dst, size_t dst_stride,
                           kleidicv_border_type_t border_type,
                           uint8_t border_value) {
  for (size_t y = 0; y != height; ++y) {
    auto *dst_row = dst + y * dst_stride;
    dst_row[0] = morphology_3x3_pixel<kDilate>(
        src, width, height, 0, y, border_type, border_value);
    for (size_t x = 1; x + 1 < width;) {
      const size_t vl = __riscv_vsetvl_e8m1(width - 1 - x);
      vuint8m1_t result = __riscv_vmv_v_x_u8m1(
          kDilate ? 0 : std::numeric_limits<uint8_t>::max(), vl);
      for (int ky = -1; ky <= 1; ++ky) {
        const ptrdiff_t source_y = static_cast<ptrdiff_t>(y) + ky;
        const uint8_t *row = nullptr;
        if (source_y >= 0 && source_y < static_cast<ptrdiff_t>(height)) {
          row = src + static_cast<size_t>(source_y) * width;
        } else if (border_type == KLEIDICV_BORDER_TYPE_REPLICATE) {
          const size_t clamped_y = static_cast<size_t>(std::clamp<ptrdiff_t>(
              source_y, 0, static_cast<ptrdiff_t>(height - 1)));
          row = src + clamped_y * width;
        }
        for (int kx = -1; kx <= 1; ++kx) {
          const auto sample = row == nullptr
                                  ? __riscv_vmv_v_x_u8m1(border_value, vl)
                                  : __riscv_vle8_v_u8m1(row + x + kx, vl);
          if constexpr (kDilate) {
            result = __riscv_vmaxu_vv_u8m1(result, sample, vl);
          } else {
            result = __riscv_vminu_vv_u8m1(result, sample, vl);
          }
        }
      }
      __riscv_vse8_v_u8m1(dst_row + x, result, vl);
      x += vl;
    }
    if (width > 1) {
      dst_row[width - 1] = morphology_3x3_pixel<kDilate>(
          src, width, height, width - 1, y, border_type, border_value);
    }
  }
}

template <bool kDilate>
uint8_t morphology_3x3_interleaved_pixel(
    const uint8_t *src, size_t width, size_t height, size_t channels,
    size_t x, size_t y, size_t channel, kleidicv_border_type_t border_type,
    const uint8_t *border_value) {
  uint8_t result = kDilate ? 0 : std::numeric_limits<uint8_t>::max();
  for (int ky = -1; ky <= 1; ++ky) {
    for (int kx = -1; kx <= 1; ++kx) {
      const ptrdiff_t sx = static_cast<ptrdiff_t>(x) + kx;
      const ptrdiff_t sy = static_cast<ptrdiff_t>(y) + ky;
      uint8_t value = border_value == nullptr ? 0 : border_value[channel];
      if (sx >= 0 && sy >= 0 && sx < static_cast<ptrdiff_t>(width) &&
          sy < static_cast<ptrdiff_t>(height)) {
        value = src[(static_cast<size_t>(sy) * width +
                    static_cast<size_t>(sx)) *
                       channels +
                   channel];
      } else if (border_type == KLEIDICV_BORDER_TYPE_REPLICATE) {
        const size_t clamped_x = static_cast<size_t>(std::clamp<ptrdiff_t>(
            sx, 0, static_cast<ptrdiff_t>(width - 1)));
        const size_t clamped_y = static_cast<size_t>(std::clamp<ptrdiff_t>(
            sy, 0, static_cast<ptrdiff_t>(height - 1)));
        value = src[(clamped_y * width + clamped_x) * channels + channel];
      }
      if constexpr (kDilate) {
        result = std::max(result, value);
      } else {
        result = std::min(result, value);
      }
    }
  }
  return result;
}

template <bool kDilate>
void morphology_3x3_u8_interleaved_rvv(
    const uint8_t *src, size_t width, size_t height, size_t channels,
    uint8_t *dst, size_t dst_stride, kleidicv_border_type_t border_type,
    const uint8_t *border_value) {
  for (size_t y = 0; y != height; ++y) {
    auto *dst_row = dst + y * dst_stride;
    for (size_t channel = 0; channel != channels; ++channel) {
      dst_row[channel] = morphology_3x3_interleaved_pixel<kDilate>(
          src, width, height, channels, 0, y, channel, border_type,
          border_value);
      for (size_t x = 1; x + 1 < width;) {
        const size_t vl = __riscv_vsetvl_e8m1(width - 1 - x);
        auto result = __riscv_vmv_v_x_u8m1(
            kDilate ? 0 : std::numeric_limits<uint8_t>::max(), vl);
        for (int ky = -1; ky <= 1; ++ky) {
          const ptrdiff_t source_y = static_cast<ptrdiff_t>(y) + ky;
          const uint8_t *row = nullptr;
          if (source_y >= 0 && source_y < static_cast<ptrdiff_t>(height)) {
            row = src + static_cast<size_t>(source_y) * width * channels;
          } else if (border_type == KLEIDICV_BORDER_TYPE_REPLICATE) {
            const size_t clamped_y = static_cast<size_t>(std::clamp<ptrdiff_t>(
                source_y, 0, static_cast<ptrdiff_t>(height - 1)));
            row = src + clamped_y * width * channels;
          }
          for (int kx = -1; kx <= 1; ++kx) {
            const auto sample =
                row == nullptr
                    ? __riscv_vmv_v_x_u8m1(
                          border_value == nullptr ? 0 : border_value[channel],
                          vl)
                    : __riscv_vlse8_v_u8m1(
                          row + (x + kx) * channels + channel,
                          static_cast<ptrdiff_t>(channels), vl);
            if constexpr (kDilate) {
              result = __riscv_vmaxu_vv_u8m1(result, sample, vl);
            } else {
              result = __riscv_vminu_vv_u8m1(result, sample, vl);
            }
          }
        }
        __riscv_vsse8_v_u8m1(
            dst_row + x * channels + channel,
            static_cast<ptrdiff_t>(channels), result, vl);
        x += vl;
      }
      if (width > 1) {
        dst_row[(width - 1) * channels + channel] =
            morphology_3x3_interleaved_pixel<kDilate>(
                src, width, height, channels, width - 1, y, channel,
                border_type, border_value);
      }
    }
  }
}

template <bool kDilate>
void morphology_generic_u8_rvv(
    uint8_t *src, size_t width, size_t height, size_t channels,
    uint8_t *dst, size_t dst_stride, size_t kernel_width, size_t kernel_height,
    size_t anchor_x, size_t anchor_y, kleidicv_border_type_t border_type,
    const uint8_t *border_value) {
  // A rectangular min/max kernel is separable.  Keep the existing packed
  // working buffer as the vertical-pass destination and use dst as the
  // horizontal-pass scratch, reducing O(kernel_width * kernel_height) work to
  // O(kernel_width + kernel_height).
  const size_t right_extent = kernel_width - anchor_x - 1;
  const size_t interior_begin = std::min(anchor_x, width);
  const size_t interior_end = width > right_extent ? width - right_extent : 0;

  for (size_t y = 0; y < height; ++y) {
    const uint8_t *src_row = src + y * width * channels;
    auto *horizontal_row = dst + y * dst_stride;
    for (size_t channel = 0; channel < channels; ++channel) {
      auto horizontal_pixel = [&](size_t x) {
        uint8_t result = kDilate ? 0 : std::numeric_limits<uint8_t>::max();
        for (size_t kx = 0; kx < kernel_width; ++kx) {
          const ptrdiff_t sx = static_cast<ptrdiff_t>(x) +
                               static_cast<ptrdiff_t>(kx) -
                               static_cast<ptrdiff_t>(anchor_x);
          uint8_t value;
          if (sx < 0 || sx >= static_cast<ptrdiff_t>(width)) {
            if (border_type == KLEIDICV_BORDER_TYPE_CONSTANT) {
              value = border_value[channel];
            } else {
              const size_t clamped_x = static_cast<size_t>(std::clamp<ptrdiff_t>(
                  sx, 0, static_cast<ptrdiff_t>(width - 1)));
              value = src_row[clamped_x * channels + channel];
            }
          } else {
            value = src_row[static_cast<size_t>(sx) * channels + channel];
          }
          if constexpr (kDilate) {
            result = std::max(result, value);
          } else {
            result = std::min(result, value);
          }
        }
        return result;
      };

      for (size_t x = 0; x < interior_begin; ++x) {
        horizontal_row[x * channels + channel] = horizontal_pixel(x);
      }
      for (size_t x = interior_begin; x < interior_end;) {
        const size_t vl = __riscv_vsetvl_e8m4(interior_end - x);
        auto result = __riscv_vmv_v_x_u8m4(
            kDilate ? 0 : std::numeric_limits<uint8_t>::max(), vl);
        for (size_t kx = 0; kx < kernel_width; ++kx) {
          const auto sample = channels == 1
                                  ? __riscv_vle8_v_u8m4(
                                        src_row + x + kx - anchor_x, vl)
                                  : __riscv_vlse8_v_u8m4(
                                        src_row +
                                            (x + kx - anchor_x) * channels +
                                            channel,
                                        static_cast<ptrdiff_t>(channels), vl);
          if constexpr (kDilate) {
            result = __riscv_vmaxu_vv_u8m4(result, sample, vl);
          } else {
            result = __riscv_vminu_vv_u8m4(result, sample, vl);
          }
        }
        if (channels == 1) {
          __riscv_vse8_v_u8m4(horizontal_row + x, result, vl);
        } else {
          __riscv_vsse8_v_u8m4(
              horizontal_row + x * channels + channel,
              static_cast<ptrdiff_t>(channels), result, vl);
        }
        x += vl;
      }
      for (size_t x = interior_end; x < width; ++x) {
        horizontal_row[x * channels + channel] = horizontal_pixel(x);
      }
    }
  }

  for (size_t y = 0; y < height; ++y) {
    auto *output_row = src + y * width * channels;
    for (size_t channel = 0; channel < channels; ++channel) {
      for (size_t x = 0; x < width;) {
        const size_t vl = __riscv_vsetvl_e8m4(width - x);
        auto result = __riscv_vmv_v_x_u8m4(
            kDilate ? 0 : std::numeric_limits<uint8_t>::max(), vl);
        for (size_t ky = 0; ky < kernel_height; ++ky) {
          const ptrdiff_t sy = static_cast<ptrdiff_t>(y) +
                               static_cast<ptrdiff_t>(ky) -
                               static_cast<ptrdiff_t>(anchor_y);
          const uint8_t *row = nullptr;
          if (sy >= 0 && sy < static_cast<ptrdiff_t>(height)) {
            row = dst + static_cast<size_t>(sy) * dst_stride;
          } else if (border_type == KLEIDICV_BORDER_TYPE_REPLICATE) {
            const size_t clamped_y = static_cast<size_t>(std::clamp<ptrdiff_t>(
                sy, 0, static_cast<ptrdiff_t>(height - 1)));
            row = dst + clamped_y * dst_stride;
          }
          const auto sample =
              row == nullptr
                  ? __riscv_vmv_v_x_u8m4(border_value[channel], vl)
                  : (channels == 1
                         ? __riscv_vle8_v_u8m4(row + x, vl)
                         : __riscv_vlse8_v_u8m4(
                               row + x * channels + channel,
                               static_cast<ptrdiff_t>(channels), vl));
          if constexpr (kDilate) {
            result = __riscv_vmaxu_vv_u8m4(result, sample, vl);
          } else {
            result = __riscv_vminu_vv_u8m4(result, sample, vl);
          }
        }
        if (channels == 1) {
          __riscv_vse8_v_u8m4(output_row + x, result, vl);
        } else {
          __riscv_vsse8_v_u8m4(
              output_row + x * channels + channel,
              static_cast<ptrdiff_t>(channels), result, vl);
        }
        x += vl;
      }
    }
  }

  for (size_t y = 0; y < height; ++y) {
    std::memcpy(dst + y * dst_stride, src + y * width * channels,
                width * channels);
  }
}

#endif

template <bool kDilate>
kleidicv_error_t morphology_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t channels, size_t kernel_width,
    size_t kernel_height, size_t anchor_x, size_t anchor_y,
    kleidicv_border_type_t border_type, const uint8_t *border_value,
    size_t iterations) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  CHECK_IMAGE_SIZE(kernel_width, kernel_height);

  if (channels == 0 || channels > KLEIDICV_MAXIMUM_CHANNEL_COUNT ||
      kernel_width == 0 || kernel_height == 0) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  if (anchor_x >= kernel_width || anchor_y >= kernel_height) {
    return KLEIDICV_ERROR_RANGE;
  }
  if (!morphology_is_implemented(width, height, kernel_width, kernel_height,
                                 channels)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  if (border_type != KLEIDICV_BORDER_TYPE_REPLICATE &&
      border_type != KLEIDICV_BORDER_TYPE_CONSTANT) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  if (border_type == KLEIDICV_BORDER_TYPE_CONSTANT && border_value == nullptr) {
    return KLEIDICV_ERROR_NULL_POINTER;
  }
  if (width == 0 || height == 0 || iterations == 0) {
    return KLEIDICV_OK;
  }

  size_t pixel_count = 0;
  if (__builtin_mul_overflow(width, height, &pixel_count)) {
    return KLEIDICV_ERROR_RANGE;
  }
  size_t image_bytes = 0;
  if (__builtin_mul_overflow(pixel_count, channels, &image_bytes)) {
    return KLEIDICV_ERROR_RANGE;
  }

  auto working = std::unique_ptr<uint8_t[], decltype(&std::free)>(
      static_cast<uint8_t *>(std::malloc(image_bytes)), &std::free);
  if (!working) {
    return KLEIDICV_ERROR_ALLOCATION;
  }
  for (size_t y = 0; y < height; ++y) {
    std::memcpy(working.get() + y * width * channels,
                src + y * src_stride, width * channels);
  }

  for (size_t iteration = 0; iteration < iterations; ++iteration) {
    const bool use_rvv_3x3 = channels != 0 && kernel_width == 3 &&
                             kernel_height == 3 && anchor_x == 1 &&
                             anchor_y == 1;
#if !defined(__riscv_vector)
    (void)use_rvv_3x3;
#endif
#if defined(__riscv_vector)
    if (use_rvv_3x3) {
      if (channels == 1) {
        morphology_3x3_u8_rvv<kDilate>(
            working.get(), width, height, dst, dst_stride, border_type,
            border_value == nullptr ? 0 : border_value[0]);
      } else {
        morphology_3x3_u8_interleaved_rvv<kDilate>(
            working.get(), width, height, channels, dst, dst_stride,
            border_type, border_value);
      }
    } else {
      morphology_generic_u8_rvv<kDilate>(
          working.get(), width, height, channels, dst, dst_stride, kernel_width,
          kernel_height, anchor_x, anchor_y, border_type, border_value);
    }
#else
    {
      for (size_t y = 0; y < height; ++y) {
      auto *dst_row = dst + y * dst_stride;
      for (size_t x = 0; x < width; ++x) {
        for (size_t c = 0; c < channels; ++c) {
          uint8_t value = kDilate ? 0 : std::numeric_limits<uint8_t>::max();
          for (size_t ky = 0; ky < kernel_height; ++ky) {
            const ptrdiff_t sy = static_cast<ptrdiff_t>(y) +
                                 static_cast<ptrdiff_t>(ky) -
                                 static_cast<ptrdiff_t>(anchor_y);
            for (size_t kx = 0; kx < kernel_width; ++kx) {
              const ptrdiff_t sx = static_cast<ptrdiff_t>(x) +
                                   static_cast<ptrdiff_t>(kx) -
                                   static_cast<ptrdiff_t>(anchor_x);
              uint8_t sample = 0;
              if (sx < 0 || sy < 0 || sx >= static_cast<ptrdiff_t>(width) ||
                  sy >= static_cast<ptrdiff_t>(height)) {
                if (border_type == KLEIDICV_BORDER_TYPE_CONSTANT) {
                  sample = border_value[c];
                } else {
                  const size_t clamped_x = static_cast<size_t>(std::clamp<
                      ptrdiff_t>(sx, 0, static_cast<ptrdiff_t>(width - 1)));
                  const size_t clamped_y = static_cast<size_t>(std::clamp<
                      ptrdiff_t>(sy, 0, static_cast<ptrdiff_t>(height - 1)));
                  sample = working[(clamped_y * width + clamped_x) * channels +
                                   c];
                }
              } else {
                sample = working[(static_cast<size_t>(sy) * width +
                                  static_cast<size_t>(sx)) *
                                     channels +
                                 c];
              }
              if constexpr (kDilate) {
                value = std::max(value, sample);
              } else {
                value = std::min(value, sample);
              }
            }
          }
          dst_row[x * channels + c] = value;
        }
      }
    }
    }
#endif
    if (iteration + 1 != iterations) {
      for (size_t y = 0; y < height; ++y) {
        std::memcpy(working.get() + y * width * channels,
                    dst + y * dst_stride, width * channels);
      }
    }
  }
  return KLEIDICV_OK;
}

}  // namespace

template <typename T>
kleidicv_error_t dilate(
    const T *src, size_t src_stride, T *dst, size_t dst_stride, size_t width,
    size_t height, size_t channels, size_t kernel_width, size_t kernel_height,
    size_t anchor_x, size_t anchor_y, kleidicv_border_type_t border_type,
    const uint8_t *border_value, size_t iterations) {
  static_assert(std::is_same_v<T, uint8_t>);
  return morphology_u8<true>(src, src_stride, dst, dst_stride, width, height,
                             channels, kernel_width, kernel_height, anchor_x,
                             anchor_y, border_type, border_value, iterations);
}

template <typename T>
kleidicv_error_t erode(
    const T *src, size_t src_stride, T *dst, size_t dst_stride, size_t width,
    size_t height, size_t channels, size_t kernel_width, size_t kernel_height,
    size_t anchor_x, size_t anchor_y, kleidicv_border_type_t border_type,
    const uint8_t *border_value, size_t iterations) {
  static_assert(std::is_same_v<T, uint8_t>);
  return morphology_u8<false>(src, src_stride, dst, dst_stride, width, height,
                              channels, kernel_width, kernel_height, anchor_x,
                              anchor_y, border_type, border_value, iterations);
}

template KLEIDICV_TARGET_FN_ATTRS kleidicv_error_t dilate<uint8_t>(
    const uint8_t *, size_t, uint8_t *, size_t, size_t, size_t, size_t, size_t,
    size_t, size_t, size_t, kleidicv_border_type_t, const uint8_t *, size_t);
template KLEIDICV_TARGET_FN_ATTRS kleidicv_error_t erode<uint8_t>(
    const uint8_t *, size_t, uint8_t *, size_t, size_t, size_t, size_t, size_t,
    size_t, size_t, size_t, kleidicv_border_type_t, const uint8_t *, size_t);

}  // namespace kleidicv::rvv
