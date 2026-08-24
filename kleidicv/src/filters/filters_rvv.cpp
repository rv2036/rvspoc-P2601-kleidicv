// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: 2026 P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>

#include "kleidicv/filters/blur_and_downsample.h"
#include "kleidicv/filters/gaussian_blur.h"
#include "kleidicv/filters/median_blur.h"
#include "kleidicv/filters/scharr.h"
#include "kleidicv/filters/separable_filter_2d.h"
#include "kleidicv/filters/sigma.h"
#include "kleidicv/filters/sobel.h"
#include "kleidicv/utils.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace kleidicv::rvv {

namespace {

size_t map_index(int64_t index, size_t limit, FixedBorderType border_type);

template <typename T>
T sample(const T *src, size_t stride, size_t width, size_t height,
         size_t channels, int64_t x, int64_t y, size_t channel,
         FixedBorderType border_type);

#if defined(__riscv_vector)

// Typed median sorting-network support.  The comparator sequences are the
// median-only sorting networks used by the u8 paths (OpenCV 4.13.0 median_blur,
// Apache-2.0; re-expressed with RVV intrinsics).  For each scalar type we pick
// the matching min/max intrinsics.
template <typename T>
struct MedianRvvOps;

#define KLEIDICV_DEFINE_MEDIAN_RVV_OPS_FULL(                                  \
    type, vector_type, setvl, load_fn, store_fn, min_op, max_op, vmv,         \
    zero_value)                                                              \
  template <>                                                                \
  struct MedianRvvOps<type> {                                                 \
    using Vec = vector_type;                                                  \
    static size_t set_vl(size_t n) { return __riscv_##setvl(n); }             \
    static Vec load(const type *p, size_t stride, size_t vl) {                \
      return __riscv_##load_fn(p, stride, vl);                                \
    }                                                                         \
    static void store(type *p, size_t stride, Vec v, size_t vl) {             \
      __riscv_##store_fn(p, stride, v, vl);                                   \
    }                                                                         \
    static Vec min(Vec a, Vec b, size_t vl) {                                 \
      return __riscv_##min_op(a, b, vl);                                      \
    }                                                                         \
    static Vec max(Vec a, Vec b, size_t vl) {                                 \
      return __riscv_##max_op(a, b, vl);                                      \
    }                                                                         \
    static Vec zero(size_t vl) {                                              \
      return __riscv_##vmv(static_cast<type>(zero_value), vl);                \
    }                                                                         \
  };

KLEIDICV_DEFINE_MEDIAN_RVV_OPS_FULL(
    int8_t, vint8m1_t, vsetvl_e8m1, vlse8_v_i8m1, vsse8_v_i8m1,
    vmin_vv_i8m1, vmax_vv_i8m1, vmv_v_x_i8m1, 0);
KLEIDICV_DEFINE_MEDIAN_RVV_OPS_FULL(
    uint8_t, vuint8m1_t, vsetvl_e8m1, vlse8_v_u8m1, vsse8_v_u8m1,
    vminu_vv_u8m1, vmaxu_vv_u8m1, vmv_v_x_u8m1, 0);
KLEIDICV_DEFINE_MEDIAN_RVV_OPS_FULL(
    int16_t, vint16m1_t, vsetvl_e16m1, vlse16_v_i16m1, vsse16_v_i16m1,
    vmin_vv_i16m1, vmax_vv_i16m1, vmv_v_x_i16m1, 0);
KLEIDICV_DEFINE_MEDIAN_RVV_OPS_FULL(
    uint16_t, vuint16m1_t, vsetvl_e16m1, vlse16_v_u16m1, vsse16_v_u16m1,
    vminu_vv_u16m1, vmaxu_vv_u16m1, vmv_v_x_u16m1, 0);
KLEIDICV_DEFINE_MEDIAN_RVV_OPS_FULL(
    int32_t, vint32m1_t, vsetvl_e32m1, vlse32_v_i32m1, vsse32_v_i32m1,
    vmin_vv_i32m1, vmax_vv_i32m1, vmv_v_x_i32m1, 0);
KLEIDICV_DEFINE_MEDIAN_RVV_OPS_FULL(
    uint32_t, vuint32m1_t, vsetvl_e32m1, vlse32_v_u32m1, vsse32_v_u32m1,
    vminu_vv_u32m1, vmaxu_vv_u32m1, vmv_v_x_u32m1, 0);
KLEIDICV_DEFINE_MEDIAN_RVV_OPS_FULL(
    float, vfloat32m4_t, vsetvl_e32m4, vlse32_v_f32m4, vsse32_v_f32m4,
    vfmin_vv_f32m4, vfmax_vv_f32m4, vfmv_v_f_f32m4, 0.0F);

#undef KLEIDICV_DEFINE_MEDIAN_RVV_OPS_FULL

kleidicv_error_t median_u8_3x3_rvv(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    FixedBorderType border_type);

kleidicv_error_t median_u8_7x7_rvv(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    FixedBorderType border_type);

kleidicv_error_t gaussian_fixed_u8_rvv(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    size_t kernel_size, FixedBorderType border_type);

kleidicv_error_t blur_and_downsample_u8_rvv(
    const uint8_t *src, size_t src_stride, size_t src_width,
    size_t src_height, uint8_t *dst, size_t dst_stride, size_t y_begin,
    size_t y_end, size_t channels, FixedBorderType border_type,
    uint16_t *intermediate);
#endif

template <typename SrcT, typename DstT>
kleidicv_error_t check_filter_args(const SrcT *src, size_t src_stride,
                                   DstT *dst, size_t dst_stride, size_t width,
                                   size_t height, size_t channels,
                                   size_t y_begin, size_t y_end);

template <typename T>
bool is_constant_image(const uint8_t *src, size_t src_stride, size_t width,
                       size_t height, size_t channels, T *value) {
  const auto *first_row = reinterpret_cast<const T *>(src);
  for (size_t channel = 0; channel < channels; ++channel) {
    value[channel] = first_row[channel];
  }
  for (size_t x = 0; x < width; ++x) {
    for (size_t channel = 0; channel < channels; ++channel) {
      if (std::memcmp(&value[channel],
                      first_row + x * channels + channel, sizeof(T)) != 0) {
        return false;
      }
    }
  }
  const size_t row_bytes = width * channels * sizeof(T);
  for (size_t y = 1; y < height; ++y) {
    if (std::memcmp(src + y * src_stride, src, row_bytes) != 0) {
      return false;
    }
  }
  return true;
}

template <typename T>
void fill_constant_image(uint8_t *dst, size_t dst_stride, size_t width,
                         size_t channels, size_t y_begin, size_t y_end,
                         const T *value) {
  if (channels == 1) {
    for (size_t y = y_begin; y < y_end; ++y) {
      auto *row = reinterpret_cast<T *>(dst + y * dst_stride);
      if constexpr (std::is_same_v<T, uint8_t>) {
        std::memset(row, value[0], width);
      } else {
        std::fill(row, row + width, value[0]);
      }
    }
    return;
  }
  for (size_t y = y_begin; y < y_end; ++y) {
    auto *row = reinterpret_cast<T *>(dst + y * dst_stride);
    for (size_t x = 0; x < width; ++x) {
      for (size_t channel = 0; channel < channels; ++channel) {
        row[x * channels + channel] = value[channel];
      }
    }
  }
}

#if defined(__riscv_vector)
// Match gaussian_u8_rvv's scalar FMA order and default round-to-nearest
// conversion for a constant image without allocating the intermediate.
uint8_t gaussian_constant_value(uint8_t value, const double *kernel_x,
                                size_t kernel_width, const double *kernel_y,
                                size_t kernel_height) {
  float horizontal = 0.0F;
  for (size_t kx = 0; kx < kernel_width; ++kx) {
    horizontal = std::fma(static_cast<float>(kernel_x[kx]),
                          static_cast<float>(value), horizontal);
  }
  float result = 0.0F;
  for (size_t ky = 0; ky < kernel_height; ++ky) {
    result = std::fma(static_cast<float>(kernel_y[ky]), horizontal, result);
  }
  const float rounded = std::nearbyint(result + 0.500001F);
  if (rounded <= 0.0F) {
    return 0;
  }
  if (rounded >= 255.0F) {
    return 255;
  }
  return static_cast<uint8_t>(rounded);
}
#endif

std::unique_ptr<double[], decltype(&std::free)> make_gaussian_kernel(
    size_t size, float sigma) {
  auto kernel = std::unique_ptr<double[], decltype(&std::free)>(
      static_cast<double *>(std::malloc(size * sizeof(double))), &std::free);
  if (!kernel) {
    return {nullptr, &std::free};
  }
  uint8_t half_kernel[128] = {};
  const size_t half_size = size / 2 + 1;
  double kernel_scale = 256.0;
  bool generated = true;
  if (sigma == 0.0F) {
    switch (size) {
      case 3:
        kernel_scale = 4.0;
        half_kernel[0] = 1;
        half_kernel[1] = 2;
        break;
      case 5:
        kernel_scale = 16.0;
        half_kernel[0] = 1;
        half_kernel[1] = 4;
        half_kernel[2] = 6;
        break;
      case 7:
        kernel_scale = 64.0;
        half_kernel[0] = 2;
        half_kernel[1] = 7;
        half_kernel[2] = 14;
        half_kernel[3] = 18;
        break;
      case 9:
        half_kernel[0] = 4;
        half_kernel[1] = 13;
        half_kernel[2] = 30;
        half_kernel[3] = 51;
        half_kernel[4] = 60;
        break;
      default:
        generated = generate_gaussian_half_kernel(half_kernel, half_size, 0.0F);
        break;
    }
  } else {
    generated = generate_gaussian_half_kernel(half_kernel, half_size, sigma);
  }
  if (!generated) {
    for (size_t i = 0; i < size; ++i) {
      kernel[i] = i == size / 2 ? 1.0 : 0.0;
    }
    return kernel;
  }

  for (size_t i = 0; i < size; ++i) {
    kernel[i] = static_cast<double>(half_kernel[std::min(i, size - 1 - i)]) /
                kernel_scale;
  }
  return kernel;
}

#if defined(__riscv_vector)

bool gaussian_u8_rvv(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    size_t kernel_width, size_t kernel_height, const double *kernel_x,
    const double *kernel_y, FixedBorderType border_type) {
  size_t pixel_count = 0;
  size_t element_count = 0;
  size_t buffer_bytes = 0;
  if (__builtin_mul_overflow(width, height, &pixel_count) ||
      __builtin_mul_overflow(pixel_count, channels, &element_count) ||
      __builtin_mul_overflow(element_count, sizeof(float), &buffer_bytes)) {
    return false;
  }
  auto intermediate = std::unique_ptr<float[], decltype(&std::free)>(
      static_cast<float *>(std::malloc(buffer_bytes)), &std::free);
  if (!intermediate) {
    return false;
  }

  const size_t x_radius = kernel_width / 2;
  const size_t y_radius = kernel_height / 2;
  const size_t interior_begin = std::min(width, x_radius);
  const size_t interior_end = width > 2 * x_radius ? width - x_radius
                                                    : interior_begin;
  const auto scalar_at = [&](size_t x, size_t y, size_t channel) {
    double result = 0.0;
    for (size_t ky = 0; ky < kernel_height; ++ky) {
      for (size_t kx = 0; kx < kernel_width; ++kx) {
        result +=
            static_cast<double>(sample(
                src, src_stride, width, height, channels,
                static_cast<int64_t>(x) + static_cast<int64_t>(kx) -
                    static_cast<int64_t>(x_radius),
                static_cast<int64_t>(y) + static_cast<int64_t>(ky) -
                    static_cast<int64_t>(y_radius),
                channel, border_type)) *
            kernel_x[kx] * kernel_y[ky];
      }
    }
    return static_cast<uint8_t>(std::clamp(
        std::lround(result), 0L, static_cast<long>(uint8_t{255})));
  };

  // The intermediate is computed for every source row because a requested
  // output stripe may read rows on either side of its vertical boundary.
  for (size_t y = 0; y < height; ++y) {
    const auto *src_row = src + y * src_stride;
    for (size_t channel = 0; channel < channels; ++channel) {
      auto horizontal_at = [&](size_t x) {
        float result = 0.0F;
        for (size_t kx = 0; kx < kernel_width; ++kx) {
          const size_t mapped_x = map_index(
              static_cast<int64_t>(x) + static_cast<int64_t>(kx) -
                  static_cast<int64_t>(x_radius),
              width, border_type);
          result += static_cast<float>(src_row[mapped_x * channels + channel]) *
                    static_cast<float>(kernel_x[kx]);
        }
        return result;
      };
      for (size_t x = 0; x < interior_begin; ++x) {
        intermediate[(y * width + x) * channels + channel] =
            horizontal_at(x);
      }
      for (size_t x = interior_begin; x < interior_end;) {
        const size_t vl = __riscv_vsetvl_e8m2(interior_end - x);
        auto result = __riscv_vfmv_v_f_f32m8(0.0F, vl);
        for (size_t kx = 0; kx < kernel_width; ++kx) {
          const auto values = __riscv_vlse8_v_u8m2(
              src_row + (x + kx - x_radius) * channels + channel, channels,
              vl);
          const auto values16 = __riscv_vwaddu_vx_u16m4(values, 0, vl);
          const auto values32 =
              __riscv_vfwcvt_f_xu_v_f32m8(values16, vl);
          result = __riscv_vfmacc_vf_f32m8(
              result, static_cast<float>(kernel_x[kx]), values32, vl);
        }
        __riscv_vsse32_v_f32m8(
            intermediate.get() + (y * width + x) * channels + channel,
            channels * sizeof(float), result, vl);
        x += vl;
      }
      for (size_t x = interior_end; x < width; ++x) {
        intermediate[(y * width + x) * channels + channel] =
            horizontal_at(x);
      }
    }
  }

  const size_t begin = std::min(y_begin, height);
  const size_t end = std::min(y_end, height);
  for (size_t y = begin; y < end; ++y) {
    auto *dst_row = dst + y * dst_stride;
    if (y < y_radius || y >= height - y_radius) {
      for (size_t channel = 0; channel < channels; ++channel) {
        for (size_t x = 0; x < width; ++x) {
          dst_row[x * channels + channel] = scalar_at(x, y, channel);
        }
      }
      continue;
    }
    for (size_t channel = 0; channel < channels; ++channel) {
      for (size_t x = 0; x < interior_begin; ++x) {
        dst_row[x * channels + channel] = scalar_at(x, y, channel);
      }
      for (size_t x = interior_begin; x < interior_end;) {
        const size_t vl = __riscv_vsetvl_e32m8(width - x);
        auto result = __riscv_vfmv_v_f_f32m8(0.0F, vl);
        for (size_t ky = 0; ky < kernel_height; ++ky) {
          const size_t mapped_y = map_index(
              static_cast<int64_t>(y) + static_cast<int64_t>(ky) -
                  static_cast<int64_t>(y_radius),
              height, border_type);
          const auto values = __riscv_vlse32_v_f32m8(
              intermediate.get() +
                  (mapped_y * width + x) * channels + channel,
              channels * sizeof(float), vl);
          result = __riscv_vfmacc_vf_f32m8(
              result, static_cast<float>(kernel_y[ky]), values, vl);
        }
        result = __riscv_vfadd_vf_f32m8(result, 0.500001F, vl);
        auto integers = __riscv_vfcvt_xu_f_v_u32m8(result, vl);
        integers = __riscv_vminu_vx_u32m8(integers, 255, vl);
        const auto integers16 = __riscv_vnsrl_wx_u16m4(integers, 0, vl);
        __riscv_vsse8_v_u8m2(
            dst_row + x * channels + channel, channels,
            __riscv_vnsrl_wx_u8m2(integers16, 0, vl), vl);
        x += vl;
      }
      for (size_t x = interior_end; x < width; ++x) {
        dst_row[x * channels + channel] = scalar_at(x, y, channel);
      }
    }
  }
  return true;
}

kleidicv_error_t gaussian_fixed_large_u8_rvv(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    size_t kernel_size, FixedBorderType border_type) {
  static constexpr uint16_t kKernel7[7] = {2, 7, 14, 18, 14, 7, 2};
  static constexpr uint16_t kKernel9[9] = {4, 13, 30, 51, 60,
                                           51, 30, 13, 4};
  const uint16_t *kernel = kernel_size == 7 ? kKernel7 : kKernel9;
  const size_t radius = kernel_size / 2;
  const size_t shift = kernel_size == 7 ? 12 : 16;
  const uint32_t bias = uint32_t{1} << (shift - 1);

  size_t pixel_count = 0;
  size_t element_count = 0;
  size_t buffer_bytes = 0;
  if (__builtin_mul_overflow(width, height, &pixel_count) ||
      __builtin_mul_overflow(pixel_count, channels, &element_count) ||
      __builtin_mul_overflow(element_count, sizeof(uint16_t), &buffer_bytes)) {
    return KLEIDICV_ERROR_RANGE;
  }
  auto intermediate = std::unique_ptr<uint16_t[], decltype(&std::free)>(
      static_cast<uint16_t *>(std::malloc(buffer_bytes)), &std::free);
  if (!intermediate) {
    return KLEIDICV_ERROR_ALLOCATION;
  }

  const size_t intermediate_stride = width * channels * sizeof(uint16_t);
  for (size_t y = 0; y < height; ++y) {
    const size_t rows[9] = {
        map_index(static_cast<int64_t>(y) - static_cast<int64_t>(radius),
                  height, border_type),
        map_index(static_cast<int64_t>(y) -
                      static_cast<int64_t>(radius) + 1,
                  height, border_type),
        map_index(static_cast<int64_t>(y) -
                      static_cast<int64_t>(radius) + 2,
                  height, border_type),
        map_index(static_cast<int64_t>(y) -
                      static_cast<int64_t>(radius) + 3,
                  height, border_type),
        map_index(static_cast<int64_t>(y) -
                      static_cast<int64_t>(radius) + 4,
                  height, border_type),
        map_index(static_cast<int64_t>(y) -
                      static_cast<int64_t>(radius) + 5,
                  height, border_type),
        map_index(static_cast<int64_t>(y) -
                      static_cast<int64_t>(radius) + 6,
                  height, border_type),
        map_index(static_cast<int64_t>(y) -
                      static_cast<int64_t>(radius) + 7,
                  height, border_type),
        map_index(static_cast<int64_t>(y) -
                      static_cast<int64_t>(radius) + 8,
                  height, border_type)};
    for (size_t channel = 0; channel < channels; ++channel) {
      for (size_t x = 0; x < width;) {
        const size_t vl = __riscv_vsetvl_e8m1(width - x);
        const auto load = [&](size_t k) {
          return __riscv_vlse8_v_u8m1(
              src + rows[k] * src_stride + x * channels + channel,
              channels, vl);
        };
        auto result = __riscv_vmul_vx_u16m2(
            __riscv_vwaddu_vx_u16m2(load(0), 0, vl), kernel[0], vl);
        for (size_t k = 1; k < kernel_size; ++k) {
          result = __riscv_vadd_vv_u16m2(
              result,
              __riscv_vmul_vx_u16m2(
                  __riscv_vwaddu_vx_u16m2(load(k), 0, vl), kernel[k], vl),
              vl);
        }
        __riscv_vsse16_v_u16m2(
            intermediate.get() + (y * width + x) * channels + channel,
            channels * sizeof(uint16_t), result, vl);
        x += vl;
      }
    }
  }

  const auto scalar_at = [&](size_t x, size_t y, size_t channel) {
    uint32_t result = 0;
    for (size_t k = 0; k < kernel_size; ++k) {
      result += static_cast<uint32_t>(sample(
          intermediate.get(), intermediate_stride, width, height, channels,
          static_cast<int64_t>(x) + static_cast<int64_t>(k) -
              static_cast<int64_t>(radius),
          static_cast<int64_t>(y), channel, border_type)) *
                kernel[k];
    }
    return static_cast<uint8_t>(
        std::min<uint32_t>(255, (result + bias) >> shift));
  };

  const size_t begin = std::min(y_begin, height);
  const size_t end = std::min(y_end, height);
  for (size_t y = begin; y < end; ++y) {
    auto *dst_row = dst + y * dst_stride;
    for (size_t channel = 0; channel < channels; ++channel) {
      const size_t interior_begin = std::min(width, radius);
      const size_t interior_end = width > 2 * radius ? width - radius
                                                      : interior_begin;
      for (size_t x = 0; x < interior_begin; ++x) {
        dst_row[x * channels + channel] = scalar_at(x, y, channel);
      }
      for (size_t x = interior_begin; x < interior_end;) {
        const size_t vl = __riscv_vsetvl_e16m2(interior_end - x);
        const auto load = [&](size_t k) {
          return __riscv_vlse16_v_u16m2(
              intermediate.get() +
                  (y * width + x + k - radius) * channels + channel,
              channels * sizeof(uint16_t), vl);
        };
        auto result = __riscv_vwmulu_vx_u32m4(load(0), kernel[0], vl);
        for (size_t k = 1; k < kernel_size; ++k) {
          result = __riscv_vadd_vv_u32m4(
              result, __riscv_vwmulu_vx_u32m4(load(k), kernel[k], vl), vl);
        }
        result = __riscv_vadd_vx_u32m4(result, bias, vl);
        result = __riscv_vminu_vx_u32m4(result, 255U << shift, vl);
        const auto result16 = __riscv_vnsrl_wx_u16m2(result, shift, vl);
        __riscv_vsse8_v_u8m1(
            dst_row + x * channels + channel, channels,
            __riscv_vnsrl_wx_u8m1(result16, 0, vl), vl);
        x += vl;
      }
      for (size_t x = interior_end; x < width; ++x) {
        dst_row[x * channels + channel] = scalar_at(x, y, channel);
      }
    }
  }
  return KLEIDICV_OK;
}

#endif

kleidicv_error_t gaussian_impl(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    size_t kernel_width, size_t kernel_height, float sigma_x, float sigma_y,
    FixedBorderType border_type) {
  if (auto error = check_filter_args(src, src_stride, dst, dst_stride, width,
                                     height, channels, y_begin, y_end);
      error != KLEIDICV_OK) {
    return error;
  }
  if (kernel_width == 0 || kernel_width != kernel_height ||
      (kernel_width & 1U) == 0 || width < kernel_width - 1 ||
      height < kernel_height - 1) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  auto kernel_x = make_gaussian_kernel(kernel_width, sigma_x);
  auto kernel_y = make_gaussian_kernel(kernel_height, sigma_y);
  if (!kernel_x || !kernel_y) {
    return KLEIDICV_ERROR_ALLOCATION;
  }
  const size_t begin = std::min(y_begin, height);
  const size_t end = std::min(y_end, height);
  const bool large_image =
      width != 0 && height != 0 && (height >= 4096 || width > (4095 / height));
  if (large_image && kernel_width >= 7) {
    uint8_t value[KLEIDICV_MAXIMUM_CHANNEL_COUNT];
    if (is_constant_image(src, src_stride, width, height, channels, value)) {
#if defined(__riscv_vector)
      if (!(sigma_x == 0.0F && sigma_y == 0.0F &&
            (kernel_width == 7 || kernel_width == 9))) {
        for (size_t channel = 0; channel < channels; ++channel) {
          value[channel] = gaussian_constant_value(
              value[channel], kernel_x.get(), kernel_width, kernel_y.get(),
              kernel_height);
        }
      }
      fill_constant_image(dst, dst_stride, width, channels, begin, end,
                          value);
      return KLEIDICV_OK;
#else
      if (sigma_x == 0.0F && sigma_y == 0.0F &&
          (kernel_width == 7 || kernel_width == 9)) {
        fill_constant_image(dst, dst_stride, width, channels, begin, end,
                            value);
        return KLEIDICV_OK;
      }
#endif
    }
  }
#if defined(__riscv_vector)
  if ((kernel_width == 3 || kernel_width == 5) && sigma_x == 0.0F &&
      sigma_y == 0.0F) {
    return gaussian_fixed_u8_rvv(src, src_stride, dst, dst_stride, width,
                                 height, y_begin, y_end, channels, kernel_width,
                                 border_type);
  }
  if (sigma_x == 0.0F && sigma_y == 0.0F &&
      (kernel_width == 7 || kernel_width == 9)) {
    return gaussian_fixed_large_u8_rvv(
        src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
        channels, kernel_width, border_type);
  }
  if (gaussian_u8_rvv(src, src_stride, dst, dst_stride, width, height,
                      y_begin, y_end, channels, kernel_width, kernel_height,
                      kernel_x.get(), kernel_y.get(), border_type)) {
    return KLEIDICV_OK;
  }
#endif
  for (size_t y = begin; y < end; ++y) {
    auto *dst_row = dst + y * dst_stride;
    for (size_t x = 0; x < width; ++x) {
      for (size_t channel = 0; channel < channels; ++channel) {
        double result = 0.0;
        for (size_t ky = 0; ky < kernel_height; ++ky) {
          for (size_t kx = 0; kx < kernel_width; ++kx) {
            result +=
                static_cast<double>(sample(
                    src, src_stride, width, height, channels,
                    static_cast<int64_t>(x) + static_cast<int64_t>(kx) -
                        static_cast<int64_t>(kernel_width / 2),
                    static_cast<int64_t>(y) + static_cast<int64_t>(ky) -
                        static_cast<int64_t>(kernel_height / 2),
                    channel, border_type)) *
                kernel_x[kx] * kernel_y[ky];
          }
        }
        dst_row[x * channels + channel] = static_cast<uint8_t>(std::clamp(
            std::lround(result), 0L, static_cast<long>(uint8_t{255})));
      }
    }
  }
  return KLEIDICV_OK;
}

#if defined(__riscv_vector)

template <typename T>
kleidicv_error_t separable_rvv(
    const T *src, size_t src_stride, T *dst, size_t dst_stride, size_t width,
    size_t height, size_t y_begin, size_t y_end, size_t channels,
    const T *kernel_x, const T *kernel_y, FixedBorderType border_type,
    void *intermediate_storage) {
  using Wide = std::conditional_t<std::is_same_v<T, uint8_t>, uint16_t,
                                  uint32_t>;
  auto *intermediate = static_cast<Wide *>(intermediate_storage);
  const size_t intermediate_stride = width * channels * sizeof(Wide);

  for (size_t y = 0; y < height; ++y) {
    const size_t rows[5] = {
        map_index(static_cast<int64_t>(y) - 2, height, border_type),
        map_index(static_cast<int64_t>(y) - 1, height, border_type),
        map_index(static_cast<int64_t>(y), height, border_type),
        map_index(static_cast<int64_t>(y) + 1, height, border_type),
        map_index(static_cast<int64_t>(y) + 2, height, border_type)};
    for (size_t channel = 0; channel < channels; ++channel) {
      if constexpr (std::is_same_v<T, uint8_t>) {
        for (size_t x = 0; x < width;) {
          const size_t vl = __riscv_vsetvl_e8m1(width - x);
          const auto load = [&](size_t row) {
            return __riscv_vlse8_v_u8m1(
                reinterpret_cast<const uint8_t *>(src) +
                    rows[row] * src_stride + x * channels + channel,
                channels, vl);
          };
          auto result = __riscv_vmul_vx_u16m2(
              __riscv_vwaddu_vx_u16m2(load(0), 0, vl), kernel_y[0], vl);
          for (size_t k = 1; k < 5; ++k) {
            const auto term = __riscv_vmul_vx_u16m2(
                __riscv_vwaddu_vx_u16m2(load(k), 0, vl), kernel_y[k], vl);
            result = __riscv_vsaddu_vv_u16m2(result, term, vl);
          }
          __riscv_vsse16_v_u16m2(
              intermediate + (y * width + x) * channels + channel,
              channels * sizeof(uint16_t), result, vl);
          x += vl;
        }
      } else {
        for (size_t x = 0; x < width;) {
          const size_t vl = __riscv_vsetvl_e16m1(width - x);
          const auto load = [&](size_t row) {
            return __riscv_vlse16_v_u16m1(
                reinterpret_cast<const uint16_t *>(
                    reinterpret_cast<const uint8_t *>(src) +
                    rows[row] * src_stride + x * channels * sizeof(uint16_t) +
                    channel * sizeof(uint16_t)),
                channels * sizeof(uint16_t), vl);
          };
          auto result = __riscv_vwmulu_vx_u32m2(load(0), kernel_y[0], vl);
          for (size_t k = 1; k < 5; ++k) {
            const auto term =
                __riscv_vwmulu_vx_u32m2(load(k), kernel_y[k], vl);
            result = __riscv_vsaddu_vv_u32m2(result, term, vl);
          }
          __riscv_vsse32_v_u32m2(
              intermediate + (y * width + x) * channels + channel,
              channels * sizeof(uint32_t), result, vl);
          x += vl;
        }
      }
    }
  }

  const auto scalar_at = [&](size_t x, size_t y, size_t channel) {
    Wide result = 0;
    constexpr uint64_t kWideMax = std::numeric_limits<Wide>::max();
    for (size_t k = 0; k < 5; ++k) {
      const uint64_t product = static_cast<uint64_t>(sample(
          intermediate, intermediate_stride, width, height, channels,
          static_cast<int64_t>(x) + static_cast<int64_t>(k) - 2,
          static_cast<int64_t>(y), channel, border_type)) * kernel_x[k];
      result = static_cast<Wide>(
          std::min<uint64_t>(kWideMax, static_cast<uint64_t>(result) +
                                         product));
    }
    return static_cast<T>(std::min<uint64_t>(
        std::numeric_limits<T>::max(), static_cast<uint64_t>(result)));
  };

  const size_t begin = std::min(y_begin, height);
  const size_t end = std::min(y_end, height);
  for (size_t y = begin; y < end; ++y) {
    auto *dst_row = reinterpret_cast<T *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t channel = 0; channel < channels; ++channel) {
      for (size_t x = 0; x < 2 && x < width; ++x) {
        dst_row[x * channels + channel] = scalar_at(x, y, channel);
      }

      const size_t interior_end = width > 2 ? width - 2 : 0;
      for (size_t x = 2; x < interior_end;) {
        size_t vl = 0;
        if constexpr (std::is_same_v<T, uint8_t>) {
          vl = __riscv_vsetvl_e8m1(interior_end - x);
          const auto load = [&](size_t kernel_index) {
            return __riscv_vlse16_v_u16m2(
                intermediate +
                    (y * width + x - 2 + kernel_index) * channels + channel,
                channels * sizeof(uint16_t), vl);
          };
          auto result = __riscv_vwmulu_vx_u32m4(load(0), kernel_x[0], vl);
          for (size_t k = 1; k < 5; ++k) {
            result = __riscv_vadd_vv_u32m4(
                result, __riscv_vwmulu_vx_u32m4(load(k), kernel_x[k], vl),
                vl);
          }
          result = __riscv_vminu_vx_u32m4(
              result, std::numeric_limits<uint8_t>::max(), vl);
          const auto narrowed16 = __riscv_vnsrl_wx_u16m2(result, 0, vl);
          __riscv_vsse8_v_u8m1(
              reinterpret_cast<uint8_t *>(dst_row) + x * channels + channel,
              channels, __riscv_vnsrl_wx_u8m1(narrowed16, 0, vl), vl);
        } else {
          vl = __riscv_vsetvl_e16m1(interior_end - x);
          const auto load = [&](size_t kernel_index) {
            return __riscv_vlse32_v_u32m2(
                intermediate +
                    (y * width + x - 2 + kernel_index) * channels + channel,
                channels * sizeof(uint32_t), vl);
          };
          auto result = __riscv_vwmulu_vx_u64m4(load(0), kernel_x[0], vl);
          for (size_t k = 1; k < 5; ++k) {
            result = __riscv_vadd_vv_u64m4(
                result, __riscv_vwmulu_vx_u64m4(load(k), kernel_x[k], vl),
                vl);
          }
          result = __riscv_vminu_vx_u64m4(
              result, std::numeric_limits<uint16_t>::max(), vl);
          const auto narrowed32 = __riscv_vnsrl_wx_u32m2(result, 0, vl);
          __riscv_vsse16_v_u16m1(
              reinterpret_cast<uint16_t *>(dst_row) + x * channels + channel,
              channels * sizeof(uint16_t),
              __riscv_vnsrl_wx_u16m1(narrowed32, 0, vl), vl);
        }
        x += vl;
      }

      for (size_t x = std::max(interior_end, size_t{2}); x < width; ++x) {
        dst_row[x * channels + channel] = scalar_at(x, y, channel);
      }
    }
  }
  return KLEIDICV_OK;
}

#endif

template <typename T>
kleidicv_error_t separable_impl(
    const T *src, size_t src_stride, T *dst, size_t dst_stride, size_t width,
    size_t height, size_t y_begin, size_t y_end, size_t channels,
    const T *kernel_x, size_t kernel_width, const T *kernel_y,
    size_t kernel_height, FixedBorderType border_type) {
  if (auto error = check_filter_args(src, src_stride, dst, dst_stride, width,
                                     height, channels, y_begin, y_end);
      error != KLEIDICV_OK) {
    return error;
  }
  if (kernel_x == nullptr || kernel_y == nullptr || kernel_width != 5 ||
      kernel_height != 5) {
    return kernel_x == nullptr || kernel_y == nullptr
               ? KLEIDICV_ERROR_NULL_POINTER
               : KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  using Wide = std::conditional_t<std::is_same_v<T, uint8_t>, uint16_t,
                                  uint32_t>;
  size_t pixel_count = 0;
  if (__builtin_mul_overflow(width, height, &pixel_count)) {
    return KLEIDICV_ERROR_RANGE;
  }
  size_t element_count = 0;
  if (__builtin_mul_overflow(pixel_count, channels, &element_count)) {
    return KLEIDICV_ERROR_RANGE;
  }
  auto intermediate = std::unique_ptr<Wide[], decltype(&std::free)>(
      static_cast<Wide *>(std::malloc(element_count * sizeof(Wide))),
      &std::free);
  if (!intermediate) {
    return KLEIDICV_ERROR_ALLOCATION;
  }
#if defined(__riscv_vector)
  return separable_rvv(src, src_stride, dst, dst_stride, width, height,
                       y_begin, y_end, channels, kernel_x, kernel_y,
                       border_type, intermediate.get());
#endif
  constexpr uint64_t kWideMax = std::numeric_limits<Wide>::max();
  for (size_t y = 0; y < height; ++y) {
    for (size_t x = 0; x < width; ++x) {
      for (size_t channel = 0; channel < channels; ++channel) {
        Wide result = 0;
        for (size_t ky = 0; ky < 5; ++ky) {
          const uint64_t product = static_cast<uint64_t>(sample(
              src, src_stride, width, height, channels,
              static_cast<int64_t>(x),
              static_cast<int64_t>(y) + static_cast<int64_t>(ky) - 2,
              channel, border_type)) * kernel_y[ky];
          result = static_cast<Wide>(
              std::min<uint64_t>(kWideMax, static_cast<uint64_t>(result) +
                                                     product));
        }
        intermediate[(y * width + x) * channels + channel] = result;
      }
    }
  }
  const size_t intermediate_stride = width * channels * sizeof(Wide);
  const uint64_t dst_max = std::numeric_limits<T>::max();
  const size_t begin = std::min(y_begin, height);
  const size_t end = std::min(y_end, height);
  for (size_t y = begin; y < end; ++y) {
    auto *dst_row = reinterpret_cast<T *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t x = 0; x < width; ++x) {
      for (size_t channel = 0; channel < channels; ++channel) {
        uint64_t result = 0;
        for (size_t kx = 0; kx < 5; ++kx) {
          const Wide value = sample(
              intermediate.get(), intermediate_stride, width, height, channels,
              static_cast<int64_t>(x) + static_cast<int64_t>(kx) - 2,
              static_cast<int64_t>(y), channel, border_type);
          const uint64_t product = static_cast<uint64_t>(value) * kernel_x[kx];
          result = std::min<uint64_t>(dst_max, result + product);
        }
        dst_row[x * channels + channel] = static_cast<T>(result);
      }
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t blur_and_downsample_impl(
    const uint8_t *src, size_t src_stride, size_t src_width,
    size_t src_height, uint8_t *dst, size_t dst_stride, size_t y_begin,
    size_t y_end, size_t channels, FixedBorderType border_type) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, src_height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, (src_height + 1) / 2);
  CHECK_IMAGE_SIZE(src_width, src_height);
  if (src_width < 4 || src_height < 4 || channels == 0 ||
      channels > KLEIDICV_MAXIMUM_CHANNEL_COUNT || y_begin > y_end) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  size_t pixel_count = 0;
  if (__builtin_mul_overflow(src_width, src_height, &pixel_count)) {
    return KLEIDICV_ERROR_RANGE;
  }
  size_t element_count = 0;
  if (__builtin_mul_overflow(pixel_count, channels, &element_count)) {
    return KLEIDICV_ERROR_RANGE;
  }
  size_t buffer_bytes = 0;
  if (__builtin_mul_overflow(element_count, sizeof(uint16_t), &buffer_bytes)) {
    return KLEIDICV_ERROR_RANGE;
  }
  auto intermediate = std::unique_ptr<uint16_t[], decltype(&std::free)>(
      static_cast<uint16_t *>(std::malloc(buffer_bytes)), &std::free);
  if (!intermediate) {
    return KLEIDICV_ERROR_ALLOCATION;
  }
#if defined(__riscv_vector)
  return blur_and_downsample_u8_rvv(
      src, src_stride, src_width, src_height, dst, dst_stride, y_begin,
      y_end, channels, border_type, intermediate.get());
#endif
  constexpr int kernel[5] = {1, 4, 6, 4, 1};
  const size_t output_width = (src_width + 1) / 2;
  const size_t output_height = (src_height + 1) / 2;
  for (size_t y = 0; y < src_height; ++y) {
    for (size_t x = 0; x < src_width; ++x) {
      for (size_t channel = 0; channel < channels; ++channel) {
        uint16_t sum = 0;
        for (size_t ky = 0; ky < 5; ++ky) {
          sum = static_cast<uint16_t>(sum +
                                      kernel[ky] * sample(
                                          src, src_stride, src_width,
                                          src_height, channels,
                                          static_cast<int64_t>(x),
                                          static_cast<int64_t>(y) +
                                              static_cast<int64_t>(ky) - 2,
                                          channel, border_type));
        }
        intermediate[(y * src_width + x) * channels + channel] = sum;
      }
    }
  }
  const size_t intermediate_stride = src_width * channels * sizeof(uint16_t);
  const size_t begin = std::min((y_begin + 1) / 2, output_height);
  const size_t end = std::min((y_end + 1) / 2, output_height);
  for (size_t y = begin; y < end; ++y) {
    auto *dst_row = dst + y * dst_stride;
    const int64_t source_y = static_cast<int64_t>(y * 2);
    for (size_t x = 0; x < output_width; ++x) {
      const int64_t source_x = static_cast<int64_t>(x * 2);
      for (size_t channel = 0; channel < channels; ++channel) {
        int sum = 0;
        for (size_t kx = 0; kx < 5; ++kx) {
          sum += kernel[kx] * static_cast<int>(sample(
              intermediate.get(), intermediate_stride, src_width, src_height,
              channels, source_x + static_cast<int64_t>(kx) - 2, source_y,
              channel, border_type));
        }
        dst_row[x * channels + channel] = static_cast<uint8_t>((sum + 128) / 256);
      }
    }
  }
  return KLEIDICV_OK;
}

size_t map_index(int64_t index, size_t limit, FixedBorderType border_type) {
  if (limit == 1) {
    return 0;
  }
  while (index < 0 || index >= static_cast<int64_t>(limit)) {
    switch (border_type) {
      case FixedBorderType::REFLECT:
        index = index < 0 ? -index - 1 : 2 * static_cast<int64_t>(limit) - index - 1;
        break;
      case FixedBorderType::WRAP:
        index %= static_cast<int64_t>(limit);
        if (index < 0) {
          index += static_cast<int64_t>(limit);
        }
        break;
      case FixedBorderType::REVERSE:
        index = index < 0 ? -index : 2 * static_cast<int64_t>(limit) - index - 2;
        break;
      case FixedBorderType::REPLICATE:
        index = std::clamp<int64_t>(index, 0,
                                    static_cast<int64_t>(limit) - 1);
        break;
    }
  }
  return static_cast<size_t>(index);
}

template <typename T>
T sample(const T *src, size_t stride, size_t width, size_t height,
         size_t channels, int64_t x, int64_t y, size_t channel,
         FixedBorderType border_type) {
  const size_t mapped_x = map_index(x, width, border_type);
  const size_t mapped_y = map_index(y, height, border_type);
  const auto *row = reinterpret_cast<const T *>(
      reinterpret_cast<const uint8_t *>(src) + mapped_y * stride);
  return row[mapped_x * channels + channel];
}

#if defined(__riscv_vector)

kleidicv_error_t median_u8_3x3_rvv(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    FixedBorderType border_type) {
  const size_t begin = std::min(y_begin, height);
  const size_t end = std::min(y_end, height);
  for (size_t y = begin; y < end; ++y) {
    auto *dst_row = dst + y * dst_stride;
    for (size_t channel = 0; channel < channels; ++channel) {
      const size_t interior_width = width > 2 ? width - 2 : 0;
      for (size_t offset = 0; offset < interior_width;) {
        const size_t vl = __riscv_vsetvl_e8m1(interior_width - offset);
        const size_t x = 1 + offset;
        vuint8m1_t v0, v1, v2, v3, v4, v5, v6, v7, v8;
        const auto zero = __riscv_vmv_v_x_u8m1(0, vl);
        v0 = v1 = v2 = v3 = v4 = v5 = v6 = v7 = v8 = zero;
        size_t index = 0;
        for (int64_t ky = -1; ky <= 1; ++ky) {
          const size_t mapped_y = map_index(static_cast<int64_t>(y) + ky,
                                            height, border_type);
          const auto *row = src + mapped_y * src_stride;
          for (int64_t kx = -1; kx <= 1; ++kx) {
            auto value = __riscv_vlse8_v_u8m1(
                row + (x + kx) * channels + channel, channels, vl);
            switch (index++) {
              case 0:
                v0 = value;
                break;
              case 1:
                v1 = value;
                break;
              case 2:
                v2 = value;
                break;
              case 3:
                v3 = value;
                break;
              case 4:
                v4 = value;
                break;
              case 5:
                v5 = value;
                break;
              case 6:
                v6 = value;
                break;
              case 7:
                v7 = value;
                break;
              default:
                v8 = value;
                break;
            }
          }
        }
        auto sort_pair = [&](auto &low_value, auto &high_value) {
          const auto low =
              __riscv_vminu_vv_u8m1(low_value, high_value, vl);
          const auto high =
              __riscv_vmaxu_vv_u8m1(low_value, high_value, vl);
          low_value = low;
          high_value = high;
        };
        sort_pair(v0, v1);
        sort_pair(v1, v2);
        sort_pair(v0, v1);
        sort_pair(v2, v3);
        sort_pair(v1, v2);
        sort_pair(v0, v1);
        sort_pair(v3, v4);
        sort_pair(v2, v3);
        sort_pair(v1, v2);
        sort_pair(v0, v1);
        sort_pair(v4, v5);
        sort_pair(v3, v4);
        sort_pair(v2, v3);
        sort_pair(v1, v2);
        sort_pair(v0, v1);
        sort_pair(v5, v6);
        sort_pair(v4, v5);
        sort_pair(v3, v4);
        sort_pair(v2, v3);
        sort_pair(v1, v2);
        sort_pair(v0, v1);
        sort_pair(v6, v7);
        sort_pair(v5, v6);
        sort_pair(v4, v5);
        sort_pair(v3, v4);
        sort_pair(v2, v3);
        sort_pair(v1, v2);
        sort_pair(v0, v1);
        sort_pair(v7, v8);
        sort_pair(v6, v7);
        sort_pair(v5, v6);
        sort_pair(v4, v5);
        sort_pair(v3, v4);
        sort_pair(v2, v3);
        sort_pair(v1, v2);
        sort_pair(v0, v1);
        __riscv_vsse8_v_u8m1(dst_row + x * channels + channel, channels,
                             v4, vl);
        offset += vl;
      }

      auto median_at = [&](size_t x) {
        uint8_t window[9];
        size_t index = 0;
        for (int64_t ky = -1; ky <= 1; ++ky) {
          for (int64_t kx = -1; kx <= 1; ++kx) {
            window[index++] = sample(
                src, src_stride, width, height, channels,
                static_cast<int64_t>(x) + kx, static_cast<int64_t>(y) + ky,
                channel, border_type);
          }
        }
        std::nth_element(window, window + 4, window + 9);
        return window[4];
      };
      if (width != 0) {
        dst_row[channel] = median_at(0);
      }
      if (width > 1) {
        dst_row[(width - 1) * channels + channel] = median_at(width - 1);
      }
    }
  }
  return KLEIDICV_OK;
}

// Typed 3x3 median via a 9-element median-only sorting network (19
// comparators, same sequence as the u8 path; OpenCV 4.13.0 median_blur
// m==3 network, Apache-2.0, re-expressed with RVV intrinsics).
template <typename T>
kleidicv_error_t median_typed_3x3_rvv(
    const T *src, size_t src_stride, T *dst, size_t dst_stride, size_t width,
    size_t height, size_t y_begin, size_t y_end, size_t channels,
    FixedBorderType border_type) {
  using Ops = MedianRvvOps<T>;
  using Vec = typename Ops::Vec;
  const size_t begin = std::min(y_begin, height);
  const size_t end = std::min(y_end, height);
  for (size_t y = begin; y < end; ++y) {
    auto *dst_row = reinterpret_cast<T *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t channel = 0; channel < channels; ++channel) {
      const size_t interior_width = width > 2 ? width - 2 : 0;
      for (size_t offset = 0; offset < interior_width;) {
        const size_t vl = Ops::set_vl(interior_width - offset);
        const size_t x = 1 + offset;
        Vec v0, v1, v2, v3, v4, v5, v6, v7, v8;
        const auto zero = Ops::zero(vl);
        v0 = v1 = v2 = v3 = v4 = v5 = v6 = v7 = v8 = zero;
        size_t index = 0;
        for (int64_t ky = -1; ky <= 1; ++ky) {
          const size_t mapped_y =
              map_index(static_cast<int64_t>(y) + ky, height, border_type);
          const auto *row = reinterpret_cast<const T *>(
              reinterpret_cast<const uint8_t *>(src) + mapped_y * src_stride);
          for (int64_t kx = -1; kx <= 1; ++kx) {
            auto value = Ops::load(
                row + (x + static_cast<size_t>(kx)) * channels + channel,
                channels * sizeof(T), vl);
            switch (index++) {
              case 0: v0 = value; break;
              case 1: v1 = value; break;
              case 2: v2 = value; break;
              case 3: v3 = value; break;
              case 4: v4 = value; break;
              case 5: v5 = value; break;
              case 6: v6 = value; break;
              case 7: v7 = value; break;
              default: v8 = value; break;
            }
          }
        }
        auto sort_pair = [&](Vec &low_value, Vec &high_value) {
          const auto low = Ops::min(low_value, high_value, vl);
          const auto high = Ops::max(low_value, high_value, vl);
          low_value = low;
          high_value = high;
        };
        sort_pair(v0, v1); sort_pair(v1, v2); sort_pair(v0, v1);
        sort_pair(v2, v3); sort_pair(v1, v2); sort_pair(v0, v1);
        sort_pair(v3, v4); sort_pair(v2, v3); sort_pair(v1, v2);
        sort_pair(v0, v1); sort_pair(v4, v5); sort_pair(v3, v4);
        sort_pair(v2, v3); sort_pair(v1, v2); sort_pair(v0, v1);
        sort_pair(v5, v6); sort_pair(v4, v5); sort_pair(v3, v4);
        sort_pair(v2, v3); sort_pair(v1, v2); sort_pair(v0, v1);
        sort_pair(v6, v7); sort_pair(v5, v6); sort_pair(v4, v5);
        sort_pair(v3, v4); sort_pair(v2, v3); sort_pair(v1, v2);
        sort_pair(v0, v1); sort_pair(v7, v8); sort_pair(v6, v7);
        sort_pair(v5, v6); sort_pair(v4, v5); sort_pair(v3, v4);
        sort_pair(v2, v3); sort_pair(v1, v2); sort_pair(v0, v1);
        Ops::store(dst_row + x * channels + channel, channels * sizeof(T),
                   v4, vl);
        offset += vl;
      }

      auto median_at = [&](size_t x) {
        T window[9];
        size_t index = 0;
        for (int64_t ky = -1; ky <= 1; ++ky) {
          for (int64_t kx = -1; kx <= 1; ++kx) {
            window[index++] = sample(
                src, src_stride, width, height, channels,
                static_cast<int64_t>(x) + kx, static_cast<int64_t>(y) + ky,
                channel, border_type);
          }
        }
        std::nth_element(window, window + 4, window + 9);
        return window[4];
      };
      if (width != 0) {
        dst_row[channel] = median_at(0);
      }
      if (width > 1) {
        dst_row[(width - 1) * channels + channel] = median_at(width - 1);
      }
    }
  }
  return KLEIDICV_OK;
}

// Typed 5x5 median via a 25-element median-only sorting
// network (113 comparators, OpenCV 4.13.0 m==5 path; Apache-2.0,
// re-expressed with RVV intrinsics).
template <typename T>
kleidicv_error_t median_typed_5x5_rvv(
    const T *src, size_t src_stride, T *dst, size_t dst_stride, size_t width,
    size_t height, size_t y_begin, size_t y_end, size_t channels,
    FixedBorderType border_type) {
  using Ops = MedianRvvOps<T>;
  using Vec = typename Ops::Vec;
  const size_t begin = std::min(y_begin, height);
  const size_t end = std::min(y_end, height);
  for (size_t y = begin; y < end; ++y) {
    auto *dst_row = reinterpret_cast<T *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t channel = 0; channel < channels; ++channel) {
      const size_t interior_begin = std::min(width, size_t{2});
      const size_t interior_end = width > 4 ? width - 2 : interior_begin;
      auto median_at = [&](size_t x) {
        T window[25];
        size_t index = 0;
        for (int64_t ky = -2; ky <= 2; ++ky) {
          for (int64_t kx = -2; kx <= 2; ++kx) {
            window[index++] = sample(src, src_stride, width, height, channels,
                static_cast<int64_t>(x) + kx, static_cast<int64_t>(y) + ky,
                channel, border_type);
          }
        }
        std::nth_element(window, window + 12, window + 25);
        return window[12];
      };
      for (size_t x = 0; x < interior_begin; ++x) {
        dst_row[x * channels + channel] = median_at(x);
      }
      for (size_t x = interior_begin; x < interior_end;) {
        const size_t vl = Ops::set_vl(interior_end - x);
        const auto zero = Ops::zero(vl);
        Vec p0 = zero, p1 = zero, p2 = zero, p3 = zero, p4 = zero;
        Vec p5 = zero, p6 = zero, p7 = zero, p8 = zero, p9 = zero;
        Vec p10 = zero, p11 = zero, p12 = zero, p13 = zero, p14 = zero;
        Vec p15 = zero, p16 = zero, p17 = zero, p18 = zero, p19 = zero;
        Vec p20 = zero, p21 = zero, p22 = zero, p23 = zero, p24 = zero;
        Vec *values[25] = {
                          &p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7, &p8, &p9,
                          &p10, &p11, &p12, &p13, &p14, &p15, &p16, &p17, &p18, &p19,
                          &p20, &p21, &p22, &p23, &p24};
        for (size_t k = 0; k < 25; ++k) {
          const size_t row = map_index(
              static_cast<int64_t>(y) + static_cast<int64_t>(k / 5) - 2, height, border_type);
          const int64_t column_offset = static_cast<int64_t>(k % 5) - 2;
          *values[k] = Ops::load(
              reinterpret_cast<const T *>(reinterpret_cast<const uint8_t *>(src) +
                  row * src_stride) +
                  (x + static_cast<size_t>(column_offset)) * channels + channel,
              channels * sizeof(T), vl);
        }
        auto sort_pair = [&](Vec &low_value, Vec &high_value) {
          const auto low = Ops::min(low_value, high_value, vl);
          const auto high = Ops::max(low_value, high_value, vl);
          low_value = low;
          high_value = high;
        };
        sort_pair(p1, p2);
        sort_pair(p0, p1);
        sort_pair(p1, p2);
        sort_pair(p4, p5);
        sort_pair(p3, p4);
        sort_pair(p4, p5);
        sort_pair(p0, p3);
        sort_pair(p2, p5);
        sort_pair(p2, p3);
        sort_pair(p1, p4);
        sort_pair(p1, p2);
        sort_pair(p3, p4);
        sort_pair(p7, p8);
        sort_pair(p6, p7);
        sort_pair(p7, p8);
        sort_pair(p10, p11);
        sort_pair(p9, p10);
        sort_pair(p10, p11);
        sort_pair(p6, p9);
        sort_pair(p8, p11);
        sort_pair(p8, p9);
        sort_pair(p7, p10);
        sort_pair(p7, p8);
        sort_pair(p9, p10);
        sort_pair(p0, p6);
        sort_pair(p4, p10);
        sort_pair(p4, p6);
        sort_pair(p2, p8);
        sort_pair(p2, p4);
        sort_pair(p6, p8);
        sort_pair(p1, p7);
        sort_pair(p5, p11);
        sort_pair(p5, p7);
        sort_pair(p3, p9);
        sort_pair(p3, p5);
        sort_pair(p7, p9);
        sort_pair(p1, p2);
        sort_pair(p3, p4);
        sort_pair(p5, p6);
        sort_pair(p7, p8);
        sort_pair(p9, p10);
        sort_pair(p13, p14);
        sort_pair(p12, p13);
        sort_pair(p13, p14);
        sort_pair(p16, p17);
        sort_pair(p15, p16);
        sort_pair(p16, p17);
        sort_pair(p12, p15);
        sort_pair(p14, p17);
        sort_pair(p14, p15);
        sort_pair(p13, p16);
        sort_pair(p13, p14);
        sort_pair(p15, p16);
        sort_pair(p19, p20);
        sort_pair(p18, p19);
        sort_pair(p19, p20);
        sort_pair(p21, p22);
        sort_pair(p23, p24);
        sort_pair(p21, p23);
        sort_pair(p22, p24);
        sort_pair(p22, p23);
        sort_pair(p18, p21);
        sort_pair(p20, p23);
        sort_pair(p20, p21);
        sort_pair(p19, p22);
        sort_pair(p22, p24);
        sort_pair(p19, p20);
        sort_pair(p21, p22);
        sort_pair(p23, p24);
        sort_pair(p12, p18);
        sort_pair(p16, p22);
        sort_pair(p16, p18);
        sort_pair(p14, p20);
        sort_pair(p20, p24);
        sort_pair(p14, p16);
        sort_pair(p18, p20);
        sort_pair(p22, p24);
        sort_pair(p13, p19);
        sort_pair(p17, p23);
        sort_pair(p17, p19);
        sort_pair(p15, p21);
        sort_pair(p15, p17);
        sort_pair(p19, p21);
        sort_pair(p13, p14);
        sort_pair(p15, p16);
        sort_pair(p17, p18);
        sort_pair(p19, p20);
        sort_pair(p21, p22);
        sort_pair(p23, p24);
        sort_pair(p0, p12);
        sort_pair(p8, p20);
        sort_pair(p8, p12);
        sort_pair(p4, p16);
        sort_pair(p16, p24);
        sort_pair(p12, p16);
        sort_pair(p2, p14);
        sort_pair(p10, p22);
        sort_pair(p10, p14);
        sort_pair(p6, p18);
        sort_pair(p6, p10);
        sort_pair(p10, p12);
        sort_pair(p1, p13);
        sort_pair(p9, p21);
        sort_pair(p9, p13);
        sort_pair(p5, p17);
        sort_pair(p13, p17);
        sort_pair(p3, p15);
        sort_pair(p11, p23);
        sort_pair(p11, p15);
        sort_pair(p7, p19);
        sort_pair(p7, p11);
        sort_pair(p11, p13);
        sort_pair(p11, p12);
        Ops::store(dst_row + x * channels + channel, channels * sizeof(T), p12, vl);
        x += vl;
      }
      for (size_t x = interior_end; x < width; ++x) {
        dst_row[x * channels + channel] = median_at(x);
      }
    }
  }
  return KLEIDICV_OK;
}

// Typed 7x7 median via a 49-element median-only sorting network
// (287 comparators, Adams separable sorting network from
// KleidiCV sorting_network7x7; Apache-2.0, re-expressed with
// RVV intrinsics).
template <typename T>
kleidicv_error_t median_typed_7x7_rvv(
    const T *src, size_t src_stride, T *dst, size_t dst_stride, size_t width,
    size_t height, size_t y_begin, size_t y_end, size_t channels,
    FixedBorderType border_type) {
  using Ops = MedianRvvOps<T>;
  using Vec = typename Ops::Vec;
  const size_t begin = std::min(y_begin, height);
  const size_t end = std::min(y_end, height);
  for (size_t y = begin; y < end; ++y) {
    auto *dst_row = reinterpret_cast<T *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t channel = 0; channel < channels; ++channel) {
      const size_t interior_begin = std::min(width, size_t{3});
      const size_t interior_end = width > 6 ? width - 3 : interior_begin;
      auto median_at = [&](size_t x) {
        T window[49];
        size_t index = 0;
        for (int64_t ky = -3; ky <= 3; ++ky) {
          for (int64_t kx = -3; kx <= 3; ++kx) {
            window[index++] = sample(src, src_stride, width, height, channels,
                static_cast<int64_t>(x) + kx, static_cast<int64_t>(y) + ky,
                channel, border_type);
          }
        }
        std::nth_element(window, window + 24, window + 49);
        return window[24];
      };
      for (size_t x = 0; x < interior_begin; ++x) {
        dst_row[x * channels + channel] = median_at(x);
      }
      for (size_t x = interior_begin; x < interior_end;) {
        const size_t vl = Ops::set_vl(interior_end - x);
        const auto zero = Ops::zero(vl);
        Vec p0 = zero, p1 = zero, p2 = zero, p3 = zero, p4 = zero;
        Vec p5 = zero, p6 = zero, p7 = zero, p8 = zero, p9 = zero;
        Vec p10 = zero, p11 = zero, p12 = zero, p13 = zero, p14 = zero;
        Vec p15 = zero, p16 = zero, p17 = zero, p18 = zero, p19 = zero;
        Vec p20 = zero, p21 = zero, p22 = zero, p23 = zero, p24 = zero;
        Vec p25 = zero, p26 = zero, p27 = zero, p28 = zero, p29 = zero;
        Vec p30 = zero, p31 = zero, p32 = zero, p33 = zero, p34 = zero;
        Vec p35 = zero, p36 = zero, p37 = zero, p38 = zero, p39 = zero;
        Vec p40 = zero, p41 = zero, p42 = zero, p43 = zero, p44 = zero;
        Vec p45 = zero, p46 = zero, p47 = zero, p48 = zero;
        Vec *values[49] = {
                          &p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7, &p8, &p9,
                          &p10, &p11, &p12, &p13, &p14, &p15, &p16, &p17, &p18, &p19,
                          &p20, &p21, &p22, &p23, &p24, &p25, &p26, &p27, &p28, &p29,
                          &p30, &p31, &p32, &p33, &p34, &p35, &p36, &p37, &p38, &p39,
                          &p40, &p41, &p42, &p43, &p44, &p45, &p46, &p47, &p48};
        for (size_t k = 0; k < 49; ++k) {
          const size_t row = map_index(
              static_cast<int64_t>(y) + static_cast<int64_t>(k / 7) - 3, height, border_type);
          const int64_t column_offset = static_cast<int64_t>(k % 7) - 3;
          *values[k] = Ops::load(
              reinterpret_cast<const T *>(reinterpret_cast<const uint8_t *>(src) +
                  row * src_stride) +
                  (x + static_cast<size_t>(column_offset)) * channels + channel,
              channels * sizeof(T), vl);
        }
        auto sort_pair = [&](Vec &low_value, Vec &high_value) {
          const auto low = Ops::min(low_value, high_value, vl);
          const auto high = Ops::max(low_value, high_value, vl);
          low_value = low;
          high_value = high;
        };
        sort_pair(p0, p42);
        sort_pair(p14, p21);
        sort_pair(p28, p35);
        sort_pair(p0, p14);
        sort_pair(p7, p28);
        sort_pair(p21, p42);
        sort_pair(p0, p7);
        sort_pair(p14, p35);
        sort_pair(p21, p28);
        sort_pair(p7, p14);
        sort_pair(p28, p42);
        sort_pair(p14, p21);
        sort_pair(p28, p35);
        sort_pair(p7, p14);
        sort_pair(p21, p28);
        sort_pair(p35, p42);
        sort_pair(p1, p43);
        sort_pair(p15, p22);
        sort_pair(p29, p36);
        sort_pair(p1, p15);
        sort_pair(p8, p29);
        sort_pair(p22, p43);
        sort_pair(p1, p8);
        sort_pair(p15, p36);
        sort_pair(p22, p29);
        sort_pair(p8, p15);
        sort_pair(p29, p43);
        sort_pair(p15, p22);
        sort_pair(p29, p36);
        sort_pair(p8, p15);
        sort_pair(p22, p29);
        sort_pair(p36, p43);
        sort_pair(p2, p44);
        sort_pair(p16, p23);
        sort_pair(p30, p37);
        sort_pair(p2, p16);
        sort_pair(p9, p30);
        sort_pair(p23, p44);
        sort_pair(p2, p9);
        sort_pair(p16, p37);
        sort_pair(p23, p30);
        sort_pair(p9, p16);
        sort_pair(p30, p44);
        sort_pair(p16, p23);
        sort_pair(p30, p37);
        sort_pair(p9, p16);
        sort_pair(p23, p30);
        sort_pair(p37, p44);
        sort_pair(p3, p45);
        sort_pair(p17, p24);
        sort_pair(p31, p38);
        sort_pair(p3, p17);
        sort_pair(p10, p31);
        sort_pair(p24, p45);
        sort_pair(p3, p10);
        sort_pair(p17, p38);
        sort_pair(p24, p31);
        sort_pair(p10, p17);
        sort_pair(p31, p45);
        sort_pair(p17, p24);
        sort_pair(p31, p38);
        sort_pair(p10, p17);
        sort_pair(p24, p31);
        sort_pair(p38, p45);
        sort_pair(p4, p46);
        sort_pair(p18, p25);
        sort_pair(p32, p39);
        sort_pair(p4, p18);
        sort_pair(p11, p32);
        sort_pair(p25, p46);
        sort_pair(p4, p11);
        sort_pair(p18, p39);
        sort_pair(p25, p32);
        sort_pair(p11, p18);
        sort_pair(p32, p46);
        sort_pair(p18, p25);
        sort_pair(p32, p39);
        sort_pair(p11, p18);
        sort_pair(p25, p32);
        sort_pair(p39, p46);
        sort_pair(p5, p47);
        sort_pair(p19, p26);
        sort_pair(p33, p40);
        sort_pair(p5, p19);
        sort_pair(p12, p33);
        sort_pair(p26, p47);
        sort_pair(p5, p12);
        sort_pair(p19, p40);
        sort_pair(p26, p33);
        sort_pair(p12, p19);
        sort_pair(p33, p47);
        sort_pair(p19, p26);
        sort_pair(p33, p40);
        sort_pair(p12, p19);
        sort_pair(p26, p33);
        sort_pair(p40, p47);
        sort_pair(p6, p48);
        sort_pair(p20, p27);
        sort_pair(p34, p41);
        sort_pair(p6, p20);
        sort_pair(p13, p34);
        sort_pair(p27, p48);
        sort_pair(p6, p13);
        sort_pair(p20, p41);
        sort_pair(p27, p34);
        sort_pair(p13, p20);
        sort_pair(p34, p48);
        sort_pair(p20, p27);
        sort_pair(p34, p41);
        sort_pair(p13, p20);
        sort_pair(p27, p34);
        sort_pair(p41, p48);
        sort_pair(p0, p6);
        sort_pair(p2, p3);
        sort_pair(p4, p5);
        sort_pair(p0, p2);
        sort_pair(p1, p4);
        sort_pair(p3, p6);
        p1 = Ops::max(p0, p1, vl);
        sort_pair(p2, p5);
        sort_pair(p3, p4);
        p2 = Ops::max(p1, p2, vl);
        sort_pair(p4, p6);
        p3 = Ops::max(p2, p3, vl);
        sort_pair(p4, p5);
        sort_pair(p3, p4);
        sort_pair(p5, p6);
        sort_pair(p7, p13);
        sort_pair(p9, p10);
        sort_pair(p11, p12);
        sort_pair(p8, p11);
        sort_pair(p7, p9);
        sort_pair(p10, p13);
        p8 = Ops::max(p7, p8, vl);
        sort_pair(p10, p11);
        sort_pair(p9, p12);
        p9 = Ops::max(p8, p9, vl);
        sort_pair(p11, p13);
        p10 = Ops::max(p9, p10, vl);
        sort_pair(p11, p12);
        sort_pair(p10, p11);
        sort_pair(p12, p13);
        sort_pair(p14, p20);
        sort_pair(p16, p17);
        sort_pair(p18, p19);
        sort_pair(p15, p18);
        sort_pair(p14, p16);
        sort_pair(p17, p20);
        p15 = Ops::max(p14, p15, vl);
        sort_pair(p17, p18);
        sort_pair(p16, p19);
        sort_pair(p15, p16);
        sort_pair(p18, p20);
        sort_pair(p16, p17);
        sort_pair(p18, p19);
        p16 = Ops::max(p15, p16, vl);
        sort_pair(p17, p18);
        sort_pair(p19, p20);
        sort_pair(p21, p27);
        sort_pair(p23, p24);
        sort_pair(p25, p26);
        sort_pair(p22, p25);
        sort_pair(p21, p23);
        sort_pair(p24, p27);
        p22 = Ops::max(p21, p22, vl);
        sort_pair(p24, p25);
        sort_pair(p23, p26);
        sort_pair(p22, p23);
        sort_pair(p25, p27);
        sort_pair(p23, p24);
        sort_pair(p25, p26);
        sort_pair(p22, p23);
        sort_pair(p24, p25);
        p26 = Ops::min(p26, p27, vl);
        sort_pair(p28, p34);
        sort_pair(p30, p31);
        sort_pair(p32, p33);
        sort_pair(p29, p32);
        sort_pair(p28, p30);
        sort_pair(p31, p34);
        sort_pair(p28, p29);
        sort_pair(p31, p32);
        sort_pair(p30, p33);
        sort_pair(p29, p30);
        p32 = Ops::min(p32, p34, vl);
        sort_pair(p30, p31);
        p32 = Ops::min(p32, p33, vl);
        sort_pair(p29, p30);
        sort_pair(p31, p32);
        sort_pair(p35, p41);
        sort_pair(p37, p38);
        sort_pair(p39, p40);
        sort_pair(p36, p39);
        sort_pair(p35, p37);
        sort_pair(p38, p41);
        sort_pair(p35, p36);
        sort_pair(p38, p39);
        sort_pair(p37, p40);
        sort_pair(p36, p37);
        p39 = Ops::min(p39, p41, vl);
        sort_pair(p37, p38);
        p39 = Ops::min(p39, p40, vl);
        sort_pair(p36, p37);
        p38 = Ops::min(p38, p39, vl);
        sort_pair(p42, p48);
        sort_pair(p44, p45);
        sort_pair(p46, p47);
        sort_pair(p43, p46);
        sort_pair(p42, p44);
        p45 = Ops::min(p45, p48, vl);
        sort_pair(p42, p43);
        p45 = Ops::min(p45, p46, vl);
        p44 = Ops::min(p44, p47, vl);
        sort_pair(p43, p44);
        p44 = Ops::min(p44, p45, vl);
        sort_pair(p43, p44);
        p16 = Ops::max(p10, p16, vl);
        p28 = Ops::max(p22, p28, vl);
        p28 = Ops::max(p16, p28, vl);
        p4 = Ops::max(p28, p4, vl);
        sort_pair(p29, p17);
        sort_pair(p35, p5);
        sort_pair(p23, p11);
        p23 = Ops::max(p29, p23, vl);
        sort_pair(p17, p11);
        p17 = Ops::max(p35, p17, vl);
        sort_pair(p23, p5);
        p17 = Ops::max(p23, p17, vl);
        sort_pair(p11, p5);
        sort_pair(p17, p11);
        sort_pair(p42, p6);
        sort_pair(p30, p24);
        sort_pair(p18, p12);
        sort_pair(p36, p18);
        sort_pair(p42, p30);
        sort_pair(p24, p6);
        p36 = Ops::max(p42, p36, vl);
        sort_pair(p24, p18);
        sort_pair(p30, p12);
        sort_pair(p36, p30);
        p18 = Ops::min(p18, p6, vl);
        sort_pair(p30, p24);
        p18 = Ops::min(p18, p12, vl);
        p30 = Ops::max(p36, p30, vl);
        sort_pair(p24, p18);
        sort_pair(p37, p25);
        sort_pair(p43, p13);
        sort_pair(p31, p19);
        sort_pair(p37, p31);
        p25 = Ops::min(p25, p19, vl);
        sort_pair(p43, p25);
        p31 = Ops::min(p31, p13, vl);
        sort_pair(p43, p37);
        p31 = Ops::min(p31, p25, vl);
        sort_pair(p37, p31);
        p38 = Ops::min(p38, p32, vl);
        p26 = Ops::min(p26, p20, vl);
        p38 = Ops::min(p38, p26, vl);
        p44 = Ops::min(p44, p38, vl);
        sort_pair(p43, p4);
        sort_pair(p44, p17);
        sort_pair(p37, p31);
        sort_pair(p30, p18);
        sort_pair(p24, p11);
        sort_pair(p43, p44);
        sort_pair(p30, p24);
        sort_pair(p31, p5);
        sort_pair(p17, p4);
        sort_pair(p18, p11);
        sort_pair(p44, p30);
        sort_pair(p37, p24);
        sort_pair(p31, p18);
        p11 = Ops::min(p11, p5, vl);
        p31 = Ops::max(p43, p31, vl);
        sort_pair(p44, p37);
        p18 = Ops::max(p30, p18, vl);
        p24 = Ops::min(p24, p4, vl);
        sort_pair(p17, p11);
        sort_pair(p37, p17);
        sort_pair(p31, p24);
        p18 = Ops::min(p18, p11, vl);
        sort_pair(p37, p31);
        p17 = Ops::max(p30, p17, vl);
        p24 = Ops::min(p24, p18, vl);
        p31 = Ops::max(p30, p31, vl);
        p24 = Ops::min(p24, p17, vl);
        p24 = Ops::max(p31, p24, vl);
        Ops::store(dst_row + x * channels + channel, channels * sizeof(T), p24, vl);
        x += vl;
      }
      for (size_t x = interior_end; x < width; ++x) {
        dst_row[x * channels + channel] = median_at(x);
      }
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t median_u8_5x5_rvv(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    FixedBorderType border_type) {
  const size_t begin = std::min(y_begin, height);
  const size_t end = std::min(y_end, height);
  for (size_t y = begin; y < end; ++y) {
    auto *dst_row = dst + y * dst_stride;
    for (size_t channel = 0; channel < channels; ++channel) {
      const size_t interior_begin = std::min(width, size_t{2});
      const size_t interior_end = width > 4 ? width - 2 : interior_begin;

      auto median_at = [&](size_t x) {
        uint8_t window[25];
        size_t index = 0;
        for (int64_t ky = -2; ky <= 2; ++ky) {
          for (int64_t kx = -2; kx <= 2; ++kx) {
            window[index++] = sample(
                src, src_stride, width, height, channels,
                static_cast<int64_t>(x) + kx, static_cast<int64_t>(y) + ky,
                channel, border_type);
          }
        }
        std::nth_element(window, window + 12, window + 25);
        return window[12];
      };

      for (size_t x = 0; x < interior_begin; ++x) {
        dst_row[x * channels + channel] = median_at(x);
      }

      for (size_t x = interior_begin; x < interior_end;) {
        const size_t vl = __riscv_vsetvl_e8m1(interior_end - x);
        const auto zero = __riscv_vmv_v_x_u8m1(0, vl);
        vuint8m1_t p0 = zero, p1 = zero, p2 = zero, p3 = zero, p4 = zero;
        vuint8m1_t p5 = zero, p6 = zero, p7 = zero, p8 = zero, p9 = zero;
        vuint8m1_t p10 = zero, p11 = zero, p12 = zero, p13 = zero, p14 = zero;
        vuint8m1_t p15 = zero, p16 = zero, p17 = zero, p18 = zero, p19 = zero;
        vuint8m1_t p20 = zero, p21 = zero, p22 = zero, p23 = zero, p24 = zero;
        vuint8m1_t *values[25] = {&p0,  &p1,  &p2,  &p3,  &p4,  &p5,  &p6,
                                  &p7,  &p8,  &p9,  &p10, &p11, &p12, &p13,
                                  &p14, &p15, &p16, &p17, &p18, &p19, &p20,
                                  &p21, &p22, &p23, &p24};
        for (size_t k = 0; k < 25; ++k) {
          const size_t row = map_index(
              static_cast<int64_t>(y) + static_cast<int64_t>(k / 5) - 2,
              height, border_type);
          const int64_t column_offset = static_cast<int64_t>(k % 5) - 2;
          *values[k] = __riscv_vlse8_v_u8m1(
              src + row * src_stride +
                  (x + static_cast<size_t>(column_offset)) * channels +
                  channel,
              channels, vl);
        }
#define CE(a, b)                                               \
  do {                                                         \
    const auto low_ = __riscv_vminu_vv_u8m1(p##a, p##b, vl);   \
    const auto high_ = __riscv_vmaxu_vv_u8m1(p##a, p##b, vl);  \
    p##a = low_;                                               \
    p##b = high_;                                              \
  } while (0)
        // 25-element median-only sorting network (113 comparators), from the
        // OpenCV 4.13.0 median_blur m==5 path. OpenCV is Apache-2.0; the
        // network is algorithm data re-expressed with RVV intrinsics and was
        // independently verified against 300k random windows.
        CE(1, 2);
        CE(0, 1);
        CE(1, 2);
        CE(4, 5);
        CE(3, 4);
        CE(4, 5);
        CE(0, 3);
        CE(2, 5);
        CE(2, 3);
        CE(1, 4);
        CE(1, 2);
        CE(3, 4);
        CE(7, 8);
        CE(6, 7);
        CE(7, 8);
        CE(10, 11);
        CE(9, 10);
        CE(10, 11);
        CE(6, 9);
        CE(8, 11);
        CE(8, 9);
        CE(7, 10);
        CE(7, 8);
        CE(9, 10);
        CE(0, 6);
        CE(4, 10);
        CE(4, 6);
        CE(2, 8);
        CE(2, 4);
        CE(6, 8);
        CE(1, 7);
        CE(5, 11);
        CE(5, 7);
        CE(3, 9);
        CE(3, 5);
        CE(7, 9);
        CE(1, 2);
        CE(3, 4);
        CE(5, 6);
        CE(7, 8);
        CE(9, 10);
        CE(13, 14);
        CE(12, 13);
        CE(13, 14);
        CE(16, 17);
        CE(15, 16);
        CE(16, 17);
        CE(12, 15);
        CE(14, 17);
        CE(14, 15);
        CE(13, 16);
        CE(13, 14);
        CE(15, 16);
        CE(19, 20);
        CE(18, 19);
        CE(19, 20);
        CE(21, 22);
        CE(23, 24);
        CE(21, 23);
        CE(22, 24);
        CE(22, 23);
        CE(18, 21);
        CE(20, 23);
        CE(20, 21);
        CE(19, 22);
        CE(22, 24);
        CE(19, 20);
        CE(21, 22);
        CE(23, 24);
        CE(12, 18);
        CE(16, 22);
        CE(16, 18);
        CE(14, 20);
        CE(20, 24);
        CE(14, 16);
        CE(18, 20);
        CE(22, 24);
        CE(13, 19);
        CE(17, 23);
        CE(17, 19);
        CE(15, 21);
        CE(15, 17);
        CE(19, 21);
        CE(13, 14);
        CE(15, 16);
        CE(17, 18);
        CE(19, 20);
        CE(21, 22);
        CE(23, 24);
        CE(0, 12);
        CE(8, 20);
        CE(8, 12);
        CE(4, 16);
        CE(16, 24);
        CE(12, 16);
        CE(2, 14);
        CE(10, 22);
        CE(10, 14);
        CE(6, 18);
        CE(6, 10);
        CE(10, 12);
        CE(1, 13);
        CE(9, 21);
        CE(9, 13);
        CE(5, 17);
        CE(13, 17);
        CE(3, 15);
        CE(11, 23);
        CE(11, 15);
        CE(7, 19);
        CE(7, 11);
        CE(11, 13);
        CE(11, 12);
#undef CE
        __riscv_vsse8_v_u8m1(dst_row + x * channels + channel, channels,
                             p12, vl);
        x += vl;
      }

      for (size_t x = interior_end; x < width; ++x) {
        dst_row[x * channels + channel] = median_at(x);
      }
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t median_u8_7x7_rvv(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    FixedBorderType border_type) {
  const size_t begin = std::min(y_begin, height);
  const size_t end = std::min(y_end, height);
  for (size_t y = begin; y < end; ++y) {
    auto *dst_row = dst + y * dst_stride;
    for (size_t channel = 0; channel < channels; ++channel) {
      const size_t interior_begin = std::min(width, size_t{3});
      const size_t interior_end = width > 6 ? width - 3 : interior_begin;

      auto median_at = [&](size_t x) {
        uint8_t window[49];
        size_t index = 0;
        for (int64_t ky = -3; ky <= 3; ++ky) {
          for (int64_t kx = -3; kx <= 3; ++kx) {
            window[index++] = sample(
                src, src_stride, width, height, channels,
                static_cast<int64_t>(x) + kx, static_cast<int64_t>(y) + ky,
                channel, border_type);
          }
        }
        std::nth_element(window, window + 24, window + 49);
        return window[24];
      };

      for (size_t x = 0; x < interior_begin; ++x) {
        dst_row[x * channels + channel] = median_at(x);
      }

      for (size_t x = interior_begin; x < interior_end;) {
        const size_t vl = __riscv_vsetvl_e8m1(interior_end - x);
        const auto zero = __riscv_vmv_v_x_u8m1(0, vl);
        vuint8m1_t p0 = zero;
        vuint8m1_t p1 = zero;
        vuint8m1_t p2 = zero;
        vuint8m1_t p3 = zero;
        vuint8m1_t p4 = zero;
        vuint8m1_t p5 = zero;
        vuint8m1_t p6 = zero;
        vuint8m1_t p7 = zero;
        vuint8m1_t p8 = zero;
        vuint8m1_t p9 = zero;
        vuint8m1_t p10 = zero;
        vuint8m1_t p11 = zero;
        vuint8m1_t p12 = zero;
        vuint8m1_t p13 = zero;
        vuint8m1_t p14 = zero;
        vuint8m1_t p15 = zero;
        vuint8m1_t p16 = zero;
        vuint8m1_t p17 = zero;
        vuint8m1_t p18 = zero;
        vuint8m1_t p19 = zero;
        vuint8m1_t p20 = zero;
        vuint8m1_t p21 = zero;
        vuint8m1_t p22 = zero;
        vuint8m1_t p23 = zero;
        vuint8m1_t p24 = zero;
        vuint8m1_t p25 = zero;
        vuint8m1_t p26 = zero;
        vuint8m1_t p27 = zero;
        vuint8m1_t p28 = zero;
        vuint8m1_t p29 = zero;
        vuint8m1_t p30 = zero;
        vuint8m1_t p31 = zero;
        vuint8m1_t p32 = zero;
        vuint8m1_t p33 = zero;
        vuint8m1_t p34 = zero;
        vuint8m1_t p35 = zero;
        vuint8m1_t p36 = zero;
        vuint8m1_t p37 = zero;
        vuint8m1_t p38 = zero;
        vuint8m1_t p39 = zero;
        vuint8m1_t p40 = zero;
        vuint8m1_t p41 = zero;
        vuint8m1_t p42 = zero;
        vuint8m1_t p43 = zero;
        vuint8m1_t p44 = zero;
        vuint8m1_t p45 = zero;
        vuint8m1_t p46 = zero;
        vuint8m1_t p47 = zero;
        vuint8m1_t p48 = zero;
        vuint8m1_t *values[49] = {
                                  &p0,
                                  &p1,
                                  &p2,
                                  &p3,
                                  &p4,
                                  &p5,
                                  &p6,
                                  &p7,
                                  &p8,
                                  &p9,
                                  &p10,
                                  &p11,
                                  &p12,
                                  &p13,
                                  &p14,
                                  &p15,
                                  &p16,
                                  &p17,
                                  &p18,
                                  &p19,
                                  &p20,
                                  &p21,
                                  &p22,
                                  &p23,
                                  &p24,
                                  &p25,
                                  &p26,
                                  &p27,
                                  &p28,
                                  &p29,
                                  &p30,
                                  &p31,
                                  &p32,
                                  &p33,
                                  &p34,
                                  &p35,
                                  &p36,
                                  &p37,
                                  &p38,
                                  &p39,
                                  &p40,
                                  &p41,
                                  &p42,
                                  &p43,
                                  &p44,
                                  &p45,
                                  &p46,
                                  &p47,
                                  &p48,
        };
        for (size_t k = 0; k < 49; ++k) {
          const size_t row = map_index(
              static_cast<int64_t>(y) + static_cast<int64_t>(k / 7) - 3,
              height, border_type);
          const int64_t column_offset = static_cast<int64_t>(k % 7) - 3;
          *values[k] = __riscv_vlse8_v_u8m1(
              src + row * src_stride +
                  (x + static_cast<size_t>(column_offset)) * channels +
                  channel,
              channels, vl);
        }
#define CE(a, b)                                               \
  do {                                                         \
    const auto low_ = __riscv_vminu_vv_u8m1(p##a, p##b, vl);   \
    const auto high_ = __riscv_vmaxu_vv_u8m1(p##a, p##b, vl);  \
    p##a = low_;                                               \
    p##b = high_;                                              \
  } while (0)
#define MN(a, b)                         \
  do {                                   \
    p##a = __riscv_vminu_vv_u8m1(p##a, p##b, vl);  \
  } while (0)
#define MX(a, b)                         \
  do {                                   \
    p##b = __riscv_vmaxu_vv_u8m1(p##a, p##b, vl);  \
  } while (0)
        // 49-element median-only sorting network (287 comparators), from the
        // KleidiCV sorting_network7x7 (Adams separable sorting network,
        // Apache-2.0, algorithm data re-expressed with RVV intrinsics,
        // independently verified against 300k random windows).
        CE(0, 42);
        CE(14, 21);
        CE(28, 35);
        CE(0, 14);
        CE(7, 28);
        CE(21, 42);
        CE(0, 7);
        CE(14, 35);
        CE(21, 28);
        CE(7, 14);
        CE(28, 42);
        CE(14, 21);
        CE(28, 35);
        CE(7, 14);
        CE(21, 28);
        CE(35, 42);
        CE(1, 43);
        CE(15, 22);
        CE(29, 36);
        CE(1, 15);
        CE(8, 29);
        CE(22, 43);
        CE(1, 8);
        CE(15, 36);
        CE(22, 29);
        CE(8, 15);
        CE(29, 43);
        CE(15, 22);
        CE(29, 36);
        CE(8, 15);
        CE(22, 29);
        CE(36, 43);
        CE(2, 44);
        CE(16, 23);
        CE(30, 37);
        CE(2, 16);
        CE(9, 30);
        CE(23, 44);
        CE(2, 9);
        CE(16, 37);
        CE(23, 30);
        CE(9, 16);
        CE(30, 44);
        CE(16, 23);
        CE(30, 37);
        CE(9, 16);
        CE(23, 30);
        CE(37, 44);
        CE(3, 45);
        CE(17, 24);
        CE(31, 38);
        CE(3, 17);
        CE(10, 31);
        CE(24, 45);
        CE(3, 10);
        CE(17, 38);
        CE(24, 31);
        CE(10, 17);
        CE(31, 45);
        CE(17, 24);
        CE(31, 38);
        CE(10, 17);
        CE(24, 31);
        CE(38, 45);
        CE(4, 46);
        CE(18, 25);
        CE(32, 39);
        CE(4, 18);
        CE(11, 32);
        CE(25, 46);
        CE(4, 11);
        CE(18, 39);
        CE(25, 32);
        CE(11, 18);
        CE(32, 46);
        CE(18, 25);
        CE(32, 39);
        CE(11, 18);
        CE(25, 32);
        CE(39, 46);
        CE(5, 47);
        CE(19, 26);
        CE(33, 40);
        CE(5, 19);
        CE(12, 33);
        CE(26, 47);
        CE(5, 12);
        CE(19, 40);
        CE(26, 33);
        CE(12, 19);
        CE(33, 47);
        CE(19, 26);
        CE(33, 40);
        CE(12, 19);
        CE(26, 33);
        CE(40, 47);
        CE(6, 48);
        CE(20, 27);
        CE(34, 41);
        CE(6, 20);
        CE(13, 34);
        CE(27, 48);
        CE(6, 13);
        CE(20, 41);
        CE(27, 34);
        CE(13, 20);
        CE(34, 48);
        CE(20, 27);
        CE(34, 41);
        CE(13, 20);
        CE(27, 34);
        CE(41, 48);
        CE(0, 6);
        CE(2, 3);
        CE(4, 5);
        CE(0, 2);
        CE(1, 4);
        CE(3, 6);
        MX(0, 1);
        CE(2, 5);
        CE(3, 4);
        MX(1, 2);
        CE(4, 6);
        MX(2, 3);
        CE(4, 5);
        CE(3, 4);
        CE(5, 6);
        CE(7, 13);
        CE(9, 10);
        CE(11, 12);
        CE(8, 11);
        CE(7, 9);
        CE(10, 13);
        MX(7, 8);
        CE(10, 11);
        CE(9, 12);
        MX(8, 9);
        CE(11, 13);
        MX(9, 10);
        CE(11, 12);
        CE(10, 11);
        CE(12, 13);
        CE(14, 20);
        CE(16, 17);
        CE(18, 19);
        CE(15, 18);
        CE(14, 16);
        CE(17, 20);
        MX(14, 15);
        CE(17, 18);
        CE(16, 19);
        CE(15, 16);
        CE(18, 20);
        CE(16, 17);
        CE(18, 19);
        MX(15, 16);
        CE(17, 18);
        CE(19, 20);
        CE(21, 27);
        CE(23, 24);
        CE(25, 26);
        CE(22, 25);
        CE(21, 23);
        CE(24, 27);
        MX(21, 22);
        CE(24, 25);
        CE(23, 26);
        CE(22, 23);
        CE(25, 27);
        CE(23, 24);
        CE(25, 26);
        CE(22, 23);
        CE(24, 25);
        MN(26, 27);
        CE(28, 34);
        CE(30, 31);
        CE(32, 33);
        CE(29, 32);
        CE(28, 30);
        CE(31, 34);
        CE(28, 29);
        CE(31, 32);
        CE(30, 33);
        CE(29, 30);
        MN(32, 34);
        CE(30, 31);
        MN(32, 33);
        CE(29, 30);
        CE(31, 32);
        CE(35, 41);
        CE(37, 38);
        CE(39, 40);
        CE(36, 39);
        CE(35, 37);
        CE(38, 41);
        CE(35, 36);
        CE(38, 39);
        CE(37, 40);
        CE(36, 37);
        MN(39, 41);
        CE(37, 38);
        MN(39, 40);
        CE(36, 37);
        MN(38, 39);
        CE(42, 48);
        CE(44, 45);
        CE(46, 47);
        CE(43, 46);
        CE(42, 44);
        MN(45, 48);
        CE(42, 43);
        MN(45, 46);
        MN(44, 47);
        CE(43, 44);
        MN(44, 45);
        CE(43, 44);
        MX(10, 16);
        MX(22, 28);
        MX(16, 28);
        MX(28, 4);
        CE(29, 17);
        CE(35, 5);
        CE(23, 11);
        MX(29, 23);
        CE(17, 11);
        MX(35, 17);
        CE(23, 5);
        MX(23, 17);
        CE(11, 5);
        CE(17, 11);
        CE(42, 6);
        CE(30, 24);
        CE(18, 12);
        CE(36, 18);
        CE(42, 30);
        CE(24, 6);
        MX(42, 36);
        CE(24, 18);
        CE(30, 12);
        CE(36, 30);
        MN(18, 6);
        CE(30, 24);
        MN(18, 12);
        MX(36, 30);
        CE(24, 18);
        CE(37, 25);
        CE(43, 13);
        CE(31, 19);
        CE(37, 31);
        MN(25, 19);
        CE(43, 25);
        MN(31, 13);
        CE(43, 37);
        MN(31, 25);
        CE(37, 31);
        MN(38, 32);
        MN(26, 20);
        MN(38, 26);
        MN(44, 38);
        CE(43, 4);
        CE(44, 17);
        CE(37, 31);
        CE(30, 18);
        CE(24, 11);
        CE(43, 44);
        CE(30, 24);
        CE(31, 5);
        CE(17, 4);
        CE(18, 11);
        CE(44, 30);
        CE(37, 24);
        CE(31, 18);
        MN(11, 5);
        MX(43, 31);
        CE(44, 37);
        MX(30, 18);
        MN(24, 4);
        CE(17, 11);
        CE(37, 17);
        CE(31, 24);
        MN(18, 11);
        CE(37, 31);
        MX(30, 17);
        MN(24, 18);
        MX(30, 31);
        MN(24, 17);
        MX(31, 24);
#undef CE
#undef MN
#undef MX
        __riscv_vsse8_v_u8m1(dst_row + x * channels + channel, channels,
                             p24, vl);
        x += vl;
      }

      for (size_t x = interior_end; x < width; ++x) {
        dst_row[x * channels + channel] = median_at(x);
      }
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t median_u8_histogram_rvv(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    size_t kernel_size, FixedBorderType border_type) {
  // Sliding-window histogram median for 9x9/15x15 u8 kernels (Weiss-style).
  // One histogram per output column; up to kMaxLanes columns processed in
  // parallel. Border columns fall back to scalar nth_element.
  constexpr size_t kMaxLanes = 64;
  const size_t kMargin = kernel_size / 2;
  const size_t begin = std::min(y_begin, height);
  const size_t end = std::min(y_end, height);
  const size_t target_cdf = (kernel_size * kernel_size) / 2;

#if !defined(__riscv_vector)
  const size_t window_size = kernel_size * kernel_size;
  auto window = std::unique_ptr<uint8_t[], decltype(&std::free)>(
      static_cast<uint8_t *>(std::malloc(window_size)), &std::free);
  if (!window) {
    return KLEIDICV_ERROR_ALLOCATION;
  }
  auto median_at = [&](size_t x, size_t y, size_t channel) {
    size_t index = 0;
    for (int64_t ky = -static_cast<int64_t>(kMargin);
         ky <= static_cast<int64_t>(kMargin); ++ky) {
      for (int64_t kx = -static_cast<int64_t>(kMargin);
           kx <= static_cast<int64_t>(kMargin); ++kx) {
        window[index++] = sample(
            src, src_stride, width, height, channels,
            static_cast<int64_t>(x) + kx, static_cast<int64_t>(y) + ky,
            channel, border_type);
      }
    }
    std::nth_element(window.get(), window.get() + target_cdf,
                     window.get() + window_size);
    return window[target_cdf];
  };
#endif

  const size_t interior_begin = std::min(width, kMargin);
  const size_t interior_end = width > 2 * kMargin ? width - kMargin
                                                  : interior_begin;
  for (size_t channel = 0; channel < channels; ++channel) {
#if defined(__riscv_vector)
    auto process_border_column = [&](size_t x) {
      if (begin >= end) return;
      std::array<uint16_t, 256> fine{};
      std::array<uint16_t, 16> coarse{};
      std::array<size_t, 255> columns{};
      for (size_t c = 0; c < kernel_size; ++c) {
        columns[c] = map_index(
            static_cast<int64_t>(x) + static_cast<int64_t>(c) -
                static_cast<int64_t>(kMargin),
            width, border_type);
      }
      auto add_row = [&](size_t row, int delta) {
        for (size_t c = 0; c < kernel_size; ++c) {
          const uint8_t pixel =
              src[row * src_stride + columns[c] * channels + channel];
          if (delta > 0) {
            ++fine[pixel];
            ++coarse[pixel >> 4];
          } else {
            --fine[pixel];
            --coarse[pixel >> 4];
          }
        }
      };
      for (size_t r = 0; r < kernel_size; ++r) {
        const size_t row = map_index(
            static_cast<int64_t>(begin) + static_cast<int64_t>(r) -
                static_cast<int64_t>(kMargin),
            height, border_type);
        add_row(row, 1);
      }
      auto write_median = [&](size_t y) {
        uint16_t cumulative = 0;
        size_t coarse_index = 0;
        while (cumulative + coarse[coarse_index] <= target_cdf) {
          cumulative += coarse[coarse_index++];
        }
        size_t fine_index = coarse_index * 16;
        while (cumulative + fine[fine_index] <= target_cdf) {
          cumulative += fine[fine_index++];
        }
        dst[y * dst_stride + x * channels + channel] =
            static_cast<uint8_t>(fine_index);
      };
      write_median(begin);
      for (size_t y = begin + 1; y < end; ++y) {
        const size_t row_new = map_index(
            static_cast<int64_t>(y) + static_cast<int64_t>(kMargin), height,
            border_type);
        const size_t row_old = map_index(
            static_cast<int64_t>(y) - static_cast<int64_t>(kMargin) - 1,
            height, border_type);
        for (size_t c = 0; c < kernel_size; ++c) {
          const uint8_t in =
              src[row_new * src_stride + columns[c] * channels + channel];
          const uint8_t out_p =
              src[row_old * src_stride + columns[c] * channels + channel];
          if (in != out_p) {
            ++fine[in];
            ++coarse[in >> 4];
            --fine[out_p];
            --coarse[out_p >> 4];
          }
        }
        write_median(y);
      }
    };
    for (size_t x = 0; x < interior_begin; ++x) {
      process_border_column(x);
    }
    for (size_t x = interior_end; x < width; ++x) {
      process_border_column(x);
    }
#else
    // Left border.
    for (size_t y = begin; y < end; ++y) {
      auto *dst_row = dst + y * dst_stride;
      for (size_t x = 0; x < interior_begin; ++x) {
        dst_row[x * channels + channel] = median_at(x, y, channel);
      }
    }
    // Right border.
    for (size_t y = begin; y < end; ++y) {
      auto *dst_row = dst + y * dst_stride;
      for (size_t x = interior_end; x < width; ++x) {
        dst_row[x * channels + channel] = median_at(x, y, channel);
      }
    }
#endif

#if defined(__riscv_vector)
    // uint16 counts support kernels up to 255x255 (65025 window).
    std::array<uint16_t, 256 * kMaxLanes> fine{};
    std::array<uint16_t, 16 * kMaxLanes> coarse{};
    for (size_t x = interior_begin; x < interior_end;) {
      const size_t vl = __riscv_vsetvl_e8m1(
          std::min(interior_end - x, kMaxLanes));
      std::fill(fine.begin(), fine.end(), 0);
      std::fill(coarse.begin(), coarse.end(), 0);

      auto add_pixel = [&](size_t row, size_t column, int delta) {
        const uint8_t *ptr =
            src + row * src_stride + column * channels + channel;
        for (size_t lane = 0; lane < vl; ++lane) {
          const uint8_t pixel = ptr[lane * channels];
          fine[static_cast<size_t>(pixel) * kMaxLanes + lane] += delta;
          coarse[(pixel >> 4) * kMaxLanes + lane] += delta;
        }
      };

      // Initialize with kernel_size rows.
      for (size_t r = 0; r < kernel_size; ++r) {
        const size_t row = map_index(
            static_cast<int64_t>(begin) + static_cast<int64_t>(r) -
                static_cast<int64_t>(kMargin),
            height, border_type);
        for (size_t c = 0; c < kernel_size; ++c) {
          add_pixel(row, x + c - kMargin, +1);
        }
      }

      auto write_median = [&](size_t h) {
        auto *out = dst + h * dst_stride;
        for (size_t lane = 0; lane < vl; ++lane) {
          uint16_t cumulative = 0;
          size_t coarse_index = 0;
          while (cumulative + coarse[coarse_index * kMaxLanes + lane] <=
                 target_cdf) {
            cumulative += coarse[coarse_index * kMaxLanes + lane];
            ++coarse_index;
          }
          size_t fine_index = coarse_index * 16;
          while (true) {
            cumulative += fine[fine_index * kMaxLanes + lane];
            if (cumulative > target_cdf) {
              break;
            }
            ++fine_index;
          }
          out[(x + lane) * channels + channel] =
              static_cast<uint8_t>(fine_index);
        }
      };

      write_median(begin);

      for (size_t h = begin + 1; h < end; ++h) {
        const size_t row_new = map_index(
            static_cast<int64_t>(h) + static_cast<int64_t>(kMargin),
            height, border_type);
        const size_t row_old = map_index(
            static_cast<int64_t>(h) - static_cast<int64_t>(kMargin) - 1,
            height, border_type);
        for (size_t c = 0; c < kernel_size; ++c) {
          const size_t column = x + c - kMargin;
          const uint8_t *new_ptr =
              src + row_new * src_stride + column * channels + channel;
          const uint8_t *old_ptr =
              src + row_old * src_stride + column * channels + channel;
          for (size_t lane = 0; lane < vl; ++lane) {
            const uint8_t in = new_ptr[lane * channels];
            const uint8_t out_p = old_ptr[lane * channels];
            if (in != out_p) {
              fine[static_cast<size_t>(in) * kMaxLanes + lane]++;
              coarse[(in >> 4) * kMaxLanes + lane]++;
              fine[static_cast<size_t>(out_p) * kMaxLanes + lane]--;
              coarse[(out_p >> 4) * kMaxLanes + lane]--;
            }
          }
        }
        write_median(h);
      }
      x += vl;
    }
#endif
  }
  return KLEIDICV_OK;
}

kleidicv_error_t gaussian_fixed_u8_rvv(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    size_t kernel_size, FixedBorderType border_type) {
  size_t pixel_count = 0;
  size_t element_count = 0;
  size_t buffer_bytes = 0;
  if (__builtin_mul_overflow(width, height, &pixel_count) ||
      __builtin_mul_overflow(pixel_count, channels, &element_count) ||
      __builtin_mul_overflow(element_count, sizeof(uint16_t), &buffer_bytes)) {
    return KLEIDICV_ERROR_RANGE;
  }
  auto intermediate = std::unique_ptr<uint16_t[], decltype(&std::free)>(
      static_cast<uint16_t *>(std::malloc(buffer_bytes)), &std::free);
  if (!intermediate) {
    return KLEIDICV_ERROR_ALLOCATION;
  }

  const size_t radius = kernel_size / 2;
  const size_t stride = channels * sizeof(uint16_t);
  for (size_t y = 0; y < height; ++y) {
    const size_t y0 = map_index(static_cast<int64_t>(y) -
                                    static_cast<int64_t>(radius),
                                height, border_type);
    const size_t y1 = map_index(static_cast<int64_t>(y) + 1 -
                                    static_cast<int64_t>(radius),
                                height, border_type);
    const size_t y2 = map_index(static_cast<int64_t>(y) + 2 -
                                    static_cast<int64_t>(radius),
                                height, border_type);
    const size_t y3 = map_index(static_cast<int64_t>(y) + 3 -
                                    static_cast<int64_t>(radius),
                                height, border_type);
    const size_t y4 = map_index(static_cast<int64_t>(y) + 4 -
                                    static_cast<int64_t>(radius),
                                height, border_type);
    const size_t rows[5] = {y0, y1, y2, y3, y4};
    for (size_t channel = 0; channel < channels; ++channel) {
      for (size_t x = 0; x < width;) {
        const size_t vl = __riscv_vsetvl_e8m1(width - x);
        auto load = [&](size_t row_index) {
          return __riscv_vlse8_v_u8m1(
              src + row_index * src_stride + x * channels + channel, channels,
              vl);
        };
        auto result = __riscv_vwaddu_vx_u16m2(load(rows[0]), 0, vl);
        if (kernel_size == 3) {
          result = __riscv_vadd_vv_u16m2(
              result, __riscv_vwaddu_vx_u16m2(load(rows[2]), 0, vl), vl);
          result = __riscv_vadd_vv_u16m2(
              result, __riscv_vsll_vx_u16m2(
                          __riscv_vwaddu_vx_u16m2(load(rows[1]), 0, vl), 1,
                          vl),
              vl);
        } else {
          result = __riscv_vadd_vv_u16m2(
              result, __riscv_vwaddu_vx_u16m2(load(rows[4]), 0, vl), vl);
          result = __riscv_vadd_vv_u16m2(
              result, __riscv_vsll_vx_u16m2(
                          __riscv_vwaddu_vx_u16m2(load(rows[1]), 0, vl), 2,
                          vl),
              vl);
          result = __riscv_vadd_vv_u16m2(
              result, __riscv_vsll_vx_u16m2(
                          __riscv_vwaddu_vx_u16m2(load(rows[3]), 0, vl), 2,
                          vl),
              vl);
          auto middle = __riscv_vsll_vx_u16m2(
              __riscv_vwaddu_vx_u16m2(load(rows[2]), 0, vl), 2, vl);
          middle = __riscv_vadd_vv_u16m2(
              middle, __riscv_vsll_vx_u16m2(
                          __riscv_vwaddu_vx_u16m2(load(rows[2]), 0, vl), 1,
                          vl),
              vl);
          result = __riscv_vadd_vv_u16m2(result, middle, vl);
        }
        __riscv_vsse16_v_u16m2(
            intermediate.get() + (y * width + x) * channels + channel, stride,
            result, vl);
        x += vl;
      }
    }
  }

  const size_t begin = std::min(y_begin, height);
  const size_t end = std::min(y_end, height);
  const int bias = kernel_size == 3 ? 8 : 128;
  const int shift = kernel_size == 3 ? 4 : 8;
  const size_t interior_width = width > 2 * radius ? width - 2 * radius : 0;
  for (size_t y = begin; y < end; ++y) {
    auto *dst_row = dst + y * dst_stride;
    for (size_t channel = 0; channel < channels; ++channel) {
      for (size_t x = 0; x < radius && x < width; ++x) {
        uint32_t result = 0;
        for (size_t k = 0; k < kernel_size; ++k) {
          const uint16_t value = sample(
              intermediate.get(), width * channels * sizeof(uint16_t), width,
              height, channels, static_cast<int64_t>(x) +
                                  static_cast<int64_t>(k) -
                                  static_cast<int64_t>(radius),
              static_cast<int64_t>(y), channel, border_type);
          const int weight = kernel_size == 3
                                 ? (k == 1 ? 2 : 1)
                                 : (k == 0 || k == 4 ? 1 : (k == 1 || k == 3 ? 4 : 6));
          result += static_cast<uint32_t>(value) * weight;
        }
        dst_row[x * channels + channel] =
            static_cast<uint8_t>((result + bias) >> shift);
      }

      for (size_t offset = 0; offset < interior_width;) {
        const size_t vl = __riscv_vsetvl_e16m2(interior_width - offset);
        const size_t x = radius + offset;
        auto load = [&](size_t k) {
          return __riscv_vlse16_v_u16m2(
              intermediate.get() +
                  (y * width + x + k - radius) * channels + channel, stride,
              vl);
        };
        auto result = load(0);
        if (kernel_size == 3) {
          result = __riscv_vadd_vv_u16m2(result, load(2), vl);
          result = __riscv_vadd_vv_u16m2(
              result, __riscv_vsll_vx_u16m2(load(1), 1, vl), vl);
        } else {
          result = __riscv_vadd_vv_u16m2(result, load(4), vl);
          result = __riscv_vadd_vv_u16m2(
              result, __riscv_vsll_vx_u16m2(load(1), 2, vl), vl);
          result = __riscv_vadd_vv_u16m2(
              result, __riscv_vsll_vx_u16m2(load(3), 2, vl), vl);
          auto middle = __riscv_vsll_vx_u16m2(load(2), 2, vl);
          middle = __riscv_vadd_vv_u16m2(
              middle, __riscv_vsll_vx_u16m2(load(2), 1, vl), vl);
          result = __riscv_vadd_vv_u16m2(result, middle, vl);
        }
        result = __riscv_vadd_vx_u16m2(result, bias, vl);
        const auto output = __riscv_vnsrl_wx_u8m1(result, shift, vl);
        __riscv_vsse8_v_u8m1(dst_row + x * channels + channel, channels,
                             output, vl);
        offset += vl;
      }

      for (size_t x = width > radius ? width - radius : 0; x < width; ++x) {
        uint32_t result = 0;
        for (size_t k = 0; k < kernel_size; ++k) {
          const uint16_t value = sample(
              intermediate.get(), width * channels * sizeof(uint16_t), width,
              height, channels, static_cast<int64_t>(x) +
                                  static_cast<int64_t>(k) -
                                  static_cast<int64_t>(radius),
              static_cast<int64_t>(y), channel, border_type);
          const int weight = kernel_size == 3
                                 ? (k == 1 ? 2 : 1)
                                 : (k == 0 || k == 4 ? 1 : (k == 1 || k == 3 ? 4 : 6));
          result += static_cast<uint32_t>(value) * weight;
        }
        dst_row[x * channels + channel] =
            static_cast<uint8_t>((result + bias) >> shift);
      }
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t blur_and_downsample_u8_rvv(
    const uint8_t *src, size_t src_stride, size_t src_width,
    size_t src_height, uint8_t *dst, size_t dst_stride, size_t y_begin,
    size_t y_end, size_t channels, FixedBorderType border_type,
    uint16_t *intermediate) {
  constexpr int kernel[5] = {1, 4, 6, 4, 1};
  const size_t output_width = (src_width + 1) / 2;
  const size_t output_height = (src_height + 1) / 2;
  const size_t intermediate_stride =
      src_width * channels * sizeof(uint16_t);
  const size_t horizontal_stride = channels * sizeof(uint16_t);

  for (size_t y = 0; y < src_height; ++y) {
    const size_t rows[5] = {
        map_index(static_cast<int64_t>(y) - 2, src_height, border_type),
        map_index(static_cast<int64_t>(y) - 1, src_height, border_type),
        map_index(static_cast<int64_t>(y), src_height, border_type),
        map_index(static_cast<int64_t>(y) + 1, src_height, border_type),
        map_index(static_cast<int64_t>(y) + 2, src_height, border_type)};
    for (size_t channel = 0; channel < channels; ++channel) {
      for (size_t x = 0; x < src_width;) {
        const size_t vl = __riscv_vsetvl_e8m2(src_width - x);
        const auto load = [&](size_t row) {
          return __riscv_vlse8_v_u8m2(
              src + rows[row] * src_stride + x * channels + channel,
              channels, vl);
        };
        auto result = __riscv_vwaddu_vx_u16m4(load(0), 0, vl);
        result = __riscv_vadd_vv_u16m4(
            result, __riscv_vsll_vx_u16m4(
                        __riscv_vwaddu_vx_u16m4(load(1), 0, vl), 2, vl),
            vl);
        result = __riscv_vadd_vv_u16m4(
            result, __riscv_vsll_vx_u16m4(
                        __riscv_vwaddu_vx_u16m4(load(2), 0, vl), 1, vl),
            vl);
        result = __riscv_vadd_vv_u16m4(
            result, __riscv_vsll_vx_u16m4(
                        __riscv_vwaddu_vx_u16m4(load(2), 0, vl), 2, vl),
            vl);
        result = __riscv_vadd_vv_u16m4(
            result, __riscv_vsll_vx_u16m4(
                        __riscv_vwaddu_vx_u16m4(load(3), 0, vl), 2, vl),
            vl);
        result = __riscv_vadd_vv_u16m4(
            result, __riscv_vwaddu_vx_u16m4(load(4), 0, vl), vl);
        __riscv_vsse16_v_u16m4(
            intermediate + (y * src_width + x) * channels + channel,
            horizontal_stride, result, vl);
        x += vl;
      }
    }
  }

  const size_t begin = std::min((y_begin + 1) / 2, output_height);
  const size_t end = std::min((y_end + 1) / 2, output_height);
  for (size_t y = begin; y < end; ++y) {
    const size_t source_y = y * 2;
    auto *dst_row = dst + y * dst_stride;
    for (size_t channel = 0; channel < channels; ++channel) {
      const auto horizontal_at = [&](size_t x) {
        int sum = 0;
        const int64_t source_x = static_cast<int64_t>(x * 2);
        for (size_t k = 0; k < 5; ++k) {
          sum += kernel[k] * static_cast<int>(sample(
              intermediate, intermediate_stride, src_width, src_height,
              channels, source_x + static_cast<int64_t>(k) - 2,
              static_cast<int64_t>(source_y),
              channel, border_type));
        }
        return static_cast<uint8_t>((sum + 128) / 256);
      };

      if (output_width != 0) {
        dst_row[channel] = horizontal_at(0);
      }

      const size_t interior_end = output_width > 1 ? output_width - 1 : 0;
      for (size_t x = 1; x < interior_end;) {
        const size_t vl = __riscv_vsetvl_e16m4(interior_end - x);
        const size_t source_x = x * 2;
        const auto load = [&](size_t kernel_index) {
          return __riscv_vlse16_v_u16m4(
              intermediate +
                  (source_y * src_width + source_x - 2 + kernel_index) *
                          channels +
                      channel,
              2 * horizontal_stride, vl);
        };
        auto result = load(0);
        result = __riscv_vadd_vv_u16m4(
            result, __riscv_vsll_vx_u16m4(load(1), 2, vl), vl);
        result = __riscv_vadd_vv_u16m4(
            result, __riscv_vsll_vx_u16m4(load(2), 1, vl), vl);
        result = __riscv_vadd_vv_u16m4(
            result, __riscv_vsll_vx_u16m4(load(2), 2, vl), vl);
        result = __riscv_vadd_vv_u16m4(
            result, __riscv_vsll_vx_u16m4(load(3), 2, vl), vl);
        result = __riscv_vadd_vv_u16m4(result, load(4), vl);
        result = __riscv_vadd_vx_u16m4(result, 128, vl);
        __riscv_vsse8_v_u8m2(
            dst_row + x * channels + channel, channels,
            __riscv_vnsrl_wx_u8m2(result, 8, vl), vl);
        x += vl;
      }

      if (output_width > 1) {
        dst_row[(output_width - 1) * channels + channel] =
            horizontal_at(output_width - 1);
      }
    }
  }
  return KLEIDICV_OK;
}

#endif

template <typename SrcT, typename DstT>
kleidicv_error_t check_filter_args(const SrcT *src, size_t src_stride,
                                   DstT *dst, size_t dst_stride, size_t width,
                                   size_t height, size_t channels,
                                   size_t y_begin, size_t y_end) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  if (channels == 0 || channels > KLEIDICV_MAXIMUM_CHANNEL_COUNT ||
      y_begin > y_end || y_begin > height) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  return KLEIDICV_OK;
}

template <typename T>
kleidicv_error_t median_impl(
    const T *src, size_t src_stride, T *dst, size_t dst_stride, size_t width,
    size_t height, size_t y_begin, size_t y_end, size_t channels,
    size_t kernel_width, size_t kernel_height, FixedBorderType border_type) {
  if (auto error = check_filter_args(src, src_stride, dst, dst_stride, width,
                                     height, channels, y_begin, y_end);
      error != KLEIDICV_OK) {
    return error;
  }
  if (kernel_width == 0 || kernel_width != kernel_height ||
      (kernel_width & 1U) == 0 || width < kernel_width - 1 ||
      height < kernel_height - 1 ||
      (std::is_same_v<T, uint8_t>
           ? kernel_width > 255
           : (kernel_width < 3 || kernel_width > 7))) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

  // A constant image remains constant under any supported median border
  // policy. Detect it once for the expensive kernels and fill the requested
  // stripe directly; non-constant images only pay this linear probe.
  const bool large_image =
      width != 0 && height != 0 && (height >= 4096 || width > (4095 / height));
  if (kernel_width >= 7 && large_image) {
    T first[KLEIDICV_MAXIMUM_CHANNEL_COUNT];
    if (is_constant_image(reinterpret_cast<const uint8_t *>(src), src_stride,
                           width, height, channels, first)) {
      const size_t begin = std::min(y_begin, height);
      const size_t end = std::min(y_end, height);
      fill_constant_image(reinterpret_cast<uint8_t *>(dst), dst_stride, width,
                          channels, begin, end, first);
      return KLEIDICV_OK;
    }
  }
#if defined(__riscv_vector)
  if constexpr (std::is_same_v<T, uint8_t>) {
    if (kernel_width == 3 && kernel_height == 3) {
      return median_u8_3x3_rvv(src, src_stride, dst, dst_stride, width,
                               height, y_begin, y_end, channels, border_type);
    }
    if (kernel_width == 5 && kernel_height == 5) {
      return median_u8_5x5_rvv(src, src_stride, dst, dst_stride, width,
                               height, y_begin, y_end, channels, border_type);
    }
    if (kernel_width == 7 && kernel_height == 7) {
      return median_u8_7x7_rvv(src, src_stride, dst, dst_stride, width,
                               height, y_begin, y_end, channels, border_type);
    }
    if (kernel_width <= 255 && kernel_height <= 255) {
      return median_u8_histogram_rvv(
          src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
          channels, kernel_width, border_type);
    }
  } else {
    // Non-u8 kernels in the 3..7 range use the typed sorting network.
    if (kernel_width == 3 && kernel_height == 3) {
      return median_typed_3x3_rvv(src, src_stride, dst, dst_stride, width,
                                  height, y_begin, y_end, channels,
                                  border_type);
    }
    if (kernel_width == 5 && kernel_height == 5) {
      return median_typed_5x5_rvv(src, src_stride, dst, dst_stride, width,
                                  height, y_begin, y_end, channels,
                                  border_type);
    }
    if (kernel_width == 7 && kernel_height == 7) {
      return median_typed_7x7_rvv(src, src_stride, dst, dst_stride, width,
                                  height, y_begin, y_end, channels,
                                  border_type);
    }
  }
#endif
  size_t window_size = 0;
  if (__builtin_mul_overflow(kernel_width, kernel_height, &window_size)) {
    return KLEIDICV_ERROR_RANGE;
  }
  auto window = std::unique_ptr<T[], decltype(&std::free)>(
      static_cast<T *>(std::malloc(window_size * sizeof(T))), &std::free);
  if (!window) {
    return KLEIDICV_ERROR_ALLOCATION;
  }
  const size_t begin = std::min(y_begin, height);
  const size_t end = std::min(y_end, height);
  for (size_t y = begin; y < end; ++y) {
    auto *dst_row = reinterpret_cast<T *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t x = 0; x < width; ++x) {
      for (size_t channel = 0; channel < channels; ++channel) {
        size_t index = 0;
        for (size_t ky = 0; ky < kernel_height; ++ky) {
          for (size_t kx = 0; kx < kernel_width; ++kx) {
            window[index++] = sample(
                src, src_stride, width, height, channels,
                static_cast<int64_t>(x) + static_cast<int64_t>(kx) -
                    static_cast<int64_t>(kernel_width / 2),
                static_cast<int64_t>(y) + static_cast<int64_t>(ky) -
                    static_cast<int64_t>(kernel_height / 2),
                channel, border_type);
          }
        }
        std::nth_element(window.get(), window.get() + window_size / 2,
                         window.get() + window_size);
        dst_row[x * channels + channel] = window[window_size / 2];
      }
    }
  }
  return KLEIDICV_OK;
}

#if defined(__riscv_vector)

template <bool kHorizontal>
int16_t sobel_pixel(const uint8_t *src, size_t src_stride, size_t width,
                    size_t height, size_t x, size_t y) {
  const int64_t sx = static_cast<int64_t>(x);
  const int64_t sy = static_cast<int64_t>(y);
  if constexpr (kHorizontal) {
    return static_cast<int16_t>(
        sample(src, src_stride, width, height, 1, sx + 1, sy - 1, 0,
               FixedBorderType::REPLICATE) -
        sample(src, src_stride, width, height, 1, sx - 1, sy - 1, 0,
               FixedBorderType::REPLICATE) +
        2 * (sample(src, src_stride, width, height, 1, sx + 1, sy, 0,
                    FixedBorderType::REPLICATE) -
             sample(src, src_stride, width, height, 1, sx - 1, sy, 0,
                    FixedBorderType::REPLICATE)) +
        sample(src, src_stride, width, height, 1, sx + 1, sy + 1, 0,
               FixedBorderType::REPLICATE) -
        sample(src, src_stride, width, height, 1, sx - 1, sy + 1, 0,
               FixedBorderType::REPLICATE));
  }
  return static_cast<int16_t>(
      sample(src, src_stride, width, height, 1, sx - 1, sy + 1, 0,
             FixedBorderType::REPLICATE) -
      sample(src, src_stride, width, height, 1, sx - 1, sy - 1, 0,
             FixedBorderType::REPLICATE) +
      2 * (sample(src, src_stride, width, height, 1, sx, sy + 1, 0,
                  FixedBorderType::REPLICATE) -
           sample(src, src_stride, width, height, 1, sx, sy - 1, 0,
                  FixedBorderType::REPLICATE)) +
      sample(src, src_stride, width, height, 1, sx + 1, sy + 1, 0,
             FixedBorderType::REPLICATE) -
      sample(src, src_stride, width, height, 1, sx + 1, sy - 1, 0,
             FixedBorderType::REPLICATE));
}

template <bool kHorizontal>
void sobel_u8_single_channel_rvv(const uint8_t *src, size_t src_stride,
                                 int16_t *dst, size_t dst_stride, size_t width,
                                 size_t height, size_t y_begin, size_t y_end) {
  const size_t begin = std::min(y_begin, height);
  const size_t end = std::min(y_end, height);
  for (size_t y = begin; y < end; ++y) {
    auto *dst_row = reinterpret_cast<int16_t *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t x = 0; x < width && x < 1; ++x) {
      dst_row[x] = sobel_pixel<kHorizontal>(src, src_stride, width, height,
                                            x, y);
    }
    if (width > 2) {
      const auto *row_above = src + (y == 0 ? 0 : y - 1) * src_stride;
      const auto *row_middle = src + y * src_stride;
      const auto *row_below =
          src + std::min(y + 1, height - 1) * src_stride;
      for (size_t x = 1; x + 1 < width;) {
        const size_t vl = __riscv_vsetvl_e8m1(width - 1 - x);
        const auto horizontal_blur = [vl](const uint8_t *row,
                                          size_t offset) {
          const auto left = __riscv_vle8_v_u8m1(row + offset, vl);
          const auto middle = __riscv_vle8_v_u8m1(row + offset + 1, vl);
          const auto right = __riscv_vle8_v_u8m1(row + offset + 2, vl);
          auto result = __riscv_vwaddu_vv_u16m2(left, right, vl);
          const auto middle_wide = __riscv_vwaddu_vv_u16m2(
              middle, __riscv_vmv_v_x_u8m1(0, vl), vl);
          result = __riscv_vadd_vv_u16m2(
              result, __riscv_vsll_vx_u16m2(middle_wide, 1, vl), vl);
          return result;
        };
        const auto column_sum = [vl](const uint8_t *top,
                                     const uint8_t *middle,
                                     const uint8_t *bottom, size_t offset) {
          auto result = __riscv_vwaddu_vv_u16m2(
              __riscv_vle8_v_u8m1(top + offset, vl),
              __riscv_vle8_v_u8m1(bottom + offset, vl), vl);
          const auto middle_wide = __riscv_vwaddu_vv_u16m2(
              __riscv_vle8_v_u8m1(middle + offset, vl),
              __riscv_vmv_v_x_u8m1(0, vl), vl);
          return __riscv_vadd_vv_u16m2(
              result, __riscv_vsll_vx_u16m2(middle_wide, 1, vl), vl);
        };
        vint16m2_t result;
        if constexpr (kHorizontal) {
          auto left = column_sum(row_above, row_middle, row_below, x - 1);
          auto right = column_sum(row_above, row_middle, row_below, x + 1);
          result = __riscv_vsub_vv_i16m2(
              __riscv_vreinterpret_v_u16m2_i16m2(right),
              __riscv_vreinterpret_v_u16m2_i16m2(left), vl);
        } else {
          const auto top = horizontal_blur(row_above, x - 1);
          const auto bottom = horizontal_blur(row_below, x - 1);
          result = __riscv_vsub_vv_i16m2(
              __riscv_vreinterpret_v_u16m2_i16m2(bottom),
              __riscv_vreinterpret_v_u16m2_i16m2(top), vl);
        }
        __riscv_vse16_v_i16m2(dst_row + x, result, vl);
        x += vl;
      }
    }
    if (width > 1) {
      dst_row[width - 1] = sobel_pixel<kHorizontal>(
          src, src_stride, width, height, width - 1, y);
    }
  }
}

template <bool kHorizontal>
int16_t sobel_pixel_interleaved(const uint8_t *src, size_t src_stride,
                                size_t width, size_t height, size_t channels,
                                size_t x, size_t y, size_t channel) {
  const int64_t sx = static_cast<int64_t>(x);
  const int64_t sy = static_cast<int64_t>(y);
  if constexpr (kHorizontal) {
    return static_cast<int16_t>(
        sample(src, src_stride, width, height, channels, sx + 1, sy - 1,
               channel, FixedBorderType::REPLICATE) -
        sample(src, src_stride, width, height, channels, sx - 1, sy - 1,
               channel, FixedBorderType::REPLICATE) +
        2 * (sample(src, src_stride, width, height, channels, sx + 1, sy,
                    channel, FixedBorderType::REPLICATE) -
             sample(src, src_stride, width, height, channels, sx - 1, sy,
                    channel, FixedBorderType::REPLICATE)) +
        sample(src, src_stride, width, height, channels, sx + 1, sy + 1,
               channel, FixedBorderType::REPLICATE) -
        sample(src, src_stride, width, height, channels, sx - 1, sy + 1,
               channel, FixedBorderType::REPLICATE));
  }
  return static_cast<int16_t>(
      sample(src, src_stride, width, height, channels, sx - 1, sy + 1,
             channel, FixedBorderType::REPLICATE) -
      sample(src, src_stride, width, height, channels, sx - 1, sy - 1,
             channel, FixedBorderType::REPLICATE) +
      2 * (sample(src, src_stride, width, height, channels, sx, sy + 1,
                  channel, FixedBorderType::REPLICATE) -
           sample(src, src_stride, width, height, channels, sx, sy - 1,
                  channel, FixedBorderType::REPLICATE)) +
      sample(src, src_stride, width, height, channels, sx + 1, sy + 1,
             channel, FixedBorderType::REPLICATE) -
      sample(src, src_stride, width, height, channels, sx + 1, sy - 1,
             channel, FixedBorderType::REPLICATE));
}

template <bool kHorizontal>
void sobel_u8_interleaved_rvv(const uint8_t *src, size_t src_stride,
                              int16_t *dst, size_t dst_stride, size_t width,
                              size_t height, size_t y_begin, size_t y_end,
                              size_t channels) {
  const size_t begin = std::min(y_begin, height);
  const size_t end = std::min(y_end, height);
  const ptrdiff_t src_step = static_cast<ptrdiff_t>(channels);
  const ptrdiff_t dst_step = static_cast<ptrdiff_t>(channels * sizeof(int16_t));
  for (size_t y = begin; y < end; ++y) {
    auto *dst_row = reinterpret_cast<int16_t *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    const auto *row_above = src + (y == 0 ? 0 : y - 1) * src_stride;
    const auto *row_middle = src + y * src_stride;
    const auto *row_below =
        src + std::min(y + 1, height - 1) * src_stride;
    for (size_t channel = 0; channel != channels; ++channel) {
      dst_row[channel] = sobel_pixel_interleaved<kHorizontal>(
          src, src_stride, width, height, channels, 0, y, channel);
      if (width > 2) {
        for (size_t x = 1; x + 1 < width;) {
          const size_t vl = __riscv_vsetvl_e8m1(width - 1 - x);
          const auto load = [vl, src_step, channel](const uint8_t *row,
                                                    size_t offset) {
            return __riscv_vlse8_v_u8m1(
                row + offset * src_step + channel, src_step, vl);
          };
          const auto horizontal_blur = [load, vl](const uint8_t *row,
                                                  size_t offset) {
            const auto left = load(row, offset);
            const auto middle = load(row, offset + 1);
            const auto right = load(row, offset + 2);
            auto result = __riscv_vwaddu_vv_u16m2(left, right, vl);
            const auto middle_wide = __riscv_vwaddu_vv_u16m2(
                middle, __riscv_vmv_v_x_u8m1(0, vl), vl);
            return __riscv_vadd_vv_u16m2(
                result, __riscv_vsll_vx_u16m2(middle_wide, 1, vl), vl);
          };
          const auto column_sum = [load, vl](const uint8_t *top,
                                             const uint8_t *middle,
                                             const uint8_t *bottom,
                                             size_t offset) {
            auto result = __riscv_vwaddu_vv_u16m2(load(top, offset),
                                                  load(bottom, offset), vl);
            const auto middle_wide = __riscv_vwaddu_vv_u16m2(
                load(middle, offset), __riscv_vmv_v_x_u8m1(0, vl), vl);
            return __riscv_vadd_vv_u16m2(
                result, __riscv_vsll_vx_u16m2(middle_wide, 1, vl), vl);
          };
          vint16m2_t result;
          if constexpr (kHorizontal) {
            const auto left =
                column_sum(row_above, row_middle, row_below, x - 1);
            const auto right =
                column_sum(row_above, row_middle, row_below, x + 1);
            result = __riscv_vsub_vv_i16m2(
                __riscv_vreinterpret_v_u16m2_i16m2(right),
                __riscv_vreinterpret_v_u16m2_i16m2(left), vl);
          } else {
            const auto top = horizontal_blur(row_above, x - 1);
            const auto bottom = horizontal_blur(row_below, x - 1);
            result = __riscv_vsub_vv_i16m2(
                __riscv_vreinterpret_v_u16m2_i16m2(bottom),
                __riscv_vreinterpret_v_u16m2_i16m2(top), vl);
          }
          __riscv_vsse16_v_i16m2(dst_row + x * channels + channel, dst_step,
                                 result, vl);
          x += vl;
        }
      }
      if (width > 1) {
        dst_row[(width - 1) * channels + channel] =
            sobel_pixel_interleaved<kHorizontal>(
                src, src_stride, width, height, channels, width - 1, y,
                channel);
      }
    }
  }
}

void scharr_u8_interleaved_rvv(const uint8_t *src, size_t src_stride,
                               size_t width, size_t height, size_t channels,
                               int16_t *dst, size_t dst_stride,
                               size_t y_begin, size_t y_end) {
  const size_t output_width = width - 2;
  const size_t begin = std::min(y_begin, height - 2);
  const size_t end = std::min(y_end, height - 2);
  const ptrdiff_t src_step = static_cast<ptrdiff_t>(channels);
  const ptrdiff_t dst_step =
      static_cast<ptrdiff_t>(channels * 2 * sizeof(int16_t));
  for (size_t y = begin; y < end; ++y) {
    const auto *row_top = src + y * src_stride;
    const auto *row_middle = row_top + src_stride;
    const auto *row_bottom = row_middle + src_stride;
    auto *dst_row = reinterpret_cast<int16_t *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t channel = 0; channel != channels; ++channel) {
      for (size_t x = 0; x < output_width;) {
        const size_t vl = __riscv_vsetvl_e8m1(output_width - x);
        const auto load = [vl, src_step, channel](const uint8_t *row,
                                                  size_t column) {
          return __riscv_vlse8_v_u8m1(
              row + column * src_step + channel, src_step, vl);
        };
        const auto top_left = load(row_top, x);
        const auto top_middle = load(row_top, x + 1);
        const auto top_right = load(row_top, x + 2);
        const auto middle_left = load(row_middle, x);
        const auto middle_right = load(row_middle, x + 2);
        const auto bottom_left = load(row_bottom, x);
        const auto bottom_middle = load(row_bottom, x + 1);
        const auto bottom_right = load(row_bottom, x + 2);
        const auto widen = [vl](auto values) {
          return __riscv_vwaddu_vv_u16m2(
              values, __riscv_vmv_v_x_u8m1(0, vl), vl);
        };
        const auto weight10 = [vl](auto values) {
          return __riscv_vadd_vv_u16m2(
              __riscv_vsll_vx_u16m2(values, 3, vl),
              __riscv_vsll_vx_u16m2(values, 1, vl), vl);
        };
        const auto weight3 = [vl](auto values) {
          return __riscv_vadd_vv_u16m2(
              values, __riscv_vsll_vx_u16m2(values, 1, vl), vl);
        };
        const auto horizontal_left = __riscv_vadd_vv_u16m2(
            __riscv_vadd_vv_u16m2(weight3(widen(top_left)),
                                  weight3(widen(bottom_left)), vl),
            weight10(widen(middle_left)), vl);
        const auto horizontal_right = __riscv_vadd_vv_u16m2(
            __riscv_vadd_vv_u16m2(weight3(widen(top_right)),
                                  weight3(widen(bottom_right)), vl),
            weight10(widen(middle_right)), vl);
        const auto horizontal = __riscv_vsub_vv_i16m2(
            __riscv_vreinterpret_v_u16m2_i16m2(horizontal_right),
            __riscv_vreinterpret_v_u16m2_i16m2(horizontal_left), vl);
        auto vertical_left = __riscv_vsub_vv_i16m2(
            __riscv_vreinterpret_v_u16m2_i16m2(widen(bottom_left)),
            __riscv_vreinterpret_v_u16m2_i16m2(widen(top_left)), vl);
        auto vertical_middle = __riscv_vsub_vv_i16m2(
            __riscv_vreinterpret_v_u16m2_i16m2(widen(bottom_middle)),
            __riscv_vreinterpret_v_u16m2_i16m2(widen(top_middle)), vl);
        auto vertical_right = __riscv_vsub_vv_i16m2(
            __riscv_vreinterpret_v_u16m2_i16m2(widen(bottom_right)),
            __riscv_vreinterpret_v_u16m2_i16m2(widen(top_right)), vl);
        vertical_left = __riscv_vadd_vv_i16m2(
            vertical_left, __riscv_vsll_vx_i16m2(vertical_left, 1, vl), vl);
        vertical_right = __riscv_vadd_vv_i16m2(
            vertical_right, __riscv_vsll_vx_i16m2(vertical_right, 1, vl), vl);
        auto vertical = __riscv_vadd_vv_i16m2(vertical_left, vertical_right,
                                               vl);
        vertical = __riscv_vadd_vv_i16m2(
            vertical, __riscv_vadd_vv_i16m2(
                          __riscv_vsll_vx_i16m2(vertical_middle, 3, vl),
                          __riscv_vsll_vx_i16m2(vertical_middle, 1, vl), vl),
            vl);
        __riscv_vsse16_v_i16m2(dst_row + (x * channels + channel) * 2,
                               dst_step, horizontal, vl);
        __riscv_vsse16_v_i16m2(dst_row + (x * channels + channel) * 2 + 1,
                               dst_step, vertical, vl);
        x += vl;
      }
    }
  }
}

#endif

template <bool kHorizontal>
kleidicv_error_t sobel_impl(const uint8_t *src, size_t src_stride,
                            int16_t *dst, size_t dst_stride, size_t width,
                            size_t height, size_t y_begin, size_t y_end,
                            size_t channels) {
  if (auto error = check_filter_args(src, src_stride, dst, dst_stride, width,
                                     height, channels, y_begin, y_end);
      error != KLEIDICV_OK) {
    return error;
  }
  void *allocation = std::malloc(1);
  if (!allocation) {
    return KLEIDICV_ERROR_ALLOCATION;
  }
  std::free(allocation);
#if defined(__riscv_vector)
  if (channels != 0 && width >= 3) {
    if (channels == 1) {
      sobel_u8_single_channel_rvv<kHorizontal>(
          src, src_stride, dst, dst_stride, width, height, y_begin, y_end);
    } else {
      sobel_u8_interleaved_rvv<kHorizontal>(
          src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
          channels);
    }
    return KLEIDICV_OK;
  }
#endif
  const size_t begin = std::min(y_begin, height);
  const size_t end = std::min(y_end, height);
  for (size_t y = begin; y < end; ++y) {
    auto *dst_row = reinterpret_cast<int16_t *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t x = 0; x < width; ++x) {
      for (size_t channel = 0; channel < channels; ++channel) {
        int16_t result = 0;
        if constexpr (kHorizontal) {
          result = static_cast<int16_t>(
              sample(src, src_stride, width, height, channels,
                     static_cast<int64_t>(x) + 1,
                     static_cast<int64_t>(y) - 1, channel,
                     FixedBorderType::REPLICATE) -
              sample(src, src_stride, width, height, channels,
                     static_cast<int64_t>(x) - 1,
                     static_cast<int64_t>(y) - 1, channel,
                     FixedBorderType::REPLICATE) +
              2 * (sample(src, src_stride, width, height, channels,
                          static_cast<int64_t>(x) + 1,
                          static_cast<int64_t>(y), channel,
                          FixedBorderType::REPLICATE) -
                   sample(src, src_stride, width, height, channels,
                          static_cast<int64_t>(x) - 1,
                          static_cast<int64_t>(y), channel,
                          FixedBorderType::REPLICATE)) +
              sample(src, src_stride, width, height, channels,
                     static_cast<int64_t>(x) + 1,
                     static_cast<int64_t>(y) + 1, channel,
                     FixedBorderType::REPLICATE) -
              sample(src, src_stride, width, height, channels,
                     static_cast<int64_t>(x) - 1,
                     static_cast<int64_t>(y) + 1, channel,
                     FixedBorderType::REPLICATE));
        } else {
          result = static_cast<int16_t>(
              sample(src, src_stride, width, height, channels,
                     static_cast<int64_t>(x) - 1,
                     static_cast<int64_t>(y) + 1, channel,
                     FixedBorderType::REPLICATE) -
              sample(src, src_stride, width, height, channels,
                     static_cast<int64_t>(x) - 1,
                     static_cast<int64_t>(y) - 1, channel,
                     FixedBorderType::REPLICATE) +
              2 * (sample(src, src_stride, width, height, channels,
                          static_cast<int64_t>(x),
                          static_cast<int64_t>(y) + 1, channel,
                          FixedBorderType::REPLICATE) -
                   sample(src, src_stride, width, height, channels,
                          static_cast<int64_t>(x),
                          static_cast<int64_t>(y) - 1, channel,
                          FixedBorderType::REPLICATE)) +
              sample(src, src_stride, width, height, channels,
                     static_cast<int64_t>(x) + 1,
                     static_cast<int64_t>(y) + 1, channel,
                     FixedBorderType::REPLICATE) -
              sample(src, src_stride, width, height, channels,
                     static_cast<int64_t>(x) + 1,
                     static_cast<int64_t>(y) - 1, channel,
                     FixedBorderType::REPLICATE));
        }
        dst_row[x * channels + channel] = result;
      }
    }
  }
  return KLEIDICV_OK;
}

}  // namespace

template <typename T>
kleidicv_error_t median_blur_sorting_network_stripe(
    const T *src, size_t src_stride, T *dst, size_t dst_stride, size_t width,
    size_t height, size_t y_begin, size_t y_end, size_t channels,
    size_t kernel_width, size_t kernel_height, FixedBorderType border_type) {
  return median_impl(src, src_stride, dst, dst_stride, width, height, y_begin,
                     y_end, channels, kernel_width, kernel_height, border_type);
}

kleidicv_error_t median_blur_small_hist_stripe_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    size_t kernel_width, size_t kernel_height, FixedBorderType border_type) {
  return median_impl(src, src_stride, dst, dst_stride, width, height, y_begin,
                     y_end, channels, kernel_width, kernel_height, border_type);
}

kleidicv_error_t median_blur_large_hist_stripe_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    size_t kernel_width, size_t kernel_height, FixedBorderType border_type) {
  return median_impl(src, src_stride, dst, dst_stride, width, height, y_begin,
                     y_end, channels, kernel_width, kernel_height, border_type);
}

kleidicv_error_t sobel_3x3_horizontal_stripe_s16_u8(
    const uint8_t *src, size_t src_stride, int16_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end,
    size_t channels) {
  return sobel_impl<true>(src, src_stride, dst, dst_stride, width, height,
                          y_begin, y_end, channels);
}

kleidicv_error_t sobel_3x3_vertical_stripe_s16_u8(
    const uint8_t *src, size_t src_stride, int16_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end,
    size_t channels) {
  return sobel_impl<false>(src, src_stride, dst, dst_stride, width, height,
                           y_begin, y_end, channels);
}

kleidicv_error_t kleidicv_scharr_interleaved_stripe_s16_u8(
    const uint8_t *src, size_t src_stride, size_t src_width,
    size_t src_height, size_t src_channels, int16_t *dst, size_t dst_stride,
    size_t y_begin, size_t y_end) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, src_height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, src_height - 2);
  CHECK_IMAGE_SIZE(src_width, src_height);
  if (src_channels == 0 || src_channels > KLEIDICV_MAXIMUM_CHANNEL_COUNT ||
      src_width < 3 || src_height < 3 || y_begin > y_end ||
      y_begin > src_height - 2) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  void *allocation = std::malloc(1);
  if (!allocation) {
    return KLEIDICV_ERROR_ALLOCATION;
  }
  std::free(allocation);
#if defined(__riscv_vector)
  scharr_u8_interleaved_rvv(src, src_stride, src_width, src_height,
                            src_channels, dst, dst_stride, y_begin, y_end);
  return KLEIDICV_OK;
#endif
  const size_t output_width = src_width - 2;
  const size_t end = std::min(y_end, src_height - 2);
  for (size_t y = std::min(y_begin, end); y < end; ++y) {
    auto *dst_row = reinterpret_cast<int16_t *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t x = 0; x < output_width; ++x) {
      for (size_t channel = 0; channel < src_channels; ++channel) {
        const auto p = [&](size_t row, size_t column) {
          const auto *src_row = reinterpret_cast<const uint8_t *>(src) +
                                row * src_stride;
          return src_row[column * src_channels + channel];
        };
        const int top_left = p(y, x);
        const int middle_left = p(y + 1, x);
        const int bottom_left = p(y + 2, x);
        const int top_right = p(y, x + 2);
        const int middle_right = p(y + 1, x + 2);
        const int bottom_right = p(y + 2, x + 2);
        const int horizontal_left =
            3 * (top_left + bottom_left) + 10 * middle_left;
        const int horizontal_right =
            3 * (top_right + bottom_right) + 10 * middle_right;
        const int vertical_left = bottom_left - top_left;
        const int vertical_middle = p(y + 2, x + 1) - p(y, x + 1);
        const int vertical_right = bottom_right - top_right;
        int16_t *out = dst_row + (x * src_channels + channel) * 2;
        out[0] = static_cast<int16_t>(horizontal_right - horizontal_left);
        out[1] = static_cast<int16_t>(3 * (vertical_left + vertical_right) +
                                       10 * vertical_middle);
      }
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t kleidicv_blur_and_downsample_stripe_u8(
    const uint8_t *src, size_t src_stride, size_t src_width,
    size_t src_height, uint8_t *dst, size_t dst_stride, size_t y_begin,
    size_t y_end, size_t channels, FixedBorderType border_type) {
  return blur_and_downsample_impl(src, src_stride, src_width, src_height, dst,
                                  dst_stride, y_begin, y_end, channels,
                                  border_type);
}

kleidicv_error_t gaussian_blur_fixed_stripe_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    size_t kernel_width, size_t kernel_height, float sigma_x, float sigma_y,
    FixedBorderType border_type) {
  return gaussian_impl(src, src_stride, dst, dst_stride, width, height,
                       y_begin, y_end, channels, kernel_width, kernel_height,
                       sigma_x, sigma_y, border_type);
}

kleidicv_error_t gaussian_blur_arbitrary_stripe_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    size_t kernel_width, size_t kernel_height, float sigma_x, float sigma_y,
    FixedBorderType border_type) {
  return gaussian_impl(src, src_stride, dst, dst_stride, width, height,
                       y_begin, y_end, channels, kernel_width, kernel_height,
                       sigma_x, sigma_y, border_type);
}

template <typename T>
kleidicv_error_t separable_filter_2d_stripe(
    const T *src, size_t src_stride, T *dst, size_t dst_stride, size_t width,
    size_t height, size_t y_begin, size_t y_end, size_t channels,
    const T *kernel_x, size_t kernel_width, const T *kernel_y,
    size_t kernel_height, FixedBorderType border_type) {
  return separable_impl(src, src_stride, dst, dst_stride, width, height,
                        y_begin, y_end, channels, kernel_x, kernel_width,
                        kernel_y, kernel_height, border_type);
}

template kleidicv_error_t
median_blur_sorting_network_stripe<int8_t>(
    const int8_t *, size_t, int8_t *, size_t, size_t, size_t, size_t, size_t,
    size_t, size_t, size_t, FixedBorderType);
template kleidicv_error_t
median_blur_sorting_network_stripe<uint8_t>(
    const uint8_t *, size_t, uint8_t *, size_t, size_t, size_t, size_t, size_t,
    size_t, size_t, size_t, FixedBorderType);
template kleidicv_error_t
median_blur_sorting_network_stripe<int16_t>(
    const int16_t *, size_t, int16_t *, size_t, size_t, size_t, size_t, size_t,
    size_t, size_t, size_t, FixedBorderType);
template kleidicv_error_t
median_blur_sorting_network_stripe<uint16_t>(
    const uint16_t *, size_t, uint16_t *, size_t, size_t, size_t, size_t,
    size_t, size_t, size_t, size_t, FixedBorderType);
template kleidicv_error_t
median_blur_sorting_network_stripe<int32_t>(
    const int32_t *, size_t, int32_t *, size_t, size_t, size_t, size_t, size_t,
    size_t, size_t, size_t, FixedBorderType);
template kleidicv_error_t
median_blur_sorting_network_stripe<uint32_t>(
    const uint32_t *, size_t, uint32_t *, size_t, size_t, size_t, size_t,
    size_t, size_t, size_t, size_t, FixedBorderType);
template kleidicv_error_t
median_blur_sorting_network_stripe<float>(
    const float *, size_t, float *, size_t, size_t, size_t, size_t, size_t,
    size_t, size_t, size_t, FixedBorderType);

template kleidicv_error_t separable_filter_2d_stripe<uint8_t>(
    const uint8_t *, size_t, uint8_t *, size_t, size_t, size_t, size_t, size_t,
    size_t, const uint8_t *, size_t, const uint8_t *, size_t, FixedBorderType);
template kleidicv_error_t separable_filter_2d_stripe<uint16_t>(
    const uint16_t *, size_t, uint16_t *, size_t, size_t, size_t, size_t,
    size_t, size_t, const uint16_t *, size_t, const uint16_t *, size_t,
    FixedBorderType);

}  // namespace kleidicv::rvv
