// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <type_traits>

#include "kleidicv/config.h"

#if KLEIDICV_ENABLE_RVV
#include <riscv_vector.h>
#endif

#include "kleidicv/filters/blur_and_downsample.h"
#include "kleidicv/filters/gaussian_blur.h"
#include "kleidicv/filters/median_blur.h"
#include "kleidicv/filters/separable_filter_2d.h"
#include "kleidicv/filters/sigma.h"

namespace kleidicv::rvv {
namespace {

void *allocate_workspace() {
  void *workspace = std::malloc(1);
  __asm__ volatile("" : "+r"(workspace) : : "memory");
  return workspace;
}

ptrdiff_t border_index(ptrdiff_t index, size_t size, FixedBorderType border) {
  const ptrdiff_t length = static_cast<ptrdiff_t>(size);
  if (length <= 1) {
    return 0;
  }
  if (border == FixedBorderType::REPLICATE) {
    return std::max<ptrdiff_t>(0, std::min(index, length - 1));
  }
  if (border == FixedBorderType::WRAP) {
    index %= length;
    return index < 0 ? index + length : index;
  }
  while (index < 0 || index >= length) {
    if (index < 0) {
      index = border == FixedBorderType::REFLECT ? -index - 1 : -index;
    } else {
      index = border == FixedBorderType::REFLECT ? 2 * length - index - 1
                                                 : 2 * length - index - 2;
    }
  }
  return index;
}

const uint8_t *row_at(const uint8_t *base, size_t stride, ptrdiff_t y) {
  return base + static_cast<size_t>(y) * stride;
}

uint8_t *row_at(uint8_t *base, size_t stride, size_t y) {
  return base + y * stride;
}

bool make_gaussian_kernel(std::array<uint8_t, 255> &kernel, size_t size,
                          float sigma) {
  if (sigma == 0.0F) {
    static constexpr uint8_t k3[] = {64, 128, 64};
    static constexpr uint8_t k5[] = {16, 64, 96, 64, 16};
    static constexpr uint8_t k7[] = {8, 28, 56, 72, 56, 28, 8};
    static constexpr uint8_t k9[] = {4, 13, 30, 51, 60, 51, 30, 13, 4};
    const uint8_t *preset = nullptr;
    switch (size) {
      case 3:
        preset = k3;
        break;
      case 5:
        preset = k5;
        break;
      case 7:
        preset = k7;
        break;
      case 9:
        preset = k9;
        break;
      default:
        break;
    }
    if (preset != nullptr) {
      std::copy_n(preset, size, kernel.begin());
      return true;
    }
  }

  const size_t half_size = get_half_kernel_size(size);
  std::array<uint8_t, 128> half{};
  if (!generate_gaussian_half_kernel(half.data(), half_size, sigma)) {
    return false;
  }
  const size_t radius = half_size - 1;
  for (size_t i = 0; i < size; ++i) {
    const size_t distance = i > radius ? i - radius : radius - i;
    kernel[i] = half[radius - distance];
  }
  return true;
}

kleidicv_error_t gaussian_blur_stripe_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    size_t kernel_width, float sigma, FixedBorderType border_type) {
  if (auto result =
          gaussian_blur_checks(src, src_stride, dst, dst_stride, width, height);
      result != KLEIDICV_OK) {
    return result;
  }
  void *workspace = allocate_workspace();
  if (workspace == nullptr) {
    return KLEIDICV_ERROR_ALLOCATION;
  }
  std::array<uint8_t, 255> kernel{};
  if (!make_gaussian_kernel(kernel, kernel_width, sigma)) {
    for (size_t y = y_begin; y < y_end; ++y) {
      std::copy_n(row_at(src, src_stride, static_cast<ptrdiff_t>(y)),
                  width * channels, row_at(dst, dst_stride, y));
    }
    std::free(workspace);
    return KLEIDICV_OK;
  }

  const ptrdiff_t radius = static_cast<ptrdiff_t>(kernel_width / 2);
  const bool binomial = sigma == 0.0F && kernel_width <= 9;
  for (size_t y = y_begin; y < y_end; ++y) {
    uint8_t *dst_row = row_at(dst, dst_stride, y);
    for (size_t x = 0; x < width; ++x) {
      if (x >= static_cast<size_t>(radius) &&
          x + static_cast<size_t>(radius) < width) {
        continue;
      }
      for (size_t c = 0; c < channels; ++c) {
        uint32_t horizontal = 0;
        for (size_t kx = 0; kx < kernel_width; ++kx) {
          const ptrdiff_t sx = border_index(
              static_cast<ptrdiff_t>(x) + static_cast<ptrdiff_t>(kx) - radius,
              width, border_type);
          uint32_t vertical = 0;
          for (size_t ky = 0; ky < kernel_width; ++ky) {
            const ptrdiff_t sy = border_index(
                static_cast<ptrdiff_t>(y) + static_cast<ptrdiff_t>(ky) - radius,
                height, border_type);
            vertical +=
                row_at(src, src_stride, sy)[sx * channels + c] * kernel[ky];
          }
          horizontal +=
              (binomial ? vertical : (vertical + 128U) >> 8U) * kernel[kx];
        }
        dst_row[x * channels + c] =
            static_cast<uint8_t>(binomial ? (horizontal + 32768U) >> 16U
                                          : (horizontal + 128U) >> 8U);
      }
    }
#if KLEIDICV_ENABLE_RVV
    size_t element = static_cast<size_t>(radius) * channels;
    const size_t element_end = (width - static_cast<size_t>(radius)) * channels;
    while (element < element_end) {
      const size_t vl = __riscv_vsetvl_e8m1(element_end - element);
      vuint32m4_t horizontal = __riscv_vmv_v_x_u32m4(0, vl);
      for (size_t kx = 0; kx < kernel_width; ++kx) {
        vuint32m4_t vertical = __riscv_vmv_v_x_u32m4(0, vl);
        for (size_t ky = 0; ky < kernel_width; ++ky) {
          const ptrdiff_t sy = border_index(
              static_cast<ptrdiff_t>(y) + static_cast<ptrdiff_t>(ky) - radius,
              height, border_type);
          const uint8_t *src_row = row_at(src, src_stride, sy);
          const ptrdiff_t tap_offset = (static_cast<ptrdiff_t>(kx) - radius) *
                                       static_cast<ptrdiff_t>(channels);
          const vuint8m1_t pixels =
              __riscv_vle8_v_u8m1(src_row + element + tap_offset, vl);
          vertical = __riscv_vwmaccu_vx_u32m4(
              vertical, kernel[ky], __riscv_vzext_vf2_u16m2(pixels, vl), vl);
        }
        if (binomial) {
          horizontal =
              __riscv_vmacc_vx_u32m4(horizontal, kernel[kx], vertical, vl);
        } else {
          horizontal = __riscv_vwmaccu_vx_u32m4(
              horizontal, kernel[kx],
              __riscv_vnclipu_wx_u16m2(vertical, 8, 0, vl), vl);
        }
      }
      const vuint16m2_t scaled =
          __riscv_vnclipu_wx_u16m2(horizontal, binomial ? 16 : 8, 0, vl);
      __riscv_vse8_v_u8m1(dst_row + element,
                          __riscv_vnclipu_wx_u8m1(scaled, 0, 0, vl), vl);
      element += vl;
    }
#else
    for (size_t x = static_cast<size_t>(radius);
         x + static_cast<size_t>(radius) < width; ++x) {
      for (size_t c = 0; c < channels; ++c) {
        uint32_t horizontal = 0;
        for (size_t kx = 0; kx < kernel_width; ++kx) {
          uint32_t vertical = 0;
          for (size_t ky = 0; ky < kernel_width; ++ky) {
            const ptrdiff_t sy = border_index(
                static_cast<ptrdiff_t>(y) + static_cast<ptrdiff_t>(ky) - radius,
                height, border_type);
            const uint8_t *src_row = row_at(src, src_stride, sy);
            const size_t sx = x + kx - static_cast<size_t>(radius);
            vertical += src_row[sx * channels + c] * kernel[ky];
          }
          horizontal +=
              (binomial ? vertical : (vertical + 128U) >> 8U) * kernel[kx];
        }
        dst_row[x * channels + c] =
            static_cast<uint8_t>(binomial ? (horizontal + 32768U) >> 16U
                                          : (horizontal + 128U) >> 8U);
      }
    }
#endif
  }
  std::free(workspace);
  return KLEIDICV_OK;
}

template <typename T>
kleidicv_error_t median_naive(const T *src, size_t src_stride, T *dst,
                              size_t dst_stride, size_t width, size_t height,
                              size_t y_begin, size_t y_end, size_t channels,
                              size_t kernel_width,
                              FixedBorderType border_type) {
  void *workspace = allocate_workspace();
  if (workspace == nullptr) {
    return KLEIDICV_ERROR_ALLOCATION;
  }
  const ptrdiff_t radius = static_cast<ptrdiff_t>(kernel_width / 2);
  std::array<T, 49> values{};
  for (size_t y = y_begin; y < y_end; ++y) {
    const auto *src_bytes = reinterpret_cast<const uint8_t *>(src);
    auto *dst_row = reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(dst) +
                                          y * dst_stride);
    for (size_t x = 0; x < width; ++x) {
      for (size_t c = 0; c < channels; ++c) {
        size_t count = 0;
        for (size_t ky = 0; ky < kernel_width; ++ky) {
          const ptrdiff_t sy = border_index(
              static_cast<ptrdiff_t>(y) + static_cast<ptrdiff_t>(ky) - radius,
              height, border_type);
          const auto *src_row = reinterpret_cast<const T *>(
              src_bytes + static_cast<size_t>(sy) * src_stride);
          for (size_t kx = 0; kx < kernel_width; ++kx) {
            const ptrdiff_t sx = border_index(
                static_cast<ptrdiff_t>(x) + static_cast<ptrdiff_t>(kx) - radius,
                width, border_type);
            values[count++] = src_row[sx * channels + c];
          }
        }
        auto middle = values.begin() + static_cast<ptrdiff_t>(count / 2);
        std::nth_element(values.begin(), middle, values.begin() + count);
        dst_row[x * channels + c] = *middle;
      }
    }
  }
  std::free(workspace);
  return KLEIDICV_OK;
}

#if KLEIDICV_ENABLE_RVV
kleidicv_error_t median3x3_u8_rvv(const uint8_t *src, size_t src_stride,
                                  uint8_t *dst, size_t dst_stride, size_t width,
                                  size_t height, size_t y_begin, size_t y_end,
                                  size_t channels,
                                  FixedBorderType border_type) {
  void *workspace = allocate_workspace();
  if (workspace == nullptr) {
    return KLEIDICV_ERROR_ALLOCATION;
  }
  for (size_t y = y_begin; y < y_end; ++y) {
    uint8_t *dst_row = row_at(dst, dst_stride, y);
    const ptrdiff_t top_y =
        border_index(static_cast<ptrdiff_t>(y) - 1, height, border_type);
    const ptrdiff_t bottom_y =
        border_index(static_cast<ptrdiff_t>(y) + 1, height, border_type);
    const uint8_t *top = row_at(src, src_stride, top_y);
    const uint8_t *middle = row_at(src, src_stride, static_cast<ptrdiff_t>(y));
    const uint8_t *bottom = row_at(src, src_stride, bottom_y);

    const size_t scalar_columns = width > 1 ? 2 : 1;
    for (size_t edge = 0; edge < scalar_columns; ++edge) {
      const size_t x = edge == 0 ? 0 : width - 1;
      for (size_t c = 0; c < channels; ++c) {
        std::array<uint8_t, 9> values{};
        size_t index = 0;
        const uint8_t *rows[3] = {top, middle, bottom};
        for (const uint8_t *row : rows) {
          for (ptrdiff_t offset = -1; offset <= 1; ++offset) {
            const ptrdiff_t sx = border_index(
                static_cast<ptrdiff_t>(x) + offset, width, border_type);
            values[index++] = row[static_cast<size_t>(sx) * channels + c];
          }
        }
        std::nth_element(values.begin(), values.begin() + 4, values.end());
        dst_row[x * channels + c] = values[4];
      }
    }

    size_t element = channels;
    const size_t element_end = width > 1 ? (width - 1) * channels : element;
    while (element < element_end) {
      const size_t vl = __riscv_vsetvl_e8m1(element_end - element);
      vuint8m1_t v0 = __riscv_vle8_v_u8m1(top + element - channels, vl);
      vuint8m1_t v1 = __riscv_vle8_v_u8m1(top + element, vl);
      vuint8m1_t v2 = __riscv_vle8_v_u8m1(top + element + channels, vl);
      vuint8m1_t v3 = __riscv_vle8_v_u8m1(middle + element - channels, vl);
      vuint8m1_t v4 = __riscv_vle8_v_u8m1(middle + element, vl);
      vuint8m1_t v5 = __riscv_vle8_v_u8m1(middle + element + channels, vl);
      vuint8m1_t v6 = __riscv_vle8_v_u8m1(bottom + element - channels, vl);
      vuint8m1_t v7 = __riscv_vle8_v_u8m1(bottom + element, vl);
      vuint8m1_t v8 = __riscv_vle8_v_u8m1(bottom + element + channels, vl);
#define COMPARE_SWAP(a, b)                                  \
  do {                                                      \
    const vuint8m1_t low = __riscv_vminu_vv_u8m1(a, b, vl); \
    b = __riscv_vmaxu_vv_u8m1(a, b, vl);                    \
    a = low;                                                \
  } while (false)
#define BUBBLE_PASS_8() \
  COMPARE_SWAP(v0, v1); \
  COMPARE_SWAP(v1, v2); \
  COMPARE_SWAP(v2, v3); \
  COMPARE_SWAP(v3, v4); \
  COMPARE_SWAP(v4, v5); \
  COMPARE_SWAP(v5, v6); \
  COMPARE_SWAP(v6, v7); \
  COMPARE_SWAP(v7, v8)
      BUBBLE_PASS_8();
      BUBBLE_PASS_8();
      BUBBLE_PASS_8();
      BUBBLE_PASS_8();
      BUBBLE_PASS_8();
#undef BUBBLE_PASS_8
#undef COMPARE_SWAP
      __riscv_vse8_v_u8m1(dst_row + element, v4, vl);
      element += vl;
    }
  }
  std::free(workspace);
  return KLEIDICV_OK;
}
#endif

kleidicv_error_t median_histogram_u8(const uint8_t *src, size_t src_stride,
                                     uint8_t *dst, size_t dst_stride,
                                     size_t width, size_t height,
                                     size_t y_begin, size_t y_end,
                                     size_t channels, size_t kernel_width,
                                     FixedBorderType border_type) {
  void *workspace = allocate_workspace();
  if (workspace == nullptr) {
    return KLEIDICV_ERROR_ALLOCATION;
  }
  const ptrdiff_t radius = static_cast<ptrdiff_t>(kernel_width / 2);
  const uint32_t midpoint =
      static_cast<uint32_t>(kernel_width * kernel_width / 2);
  for (size_t y = y_begin; y < y_end; ++y) {
    uint8_t *dst_row = row_at(dst, dst_stride, y);
    for (size_t x = 0; x < width; ++x) {
      for (size_t c = 0; c < channels; ++c) {
        std::array<uint32_t, 256> histogram{};
        for (size_t ky = 0; ky < kernel_width; ++ky) {
          const ptrdiff_t sy = border_index(
              static_cast<ptrdiff_t>(y) + static_cast<ptrdiff_t>(ky) - radius,
              height, border_type);
          const uint8_t *src_row = row_at(src, src_stride, sy);
          for (size_t kx = 0; kx < kernel_width; ++kx) {
            const ptrdiff_t sx = border_index(
                static_cast<ptrdiff_t>(x) + static_cast<ptrdiff_t>(kx) - radius,
                width, border_type);
            ++histogram[src_row[sx * channels + c]];
          }
        }
        uint32_t cumulative = 0;
        size_t value = 0;
        while ((cumulative += histogram[value]) <= midpoint) {
          ++value;
        }
        dst_row[x * channels + c] = static_cast<uint8_t>(value);
      }
    }
  }
  std::free(workspace);
  return KLEIDICV_OK;
}

}  // namespace

kleidicv_error_t gaussian_blur_fixed_stripe_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    size_t kernel_width, size_t, float sigma_x, float,
    FixedBorderType border_type) {
  return gaussian_blur_stripe_u8(src, src_stride, dst, dst_stride, width,
                                 height, y_begin, y_end, channels, kernel_width,
                                 sigma_x, border_type);
}

kleidicv_error_t gaussian_blur_arbitrary_stripe_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    size_t kernel_width, size_t, float sigma_x, float,
    FixedBorderType border_type) {
  return gaussian_blur_stripe_u8(src, src_stride, dst, dst_stride, width,
                                 height, y_begin, y_end, channels, kernel_width,
                                 sigma_x, border_type);
}

template <typename T>
kleidicv_error_t median_blur_sorting_network_stripe(
    const T *src, size_t src_stride, T *dst, size_t dst_stride, size_t width,
    size_t height, size_t y_begin, size_t y_end, size_t channels,
    size_t kernel_width, size_t, FixedBorderType border_type) {
#if KLEIDICV_ENABLE_RVV
  if constexpr (std::is_same_v<T, uint8_t>) {
    if (kernel_width == 3) {
      return median3x3_u8_rvv(src, src_stride, dst, dst_stride, width, height,
                              y_begin, y_end, channels, border_type);
    }
  }
#endif
  return median_naive(src, src_stride, dst, dst_stride, width, height, y_begin,
                      y_end, channels, kernel_width, border_type);
}

#define INSTANTIATE_MEDIAN(type)                                            \
  template kleidicv_error_t median_blur_sorting_network_stripe<type>(       \
      const type *, size_t, type *, size_t, size_t, size_t, size_t, size_t, \
      size_t, size_t, size_t, FixedBorderType)
INSTANTIATE_MEDIAN(int8_t);
INSTANTIATE_MEDIAN(uint8_t);
INSTANTIATE_MEDIAN(int16_t);
INSTANTIATE_MEDIAN(uint16_t);
INSTANTIATE_MEDIAN(int32_t);
INSTANTIATE_MEDIAN(uint32_t);
INSTANTIATE_MEDIAN(float);
#undef INSTANTIATE_MEDIAN

kleidicv_error_t median_blur_small_hist_stripe_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    size_t kernel_width, size_t, FixedBorderType border_type) {
  return median_histogram_u8(src, src_stride, dst, dst_stride, width, height,
                             y_begin, y_end, channels, kernel_width,
                             border_type);
}

kleidicv_error_t median_blur_large_hist_stripe_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t y_begin, size_t y_end, size_t channels,
    size_t kernel_width, size_t, FixedBorderType border_type) {
  return median_histogram_u8(src, src_stride, dst, dst_stride, width, height,
                             y_begin, y_end, channels, kernel_width,
                             border_type);
}

kleidicv_error_t kleidicv_blur_and_downsample_stripe_u8(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    uint8_t *dst, size_t dst_stride, size_t y_begin, size_t y_end,
    size_t channels, FixedBorderType border_type) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, src_height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, (src_height + 1) / 2);
  CHECK_IMAGE_SIZE(src_width, src_height);
  void *workspace = allocate_workspace();
  if (workspace == nullptr) {
    return KLEIDICV_ERROR_ALLOCATION;
  }
  static constexpr uint8_t kernel[5] = {1, 4, 6, 4, 1};
  for (size_t sy = (y_begin + 1) & ~size_t{1}; sy < y_end; sy += 2) {
    uint8_t *dst_row = row_at(dst, dst_stride, sy / 2);
    for (size_t x = 0; x < src_width; x += 2) {
      if (x >= 2 && x + 2 < src_width) {
        continue;
      }
      for (size_t c = 0; c < channels; ++c) {
        uint32_t sum = 0;
        for (size_t ky = 0; ky < 5; ++ky) {
          const ptrdiff_t iy = border_index(
              static_cast<ptrdiff_t>(sy) + static_cast<ptrdiff_t>(ky) - 2,
              src_height, border_type);
          const uint8_t *src_row = row_at(src, src_stride, iy);
          for (size_t kx = 0; kx < 5; ++kx) {
            const ptrdiff_t ix = border_index(
                static_cast<ptrdiff_t>(x) + static_cast<ptrdiff_t>(kx) - 2,
                src_width, border_type);
            sum += src_row[ix * channels + c] * kernel[kx] * kernel[ky];
          }
        }
        dst_row[(x / 2) * channels + c] =
            static_cast<uint8_t>((sum + 128U) >> 8U);
      }
    }
#if KLEIDICV_ENABLE_RVV
    const size_t dx_end = (src_width - 1) / 2;
    for (size_t c = 0; c < channels; ++c) {
      size_t dx = 1;
      while (dx < dx_end) {
        const size_t vl = __riscv_vsetvl_e8m1(dx_end - dx);
        vuint16m2_t sum = __riscv_vmv_v_x_u16m2(0, vl);
        for (size_t ky = 0; ky < 5; ++ky) {
          const ptrdiff_t iy = border_index(
              static_cast<ptrdiff_t>(sy) + static_cast<ptrdiff_t>(ky) - 2,
              src_height, border_type);
          const uint8_t *src_row = row_at(src, src_stride, iy);
          for (size_t kx = 0; kx < 5; ++kx) {
            const size_t source_x = 2 * dx + kx - 2;
            const vuint8m1_t pixels =
                __riscv_vlse8_v_u8m1(src_row + source_x * channels + c,
                                     static_cast<ptrdiff_t>(2 * channels), vl);
            sum = __riscv_vwmaccu_vx_u16m2(
                sum, static_cast<uint8_t>(kernel[kx] * kernel[ky]), pixels, vl);
          }
        }
        __riscv_vsse8_v_u8m1(dst_row + dx * channels + c,
                             static_cast<ptrdiff_t>(channels),
                             __riscv_vnclipu_wx_u8m1(sum, 8, 0, vl), vl);
        dx += vl;
      }
    }
#else
    for (size_t x = 2; x + 2 < src_width; x += 2) {
      for (size_t c = 0; c < channels; ++c) {
        uint32_t sum = 0;
        for (size_t ky = 0; ky < 5; ++ky) {
          const ptrdiff_t iy = border_index(
              static_cast<ptrdiff_t>(sy) + static_cast<ptrdiff_t>(ky) - 2,
              src_height, border_type);
          const uint8_t *src_row = row_at(src, src_stride, iy);
          for (size_t kx = 0; kx < 5; ++kx) {
            sum +=
                src_row[(x + kx - 2) * channels + c] * kernel[kx] * kernel[ky];
          }
        }
        dst_row[(x / 2) * channels + c] =
            static_cast<uint8_t>((sum + 128U) >> 8U);
      }
    }
#endif
  }
  std::free(workspace);
  return KLEIDICV_OK;
}

template <typename T>
kleidicv_error_t separable_filter_2d_stripe(const T *src, size_t src_stride,
                                            T *dst, size_t dst_stride,
                                            size_t width, size_t height,
                                            size_t y_begin, size_t y_end,
                                            size_t channels, const T *kernel_x,
                                            size_t, const T *kernel_y, size_t,
                                            FixedBorderType border_type) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  CHECK_POINTERS(kernel_x, kernel_y);
  if (channels > KLEIDICV_MAXIMUM_CHANNEL_COUNT) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  void *workspace = allocate_workspace();
  if (workspace == nullptr) {
    return KLEIDICV_ERROR_ALLOCATION;
  }
  constexpr uint64_t maximum = std::numeric_limits<T>::max();
  const auto *src_bytes = reinterpret_cast<const uint8_t *>(src);
  for (size_t y = y_begin; y < y_end; ++y) {
    auto *dst_row = reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(dst) +
                                          y * dst_stride);
    for (size_t x = 0; x < width; ++x) {
      if (x >= 2 && x + 2 < width) {
        continue;
      }
      for (size_t c = 0; c < channels; ++c) {
        uint64_t horizontal = 0;
        for (size_t kx = 0; kx < 5; ++kx) {
          const ptrdiff_t sx = border_index(
              static_cast<ptrdiff_t>(x) + static_cast<ptrdiff_t>(kx) - 2, width,
              border_type);
          uint64_t vertical = 0;
          for (size_t ky = 0; ky < 5; ++ky) {
            const ptrdiff_t sy = border_index(
                static_cast<ptrdiff_t>(y) + static_cast<ptrdiff_t>(ky) - 2,
                height, border_type);
            const auto *src_row = reinterpret_cast<const T *>(
                src_bytes + static_cast<size_t>(sy) * src_stride);
            vertical = std::min(
                maximum,
                vertical +
                    std::min(maximum, uint64_t{src_row[sx * channels + c]} *
                                          kernel_y[ky]));
          }
          horizontal = std::min(
              maximum, horizontal + std::min(maximum, vertical * kernel_x[kx]));
        }
        dst_row[x * channels + c] = static_cast<T>(horizontal);
      }
    }
#if KLEIDICV_ENABLE_RVV
    size_t element = 2 * channels;
    const size_t element_end = (width - 2) * channels;
    while (element < element_end) {
      if constexpr (sizeof(T) == 1) {
        const size_t vl = __riscv_vsetvl_e8m1(element_end - element);
        vuint32m4_t horizontal = __riscv_vmv_v_x_u32m4(0, vl);
        for (size_t kx = 0; kx < 5; ++kx) {
          vuint32m4_t vertical = __riscv_vmv_v_x_u32m4(0, vl);
          for (size_t ky = 0; ky < 5; ++ky) {
            const ptrdiff_t sy = border_index(
                static_cast<ptrdiff_t>(y) + static_cast<ptrdiff_t>(ky) - 2,
                height, border_type);
            const auto *src_row = reinterpret_cast<const uint8_t *>(
                src_bytes + static_cast<size_t>(sy) * src_stride);
            const ptrdiff_t offset = (static_cast<ptrdiff_t>(kx) - 2) *
                                     static_cast<ptrdiff_t>(channels);
            const vuint16m2_t pixels = __riscv_vzext_vf2_u16m2(
                __riscv_vle8_v_u8m1(src_row + element + offset, vl), vl);
            vertical = __riscv_vsaddu_vv_u32m4(
                vertical, __riscv_vwmulu_vx_u32m4(pixels, kernel_y[ky], vl),
                vl);
          }
          vertical = __riscv_vminu_vx_u32m4(vertical, maximum, vl);
          const vuint16m2_t vertical_narrow =
              __riscv_vnclipu_wx_u16m2(vertical, 0, 0, vl);
          horizontal = __riscv_vsaddu_vv_u32m4(
              horizontal,
              __riscv_vwmulu_vx_u32m4(vertical_narrow, kernel_x[kx], vl), vl);
        }
        horizontal = __riscv_vminu_vx_u32m4(horizontal, maximum, vl);
        const vuint16m2_t narrow =
            __riscv_vnclipu_wx_u16m2(horizontal, 0, 0, vl);
        __riscv_vse8_v_u8m1(reinterpret_cast<uint8_t *>(dst_row) + element,
                            __riscv_vnclipu_wx_u8m1(narrow, 0, 0, vl), vl);
        element += vl;
      } else {
        const size_t vl = __riscv_vsetvl_e16m1(element_end - element);
        vuint32m2_t horizontal = __riscv_vmv_v_x_u32m2(0, vl);
        for (size_t kx = 0; kx < 5; ++kx) {
          vuint32m2_t vertical = __riscv_vmv_v_x_u32m2(0, vl);
          for (size_t ky = 0; ky < 5; ++ky) {
            const ptrdiff_t sy = border_index(
                static_cast<ptrdiff_t>(y) + static_cast<ptrdiff_t>(ky) - 2,
                height, border_type);
            const auto *src_row = reinterpret_cast<const uint16_t *>(
                src_bytes + static_cast<size_t>(sy) * src_stride);
            const ptrdiff_t offset = (static_cast<ptrdiff_t>(kx) - 2) *
                                     static_cast<ptrdiff_t>(channels);
            const vuint16m1_t pixels =
                __riscv_vle16_v_u16m1(src_row + element + offset, vl);
            vertical = __riscv_vsaddu_vv_u32m2(
                vertical, __riscv_vwmulu_vx_u32m2(pixels, kernel_y[ky], vl),
                vl);
          }
          vertical = __riscv_vminu_vx_u32m2(vertical, maximum, vl);
          const vuint16m1_t vertical_narrow =
              __riscv_vnclipu_wx_u16m1(vertical, 0, 0, vl);
          horizontal = __riscv_vsaddu_vv_u32m2(
              horizontal,
              __riscv_vwmulu_vx_u32m2(vertical_narrow, kernel_x[kx], vl), vl);
        }
        horizontal = __riscv_vminu_vx_u32m2(horizontal, maximum, vl);
        __riscv_vse16_v_u16m1(reinterpret_cast<uint16_t *>(dst_row) + element,
                              __riscv_vnclipu_wx_u16m1(horizontal, 0, 0, vl),
                              vl);
        element += vl;
      }
    }
#else
    for (size_t x = 2; x + 2 < width; ++x) {
      for (size_t c = 0; c < channels; ++c) {
        uint64_t horizontal = 0;
        for (size_t kx = 0; kx < 5; ++kx) {
          uint64_t vertical = 0;
          for (size_t ky = 0; ky < 5; ++ky) {
            const ptrdiff_t sy = border_index(
                static_cast<ptrdiff_t>(y) + static_cast<ptrdiff_t>(ky) - 2,
                height, border_type);
            const auto *src_row = reinterpret_cast<const T *>(
                src_bytes + static_cast<size_t>(sy) * src_stride);
            vertical = std::min(
                maximum,
                vertical +
                    std::min(maximum,
                             uint64_t{src_row[(x + kx - 2) * channels + c]} *
                                 kernel_y[ky]));
          }
          horizontal = std::min(
              maximum, horizontal + std::min(maximum, vertical * kernel_x[kx]));
        }
        dst_row[x * channels + c] = static_cast<T>(horizontal);
      }
    }
#endif
  }
  std::free(workspace);
  return KLEIDICV_OK;
}

template kleidicv_error_t separable_filter_2d_stripe<uint8_t>(
    const uint8_t *, size_t, uint8_t *, size_t, size_t, size_t, size_t, size_t,
    size_t, const uint8_t *, size_t, const uint8_t *, size_t, FixedBorderType);
template kleidicv_error_t separable_filter_2d_stripe<uint16_t>(
    const uint16_t *, size_t, uint16_t *, size_t, size_t, size_t, size_t,
    size_t, size_t, const uint16_t *, size_t, const uint16_t *, size_t,
    FixedBorderType);

}  // namespace kleidicv::rvv
