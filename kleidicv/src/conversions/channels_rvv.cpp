// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <cstring>

#include "kleidicv/config.h"

#if KLEIDICV_ENABLE_RVV
#include <riscv_vector.h>
#endif

#include "kleidicv/conversions/gray_to_rgb.h"
#include "kleidicv/conversions/merge.h"
#include "kleidicv/conversions/rgb_to_rgb.h"
#include "kleidicv/conversions/split.h"
#include "kleidicv/kleidicv.h"
#include "kleidicv/utils.h"

namespace kleidicv::rvv {

template <size_t Channels>
static kleidicv_error_t gray_to_color(const uint8_t *src, size_t src_stride,
                                      uint8_t *dst, size_t dst_stride,
                                      size_t width, size_t height) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);

  for (size_t y = 0; y < height; ++y) {
    const uint8_t *in = src + y * src_stride;
    uint8_t *out = dst + y * dst_stride;
    if (in == out) {
      for (size_t x = width; x-- > 0;) {
        const uint8_t gray = in[x];
        out[Channels * x] = gray;
        out[Channels * x + 1] = gray;
        out[Channels * x + 2] = gray;
        if constexpr (Channels == 4) {
          out[Channels * x + 3] = 0xFF;
        }
      }
      continue;
    }

    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    while (x < width) {
      const size_t vl = __riscv_vsetvl_e8m1(width - x);
      const vuint8m1_t gray = __riscv_vle8_v_u8m1(in + x, vl);
      if constexpr (Channels == 3) {
        const vuint8m1x3_t rgb =
            __riscv_vcreate_v_u8m1x3(gray, gray, gray);
        __riscv_vsseg3e8_v_u8m1x3(out + Channels * x, rgb, vl);
      } else {
        const vuint8m1_t alpha = __riscv_vmv_v_x_u8m1(0xFF, vl);
        const vuint8m1x4_t rgba =
            __riscv_vcreate_v_u8m1x4(gray, gray, gray, alpha);
        __riscv_vsseg4e8_v_u8m1x4(out + Channels * x, rgba, vl);
      }
      x += vl;
    }
#else
    for (; x < width; ++x) {
      out[Channels * x] = in[x];
      out[Channels * x + 1] = in[x];
      out[Channels * x + 2] = in[x];
      if constexpr (Channels == 4) {
        out[Channels * x + 3] = 0xFF;
      }
    }
#endif
  }
  return KLEIDICV_OK;
}

kleidicv_error_t gray_to_rgb_u8(const uint8_t *src, size_t src_stride,
                                uint8_t *dst, size_t dst_stride, size_t width,
                                size_t height) {
  return gray_to_color<3>(src, src_stride, dst, dst_stride, width, height);
}

kleidicv_error_t gray_to_rgba_u8(const uint8_t *src, size_t src_stride,
                                 uint8_t *dst, size_t dst_stride, size_t width,
                                 size_t height) {
  return gray_to_color<4>(src, src_stride, dst, dst_stride, width, height);
}

template <size_t SrcChannels, size_t DstChannels, bool SwapRedBlue>
static kleidicv_error_t convert_color(const uint8_t *src, size_t src_stride,
                                      uint8_t *dst, size_t dst_stride,
                                      size_t width, size_t height) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);

  for (size_t y = 0; y < height; ++y) {
    const uint8_t *in = src + y * src_stride;
    uint8_t *out = dst + y * dst_stride;
    if (in == out && DstChannels > SrcChannels) {
      for (size_t x = width; x-- > 0;) {
        const uint8_t red = in[SrcChannels * x];
        const uint8_t green = in[SrcChannels * x + 1];
        const uint8_t blue = in[SrcChannels * x + 2];
        out[DstChannels * x] = SwapRedBlue ? blue : red;
        out[DstChannels * x + 1] = green;
        out[DstChannels * x + 2] = SwapRedBlue ? red : blue;
        out[DstChannels * x + 3] = 0xFF;
      }
      continue;
    }

    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    while (x < width) {
      const size_t vl = __riscv_vsetvl_e8m1(width - x);
      if constexpr (SrcChannels == 3) {
        const vuint8m1x3_t source =
            __riscv_vlseg3e8_v_u8m1x3(in + SrcChannels * x, vl);
        const vuint8m1_t red =
            __riscv_vget_v_u8m1x3_u8m1(source, 0);
        const vuint8m1_t green =
            __riscv_vget_v_u8m1x3_u8m1(source, 1);
        const vuint8m1_t blue =
            __riscv_vget_v_u8m1x3_u8m1(source, 2);
        if constexpr (DstChannels == 3) {
          const vuint8m1x3_t result = __riscv_vcreate_v_u8m1x3(
              SwapRedBlue ? blue : red, green, SwapRedBlue ? red : blue);
          __riscv_vsseg3e8_v_u8m1x3(out + DstChannels * x, result, vl);
        } else {
          const vuint8m1_t alpha = __riscv_vmv_v_x_u8m1(0xFF, vl);
          const vuint8m1x4_t result = __riscv_vcreate_v_u8m1x4(
              SwapRedBlue ? blue : red, green, SwapRedBlue ? red : blue,
              alpha);
          __riscv_vsseg4e8_v_u8m1x4(out + DstChannels * x, result, vl);
        }
      } else {
        const vuint8m1x4_t source =
            __riscv_vlseg4e8_v_u8m1x4(in + SrcChannels * x, vl);
        const vuint8m1_t red =
            __riscv_vget_v_u8m1x4_u8m1(source, 0);
        const vuint8m1_t green =
            __riscv_vget_v_u8m1x4_u8m1(source, 1);
        const vuint8m1_t blue =
            __riscv_vget_v_u8m1x4_u8m1(source, 2);
        const vuint8m1_t alpha =
            __riscv_vget_v_u8m1x4_u8m1(source, 3);
        if constexpr (DstChannels == 3) {
          const vuint8m1x3_t result = __riscv_vcreate_v_u8m1x3(
              SwapRedBlue ? blue : red, green, SwapRedBlue ? red : blue);
          __riscv_vsseg3e8_v_u8m1x3(out + DstChannels * x, result, vl);
        } else {
          const vuint8m1x4_t result = __riscv_vcreate_v_u8m1x4(
              SwapRedBlue ? blue : red, green, SwapRedBlue ? red : blue,
              alpha);
          __riscv_vsseg4e8_v_u8m1x4(out + DstChannels * x, result, vl);
        }
      }
      x += vl;
    }
#else
    for (; x < width; ++x) {
      const uint8_t red = in[SrcChannels * x];
      const uint8_t green = in[SrcChannels * x + 1];
      const uint8_t blue = in[SrcChannels * x + 2];
      out[DstChannels * x] = SwapRedBlue ? blue : red;
      out[DstChannels * x + 1] = green;
      out[DstChannels * x + 2] = SwapRedBlue ? red : blue;
      if constexpr (DstChannels == 4) {
        out[DstChannels * x + 3] =
            SrcChannels == 4 ? in[SrcChannels * x + 3] : 0xFF;
      }
    }
#endif
  }
  return KLEIDICV_OK;
}

kleidicv_error_t rgb_to_bgr_u8(const uint8_t *src, size_t src_stride,
                               uint8_t *dst, size_t dst_stride, size_t width,
                               size_t height) {
  return convert_color<3, 3, true>(src, src_stride, dst, dst_stride, width,
                                   height);
}

kleidicv_error_t rgba_to_bgra_u8(const uint8_t *src, size_t src_stride,
                                 uint8_t *dst, size_t dst_stride, size_t width,
                                 size_t height) {
  return convert_color<4, 4, true>(src, src_stride, dst, dst_stride, width,
                                   height);
}

kleidicv_error_t rgb_to_bgra_u8(const uint8_t *src, size_t src_stride,
                                uint8_t *dst, size_t dst_stride, size_t width,
                                size_t height) {
  return convert_color<3, 4, true>(src, src_stride, dst, dst_stride, width,
                                   height);
}

kleidicv_error_t rgb_to_rgba_u8(const uint8_t *src, size_t src_stride,
                                uint8_t *dst, size_t dst_stride, size_t width,
                                size_t height) {
  return convert_color<3, 4, false>(src, src_stride, dst, dst_stride, width,
                                    height);
}

kleidicv_error_t rgba_to_bgr_u8(const uint8_t *src, size_t src_stride,
                                uint8_t *dst, size_t dst_stride, size_t width,
                                size_t height) {
  return convert_color<4, 3, true>(src, src_stride, dst, dst_stride, width,
                                   height);
}

kleidicv_error_t rgba_to_rgb_u8(const uint8_t *src, size_t src_stride,
                                uint8_t *dst, size_t dst_stride, size_t width,
                                size_t height) {
  return convert_color<4, 3, false>(src, src_stride, dst, dst_stride, width,
                                    height);
}

static bool is_supported_element_size(size_t element_size) {
  return element_size == 1 || element_size == 2 || element_size == 4 ||
         element_size == 8;
}

static bool is_aligned(const void *pointer, size_t alignment) {
  return reinterpret_cast<uintptr_t>(pointer) % alignment == 0;
}

kleidicv_error_t split(const void *src_data, size_t src_stride, void **dst_data,
                       const size_t *dst_strides, size_t width, size_t height,
                       size_t channels, size_t element_size) {
  if (channels < 2) {
    return KLEIDICV_ERROR_RANGE;
  }
  if (channels > 4 || !is_supported_element_size(element_size)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  if (src_data == nullptr || dst_data == nullptr || dst_strides == nullptr) {
    return KLEIDICV_ERROR_NULL_POINTER;
  }
  if (!is_aligned(src_data, element_size) ||
      (height > 1 && src_stride % element_size != 0)) {
    return KLEIDICV_ERROR_ALIGNMENT;
  }
  for (size_t channel = 0; channel < channels; ++channel) {
    if (dst_data[channel] == nullptr) {
      return KLEIDICV_ERROR_NULL_POINTER;
    }
    if (!is_aligned(dst_data[channel], element_size) ||
        (height > 1 && dst_strides[channel] % element_size != 0)) {
      return KLEIDICV_ERROR_ALIGNMENT;
    }
  }
  CHECK_IMAGE_SIZE(width, height);

  const auto *src_bytes = static_cast<const uint8_t *>(src_data);
  for (size_t y = 0; y < height; ++y) {
    const uint8_t *in = src_bytes + y * src_stride;
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    if (element_size == 1) {
      while (x < width) {
        const size_t vl = __riscv_vsetvl_e8m1(width - x);
        for (size_t channel = 0; channel < channels; ++channel) {
          const vuint8m1_t values = __riscv_vlse8_v_u8m1(
              in + channels * x + channel, static_cast<ptrdiff_t>(channels),
              vl);
          auto *out = static_cast<uint8_t *>(dst_data[channel]) +
                      y * dst_strides[channel];
          __riscv_vse8_v_u8m1(out + x, values, vl);
        }
        x += vl;
      }
    }
#endif
    for (; x < width; ++x) {
      for (size_t channel = 0; channel < channels; ++channel) {
        auto *out = static_cast<uint8_t *>(dst_data[channel]) +
                    y * dst_strides[channel];
        std::memcpy(out + x * element_size,
                    in + (x * channels + channel) * element_size,
                    element_size);
      }
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t merge(const void **srcs, const size_t *src_strides, void *dst,
                       size_t dst_stride, size_t width, size_t height,
                       size_t channels, size_t element_size) {
  if (channels < 2) {
    return KLEIDICV_ERROR_RANGE;
  }
  if (channels > 4 || !is_supported_element_size(element_size)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  if (srcs == nullptr || src_strides == nullptr || dst == nullptr) {
    return KLEIDICV_ERROR_NULL_POINTER;
  }
  if (!is_aligned(dst, element_size) ||
      (height > 1 && dst_stride % element_size != 0)) {
    return KLEIDICV_ERROR_ALIGNMENT;
  }
  for (size_t channel = 0; channel < channels; ++channel) {
    if (srcs[channel] == nullptr) {
      return KLEIDICV_ERROR_NULL_POINTER;
    }
    if (!is_aligned(srcs[channel], element_size) ||
        (height > 1 && src_strides[channel] % element_size != 0)) {
      return KLEIDICV_ERROR_ALIGNMENT;
    }
  }
  CHECK_IMAGE_SIZE(width, height);

  auto *dst_bytes = static_cast<uint8_t *>(dst);
  for (size_t y = 0; y < height; ++y) {
    uint8_t *out = dst_bytes + y * dst_stride;
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    if (element_size == 1) {
      while (x < width) {
        const size_t vl = __riscv_vsetvl_e8m1(width - x);
        for (size_t channel = 0; channel < channels; ++channel) {
          const auto *in = static_cast<const uint8_t *>(srcs[channel]) +
                           y * src_strides[channel];
          const vuint8m1_t values = __riscv_vle8_v_u8m1(in + x, vl);
          __riscv_vsse8_v_u8m1(out + channels * x + channel,
                               static_cast<ptrdiff_t>(channels), values, vl);
        }
        x += vl;
      }
    }
#endif
    for (; x < width; ++x) {
      for (size_t channel = 0; channel < channels; ++channel) {
        const auto *in = static_cast<const uint8_t *>(srcs[channel]) +
                         y * src_strides[channel];
        std::memcpy(out + (x * channels + channel) * element_size,
                    in + x * element_size, element_size);
      }
    }
  }
  return KLEIDICV_OK;
}

}  // namespace kleidicv::rvv
