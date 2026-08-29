// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>

#include "kleidicv/config.h"

#if KLEIDICV_ENABLE_RVV
#include <riscv_vector.h>
#endif

#include "kleidicv/kleidicv.h"
#include "kleidicv/morphology/morphology.h"
#include "kleidicv/morphology/workspace.h"
#include "kleidicv/types.h"
#include "kleidicv/utils.h"

namespace kleidicv::rvv {

template <bool kDilate>
class MorphologyOperation final {
 public:
  using SourceType = uint8_t;
  using BufferType = uint8_t;
  using DestinationType = uint8_t;
  using CopyData = MorphologyWorkspace::CopyDataMemcpy<uint8_t>;

  explicit MorphologyOperation(Rectangle kernel) : kernel_{kernel} {}

  void process_horizontal(Rectangle rect, Rows<const uint8_t> src_rows,
                          Rows<uint8_t> dst_rows) {
    const size_t length = rect.width() * src_rows.channels();
    for (size_t y = 0; y < rect.height(); ++y) {
      size_t x = 0;
#if KLEIDICV_ENABLE_RVV
      while (x < length) {
        const size_t vl = __riscv_vsetvl_e8m1(length - x);
        vuint8m1_t result = __riscv_vle8_v_u8m1(&src_rows[x], vl);
        for (size_t kx = 1; kx < kernel_.width(); ++kx) {
          const vuint8m1_t value = __riscv_vle8_v_u8m1(
              &src_rows[x + kx * src_rows.channels()], vl);
          if constexpr (kDilate) {
            result = __riscv_vmaxu_vv_u8m1(result, value, vl);
          } else {
            result = __riscv_vminu_vv_u8m1(result, value, vl);
          }
        }
        __riscv_vse8_v_u8m1(&dst_rows[x], result, vl);
        x += vl;
      }
#else
      for (; x < length; ++x) {
        uint8_t result = src_rows[x];
        for (size_t kx = 1; kx < kernel_.width(); ++kx) {
          const uint8_t value = src_rows[x + kx * src_rows.channels()];
          result = kDilate ? std::max(result, value) : std::min(result, value);
        }
        dst_rows[x] = result;
      }
#endif
      ++src_rows;
      ++dst_rows;
    }
  }

  void process_vertical(Rectangle rect, IndirectRows<uint8_t> src_rows,
                        Rows<uint8_t> dst_rows) {
    const size_t length = rect.width() * src_rows.channels();
    for (size_t y = 0; y < rect.height(); ++y) {
      size_t x = 0;
#if KLEIDICV_ENABLE_RVV
      while (x < length) {
        const size_t vl = __riscv_vsetvl_e8m1(length - x);
        vuint8m1_t result = __riscv_vle8_v_u8m1(&src_rows.at(0)[x], vl);
        for (size_t ky = 1; ky < kernel_.height(); ++ky) {
          const vuint8m1_t value =
              __riscv_vle8_v_u8m1(&src_rows.at(ky)[x], vl);
          if constexpr (kDilate) {
            result = __riscv_vmaxu_vv_u8m1(result, value, vl);
          } else {
            result = __riscv_vminu_vv_u8m1(result, value, vl);
          }
        }
        __riscv_vse8_v_u8m1(&dst_rows[x], result, vl);
        x += vl;
      }
#else
      for (; x < length; ++x) {
        uint8_t result = src_rows.at(0)[x];
        for (size_t ky = 1; ky < kernel_.height(); ++ky) {
          const uint8_t value = src_rows.at(ky)[x];
          result = kDilate ? std::max(result, value) : std::min(result, value);
        }
        dst_rows[x] = result;
      }
#endif
      ++src_rows;
      ++dst_rows;
    }
  }

 private:
  Rectangle kernel_;
};

template <bool kDilate>
static kleidicv_error_t morphology(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t channels, size_t kernel_width,
    size_t kernel_height, size_t anchor_x, size_t anchor_y,
    kleidicv_border_type_t border_type, const uint8_t *border_value,
    size_t iterations) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  CHECK_IMAGE_SIZE(kernel_width, kernel_height);
  auto workspace_border_type = MorphologyWorkspace::get_border_type(border_type);
  if (!workspace_border_type) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  if (!morphology_is_implemented(width, height, kernel_width, kernel_height,
                                 channels)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

  const Rectangle rect{width, height};
  const Rectangle kernel{kernel_width, kernel_height};
  auto workspace_variant = MorphologyWorkspace::create(
      kernel, Point{anchor_x, anchor_y}, *workspace_border_type, border_value,
      channels, sizeof(uint8_t), rect);
  if (auto *error = std::get_if<kleidicv_error_t>(&workspace_variant)) {
    return *error;
  }
  auto &workspace = *std::get_if<MorphologyWorkspace>(&workspace_variant);
  Rows<const uint8_t> current_src{src, src_stride, channels};
  Rows<uint8_t> dst_rows{dst, dst_stride, channels};
  for (size_t i = 0; i < iterations; ++i) {
    workspace.process(current_src, dst_rows, MorphologyOperation<kDilate>{kernel});
    current_src = dst_rows;
  }
  return KLEIDICV_OK;
}

template <typename T>
kleidicv_error_t dilate(const T *src, size_t src_stride, T *dst,
                        size_t dst_stride, size_t width, size_t height,
                        size_t channels, size_t kernel_width,
                        size_t kernel_height, size_t anchor_x, size_t anchor_y,
                        kleidicv_border_type_t border_type,
                        const uint8_t *border_value, size_t iterations) {
  return morphology<true>(src, src_stride, dst, dst_stride, width, height,
                          channels, kernel_width, kernel_height, anchor_x,
                          anchor_y, border_type, border_value, iterations);
}

template <typename T>
kleidicv_error_t erode(const T *src, size_t src_stride, T *dst,
                       size_t dst_stride, size_t width, size_t height,
                       size_t channels, size_t kernel_width,
                       size_t kernel_height, size_t anchor_x, size_t anchor_y,
                       kleidicv_border_type_t border_type,
                       const uint8_t *border_value, size_t iterations) {
  return morphology<false>(src, src_stride, dst, dst_stride, width, height,
                           channels, kernel_width, kernel_height, anchor_x,
                           anchor_y, border_type, border_value, iterations);
}

template kleidicv_error_t dilate<uint8_t>(
    const uint8_t *, size_t, uint8_t *, size_t, size_t, size_t, size_t, size_t,
    size_t, size_t, size_t, kleidicv_border_type_t, const uint8_t *, size_t);
template kleidicv_error_t erode<uint8_t>(
    const uint8_t *, size_t, uint8_t *, size_t, size_t, size_t, size_t, size_t,
    size_t, size_t, size_t, kleidicv_border_type_t, const uint8_t *, size_t);

}  // namespace kleidicv::rvv
