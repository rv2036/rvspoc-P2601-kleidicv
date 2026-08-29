// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <limits>

#include "kleidicv/config.h"

#if KLEIDICV_ENABLE_RVV
#include <riscv_vector.h>
#endif

#include "kleidicv/kleidicv.h"
#include "kleidicv/utils.h"

namespace kleidicv::rvv {

template <typename T>
static kleidicv_error_t count_nonzeros(const T *src, size_t src_stride,
                                       size_t width, size_t height,
                                       size_t *count) {
  CHECK_POINTERS(count);
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_IMAGE_SIZE(width, height);

  size_t result = 0;
  for (size_t y = 0; y < height; ++y) {
    const T *row = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    while (x < width) {
      const size_t vl = __riscv_vsetvl_e8m1(width - x);
      const vuint8m1_t input = __riscv_vle8_v_u8m1(row + x, vl);
      const vbool8_t nonzero = __riscv_vmsne_vx_u8m1_b8(input, 0, vl);
      result += __riscv_vcpop_m_b8(nonzero, vl);
      x += vl;
    }
#else
    for (; x < width; ++x) {
      result += row[x] != 0;
    }
#endif
  }
  *count = result;
  return KLEIDICV_OK;
}

template <typename T>
kleidicv_error_t min_max(const T *src, size_t src_stride, size_t width,
                         size_t height, T *min_value, T *max_value) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  if (KLEIDICV_UNLIKELY(width == 0 || height == 0)) {
    return KLEIDICV_ERROR_RANGE;
  }

  T minimum = std::numeric_limits<T>::max();
  T maximum = std::numeric_limits<T>::lowest();
  for (size_t y = 0; y < height; ++y) {
    const T *row = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    for (size_t x = 0; x < width; ++x) {
      minimum = std::min(minimum, row[x]);
      maximum = std::max(maximum, row[x]);
    }
  }
  if (min_value != nullptr) {
    *min_value = minimum;
  }
  if (max_value != nullptr) {
    *max_value = maximum;
  }
  return KLEIDICV_OK;
}

template <typename T>
kleidicv_error_t min_max_loc(const T *src, size_t src_stride, size_t width,
                             size_t height, size_t *min_offset,
                             size_t *max_offset) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  if (KLEIDICV_UNLIKELY(width == 0 || height == 0)) {
    return KLEIDICV_ERROR_RANGE;
  }

  T minimum = std::numeric_limits<T>::max();
  T maximum = std::numeric_limits<T>::lowest();
  size_t minimum_offset = 0;
  size_t maximum_offset = 0;
  for (size_t y = 0; y < height; ++y) {
    const T *row = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    for (size_t x = 0; x < width; ++x) {
      const size_t offset = y * src_stride + x * sizeof(T);
      if (row[x] < minimum) {
        minimum = row[x];
        minimum_offset = offset;
      }
      if (row[x] > maximum) {
        maximum = row[x];
        maximum_offset = offset;
      }
    }
  }
  if (min_offset != nullptr) {
    *min_offset = minimum_offset;
  }
  if (max_offset != nullptr) {
    *max_offset = maximum_offset;
  }
  return KLEIDICV_OK;
}

template <typename T, typename TInternal>
kleidicv_error_t sum(const T *src, size_t src_stride, size_t width,
                     size_t height, T *sum_value) {
  CHECK_POINTERS(sum_value);
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_IMAGE_SIZE(width, height);

  TInternal result = 0;
  for (size_t y = 0; y < height; ++y) {
    const T *row = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    for (size_t x = 0; x < width; ++x) {
      result += static_cast<TInternal>(row[x]);
    }
  }
  *sum_value = static_cast<T>(result);
  return KLEIDICV_OK;
}

#define KLEIDICV_INSTANTIATE_MIN_MAX(type)                             \
  template kleidicv_error_t min_max<type>(const type *, size_t, size_t, \
                                           size_t, type *, type *)

KLEIDICV_INSTANTIATE_MIN_MAX(uint8_t);
KLEIDICV_INSTANTIATE_MIN_MAX(int8_t);
KLEIDICV_INSTANTIATE_MIN_MAX(uint16_t);
KLEIDICV_INSTANTIATE_MIN_MAX(int16_t);
KLEIDICV_INSTANTIATE_MIN_MAX(int32_t);
KLEIDICV_INSTANTIATE_MIN_MAX(float);

#undef KLEIDICV_INSTANTIATE_MIN_MAX

template kleidicv_error_t min_max_loc<uint8_t>(const uint8_t *, size_t,
                                                size_t, size_t, size_t *,
                                                size_t *);
template kleidicv_error_t sum<float, double>(const float *, size_t, size_t,
                                             size_t, float *);

}  // namespace kleidicv::rvv

extern "C" {

decltype(kleidicv::rvv::count_nonzeros<uint8_t>) *kleidicv_count_nonzeros_u8 =
    kleidicv::rvv::count_nonzeros<uint8_t>;

}  // extern "C"
