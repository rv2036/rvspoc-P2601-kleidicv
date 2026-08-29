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

#if KLEIDICV_ENABLE_RVV

template <typename T>
struct MinMaxOps;

#define KLEIDICV_SIGNED_MIN_MAX_OPS(type, bits)                         \
  template <>                                                          \
  struct MinMaxOps<type> {                                             \
    using Vector = vint##bits##m1_t;                                   \
    static size_t setvl(size_t n) { return __riscv_vsetvl_e##bits##m1(n); } \
    static Vector load(const type *src, size_t vl) {                    \
      return __riscv_vle##bits##_v_i##bits##m1(src, vl);               \
    }                                                                   \
    static Vector broadcast(type value) {                              \
      return __riscv_vmv_v_x_i##bits##m1(value, 1);                    \
    }                                                                   \
    static Vector reduce_min(Vector input, Vector seed, size_t vl) {    \
      return __riscv_vredmin_vs_i##bits##m1_i##bits##m1(input, seed, vl); \
    }                                                                   \
    static Vector reduce_max(Vector input, Vector seed, size_t vl) {    \
      return __riscv_vredmax_vs_i##bits##m1_i##bits##m1(input, seed, vl); \
    }                                                                   \
    static type extract(Vector value) {                                \
      return static_cast<type>(__riscv_vmv_x_s_i##bits##m1_i##bits(value)); \
    }                                                                   \
  }

#define KLEIDICV_UNSIGNED_MIN_MAX_OPS(type, bits)                       \
  template <>                                                          \
  struct MinMaxOps<type> {                                             \
    using Vector = vuint##bits##m1_t;                                  \
    static size_t setvl(size_t n) { return __riscv_vsetvl_e##bits##m1(n); } \
    static Vector load(const type *src, size_t vl) {                    \
      return __riscv_vle##bits##_v_u##bits##m1(src, vl);               \
    }                                                                   \
    static Vector broadcast(type value) {                              \
      return __riscv_vmv_v_x_u##bits##m1(value, 1);                    \
    }                                                                   \
    static Vector reduce_min(Vector input, Vector seed, size_t vl) {    \
      return __riscv_vredminu_vs_u##bits##m1_u##bits##m1(input, seed, vl); \
    }                                                                   \
    static Vector reduce_max(Vector input, Vector seed, size_t vl) {    \
      return __riscv_vredmaxu_vs_u##bits##m1_u##bits##m1(input, seed, vl); \
    }                                                                   \
    static type extract(Vector value) {                                \
      return static_cast<type>(__riscv_vmv_x_s_u##bits##m1_u##bits(value)); \
    }                                                                   \
  }

KLEIDICV_UNSIGNED_MIN_MAX_OPS(uint8_t, 8);
KLEIDICV_SIGNED_MIN_MAX_OPS(int8_t, 8);
KLEIDICV_UNSIGNED_MIN_MAX_OPS(uint16_t, 16);
KLEIDICV_SIGNED_MIN_MAX_OPS(int16_t, 16);
KLEIDICV_SIGNED_MIN_MAX_OPS(int32_t, 32);

#undef KLEIDICV_UNSIGNED_MIN_MAX_OPS
#undef KLEIDICV_SIGNED_MIN_MAX_OPS

template <>
struct MinMaxOps<float> {
  using Vector = vfloat32m1_t;
  static size_t setvl(size_t n) { return __riscv_vsetvl_e32m1(n); }
  static Vector load(const float *src, size_t vl) {
    return __riscv_vle32_v_f32m1(src, vl);
  }
  static Vector broadcast(float value) {
    return __riscv_vfmv_v_f_f32m1(value, 1);
  }
  static Vector reduce_min(Vector input, Vector seed, size_t vl) {
    return __riscv_vfredmin_vs_f32m1_f32m1(input, seed, vl);
  }
  static Vector reduce_max(Vector input, Vector seed, size_t vl) {
    return __riscv_vfredmax_vs_f32m1_f32m1(input, seed, vl);
  }
  static float extract(Vector value) {
    return __riscv_vfmv_f_s_f32m1_f32(value);
  }
};

#endif  // KLEIDICV_ENABLE_RVV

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
#if KLEIDICV_ENABLE_RVV
  auto vector_minimum = MinMaxOps<T>::broadcast(minimum);
  auto vector_maximum = MinMaxOps<T>::broadcast(maximum);
#endif
  for (size_t y = 0; y < height; ++y) {
    const T *row = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    while (x < width) {
      const size_t vl = MinMaxOps<T>::setvl(width - x);
      const auto input = MinMaxOps<T>::load(row + x, vl);
      vector_minimum =
          MinMaxOps<T>::reduce_min(input, vector_minimum, vl);
      vector_maximum =
          MinMaxOps<T>::reduce_max(input, vector_maximum, vl);
      x += vl;
    }
#else
    for (; x < width; ++x) {
      minimum = std::min(minimum, row[x]);
      maximum = std::max(maximum, row[x]);
    }
#endif
  }
#if KLEIDICV_ENABLE_RVV
  minimum = MinMaxOps<T>::extract(vector_minimum);
  maximum = MinMaxOps<T>::extract(vector_maximum);
#endif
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

  T minimum = 0;
  T maximum = 0;
  kleidicv_error_t result =
      min_max(src, src_stride, width, height, &minimum, &maximum);
  if (result != KLEIDICV_OK) {
    return result;
  }
  size_t minimum_offset = 0;
  size_t maximum_offset = 0;
  bool found_minimum = false;
  bool found_maximum = false;
  for (size_t y = 0; y < height; ++y) {
    const T *row = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    while (x < width && (!found_minimum || !found_maximum)) {
      const size_t vl = __riscv_vsetvl_e8m1(width - x);
      const vuint8m1_t input = __riscv_vle8_v_u8m1(row + x, vl);
      if (!found_minimum) {
        const vbool8_t matches =
            __riscv_vmseq_vx_u8m1_b8(input, minimum, vl);
        const ptrdiff_t index = __riscv_vfirst_m_b8(matches, vl);
        if (index >= 0) {
          minimum_offset = y * src_stride + x + static_cast<size_t>(index);
          found_minimum = true;
        }
      }
      if (!found_maximum) {
        const vbool8_t matches =
            __riscv_vmseq_vx_u8m1_b8(input, maximum, vl);
        const ptrdiff_t index = __riscv_vfirst_m_b8(matches, vl);
        if (index >= 0) {
          maximum_offset = y * src_stride + x + static_cast<size_t>(index);
          found_maximum = true;
        }
      }
      x += vl;
    }
#else
    for (; x < width; ++x) {
      const size_t offset = y * src_stride + x * sizeof(T);
      if (!found_minimum && row[x] == minimum) {
        minimum_offset = offset;
        found_minimum = true;
      }
      if (!found_maximum && row[x] == maximum) {
        maximum_offset = offset;
        found_maximum = true;
      }
    }
#endif
    if (found_minimum && found_maximum) {
      break;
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
#if KLEIDICV_ENABLE_RVV
  vfloat64m1_t vector_result = __riscv_vfmv_v_f_f64m1(0.0, 1);
#endif
  for (size_t y = 0; y < height; ++y) {
    const T *row = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    while (x < width) {
      const size_t vl = __riscv_vsetvl_e32m1(width - x);
      const vfloat32m1_t input = __riscv_vle32_v_f32m1(row + x, vl);
      vector_result =
          __riscv_vfwredosum_vs_f32m1_f64m1(input, vector_result, vl);
      x += vl;
    }
#else
    for (; x < width; ++x) {
      result += static_cast<TInternal>(row[x]);
    }
#endif
  }
#if KLEIDICV_ENABLE_RVV
  result = static_cast<TInternal>(__riscv_vfmv_f_s_f64m1_f64(vector_result));
#endif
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
