// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: 2026 P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <limits>
#include <type_traits>

#include "kleidicv/kleidicv.h"
#include "kleidicv/utils.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace kleidicv::rvv {

#if defined(__riscv_vector)

namespace {

template <typename T>
struct RvvMinMax;

#define KLEIDICV_DEFINE_RVV_MINMAX(                                         \
    type, vector_type, reduce_type, setvl, load_intrinsic, min_intrinsic,     \
    max_intrinsic, seed_intrinsic, extract_intrinsic)                        \
  template <>                                                               \
  struct RvvMinMax<type> {                                                   \
    using VectorType = vector_type;                                          \
    using ReduceType = reduce_type;                                          \
    static size_t set_vl(size_t length) { return __riscv_##setvl(length); }   \
    static VectorType load(const type *src, size_t vl) {                     \
      return __riscv_##load_intrinsic(src, vl);                              \
    }                                                                        \
    static ReduceType minimum(VectorType values, size_t vl) {                \
      return __riscv_##min_intrinsic(                                        \
          values, __riscv_##seed_intrinsic(                                  \
              std::numeric_limits<type>::max(), 1), vl);                    \
    }                                                                        \
    static ReduceType maximum(VectorType values, size_t vl) {                \
      return __riscv_##max_intrinsic(                                        \
          values, __riscv_##seed_intrinsic(                                  \
              std::numeric_limits<type>::lowest(), 1), vl);                 \
    }                                                                        \
    static type extract(ReduceType value) {                                  \
      return __riscv_##extract_intrinsic(value);                             \
    }                                                                        \
  };

KLEIDICV_DEFINE_RVV_MINMAX(int8_t, vint8m8_t, vint8m1_t, vsetvl_e8m8, vle8_v_i8m8,
                           vredmin_vs_i8m8_i8m1, vredmax_vs_i8m8_i8m1,
                           vmv_v_x_i8m1, vmv_x_s_i8m1_i8);
KLEIDICV_DEFINE_RVV_MINMAX(uint8_t, vuint8m8_t, vuint8m1_t, vsetvl_e8m8, vle8_v_u8m8,
                           vredminu_vs_u8m8_u8m1, vredmaxu_vs_u8m8_u8m1,
                           vmv_v_x_u8m1, vmv_x_s_u8m1_u8);
KLEIDICV_DEFINE_RVV_MINMAX(int16_t, vint16m8_t, vint16m1_t, vsetvl_e16m8, vle16_v_i16m8,
                           vredmin_vs_i16m8_i16m1, vredmax_vs_i16m8_i16m1,
                           vmv_v_x_i16m1, vmv_x_s_i16m1_i16);
KLEIDICV_DEFINE_RVV_MINMAX(uint16_t, vuint16m8_t, vuint16m1_t, vsetvl_e16m8,
                           vle16_v_u16m8, vredminu_vs_u16m8_u16m1,
                           vredmaxu_vs_u16m8_u16m1, vmv_v_x_u16m1,
                           vmv_x_s_u16m1_u16);
KLEIDICV_DEFINE_RVV_MINMAX(int32_t, vint32m8_t, vint32m1_t, vsetvl_e32m8, vle32_v_i32m8,
                           vredmin_vs_i32m8_i32m1, vredmax_vs_i32m8_i32m1,
                           vmv_v_x_i32m1, vmv_x_s_i32m1_i32);

// float: vfredmin/vfredmax reduce with a seed; NaN lanes are ignored by the
// IEEE minimumNumber/maximumNumber semantics (same as the Neon vminq/vmaxq
// reference).  Seed with +inf/-inf so the first finite lane wins.
template <>
struct RvvMinMax<float> {
  using VectorType = vfloat32m8_t;
  using ReduceType = vfloat32m1_t;
  static size_t set_vl(size_t length) { return __riscv_vsetvl_e32m8(length); }
  static VectorType load(const float *src, size_t vl) {
    return __riscv_vle32_v_f32m8(src, vl);
  }
  static ReduceType minimum(VectorType values, size_t vl) {
    return __riscv_vfredmin_vs_f32m8_f32m1(
        values, __riscv_vfmv_v_f_f32m1(
                    std::numeric_limits<float>::infinity(), 1),
        vl);
  }
  static ReduceType maximum(VectorType values, size_t vl) {
    return __riscv_vfredmax_vs_f32m8_f32m1(
        values, __riscv_vfmv_v_f_f32m1(
                    -std::numeric_limits<float>::infinity(), 1),
        vl);
  }
  static float extract(ReduceType value) {
    return __riscv_vfmv_f_s_f32m1_f32(value);
  }
};

#undef KLEIDICV_DEFINE_RVV_MINMAX

}  // namespace

#endif

template <typename T>
KLEIDICV_TARGET_FN_ATTRS kleidicv_error_t min_max(
    const T *src, size_t src_stride, size_t width, size_t height, T *min_value,
    T *max_value) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  if (width == 0 || height == 0) {
    return KLEIDICV_ERROR_RANGE;
  }

#if defined(__riscv_vector)
  if constexpr (std::is_integral_v<T> || std::is_same_v<T, float>) {
    T vector_minimum = std::numeric_limits<T>::max();
    T vector_maximum = std::numeric_limits<T>::lowest();
    for (size_t y = 0; y != height; ++y) {
      const auto *row = reinterpret_cast<const T *>(
          reinterpret_cast<const uint8_t *>(src) + y * src_stride);
      for (size_t x = 0; x < width;) {
        const size_t vl = RvvMinMax<T>::set_vl(width - x);
        const auto values = RvvMinMax<T>::load(row + x, vl);
        vector_minimum = std::min(vector_minimum,
                                  RvvMinMax<T>::extract(
                                      RvvMinMax<T>::minimum(values, vl)));
        vector_maximum = std::max(vector_maximum,
                                  RvvMinMax<T>::extract(
                                      RvvMinMax<T>::maximum(values, vl)));
        x += vl;
      }
    }
    if (min_value != nullptr) {
      *min_value = vector_minimum;
    }
    if (max_value != nullptr) {
      *max_value = vector_maximum;
    }
    return KLEIDICV_OK;
  }
#endif

  T minimum = std::numeric_limits<T>::max();
  T maximum = std::numeric_limits<T>::lowest();
  for (size_t y = 0; y != height; ++y) {
    const T *row = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    for (size_t x = 0; x != width; ++x) {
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
KLEIDICV_TARGET_FN_ATTRS kleidicv_error_t min_max_loc(
    const T *src, size_t src_stride, size_t width, size_t height,
    size_t *min_offset, size_t *max_offset) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  if (width == 0 || height == 0) {
    return KLEIDICV_ERROR_RANGE;
  }

#if defined(__riscv_vector)
  if constexpr (std::is_same_v<T, uint8_t>) {
    uint8_t vector_minimum = std::numeric_limits<uint8_t>::max();
    uint8_t vector_maximum = std::numeric_limits<uint8_t>::lowest();
    for (size_t y = 0; y != height; ++y) {
      const auto *row = reinterpret_cast<const uint8_t *>(
          reinterpret_cast<const uint8_t *>(src) + y * src_stride);
      for (size_t x = 0; x < width;) {
        const size_t vl = __riscv_vsetvl_e8m8(width - x);
        const auto values = __riscv_vle8_v_u8m8(row + x, vl);
        const auto minimum = __riscv_vredminu_vs_u8m8_u8m1(
            values, __riscv_vmv_v_x_u8m1(0xff, 1), vl);
        const auto maximum = __riscv_vredmaxu_vs_u8m8_u8m1(
            values, __riscv_vmv_v_x_u8m1(0, 1), vl);
        vector_minimum = std::min(
            vector_minimum, __riscv_vmv_x_s_u8m1_u8(minimum));
        vector_maximum = std::max(
            vector_maximum, __riscv_vmv_x_s_u8m1_u8(maximum));
        x += vl;
      }
    }
    size_t first_minimum_offset = 0;
    size_t first_maximum_offset = 0;
    bool found_minimum = false;
    bool found_maximum = false;
    for (size_t y = 0; y != height; ++y) {
      const auto *row = reinterpret_cast<const uint8_t *>(
          reinterpret_cast<const uint8_t *>(src) + y * src_stride);
      // Vectorised first-match scan: vmseq + vcpop to skip blocks without a
      // match; only blocks that contain the target value fall back to a
      // short scalar probe.  (GCC 13 lacks vfirst, so this is the fastest
      // portable check.)  r21: min_max_loc_u8 0.81x with a full scalar scan.
      for (size_t x = 0; x < width;) {
        const size_t vl = __riscv_vsetvl_e8m1(width - x);
        const auto values = __riscv_vle8_v_u8m1(row + x, vl);
        if (!found_minimum) {
          const auto eq_min = __riscv_vmseq_vx_u8m1_b8(
              values, vector_minimum, vl);
          const size_t count_min = __riscv_vcpop_m_b8(eq_min, vl);
          if (count_min != 0) {
            for (size_t i = 0; i != vl; ++i) {
              if (row[x + i] == vector_minimum) {
                first_minimum_offset = y * src_stride + x + i;
                found_minimum = true;
                break;
              }
            }
          }
        }
        if (!found_maximum) {
          const auto eq_max = __riscv_vmseq_vx_u8m1_b8(
              values, vector_maximum, vl);
          const size_t count_max = __riscv_vcpop_m_b8(eq_max, vl);
          if (count_max != 0) {
            for (size_t i = 0; i != vl; ++i) {
              if (row[x + i] == vector_maximum) {
                first_maximum_offset = y * src_stride + x + i;
                found_maximum = true;
                break;
              }
            }
          }
        }
        if (found_minimum && found_maximum) {
          break;
        }
        x += vl;
      }
      if (found_minimum && found_maximum) {
        break;
      }
    }
    if (min_offset != nullptr) {
      *min_offset = first_minimum_offset;
    }
    if (max_offset != nullptr) {
      *max_offset = first_maximum_offset;
    }
    return KLEIDICV_OK;
  }
#endif

  T minimum = std::numeric_limits<T>::max();
  T maximum = std::numeric_limits<T>::lowest();
  size_t minimum_offset = 0;
  size_t maximum_offset = 0;
  for (size_t y = 0; y != height; ++y) {
    const T *row = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    for (size_t x = 0; x != width; ++x) {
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

template <typename T>
KLEIDICV_TARGET_FN_ATTRS kleidicv_error_t count_nonzeros(
    const T *src, size_t src_stride, size_t width, size_t height,
    size_t *count) {
  CHECK_POINTERS(count);
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_IMAGE_SIZE(width, height);

#if defined(__riscv_vector)
  if constexpr (std::is_same_v<T, uint8_t>) {
    size_t result = 0;
    for (size_t y = 0; y != height; ++y) {
      const auto *row = reinterpret_cast<const uint8_t *>(
          reinterpret_cast<const uint8_t *>(src) + y * src_stride);
      for (size_t x = 0; x < width;) {
        const size_t vl = __riscv_vsetvl_e8m1(width - x);
        const auto values = __riscv_vle8_v_u8m1(row + x, vl);
        const auto nonzero = __riscv_vmsne_vx_u8m1_b8(values, 0, vl);
        result += __riscv_vcpop_m_b8(nonzero, vl);
        x += vl;
      }
    }
    *count = result;
    return KLEIDICV_OK;
  }
#endif

  size_t result = 0;
  for (size_t y = 0; y != height; ++y) {
    const T *row = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    for (size_t x = 0; x != width; ++x) {
      result += row[x] != T{0};
    }
  }
  *count = result;
  return KLEIDICV_OK;
}

template <typename T, typename TInternal>
KLEIDICV_TARGET_FN_ATTRS kleidicv_error_t sum(
    const T *src, size_t src_stride, size_t width, size_t height, T *sum_value) {
  CHECK_POINTERS(sum_value);
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_IMAGE_SIZE(width, height);

#if defined(__riscv_vector)
  if constexpr (std::is_same_v<T, float> && std::is_same_v<TInternal, double>) {
    double vector_result = 0.0;
    for (size_t y = 0; y != height; ++y) {
      const auto *row = reinterpret_cast<const float *>(
          reinterpret_cast<const uint8_t *>(src) + y * src_stride);
      for (size_t x = 0; x < width;) {
        // e32m4 -> widened f64m8 keeps the f64 accumulation precision
        // (r17 fix) while processing 4x more elements per iteration.
        const size_t vl = __riscv_vsetvl_e32m4(width - x);
        const auto values = __riscv_vle32_v_f32m4(row + x, vl);
        const size_t vl64 = __riscv_vsetvl_e64m8(width - x);
        const auto values64 = __riscv_vfwcvt_f_f_v_f64m8(values, vl64);
        const auto partial = __riscv_vfredusum_vs_f64m8_f64m1(
            values64, __riscv_vfmv_v_f_f64m1(0.0, 1), vl64);
        vector_result += __riscv_vfmv_f_s_f64m1_f64(partial);
        x += vl;
      }
    }
    *sum_value = static_cast<T>(vector_result);
    return KLEIDICV_OK;
  }
#endif

  TInternal result = 0;
  for (size_t y = 0; y != height; ++y) {
    const T *row = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    for (size_t x = 0; x != width; ++x) {
      result += static_cast<TInternal>(row[x]);
    }
  }
  *sum_value = static_cast<T>(result);
  return KLEIDICV_OK;
}

#define KLEIDICV_INSTANTIATE_MINMAX(type)                                   \
  template KLEIDICV_TARGET_FN_ATTRS kleidicv_error_t min_max<type>(          \
      const type *, size_t, size_t, size_t, type *, type *)

KLEIDICV_INSTANTIATE_MINMAX(uint8_t);
KLEIDICV_INSTANTIATE_MINMAX(int8_t);
KLEIDICV_INSTANTIATE_MINMAX(uint16_t);
KLEIDICV_INSTANTIATE_MINMAX(int16_t);
KLEIDICV_INSTANTIATE_MINMAX(int32_t);
KLEIDICV_INSTANTIATE_MINMAX(float);

template KLEIDICV_TARGET_FN_ATTRS kleidicv_error_t min_max_loc<uint8_t>(
    const uint8_t *, size_t, size_t, size_t, size_t *, size_t *);
template KLEIDICV_TARGET_FN_ATTRS kleidicv_error_t sum<float, double>(
    const float *, size_t, size_t, size_t, float *);

#undef KLEIDICV_INSTANTIATE_MINMAX

}  // namespace kleidicv::rvv

extern "C" {

decltype(kleidicv_count_nonzeros_u8) kleidicv_count_nonzeros_u8 =
    kleidicv::rvv::count_nonzeros<uint8_t>;

}
