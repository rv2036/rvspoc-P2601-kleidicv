// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: 2026 P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <limits>
#include <type_traits>

#include "kleidicv/kleidicv.h"
#include "kleidicv/utils.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace kleidicv::rvv {

namespace {

template <typename T>
T scalar_saturating_add(T a, T b) {
  T result;
  if (__builtin_add_overflow(a, b, &result)) {
    if constexpr (std::is_signed_v<T>) {
      return b < 0 ? std::numeric_limits<T>::lowest()
                   : std::numeric_limits<T>::max();
    }
    return std::numeric_limits<T>::max();
  }
  return result;
}

#if defined(__riscv_vector)

template <typename T>
struct RvvSaturatingAdd;

#define KLEIDICV_DEFINE_RVV_SATURATING_ADD(                                 \
    type, vector_type, setvl, load_intrinsic, add_intrinsic,                 \
    store_intrinsic)                                                         \
  template <>                                                                \
  struct RvvSaturatingAdd<type> {                                            \
    using VectorType = vector_type;                                          \
    static size_t set_vl(size_t length) { return __riscv_##setvl(length); }   \
    static VectorType load(const type *src, size_t vl) {                     \
      return __riscv_##load_intrinsic(src, vl);                               \
    }                                                                        \
    static VectorType add(VectorType a, VectorType b, size_t vl) {            \
      return __riscv_##add_intrinsic(a, b, vl);                               \
    }                                                                        \
    static void store(type *dst, VectorType value, size_t vl) {              \
      __riscv_##store_intrinsic(dst, value, vl);                              \
    }                                                                        \
  };

KLEIDICV_DEFINE_RVV_SATURATING_ADD(int8_t, vint8m1_t, vsetvl_e8m1,
                                   vle8_v_i8m1, vsadd_vv_i8m1, vse8_v_i8m1);
KLEIDICV_DEFINE_RVV_SATURATING_ADD(uint8_t, vuint8m1_t, vsetvl_e8m1,
                                   vle8_v_u8m1, vsaddu_vv_u8m1, vse8_v_u8m1);
KLEIDICV_DEFINE_RVV_SATURATING_ADD(int16_t, vint16m1_t, vsetvl_e16m1,
                                   vle16_v_i16m1, vsadd_vv_i16m1, vse16_v_i16m1);
KLEIDICV_DEFINE_RVV_SATURATING_ADD(uint16_t, vuint16m1_t, vsetvl_e16m1,
                                   vle16_v_u16m1, vsaddu_vv_u16m1, vse16_v_u16m1);
KLEIDICV_DEFINE_RVV_SATURATING_ADD(int32_t, vint32m1_t, vsetvl_e32m1,
                                   vle32_v_i32m1, vsadd_vv_i32m1, vse32_v_i32m1);
KLEIDICV_DEFINE_RVV_SATURATING_ADD(uint32_t, vuint32m1_t, vsetvl_e32m1,
                                   vle32_v_u32m1, vsaddu_vv_u32m1, vse32_v_u32m1);
KLEIDICV_DEFINE_RVV_SATURATING_ADD(int64_t, vint64m1_t, vsetvl_e64m1,
                                   vle64_v_i64m1, vsadd_vv_i64m1, vse64_v_i64m1);
KLEIDICV_DEFINE_RVV_SATURATING_ADD(uint64_t, vuint64m1_t, vsetvl_e64m1,
                                   vle64_v_u64m1, vsaddu_vv_u64m1, vse64_v_u64m1);

#undef KLEIDICV_DEFINE_RVV_SATURATING_ADD

#endif

template <typename T>
kleidicv_error_t saturating_add_impl(const T *src_a, size_t src_a_stride,
                                     const T *src_b, size_t src_b_stride,
                                     T *dst, size_t dst_stride, size_t width,
                                     size_t height) {
  CHECK_POINTER_AND_STRIDE(src_a, src_a_stride, height);
  CHECK_POINTER_AND_STRIDE(src_b, src_b_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);

  for (size_t y = 0; y < height; ++y) {
    const T *row_a = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src_a) + y * src_a_stride);
    const T *row_b = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src_b) + y * src_b_stride);
    T *row_dst = reinterpret_cast<T *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);

    size_t x = 0;
#if defined(__riscv_vector)
    while (x < width) {
      const size_t vl = RvvSaturatingAdd<T>::set_vl(width - x);
      const auto a = RvvSaturatingAdd<T>::load(row_a + x, vl);
      const auto b = RvvSaturatingAdd<T>::load(row_b + x, vl);
      RvvSaturatingAdd<T>::store(
          row_dst + x, RvvSaturatingAdd<T>::add(a, b, vl), vl);
      x += vl;
    }
#else
    for (; x < width; ++x) {
      row_dst[x] = scalar_saturating_add(row_a[x], row_b[x]);
    }
#endif
  }
  return KLEIDICV_OK;
}

}  // namespace

template <typename T>
KLEIDICV_TARGET_FN_ATTRS kleidicv_error_t saturating_add(
    const T *src_a, size_t src_a_stride, const T *src_b, size_t src_b_stride,
    T *dst, size_t dst_stride, size_t width, size_t height) {
  return saturating_add_impl(src_a, src_a_stride, src_b, src_b_stride, dst,
                             dst_stride, width, height);
}

#define KLEIDICV_INSTANTIATE_TEMPLATE(type)                                \
  template KLEIDICV_TARGET_FN_ATTRS kleidicv_error_t saturating_add<type>(  \
      const type *src_a, size_t src_a_stride, const type *src_b,            \
      size_t src_b_stride, type *dst, size_t dst_stride, size_t width,      \
      size_t height)

KLEIDICV_INSTANTIATE_TEMPLATE(int8_t);
KLEIDICV_INSTANTIATE_TEMPLATE(uint8_t);
KLEIDICV_INSTANTIATE_TEMPLATE(int16_t);
KLEIDICV_INSTANTIATE_TEMPLATE(uint16_t);
KLEIDICV_INSTANTIATE_TEMPLATE(int32_t);
KLEIDICV_INSTANTIATE_TEMPLATE(uint32_t);
KLEIDICV_INSTANTIATE_TEMPLATE(int64_t);
KLEIDICV_INSTANTIATE_TEMPLATE(uint64_t);

}  // namespace kleidicv::rvv
