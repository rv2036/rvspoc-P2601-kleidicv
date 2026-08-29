// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "kleidicv/config.h"

#if KLEIDICV_ENABLE_RVV
#include <riscv_vector.h>
#endif

#include "kleidicv/kleidicv.h"
#include "kleidicv/utils.h"

namespace kleidicv::rvv {

template <typename T>
static T scalar_saturating_add(T a, T b) {
  T result;
  if (!__builtin_add_overflow(a, b, &result)) {
    return result;
  }
  if constexpr (std::is_signed_v<T>) {
    return b < 0 ? std::numeric_limits<T>::lowest()
                 : std::numeric_limits<T>::max();
  }
  return std::numeric_limits<T>::max();
}

template <typename T>
static T scalar_saturating_sub(T a, T b) {
  T result;
  if (!__builtin_sub_overflow(a, b, &result)) {
    return result;
  }
  if constexpr (std::is_signed_v<T>) {
    return b < 0 ? std::numeric_limits<T>::max()
                 : std::numeric_limits<T>::lowest();
  }
  return 0;
}

template <typename T>
static T scalar_saturating_absdiff(T a, T b) {
  using U = std::make_unsigned_t<T>;
  const U ua = static_cast<U>(a);
  const U ub = static_cast<U>(b);
  const U difference = a > b ? ua - ub : ub - ua;
  if constexpr (std::is_signed_v<T>) {
    const U max = static_cast<U>(std::numeric_limits<T>::max());
    return static_cast<T>(std::min(difference, max));
  }
  return static_cast<T>(difference);
}

#if KLEIDICV_ENABLE_RVV

template <typename T>
struct RvvOps;

#define KLEIDICV_DEFINE_SIGNED_RVV_OPS(type, bits, suffix, mask_suffix)       \
  template <>                                                               \
  struct RvvOps<type> {                                                      \
    using Vector = vint##bits##m1_t;                                         \
    static size_t setvl(size_t n) { return __riscv_vsetvl_e##bits##m1(n); }  \
    static Vector load(const type *p, size_t vl) {                           \
      return __riscv_vle##bits##_v_i##bits##m1(p, vl);                       \
    }                                                                        \
    static void store(type *p, Vector v, size_t vl) {                        \
      __riscv_vse##bits##_v_i##bits##m1(p, v, vl);                           \
    }                                                                        \
    static Vector add(Vector a, Vector b, size_t vl) {                       \
      return __riscv_vsadd_vv_i##bits##m1(a, b, vl);                         \
    }                                                                        \
    static Vector sub(Vector a, Vector b, size_t vl) {                       \
      return __riscv_vssub_vv_i##bits##m1(a, b, vl);                         \
    }                                                                        \
    static Vector absdiff(Vector a, Vector b, size_t vl) {                   \
      const Vector ab = sub(a, b, vl);                                       \
      const Vector ba = sub(b, a, vl);                                       \
      return __riscv_vmax_vv_i##bits##m1(ab, ba, vl);                        \
    }                                                                        \
  }

#define KLEIDICV_DEFINE_UNSIGNED_RVV_OPS(type, bits, suffix, mask_suffix)     \
  template <>                                                               \
  struct RvvOps<type> {                                                      \
    using Vector = vuint##bits##m1_t;                                        \
    static size_t setvl(size_t n) { return __riscv_vsetvl_e##bits##m1(n); }  \
    static Vector load(const type *p, size_t vl) {                           \
      return __riscv_vle##bits##_v_u##bits##m1(p, vl);                       \
    }                                                                        \
    static void store(type *p, Vector v, size_t vl) {                        \
      __riscv_vse##bits##_v_u##bits##m1(p, v, vl);                           \
    }                                                                        \
    static Vector add(Vector a, Vector b, size_t vl) {                       \
      return __riscv_vsaddu_vv_u##bits##m1(a, b, vl);                        \
    }                                                                        \
    static Vector sub(Vector a, Vector b, size_t vl) {                       \
      return __riscv_vssubu_vv_u##bits##m1(a, b, vl);                        \
    }                                                                        \
    static Vector absdiff(Vector a, Vector b, size_t vl) {                   \
      return __riscv_vor_vv_u##bits##m1(sub(a, b, vl), sub(b, a, vl), vl);  \
    }                                                                        \
  }

KLEIDICV_DEFINE_SIGNED_RVV_OPS(int8_t, 8, i8m1, b8);
KLEIDICV_DEFINE_UNSIGNED_RVV_OPS(uint8_t, 8, u8m1, b8);
KLEIDICV_DEFINE_SIGNED_RVV_OPS(int16_t, 16, i16m1, b16);
KLEIDICV_DEFINE_UNSIGNED_RVV_OPS(uint16_t, 16, u16m1, b16);
KLEIDICV_DEFINE_SIGNED_RVV_OPS(int32_t, 32, i32m1, b32);
KLEIDICV_DEFINE_UNSIGNED_RVV_OPS(uint32_t, 32, u32m1, b32);
KLEIDICV_DEFINE_SIGNED_RVV_OPS(int64_t, 64, i64m1, b64);
KLEIDICV_DEFINE_UNSIGNED_RVV_OPS(uint64_t, 64, u64m1, b64);

#undef KLEIDICV_DEFINE_UNSIGNED_RVV_OPS
#undef KLEIDICV_DEFINE_SIGNED_RVV_OPS

#endif  // KLEIDICV_ENABLE_RVV

enum class BinaryOperation { Add, Sub, AbsDiff };

template <BinaryOperation Operation, typename T>
static kleidicv_error_t binary_operation(const T *src_a, size_t src_a_stride,
                                         const T *src_b, size_t src_b_stride,
                                         T *dst, size_t dst_stride,
                                         size_t width, size_t height) {
  CHECK_POINTER_AND_STRIDE(src_a, src_a_stride, height);
  CHECK_POINTER_AND_STRIDE(src_b, src_b_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);

  for (size_t y = 0; y < height; ++y) {
    const T *a = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src_a) + y * src_a_stride);
    const T *b = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src_b) + y * src_b_stride);
    T *out = reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(dst) +
                                   y * dst_stride);
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    while (x < width) {
      const size_t vl = RvvOps<T>::setvl(width - x);
      const auto va = RvvOps<T>::load(a + x, vl);
      const auto vb = RvvOps<T>::load(b + x, vl);
      if constexpr (Operation == BinaryOperation::Add) {
        RvvOps<T>::store(out + x, RvvOps<T>::add(va, vb, vl), vl);
      } else if constexpr (Operation == BinaryOperation::Sub) {
        RvvOps<T>::store(out + x, RvvOps<T>::sub(va, vb, vl), vl);
      } else {
        RvvOps<T>::store(out + x, RvvOps<T>::absdiff(va, vb, vl), vl);
      }
      x += vl;
    }
#else
    for (; x < width; ++x) {
      if constexpr (Operation == BinaryOperation::Add) {
        out[x] = scalar_saturating_add(a[x], b[x]);
      } else if constexpr (Operation == BinaryOperation::Sub) {
        out[x] = scalar_saturating_sub(a[x], b[x]);
      } else {
        out[x] = scalar_saturating_absdiff(a[x], b[x]);
      }
    }
#endif
  }
  return KLEIDICV_OK;
}

template <typename T>
kleidicv_error_t saturating_add(const T *src_a, size_t src_a_stride,
                                const T *src_b, size_t src_b_stride, T *dst,
                                size_t dst_stride, size_t width,
                                size_t height) {
  return binary_operation<BinaryOperation::Add>(
      src_a, src_a_stride, src_b, src_b_stride, dst, dst_stride, width,
      height);
}

template <typename T>
kleidicv_error_t saturating_sub(const T *src_a, size_t src_a_stride,
                                const T *src_b, size_t src_b_stride, T *dst,
                                size_t dst_stride, size_t width,
                                size_t height) {
  return binary_operation<BinaryOperation::Sub>(
      src_a, src_a_stride, src_b, src_b_stride, dst, dst_stride, width,
      height);
}

template <typename T>
kleidicv_error_t saturating_absdiff(const T *src_a, size_t src_a_stride,
                                    const T *src_b, size_t src_b_stride, T *dst,
                                    size_t dst_stride, size_t width,
                                    size_t height) {
  return binary_operation<BinaryOperation::AbsDiff>(
      src_a, src_a_stride, src_b, src_b_stride, dst, dst_stride, width,
      height);
}

#define KLEIDICV_INSTANTIATE_BINARY(name, type)                            \
  template kleidicv_error_t name<type>(                                   \
      const type *, size_t, const type *, size_t, type *, size_t, size_t, \
      size_t)

#define KLEIDICV_INSTANTIATE_ADD_SUB(type)          \
  KLEIDICV_INSTANTIATE_BINARY(saturating_add, type); \
  KLEIDICV_INSTANTIATE_BINARY(saturating_sub, type)

KLEIDICV_INSTANTIATE_ADD_SUB(int8_t);
KLEIDICV_INSTANTIATE_ADD_SUB(uint8_t);
KLEIDICV_INSTANTIATE_ADD_SUB(int16_t);
KLEIDICV_INSTANTIATE_ADD_SUB(uint16_t);
KLEIDICV_INSTANTIATE_ADD_SUB(int32_t);
KLEIDICV_INSTANTIATE_ADD_SUB(uint32_t);
KLEIDICV_INSTANTIATE_ADD_SUB(int64_t);
KLEIDICV_INSTANTIATE_ADD_SUB(uint64_t);

KLEIDICV_INSTANTIATE_BINARY(saturating_absdiff, uint8_t);
KLEIDICV_INSTANTIATE_BINARY(saturating_absdiff, int8_t);
KLEIDICV_INSTANTIATE_BINARY(saturating_absdiff, uint16_t);
KLEIDICV_INSTANTIATE_BINARY(saturating_absdiff, int16_t);
KLEIDICV_INSTANTIATE_BINARY(saturating_absdiff, int32_t);

#undef KLEIDICV_INSTANTIATE_ADD_SUB
#undef KLEIDICV_INSTANTIATE_BINARY

template <typename T>
kleidicv_error_t bitwise_and(const T *src_a, size_t src_a_stride,
                             const T *src_b, size_t src_b_stride, T *dst,
                             size_t dst_stride, size_t width, size_t height) {
  CHECK_POINTER_AND_STRIDE(src_a, src_a_stride, height);
  CHECK_POINTER_AND_STRIDE(src_b, src_b_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);

  for (size_t y = 0; y < height; ++y) {
    const T *a = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src_a) + y * src_a_stride);
    const T *b = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src_b) + y * src_b_stride);
    T *out = reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(dst) +
                                   y * dst_stride);
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    while (x < width) {
      const size_t vl = __riscv_vsetvl_e8m1(width - x);
      const vuint8m1_t va = __riscv_vle8_v_u8m1(a + x, vl);
      const vuint8m1_t vb = __riscv_vle8_v_u8m1(b + x, vl);
      __riscv_vse8_v_u8m1(out + x, __riscv_vand_vv_u8m1(va, vb, vl), vl);
      x += vl;
    }
#else
    for (; x < width; ++x) {
      out[x] = static_cast<T>(a[x] & b[x]);
    }
#endif
  }
  return KLEIDICV_OK;
}

template kleidicv_error_t bitwise_and<uint8_t>(
    const uint8_t *, size_t, const uint8_t *, size_t, uint8_t *, size_t,
    size_t, size_t);

template <typename T>
kleidicv_error_t threshold_binary(const T *src, size_t src_stride, T *dst,
                                  size_t dst_stride, size_t width,
                                  size_t height, T threshold, T value) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);

  for (size_t y = 0; y < height; ++y) {
    const T *in = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    T *out = reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(dst) +
                                   y * dst_stride);
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    while (x < width) {
      const size_t vl = __riscv_vsetvl_e8m1(width - x);
      const vuint8m1_t input = __riscv_vle8_v_u8m1(in + x, vl);
      const vbool8_t mask = __riscv_vmsgtu_vx_u8m1_b8(input, threshold, vl);
      const vuint8m1_t zero = __riscv_vmv_v_x_u8m1(0, vl);
      const vuint8m1_t result =
          __riscv_vmerge_vxm_u8m1(zero, value, mask, vl);
      __riscv_vse8_v_u8m1(out + x, result, vl);
      x += vl;
    }
#else
    for (; x < width; ++x) {
      out[x] = in[x] > threshold ? value : 0;
    }
#endif
  }
  return KLEIDICV_OK;
}

template kleidicv_error_t threshold_binary<uint8_t>(
    const uint8_t *, size_t, uint8_t *, size_t, size_t, size_t, uint8_t,
    uint8_t);

enum class Comparison { Equal, Greater };

template <Comparison Operation>
static kleidicv_error_t compare_u8(const uint8_t *src_a, size_t src_a_stride,
                                   const uint8_t *src_b, size_t src_b_stride,
                                   uint8_t *dst, size_t dst_stride,
                                   size_t width, size_t height) {
  CHECK_POINTER_AND_STRIDE(src_a, src_a_stride, height);
  CHECK_POINTER_AND_STRIDE(src_b, src_b_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);

  for (size_t y = 0; y < height; ++y) {
    const uint8_t *a = src_a + y * src_a_stride;
    const uint8_t *b = src_b + y * src_b_stride;
    uint8_t *out = dst + y * dst_stride;
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    while (x < width) {
      const size_t vl = __riscv_vsetvl_e8m1(width - x);
      const vuint8m1_t va = __riscv_vle8_v_u8m1(a + x, vl);
      const vuint8m1_t vb = __riscv_vle8_v_u8m1(b + x, vl);
      vbool8_t mask;
      if constexpr (Operation == Comparison::Equal) {
        mask = __riscv_vmseq_vv_u8m1_b8(va, vb, vl);
      } else {
        mask = __riscv_vmsgtu_vv_u8m1_b8(va, vb, vl);
      }
      const vuint8m1_t zero = __riscv_vmv_v_x_u8m1(0, vl);
      const vuint8m1_t result =
          __riscv_vmerge_vxm_u8m1(zero, 0xFF, mask, vl);
      __riscv_vse8_v_u8m1(out + x, result, vl);
      x += vl;
    }
#else
    for (; x < width; ++x) {
      if constexpr (Operation == Comparison::Equal) {
        out[x] = a[x] == b[x] ? 0xFF : 0;
      } else {
        out[x] = a[x] > b[x] ? 0xFF : 0;
      }
    }
#endif
  }
  return KLEIDICV_OK;
}

template <typename T>
kleidicv_error_t compare_equal(const T *src_a, size_t src_a_stride,
                               const T *src_b, size_t src_b_stride, T *dst,
                               size_t dst_stride, size_t width, size_t height) {
  return compare_u8<Comparison::Equal>(src_a, src_a_stride, src_b,
                                       src_b_stride, dst, dst_stride, width,
                                       height);
}

template <typename T>
kleidicv_error_t compare_greater(const T *src_a, size_t src_a_stride,
                                 const T *src_b, size_t src_b_stride, T *dst,
                                 size_t dst_stride, size_t width,
                                 size_t height) {
  return compare_u8<Comparison::Greater>(src_a, src_a_stride, src_b,
                                         src_b_stride, dst, dst_stride, width,
                                         height);
}

template kleidicv_error_t compare_equal<uint8_t>(
    const uint8_t *, size_t, const uint8_t *, size_t, uint8_t *, size_t,
    size_t, size_t);
template kleidicv_error_t compare_greater<uint8_t>(
    const uint8_t *, size_t, const uint8_t *, size_t, uint8_t *, size_t,
    size_t, size_t);

template <typename T>
kleidicv_error_t in_range(const T *src, size_t src_stride, uint8_t *dst,
                          size_t dst_stride, size_t width, size_t height,
                          T lower_bound, T upper_bound) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);

  for (size_t y = 0; y < height; ++y) {
    const T *in = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    uint8_t *out = dst + y * dst_stride;
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    if constexpr (std::is_same_v<T, uint8_t>) {
      while (x < width) {
        const size_t vl = __riscv_vsetvl_e8m1(width - x);
        const vuint8m1_t input = __riscv_vle8_v_u8m1(in + x, vl);
        const vbool8_t ge =
            __riscv_vmsgeu_vx_u8m1_b8(input, lower_bound, vl);
        const vbool8_t le =
            __riscv_vmsleu_vx_u8m1_b8(input, upper_bound, vl);
        const vbool8_t mask = __riscv_vmand_mm_b8(ge, le, vl);
        const vuint8m1_t zero = __riscv_vmv_v_x_u8m1(0, vl);
        const vuint8m1_t result =
            __riscv_vmerge_vxm_u8m1(zero, 0xFF, mask, vl);
        __riscv_vse8_v_u8m1(out + x, result, vl);
        x += vl;
      }
    }
#endif
    for (; x < width; ++x) {
      out[x] = in[x] >= lower_bound && in[x] <= upper_bound ? 0xFF : 0;
    }
  }
  return KLEIDICV_OK;
}

template kleidicv_error_t in_range<uint8_t>(const uint8_t *, size_t, uint8_t *,
                                            size_t, size_t, size_t, uint8_t,
                                            uint8_t);
template kleidicv_error_t in_range<float>(const float *, size_t, uint8_t *,
                                          size_t, size_t, size_t, float, float);

template <typename T>
kleidicv_error_t saturating_add_abs_with_threshold(
    const T *src_a, size_t src_a_stride, const T *src_b, size_t src_b_stride,
    T *dst, size_t dst_stride, size_t width, size_t height, T threshold) {
  CHECK_POINTER_AND_STRIDE(src_a, src_a_stride, height);
  CHECK_POINTER_AND_STRIDE(src_b, src_b_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);

  for (size_t y = 0; y < height; ++y) {
    const T *a = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src_a) + y * src_a_stride);
    const T *b = reinterpret_cast<const T *>(
        reinterpret_cast<const uint8_t *>(src_b) + y * src_b_stride);
    T *out = reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(dst) +
                                   y * dst_stride);
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    while (x < width) {
      const size_t vl = __riscv_vsetvl_e16m1(width - x);
      const vint16m1_t va = __riscv_vle16_v_i16m1(a + x, vl);
      const vint16m1_t vb = __riscv_vle16_v_i16m1(b + x, vl);
      const vint16m1_t zero = __riscv_vmv_v_x_i16m1(0, vl);
      const vint16m1_t abs_a = __riscv_vmax_vv_i16m1(
          va, __riscv_vssub_vv_i16m1(zero, va, vl), vl);
      const vint16m1_t abs_b = __riscv_vmax_vv_i16m1(
          vb, __riscv_vssub_vv_i16m1(zero, vb, vl), vl);
      const vint16m1_t sum = __riscv_vsadd_vv_i16m1(abs_a, abs_b, vl);
      const vbool16_t mask =
          __riscv_vmsgt_vx_i16m1_b16(sum, threshold, vl);
      const vint16m1_t result =
          __riscv_vmerge_vvm_i16m1(zero, sum, mask, vl);
      __riscv_vse16_v_i16m1(out + x, result, vl);
      x += vl;
    }
#else
    for (; x < width; ++x) {
      const T abs_a = a[x] == std::numeric_limits<T>::lowest()
                          ? std::numeric_limits<T>::max()
                          : static_cast<T>(std::abs(a[x]));
      const T abs_b = b[x] == std::numeric_limits<T>::lowest()
                          ? std::numeric_limits<T>::max()
                          : static_cast<T>(std::abs(b[x]));
      const T sum = scalar_saturating_add(abs_a, abs_b);
      out[x] = sum > threshold ? sum : 0;
    }
#endif
  }
  return KLEIDICV_OK;
}

template kleidicv_error_t saturating_add_abs_with_threshold<int16_t>(
    const int16_t *, size_t, const int16_t *, size_t, int16_t *, size_t,
    size_t, size_t, int16_t);

}  // namespace kleidicv::rvv
