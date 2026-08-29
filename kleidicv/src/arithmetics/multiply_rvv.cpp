// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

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
static T scalar_saturating_multiply(T a, T b) {
  T result;
  if (!__builtin_mul_overflow(a, b, &result)) {
    return result;
  }
  if constexpr (std::is_signed_v<T>) {
    return (a < 0) != (b < 0) ? std::numeric_limits<T>::lowest()
                              : std::numeric_limits<T>::max();
  }
  return std::numeric_limits<T>::max();
}

#if KLEIDICV_ENABLE_RVV

template <typename T>
struct MultiplyOps;

#define KLEIDICV_SIGNED_MULTIPLY_OPS(type, bits, wide_bits)                  \
  template <>                                                               \
  struct MultiplyOps<type> {                                                \
    using Vector = vint##bits##m1_t;                                        \
    static size_t setvl(size_t n) { return __riscv_vsetvl_e##bits##m1(n); } \
    static Vector run(const type *a, const type *b, size_t vl) {             \
      const Vector va = __riscv_vle##bits##_v_i##bits##m1(a, vl);           \
      const Vector vb = __riscv_vle##bits##_v_i##bits##m1(b, vl);           \
      const vint##wide_bits##m2_t wide =                                    \
          __riscv_vwmul_vv_i##wide_bits##m2(va, vb, vl);                    \
      return __riscv_vnclip_wx_i##bits##m1(wide, 0, 0, vl);                 \
    }                                                                        \
    static void store(type *dst, Vector value, size_t vl) {                 \
      __riscv_vse##bits##_v_i##bits##m1(dst, value, vl);                    \
    }                                                                        \
  }

#define KLEIDICV_UNSIGNED_MULTIPLY_OPS(type, bits, wide_bits)                \
  template <>                                                               \
  struct MultiplyOps<type> {                                                \
    using Vector = vuint##bits##m1_t;                                       \
    static size_t setvl(size_t n) { return __riscv_vsetvl_e##bits##m1(n); } \
    static Vector run(const type *a, const type *b, size_t vl) {             \
      const Vector va = __riscv_vle##bits##_v_u##bits##m1(a, vl);           \
      const Vector vb = __riscv_vle##bits##_v_u##bits##m1(b, vl);           \
      const vuint##wide_bits##m2_t wide =                                   \
          __riscv_vwmulu_vv_u##wide_bits##m2(va, vb, vl);                   \
      return __riscv_vnclipu_wx_u##bits##m1(wide, 0, 0, vl);                \
    }                                                                        \
    static void store(type *dst, Vector value, size_t vl) {                 \
      __riscv_vse##bits##_v_u##bits##m1(dst, value, vl);                    \
    }                                                                        \
  }

KLEIDICV_SIGNED_MULTIPLY_OPS(int8_t, 8, 16);
KLEIDICV_UNSIGNED_MULTIPLY_OPS(uint8_t, 8, 16);
KLEIDICV_SIGNED_MULTIPLY_OPS(int16_t, 16, 32);
KLEIDICV_UNSIGNED_MULTIPLY_OPS(uint16_t, 16, 32);
KLEIDICV_SIGNED_MULTIPLY_OPS(int32_t, 32, 64);

#undef KLEIDICV_UNSIGNED_MULTIPLY_OPS
#undef KLEIDICV_SIGNED_MULTIPLY_OPS

#endif  // KLEIDICV_ENABLE_RVV

template <typename T>
kleidicv_error_t saturating_multiply(const T *src_a, size_t src_a_stride,
                                     const T *src_b, size_t src_b_stride,
                                     T *dst, size_t dst_stride, size_t width,
                                     size_t height, double scale) {
  CHECK_POINTER_AND_STRIDE(src_a, src_a_stride, height);
  CHECK_POINTER_AND_STRIDE(src_b, src_b_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  (void)scale;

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
      const size_t vl = MultiplyOps<T>::setvl(width - x);
      MultiplyOps<T>::store(out + x, MultiplyOps<T>::run(a + x, b + x, vl),
                            vl);
      x += vl;
    }
#else
    for (; x < width; ++x) {
      out[x] = scalar_saturating_multiply(a[x], b[x]);
    }
#endif
  }
  return KLEIDICV_OK;
}

#define KLEIDICV_INSTANTIATE_MULTIPLY(type)                                \
  template kleidicv_error_t saturating_multiply<type>(                     \
      const type *, size_t, const type *, size_t, type *, size_t, size_t,  \
      size_t, double)

KLEIDICV_INSTANTIATE_MULTIPLY(uint8_t);
KLEIDICV_INSTANTIATE_MULTIPLY(int8_t);
KLEIDICV_INSTANTIATE_MULTIPLY(uint16_t);
KLEIDICV_INSTANTIATE_MULTIPLY(int16_t);
KLEIDICV_INSTANTIATE_MULTIPLY(int32_t);

#undef KLEIDICV_INSTANTIATE_MULTIPLY

}  // namespace kleidicv::rvv
