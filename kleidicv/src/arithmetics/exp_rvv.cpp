// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <cstdint>

#include "kleidicv/arithmetics/exp_constants.h"
#include "kleidicv/config.h"
#include "kleidicv/kleidicv.h"
#include "kleidicv/utils.h"

#if KLEIDICV_ENABLE_RVV
#include <riscv_vector.h>
#endif

namespace kleidicv::rvv {

template <typename T>
kleidicv_error_t exp(const T *src, size_t src_stride, T *dst,
                     size_t dst_stride, size_t width, size_t height);

template <>
kleidicv_error_t exp<float>(const float *src, size_t src_stride, float *dst,
                            size_t dst_stride, size_t width, size_t height) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);

  for (size_t y = 0; y < height; ++y) {
    const float *src_row = reinterpret_cast<const float *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    float *dst_row = reinterpret_cast<float *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    while (x < width) {
      const size_t vl = __riscv_vsetvl_e32m1(width - x);
      const vfloat32m1_t input = __riscv_vle32_v_f32m1(src_row + x, vl);
      vfloat32m1_t z = __riscv_vfmacc_vf_f32m1(
          __riscv_vfmv_v_f_f32m1(exp_f32::kShift, vl), exp_f32::kInvLn2,
          input, vl);
      const vfloat32m1_t n = __riscv_vfsub_vf_f32m1(z, exp_f32::kShift, vl);
      vfloat32m1_t remainder =
          __riscv_vfmacc_vf_f32m1(input, -exp_f32::kLn2Hi, n, vl);
      remainder = __riscv_vfmacc_vf_f32m1(remainder, -exp_f32::kLn2Lo, n, vl);
      vfloat32m1_t polynomial = __riscv_vfmacc_vf_f32m1(
          __riscv_vfmv_v_f_f32m1(exp_f32::kPoly[1], vl),
          exp_f32::kPoly[0], remainder, vl);
      polynomial = __riscv_vfmacc_vv_f32m1(
          __riscv_vfmv_v_f_f32m1(exp_f32::kPoly[2], vl), polynomial,
          remainder, vl);
      polynomial = __riscv_vfmacc_vv_f32m1(
          __riscv_vfmv_v_f_f32m1(exp_f32::kPoly[3], vl), polynomial,
          remainder, vl);
      polynomial = __riscv_vfmacc_vv_f32m1(
          __riscv_vfmv_v_f_f32m1(exp_f32::kPoly[4], vl), polynomial,
          remainder, vl);
      polynomial = __riscv_vfmacc_vv_f32m1(
          __riscv_vfmv_v_f_f32m1(1.0F, vl), polynomial, remainder, vl);
      polynomial = __riscv_vfmacc_vv_f32m1(
          __riscv_vfmv_v_f_f32m1(1.0F, vl), polynomial, remainder, vl);
      vuint32m1_t exponent = __riscv_vreinterpret_v_f32m1_u32m1(z);
      exponent = __riscv_vsll_vx_u32m1(exponent, 23, vl);
      exponent = __riscv_vadd_vx_u32m1(exponent, UINT32_C(0x3f800000), vl);
      const vfloat32m1_t scale =
          __riscv_vreinterpret_v_u32m1_f32m1(exponent);
      const vfloat32m1_t result =
          __riscv_vfmul_vv_f32m1(scale, polynomial, vl);

      const vfloat32m1_t magnitude = __riscv_vfabs_v_f32m1(n, vl);
      const vbool32_t special =
          __riscv_vmfgt_vf_f32m1_b32(magnitude, 126.0F, vl);
      if (__riscv_vcpop_m_b32(special, vl) != 0) {
        for (size_t lane = 0; lane < vl; ++lane) {
          dst_row[x + lane] = std::exp(src_row[x + lane]);
        }
      } else {
        __riscv_vse32_v_f32m1(dst_row + x, result, vl);
      }
      x += vl;
    }
#else
    for (; x < width; ++x) {
      dst_row[x] = std::exp(src_row[x]);
    }
#endif
  }
  return KLEIDICV_OK;
}

}  // namespace kleidicv::rvv
