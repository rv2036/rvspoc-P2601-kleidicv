// SPDX-FileCopyrightText: 2023 - 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#include "kleidicv/dispatch.h"
#include "kleidicv/kleidicv.h"
#include "kleidicv/types.h"

namespace kleidicv {

namespace KLEIDICV_BASELINE_NAMESPACE {

template <typename T>
kleidicv_error_t saturating_add_abs_with_threshold(
    const T *src_a, size_t src_a_stride, const T *src_b, size_t src_b_stride,
    T *dst, size_t dst_stride, size_t width, size_t height, T threshold);

}  // namespace KLEIDICV_BASELINE_NAMESPACE

namespace sve2 {
template <typename T>
kleidicv_error_t saturating_add_abs_with_threshold(
    const T *src_a, size_t src_a_stride, const T *src_b, size_t src_b_stride,
    T *dst, size_t dst_stride, size_t width, size_t height, T threshold);

}  // namespace sve2

namespace sme {
template <typename T>
kleidicv_error_t saturating_add_abs_with_threshold(
    const T *src_a, size_t src_a_stride, const T *src_b, size_t src_b_stride,
    T *dst, size_t dst_stride, size_t width, size_t height, T threshold);

}  // namespace sme

namespace sme2 {
template <typename T>
kleidicv_error_t saturating_add_abs_with_threshold(
    const T *src_a, size_t src_a_stride, const T *src_b, size_t src_b_stride,
    T *dst, size_t dst_stride, size_t width, size_t height, T threshold);

}  // namespace sme2

}  // namespace kleidicv

#define KLEIDICV_DEFINE_C_API(name, type)                             \
  KLEIDICV_MULTIVERSION_C_API_WITH_SME(                               \
      name,                                                          \
      &kleidicv::KLEIDICV_BASELINE_NAMESPACE::                       \
          saturating_add_abs_with_threshold<type>,                   \
      KLEIDICV_SVE2_IMPL_IF(                                          \
          &kleidicv::sve2::saturating_add_abs_with_threshold<type>),  \
      &kleidicv::sme::saturating_add_abs_with_threshold<type>,        \
      KLEIDICV_SME2_IMPL_IF(                                          \
          &kleidicv::sme2::saturating_add_abs_with_threshold<type>))

KLEIDICV_DEFINE_C_API(kleidicv_saturating_add_abs_with_threshold_s16, int16_t);
