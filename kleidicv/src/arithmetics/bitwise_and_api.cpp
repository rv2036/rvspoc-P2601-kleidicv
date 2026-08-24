// SPDX-FileCopyrightText: 2024 - 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#include "kleidicv/dispatch.h"
#include "kleidicv/kleidicv.h"
#include "kleidicv/types.h"

namespace kleidicv {

namespace KLEIDICV_PRIMARY_BACKEND_NAMESPACE_NAME {

template <typename T>
kleidicv_error_t bitwise_and(const T *src_a, size_t src_a_stride,
                             const T *src_b, size_t src_b_stride, T *dst,
                             size_t dst_stride, size_t width, size_t height);

}  // namespace KLEIDICV_PRIMARY_BACKEND_NAMESPACE_NAME

namespace sve2 {

template <typename T>
kleidicv_error_t bitwise_and(const T *src_a, size_t src_a_stride,
                             const T *src_b, size_t src_b_stride, T *dst,
                             size_t dst_stride, size_t width, size_t height);

}  // namespace sve2

namespace sme {
template <typename T>
kleidicv_error_t bitwise_and(const T *src_a, size_t src_a_stride,
                             const T *src_b, size_t src_b_stride, T *dst,
                             size_t dst_stride, size_t width, size_t height);

}  // namespace sme

namespace sme2 {
template <typename T>
kleidicv_error_t bitwise_and(const T *src_a, size_t src_a_stride,
                             const T *src_b, size_t src_b_stride, T *dst,
                             size_t dst_stride, size_t width, size_t height);

}  // namespace sme2

}  // namespace kleidicv

#define KLEIDICV_DEFINE_C_API(name, type)                        \
  KLEIDICV_MULTIVERSION_C_API_WITH_SME(                          \
      name, &KLEIDICV_PRIMARY_BACKEND_NAMESPACE::bitwise_and<type>,                  \
      KLEIDICV_SVE2_IMPL_IF(&kleidicv::sve2::bitwise_and<type>), \
      &kleidicv::sme::bitwise_and<type>,                         \
      KLEIDICV_SME2_IMPL_IF(&kleidicv::sme2::bitwise_and<type>))

KLEIDICV_DEFINE_C_API(kleidicv_bitwise_and, uint8_t);
