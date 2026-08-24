// SPDX-FileCopyrightText: 2023 - 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#include "kleidicv/dispatch.h"
#include "kleidicv/kleidicv.h"
#include "kleidicv/types.h"

namespace kleidicv {

namespace KLEIDICV_PRIMARY_BACKEND_NAMESPACE_NAME {

template <typename T>
kleidicv_error_t saturating_add(const T *src_a, size_t src_a_stride,
                                const T *src_b, size_t src_b_stride, T *dst,
                                size_t dst_stride, size_t width, size_t height);

}  // namespace KLEIDICV_PRIMARY_BACKEND_NAMESPACE_NAME

namespace sve2 {

template <typename T>
kleidicv_error_t saturating_add(const T *src_a, size_t src_a_stride,
                                const T *src_b, size_t src_b_stride, T *dst,
                                size_t dst_stride, size_t width, size_t height);

}  // namespace sve2

namespace sme {
template <typename T>
kleidicv_error_t saturating_add(const T *src_a, size_t src_a_stride,
                                const T *src_b, size_t src_b_stride, T *dst,
                                size_t dst_stride, size_t width, size_t height);

}  // namespace sme

namespace sme2 {
template <typename T>
kleidicv_error_t saturating_add(const T *src_a, size_t src_a_stride,
                                const T *src_b, size_t src_b_stride, T *dst,
                                size_t dst_stride, size_t width, size_t height);

}  // namespace sme2

}  // namespace kleidicv

#define KLEIDICV_DEFINE_C_API(name, type)                           \
  KLEIDICV_MULTIVERSION_C_API_WITH_SME(                             \
      name, &KLEIDICV_PRIMARY_BACKEND_NAMESPACE::saturating_add<type>, \
      KLEIDICV_SVE2_IMPL_IF(&kleidicv::sve2::saturating_add<type>), \
      &kleidicv::sme::saturating_add<type>,                         \
      KLEIDICV_SME2_IMPL_IF(&kleidicv::sme2::saturating_add<type>))

KLEIDICV_DEFINE_C_API(kleidicv_saturating_add_s8, int8_t);
KLEIDICV_DEFINE_C_API(kleidicv_saturating_add_u8, uint8_t);
KLEIDICV_DEFINE_C_API(kleidicv_saturating_add_s16, int16_t);
KLEIDICV_DEFINE_C_API(kleidicv_saturating_add_u16, uint16_t);
KLEIDICV_DEFINE_C_API(kleidicv_saturating_add_s32, int32_t);
KLEIDICV_DEFINE_C_API(kleidicv_saturating_add_u32, uint32_t);
KLEIDICV_DEFINE_C_API(kleidicv_saturating_add_s64, int64_t);
KLEIDICV_DEFINE_C_API(kleidicv_saturating_add_u64, uint64_t);
