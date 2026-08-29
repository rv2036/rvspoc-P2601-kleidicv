// SPDX-FileCopyrightText: 2024 - 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#include "kleidicv/dispatch.h"
#include "kleidicv/kleidicv.h"
#include "kleidicv/types.h"

namespace kleidicv {

namespace KLEIDICV_BASELINE_NAMESPACE {

template <typename T>
kleidicv_error_t exp(const T* src, size_t src_stride, T* dst, size_t dst_stride,
                     size_t width, size_t height);

}  // namespace KLEIDICV_BASELINE_NAMESPACE

namespace sve2 {

template <typename T>
kleidicv_error_t exp(const T* src, size_t src_stride, T* dst, size_t dst_stride,
                     size_t width, size_t height);

}  // namespace sve2

namespace sme {

template <typename T>
kleidicv_error_t exp(const T* src, size_t src_stride, T* dst, size_t dst_stride,
                     size_t width, size_t height);

}  // namespace sme

namespace sme2 {

template <typename T>
kleidicv_error_t exp(const T* src, size_t src_stride, T* dst, size_t dst_stride,
                     size_t width, size_t height);

}  // namespace sme2

}  // namespace kleidicv

#define KLEIDICV_DEFINE_C_API(name, type)                           \
  KLEIDICV_MULTIVERSION_C_API_WITH_SME(                             \
      name, &kleidicv::KLEIDICV_BASELINE_NAMESPACE::exp<type>,      \
      &kleidicv::sve2::exp<type>,                                   \
      &kleidicv::sme::exp<type>, &kleidicv::sme2::exp<type>)

KLEIDICV_DEFINE_C_API(kleidicv_exp_f32, float);
