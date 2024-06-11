// SPDX-FileCopyrightText: 2023 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#include "in_range_sc.h"

namespace kleidicv::sve2 {

template <typename T>
KLEIDICV_LOCALLY_STREAMING KLEIDICV_TARGET_FN_ATTRS kleidicv_error_t
in_range(const T *src, size_t src_stride, T *dst, size_t dst_stride,
         size_t width, size_t height, T lowerb, T upperb) {
  return in_range_sc(src, src_stride, dst, dst_stride, width, height, lowerb,
                     upperb);
}

#define KLEIDICV_INSTANTIATE_TEMPLATE(type)                             \
  template KLEIDICV_TARGET_FN_ATTRS kleidicv_error_t in_range<type>(    \
      const type *src, size_t src_stride, type *dst, size_t dst_stride, \
      size_t width, size_t height, type lowerb, type upperb)

KLEIDICV_INSTANTIATE_TEMPLATE(uint8_t);
KLEIDICV_INSTANTIATE_TEMPLATE(float);

}  // namespace kleidicv::sve2
