// SPDX-FileCopyrightText: 2023 - 2024 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#include "kleidicv/kleidicv.h"
#include "kleidicv/neon.h"

namespace kleidicv::neon {

template <typename ScalarType>
class InRange : public UnrollTwice {
 public:
  using VecTraits = neon::VecTraits<ScalarType>;
  using VectorType = typename VecTraits::VectorType;

  InRange(ScalarType lowerb, ScalarType upperb)
      : lowerb_vect_{vdupq_n(lowerb)},
        upperb_vect_{vdupq_n(upperb)},
        lowerb_{lowerb},
        upperb_{upperb} {}

  VectorType vector_path(VectorType src) {
    VectorType predicate =
        vandq(vcgeq(src, lowerb_vect_), vcleq(src, upperb_vect_));
    return vbslq(predicate, vdupq_n(static_cast<ScalarType>(255)),
                 vdupq_n(static_cast<ScalarType>(0)));
  }

  ScalarType scalar_path(ScalarType src) {
    return src >= lowerb_ && src <= upperb_ ? static_cast<ScalarType>(255)
                                            : static_cast<ScalarType>(0);
  }

 private:
  VectorType lowerb_vect_;
  VectorType upperb_vect_;
  ScalarType lowerb_;
  ScalarType upperb_;
};  // end of class InRange<ScalarType>

template <typename T>
kleidicv_error_t in_range(const T *src, size_t src_stride, T *dst,
                          size_t dst_stride, size_t width, size_t height,
                          T lowerb, T upperb) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);

  InRange<T> operation{lowerb, upperb};
  Rectangle rect{width, height};
  Rows<const T> src_rows{src, src_stride};
  Rows<T> dst_rows{dst, dst_stride};

  apply_operation_by_rows(operation, rect, src_rows, dst_rows);

  return KLEIDICV_OK;
}

#define KLEIDICV_INSTANTIATE_TEMPLATE(type)                             \
  template KLEIDICV_TARGET_FN_ATTRS kleidicv_error_t in_range<type>(    \
      const type *src, size_t src_stride, type *dst, size_t dst_stride, \
      size_t width, size_t height, type lowerb, type upperb)

KLEIDICV_INSTANTIATE_TEMPLATE(uint8_t);
KLEIDICV_INSTANTIATE_TEMPLATE(float);

}  // namespace kleidicv::neon
