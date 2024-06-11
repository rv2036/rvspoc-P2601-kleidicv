// SPDX-FileCopyrightText: 2023 - 2024 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#ifndef KLEIDICV_IN_RANGE_SC_H
#define KLEIDICV_IN_RANGE_SC_H

#include "kleidicv/kleidicv.h"
#include "kleidicv/sve2.h"

namespace KLEIDICV_TARGET_NAMESPACE {

template <typename ScalarType>
class InRange : public UnrollTwice {
 public:
  using ContextType = Context;
  using VecTraits = KLEIDICV_TARGET_NAMESPACE::VecTraits<ScalarType>;
  using VectorType = typename VecTraits::VectorType;

  InRange(ScalarType lowerb, ScalarType upperb) KLEIDICV_STREAMING_COMPATIBLE
      : lowerb_(lowerb),
        upperb_(upperb) {}

  VectorType vector_path(ContextType ctx,
                         VectorType src) KLEIDICV_STREAMING_COMPATIBLE {
    svbool_t pg = ctx.predicate();
    svbool_t predicate =
        svand_z(pg, svcmpge(pg, src, lowerb_), svcmple(pg, src, upperb_));
    return svsel(predicate, VecTraits::svdup(255), VecTraits::svdup(0));
  }

 private:
  ScalarType lowerb_;
  ScalarType upperb_;
};  // end of class InRange<ScalarType>

template <typename T>
kleidicv_error_t in_range_sc(const T *src, size_t src_stride, T *dst,
                             size_t dst_stride, size_t width, size_t height,
                             T lowerb, T upperb) KLEIDICV_STREAMING_COMPATIBLE {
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

}  // namespace KLEIDICV_TARGET_NAMESPACE

#endif  // KLEIDICV_IN_RANGE_SC_H
