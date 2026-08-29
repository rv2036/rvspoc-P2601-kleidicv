// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "kleidicv/config.h"

#if KLEIDICV_ENABLE_RVV
#include <riscv_vector.h>
#endif

#include "kleidicv/kleidicv.h"
#include "kleidicv/transform/remap.h"
#include "kleidicv/utils.h"

namespace kleidicv::rvv {
namespace {

template <typename T>
const T *row_at(const T *base, size_t stride, size_t row) {
  return reinterpret_cast<const T *>(reinterpret_cast<const uint8_t *>(base) +
                                     row * stride);
}

template <typename T>
T *row_at(T *base, size_t stride, size_t row) {
  return reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(base) +
                               row * stride);
}

template <typename T>
T sample(const T *src, size_t src_stride, size_t src_width, size_t src_height,
         size_t channels, ptrdiff_t x, ptrdiff_t y, size_t channel,
         kleidicv_border_type_t border_type, const T *border_value) {
  if (border_type == KLEIDICV_BORDER_TYPE_CONSTANT &&
      (x < 0 || y < 0 || x >= static_cast<ptrdiff_t>(src_width) ||
       y >= static_cast<ptrdiff_t>(src_height))) {
    return border_value[channel];
  }
  x = std::clamp<ptrdiff_t>(x, 0, static_cast<ptrdiff_t>(src_width) - 1);
  y = std::clamp<ptrdiff_t>(y, 0, static_cast<ptrdiff_t>(src_height) - 1);
  return row_at(
      src, src_stride,
      static_cast<size_t>(y))[static_cast<size_t>(x) * channels + channel];
}

template <typename T>
kleidicv_error_t validate_common(const T *src, size_t src_stride,
                                 size_t src_width, size_t src_height, T *dst,
                                 size_t dst_stride, size_t dst_width,
                                 size_t dst_height,
                                 kleidicv_border_type_t border_type,
                                 const T *border_value) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, src_height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, dst_height);
  CHECK_IMAGE_SIZE(src_width, src_height);
  CHECK_IMAGE_SIZE(dst_width, dst_height);
  if (border_type == KLEIDICV_BORDER_TYPE_CONSTANT && border_value == nullptr) {
    return KLEIDICV_ERROR_NULL_POINTER;
  }
  return KLEIDICV_OK;
}

}  // namespace

template <typename T>
kleidicv_error_t remap_s16(const T *src, size_t src_stride, size_t src_width,
                           size_t src_height, T *dst, size_t dst_stride,
                           size_t dst_width, size_t dst_height, size_t channels,
                           const int16_t *mapxy, size_t mapxy_stride,
                           kleidicv_border_type_t border_type,
                           const T *border_value) {
  kleidicv_error_t status =
      validate_common(src, src_stride, src_width, src_height, dst, dst_stride,
                      dst_width, dst_height, border_type, border_value);
  if (status != KLEIDICV_OK) {
    return status;
  }
  CHECK_POINTER_AND_STRIDE(mapxy, mapxy_stride, dst_height);
  if (!remap_s16_is_implemented<T>(src_stride, src_width, src_height, dst_width,
                                   border_type, channels)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  for (size_t y = 0; y < dst_height; ++y) {
    const int16_t *map = row_at(mapxy, mapxy_stride, y);
    T *out = row_at(dst, dst_stride, y);
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    while (x < dst_width) {
      const size_t vl = __riscv_vsetvl_e16m2(dst_width - x);
      const vint16m2x2_t xy = __riscv_vlseg2e16_v_i16m2x2(map + x * 2, vl);
      vint32m4_t sx =
          __riscv_vwcvt_x_x_v_i32m4(__riscv_vget_v_i16m2x2_i16m2(xy, 0), vl);
      vint32m4_t sy =
          __riscv_vwcvt_x_x_v_i32m4(__riscv_vget_v_i16m2x2_i16m2(xy, 1), vl);
      vbool8_t invalid = __riscv_vmslt_vx_i32m4_b8(sx, 0, vl);
      invalid =
          __riscv_vmor_mm_b8(invalid, __riscv_vmslt_vx_i32m4_b8(sy, 0, vl), vl);
      invalid = __riscv_vmor_mm_b8(
          invalid,
          __riscv_vmsge_vx_i32m4_b8(sx, static_cast<int32_t>(src_width), vl),
          vl);
      invalid = __riscv_vmor_mm_b8(
          invalid,
          __riscv_vmsge_vx_i32m4_b8(sy, static_cast<int32_t>(src_height), vl),
          vl);
      sx = __riscv_vmax_vx_i32m4(sx, 0, vl);
      sx = __riscv_vmin_vx_i32m4(sx, static_cast<int32_t>(src_width - 1), vl);
      sy = __riscv_vmax_vx_i32m4(sy, 0, vl);
      sy = __riscv_vmin_vx_i32m4(sy, static_cast<int32_t>(src_height - 1), vl);
      vuint32m4_t offsets =
          __riscv_vmul_vx_u32m4(__riscv_vreinterpret_v_i32m4_u32m4(sy),
                                static_cast<uint32_t>(src_stride), vl);
      offsets = __riscv_vmacc_vx_u32m4(
          offsets, sizeof(T), __riscv_vreinterpret_v_i32m4_u32m4(sx), vl);
      if constexpr (sizeof(T) == 1) {
        vuint8m1_t values = __riscv_vluxei32_v_u8m1(
            reinterpret_cast<const uint8_t *>(src), offsets, vl);
        if (border_type == KLEIDICV_BORDER_TYPE_CONSTANT) {
          values =
              __riscv_vmerge_vxm_u8m1(values, border_value[0], invalid, vl);
        }
        __riscv_vse8_v_u8m1(reinterpret_cast<uint8_t *>(out + x), values, vl);
      } else {
        vuint16m2_t values = __riscv_vluxei32_v_u16m2(
            reinterpret_cast<const uint16_t *>(src), offsets, vl);
        if (border_type == KLEIDICV_BORDER_TYPE_CONSTANT) {
          values =
              __riscv_vmerge_vxm_u16m2(values, border_value[0], invalid, vl);
        }
        __riscv_vse16_v_u16m2(reinterpret_cast<uint16_t *>(out + x), values,
                              vl);
      }
      x += vl;
    }
#else
    for (; x < dst_width; ++x) {
      out[x] = sample(src, src_stride, src_width, src_height, 1, map[x * 2],
                      map[x * 2 + 1], 0, border_type, border_value);
    }
#endif
  }
  return KLEIDICV_OK;
}

template <typename T>
kleidicv_error_t remap_s16point5(const T *src, size_t src_stride,
                                 size_t src_width, size_t src_height, T *dst,
                                 size_t dst_stride, size_t dst_width,
                                 size_t dst_height, size_t channels,
                                 const int16_t *mapxy, size_t mapxy_stride,
                                 const uint16_t *mapfrac, size_t mapfrac_stride,
                                 kleidicv_border_type_t border_type,
                                 const T *border_value) {
  kleidicv_error_t status =
      validate_common(src, src_stride, src_width, src_height, dst, dst_stride,
                      dst_width, dst_height, border_type, border_value);
  if (status != KLEIDICV_OK) {
    return status;
  }
  CHECK_POINTER_AND_STRIDE(mapxy, mapxy_stride, dst_height);
  CHECK_POINTER_AND_STRIDE(mapfrac, mapfrac_stride, dst_height);
  if (!remap_s16point5_is_implemented<T>(src_stride, src_width, src_height,
                                         dst_width, border_type, channels)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  constexpr uint32_t kFracMax = REMAP16POINT5_FRAC_MAX;
  constexpr uint32_t kBias = REMAP16POINT5_FRAC_MAX_SQUARE / 2;
  for (size_t y = 0; y < dst_height; ++y) {
    const int16_t *xy = row_at(mapxy, mapxy_stride, y);
    const uint16_t *frac = row_at(mapfrac, mapfrac_stride, y);
    T *out = row_at(dst, dst_stride, y);
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    if (channels == 1 && border_type == KLEIDICV_BORDER_TYPE_REPLICATE) {
      while (x < dst_width) {
        const size_t vl = __riscv_vsetvl_e16m2(dst_width - x);
        const vint16m2x2_t coordinates =
            __riscv_vlseg2e16_v_i16m2x2(xy + x * 2, vl);
        vint32m4_t sx0 = __riscv_vwcvt_x_x_v_i32m4(
            __riscv_vget_v_i16m2x2_i16m2(coordinates, 0), vl);
        vint32m4_t sy0 = __riscv_vwcvt_x_x_v_i32m4(
            __riscv_vget_v_i16m2x2_i16m2(coordinates, 1), vl);
        vint32m4_t sx1 = __riscv_vadd_vx_i32m4(sx0, 1, vl);
        vint32m4_t sy1 = __riscv_vadd_vx_i32m4(sy0, 1, vl);
        sx0 = __riscv_vmax_vx_i32m4(sx0, 0, vl);
        sy0 = __riscv_vmax_vx_i32m4(sy0, 0, vl);
        sx1 = __riscv_vmax_vx_i32m4(sx1, 0, vl);
        sy1 = __riscv_vmax_vx_i32m4(sy1, 0, vl);
        sx0 =
            __riscv_vmin_vx_i32m4(sx0, static_cast<int32_t>(src_width - 1), vl);
        sy0 = __riscv_vmin_vx_i32m4(sy0, static_cast<int32_t>(src_height - 1),
                                    vl);
        sx1 =
            __riscv_vmin_vx_i32m4(sx1, static_cast<int32_t>(src_width - 1), vl);
        sy1 = __riscv_vmin_vx_i32m4(sy1, static_cast<int32_t>(src_height - 1),
                                    vl);
        const vuint32m4_t row0_offsets =
            __riscv_vmul_vx_u32m4(__riscv_vreinterpret_v_i32m4_u32m4(sy0),
                                  static_cast<uint32_t>(src_stride), vl);
        const vuint32m4_t row1_offsets =
            __riscv_vmul_vx_u32m4(__riscv_vreinterpret_v_i32m4_u32m4(sy1),
                                  static_cast<uint32_t>(src_stride), vl);
        const vuint32m4_t a_offsets =
            __riscv_vmacc_vx_u32m4(row0_offsets, sizeof(T),
                                   __riscv_vreinterpret_v_i32m4_u32m4(sx0), vl);
        const vuint32m4_t b_offsets =
            __riscv_vmacc_vx_u32m4(row0_offsets, sizeof(T),
                                   __riscv_vreinterpret_v_i32m4_u32m4(sx1), vl);
        const vuint32m4_t c_offsets =
            __riscv_vmacc_vx_u32m4(row1_offsets, sizeof(T),
                                   __riscv_vreinterpret_v_i32m4_u32m4(sx0), vl);
        const vuint32m4_t d_offsets =
            __riscv_vmacc_vx_u32m4(row1_offsets, sizeof(T),
                                   __riscv_vreinterpret_v_i32m4_u32m4(sx1), vl);
        vuint32m4_t a;
        vuint32m4_t b;
        vuint32m4_t c;
        vuint32m4_t d;
        if constexpr (sizeof(T) == 1) {
          a = __riscv_vzext_vf4_u32m4(
              __riscv_vluxei32_v_u8m1(reinterpret_cast<const uint8_t *>(src),
                                      a_offsets, vl),
              vl);
          b = __riscv_vzext_vf4_u32m4(
              __riscv_vluxei32_v_u8m1(reinterpret_cast<const uint8_t *>(src),
                                      b_offsets, vl),
              vl);
          c = __riscv_vzext_vf4_u32m4(
              __riscv_vluxei32_v_u8m1(reinterpret_cast<const uint8_t *>(src),
                                      c_offsets, vl),
              vl);
          d = __riscv_vzext_vf4_u32m4(
              __riscv_vluxei32_v_u8m1(reinterpret_cast<const uint8_t *>(src),
                                      d_offsets, vl),
              vl);
        } else {
          a = __riscv_vzext_vf2_u32m4(
              __riscv_vluxei32_v_u16m2(reinterpret_cast<const uint16_t *>(src),
                                       a_offsets, vl),
              vl);
          b = __riscv_vzext_vf2_u32m4(
              __riscv_vluxei32_v_u16m2(reinterpret_cast<const uint16_t *>(src),
                                       b_offsets, vl),
              vl);
          c = __riscv_vzext_vf2_u32m4(
              __riscv_vluxei32_v_u16m2(reinterpret_cast<const uint16_t *>(src),
                                       c_offsets, vl),
              vl);
          d = __riscv_vzext_vf2_u32m4(
              __riscv_vluxei32_v_u16m2(reinterpret_cast<const uint16_t *>(src),
                                       d_offsets, vl),
              vl);
        }
        const vuint16m2_t packed_fraction = __riscv_vle16_v_u16m2(frac + x, vl);
        const vuint32m4_t fx = __riscv_vzext_vf2_u32m4(
            __riscv_vand_vx_u16m2(packed_fraction, kFracMax - 1, vl), vl);
        const vuint32m4_t fy = __riscv_vzext_vf2_u32m4(
            __riscv_vand_vx_u16m2(
                __riscv_vsrl_vx_u16m2(packed_fraction, REMAP16POINT5_FRAC_BITS,
                                      vl),
                kFracMax - 1, vl),
            vl);
        const vuint32m4_t inverse_fx = __riscv_vrsub_vx_u32m4(fx, kFracMax, vl);
        const vuint32m4_t inverse_fy = __riscv_vrsub_vx_u32m4(fy, kFracMax, vl);
        const vuint32m4_t weight_a =
            __riscv_vmul_vv_u32m4(inverse_fx, inverse_fy, vl);
        const vuint32m4_t weight_b = __riscv_vmul_vv_u32m4(fx, inverse_fy, vl);
        const vuint32m4_t weight_c = __riscv_vmul_vv_u32m4(inverse_fx, fy, vl);
        const vuint32m4_t weight_d = __riscv_vmul_vv_u32m4(fx, fy, vl);
        vuint32m4_t result = __riscv_vmul_vv_u32m4(a, weight_a, vl);
        result = __riscv_vmacc_vv_u32m4(result, b, weight_b, vl);
        result = __riscv_vmacc_vv_u32m4(result, c, weight_c, vl);
        result = __riscv_vmacc_vv_u32m4(result, d, weight_d, vl);
        result = __riscv_vadd_vx_u32m4(result, kBias, vl);
        const vuint16m2_t narrowed =
            __riscv_vnsrl_wx_u16m2(result, 2 * REMAP16POINT5_FRAC_BITS, vl);
        if constexpr (sizeof(T) == 1) {
          __riscv_vse8_v_u8m1(reinterpret_cast<uint8_t *>(out + x),
                              __riscv_vnsrl_wx_u8m1(narrowed, 0, vl), vl);
        } else {
          __riscv_vse16_v_u16m2(reinterpret_cast<uint16_t *>(out + x), narrowed,
                                vl);
        }
        x += vl;
      }
    }
#endif
    for (; x < dst_width; ++x) {
      const ptrdiff_t sx = xy[x * 2];
      const ptrdiff_t sy = xy[x * 2 + 1];
      const uint32_t fx = frac[x] & (kFracMax - 1);
      const uint32_t fy = (frac[x] >> REMAP16POINT5_FRAC_BITS) & (kFracMax - 1);
      for (size_t c = 0; c < channels; ++c) {
        const uint64_t a =
            sample(src, src_stride, src_width, src_height, channels, sx, sy, c,
                   border_type, border_value);
        const uint64_t b =
            sample(src, src_stride, src_width, src_height, channels, sx + 1, sy,
                   c, border_type, border_value);
        const uint64_t cc =
            sample(src, src_stride, src_width, src_height, channels, sx, sy + 1,
                   c, border_type, border_value);
        const uint64_t d =
            sample(src, src_stride, src_width, src_height, channels, sx + 1,
                   sy + 1, c, border_type, border_value);
        out[x * channels + c] = static_cast<T>(
            ((kFracMax - fx) * (kFracMax - fy) * a + fx * (kFracMax - fy) * b +
             (kFracMax - fx) * fy * cc + fx * fy * d + kBias) /
            REMAP16POINT5_FRAC_MAX_SQUARE);
      }
    }
  }
  return KLEIDICV_OK;
}

template <typename T>
kleidicv_error_t remap_f32(const T *src, size_t src_stride, size_t src_width,
                           size_t src_height, T *dst, size_t dst_stride,
                           size_t dst_width, size_t dst_height, size_t channels,
                           const float *mapx, size_t mapx_stride,
                           const float *mapy, size_t mapy_stride,
                           kleidicv_interpolation_type_t interpolation,
                           kleidicv_border_type_t border_type,
                           const T *border_value) {
  kleidicv_error_t status =
      validate_common(src, src_stride, src_width, src_height, dst, dst_stride,
                      dst_width, dst_height, border_type, border_value);
  if (status != KLEIDICV_OK) {
    return status;
  }
  CHECK_POINTER_AND_STRIDE(mapx, mapx_stride, dst_height);
  CHECK_POINTER_AND_STRIDE(mapy, mapy_stride, dst_height);
  if (!remap_f32_is_implemented<T>(src_stride, src_width, src_height, dst_width,
                                   dst_height, border_type, channels,
                                   interpolation)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  for (size_t y = 0; y < dst_height; ++y) {
    const float *xs = row_at(mapx, mapx_stride, y);
    const float *ys = row_at(mapy, mapy_stride, y);
    T *out = row_at(dst, dst_stride, y);
    size_t x = 0;
#if KLEIDICV_ENABLE_RVV
    const uint64_t maximum_source_offset =
        static_cast<uint64_t>(src_height - 1) * src_stride +
        static_cast<uint64_t>(src_width * channels - 1) * sizeof(T);
    if (interpolation == KLEIDICV_INTERPOLATION_NEAREST &&
        maximum_source_offset <= UINT32_MAX) {
      while (x < dst_width) {
        const size_t vl = __riscv_vsetvl_e32m4(dst_width - x);
        vfloat32m4_t xf = __riscv_vle32_v_f32m4(xs + x, vl);
        vfloat32m4_t yf = __riscv_vle32_v_f32m4(ys + x, vl);
        xf = __riscv_vfmax_vf_f32m4(xf, static_cast<float>(INT32_MIN), vl);
        yf = __riscv_vfmax_vf_f32m4(yf, static_cast<float>(INT32_MIN), vl);
        xf = __riscv_vfmin_vf_f32m4(
            xf, static_cast<float>(KLEIDICV_MAX_IMAGE_PIXELS), vl);
        yf = __riscv_vfmin_vf_f32m4(
            yf, static_cast<float>(KLEIDICV_MAX_IMAGE_PIXELS), vl);
        const vbool8_t x_negative = __riscv_vmflt_vf_f32m4_b8(xf, 0.0F, vl);
        const vbool8_t y_negative = __riscv_vmflt_vf_f32m4_b8(yf, 0.0F, vl);
        vfloat32m4_t x_adjust = __riscv_vfmv_v_f_f32m4(0.5F, vl);
        vfloat32m4_t y_adjust = __riscv_vfmv_v_f_f32m4(0.5F, vl);
        const vfloat32m4_t negative_adjust = __riscv_vfmv_v_f_f32m4(-0.5F, vl);
        x_adjust =
            __riscv_vmerge_vvm_f32m4(x_adjust, negative_adjust, x_negative, vl);
        y_adjust =
            __riscv_vmerge_vvm_f32m4(y_adjust, negative_adjust, y_negative, vl);
        xf = __riscv_vfadd_vv_f32m4(xf, x_adjust, vl);
        yf = __riscv_vfadd_vv_f32m4(yf, y_adjust, vl);
        vint32m4_t sx = __riscv_vfcvt_rtz_x_f_v_i32m4(xf, vl);
        vint32m4_t sy = __riscv_vfcvt_rtz_x_f_v_i32m4(yf, vl);
        vbool8_t invalid = __riscv_vmslt_vx_i32m4_b8(sx, 0, vl);
        invalid = __riscv_vmor_mm_b8(invalid,
                                     __riscv_vmslt_vx_i32m4_b8(sy, 0, vl), vl);
        invalid = __riscv_vmor_mm_b8(
            invalid,
            __riscv_vmsge_vx_i32m4_b8(sx, static_cast<int32_t>(src_width), vl),
            vl);
        invalid = __riscv_vmor_mm_b8(
            invalid,
            __riscv_vmsge_vx_i32m4_b8(sy, static_cast<int32_t>(src_height), vl),
            vl);
        sx = __riscv_vmax_vx_i32m4(sx, 0, vl);
        sy = __riscv_vmax_vx_i32m4(sy, 0, vl);
        sx = __riscv_vmin_vx_i32m4(sx, static_cast<int32_t>(src_width - 1), vl);
        sy =
            __riscv_vmin_vx_i32m4(sy, static_cast<int32_t>(src_height - 1), vl);
        vuint32m4_t offsets =
            __riscv_vmul_vx_u32m4(__riscv_vreinterpret_v_i32m4_u32m4(sy),
                                  static_cast<uint32_t>(src_stride), vl);
        offsets = __riscv_vmacc_vx_u32m4(
            offsets, static_cast<uint32_t>(channels * sizeof(T)),
            __riscv_vreinterpret_v_i32m4_u32m4(sx), vl);
        if constexpr (sizeof(T) == 1) {
          vuint8m1_t first = __riscv_vluxei32_v_u8m1(
              reinterpret_cast<const uint8_t *>(src), offsets, vl);
          if (border_type == KLEIDICV_BORDER_TYPE_CONSTANT) {
            first =
                __riscv_vmerge_vxm_u8m1(first, border_value[0], invalid, vl);
          }
          if (channels == 1) {
            __riscv_vse8_v_u8m1(reinterpret_cast<uint8_t *>(out + x), first,
                                vl);
          } else {
            const vuint32m4_t second_offsets =
                __riscv_vadd_vx_u32m4(offsets, sizeof(T), vl);
            vuint8m1_t second = __riscv_vluxei32_v_u8m1(
                reinterpret_cast<const uint8_t *>(src), second_offsets, vl);
            if (border_type == KLEIDICV_BORDER_TYPE_CONSTANT) {
              second =
                  __riscv_vmerge_vxm_u8m1(second, border_value[1], invalid, vl);
            }
            vuint8m1x2_t values = __riscv_vcreate_v_u8m1x2(first, second);
            __riscv_vsseg2e8_v_u8m1x2(reinterpret_cast<uint8_t *>(out + x * 2),
                                      values, vl);
          }
        } else {
          vuint16m2_t first = __riscv_vluxei32_v_u16m2(
              reinterpret_cast<const uint16_t *>(src), offsets, vl);
          if (border_type == KLEIDICV_BORDER_TYPE_CONSTANT) {
            first =
                __riscv_vmerge_vxm_u16m2(first, border_value[0], invalid, vl);
          }
          if (channels == 1) {
            __riscv_vse16_v_u16m2(reinterpret_cast<uint16_t *>(out + x), first,
                                  vl);
          } else {
            const vuint32m4_t second_offsets =
                __riscv_vadd_vx_u32m4(offsets, sizeof(T), vl);
            vuint16m2_t second = __riscv_vluxei32_v_u16m2(
                reinterpret_cast<const uint16_t *>(src), second_offsets, vl);
            if (border_type == KLEIDICV_BORDER_TYPE_CONSTANT) {
              second = __riscv_vmerge_vxm_u16m2(second, border_value[1],
                                                invalid, vl);
            }
            vuint16m2x2_t values = __riscv_vcreate_v_u16m2x2(first, second);
            __riscv_vsseg2e16_v_u16m2x2(
                reinterpret_cast<uint16_t *>(out + x * 2), values, vl);
          }
        }
        x += vl;
      }
    }
#endif
    for (; x < dst_width; ++x) {
      if (interpolation == KLEIDICV_INTERPOLATION_NEAREST) {
        const ptrdiff_t sx = static_cast<ptrdiff_t>(std::round(xs[x]));
        const ptrdiff_t sy = static_cast<ptrdiff_t>(std::round(ys[x]));
        for (size_t c = 0; c < channels; ++c) {
          out[x * channels + c] =
              sample(src, src_stride, src_width, src_height, channels, sx, sy,
                     c, border_type, border_value);
        }
      } else {
        const float floor_x = std::floor(xs[x]);
        const float floor_y = std::floor(ys[x]);
        const ptrdiff_t sx = static_cast<ptrdiff_t>(std::clamp(
            floor_x, static_cast<float>(std::numeric_limits<int>::min()),
            static_cast<float>(KLEIDICV_MAX_IMAGE_PIXELS)));
        const ptrdiff_t sy = static_cast<ptrdiff_t>(std::clamp(
            floor_y, static_cast<float>(std::numeric_limits<int>::min()),
            static_cast<float>(KLEIDICV_MAX_IMAGE_PIXELS)));
        const float fx = xs[x] - floor_x;
        const float fy = ys[x] - floor_y;
        for (size_t c = 0; c < channels; ++c) {
          const float a =
              sample(src, src_stride, src_width, src_height, channels, sx, sy,
                     c, border_type, border_value);
          const float b =
              sample(src, src_stride, src_width, src_height, channels, sx + 1,
                     sy, c, border_type, border_value);
          const float cc =
              sample(src, src_stride, src_width, src_height, channels, sx,
                     sy + 1, c, border_type, border_value);
          const float d =
              sample(src, src_stride, src_width, src_height, channels, sx + 1,
                     sy + 1, c, border_type, border_value);
          const float top = a + fx * (b - a);
          const float bottom = cc + fx * (d - cc);
          out[x * channels + c] =
              static_cast<T>(std::lround(top + fy * (bottom - top)));
        }
      }
    }
  }
  return KLEIDICV_OK;
}

#define KLEIDICV_INSTANTIATE_REMAP(type)                                      \
  template kleidicv_error_t remap_s16<type>(                                  \
      const type *, size_t, size_t, size_t, type *, size_t, size_t, size_t,   \
      size_t, const int16_t *, size_t, kleidicv_border_type_t, const type *); \
  template kleidicv_error_t remap_s16point5<type>(                            \
      const type *, size_t, size_t, size_t, type *, size_t, size_t, size_t,   \
      size_t, const int16_t *, size_t, const uint16_t *, size_t,              \
      kleidicv_border_type_t, const type *);                                  \
  template kleidicv_error_t remap_f32<type>(                                  \
      const type *, size_t, size_t, size_t, type *, size_t, size_t, size_t,   \
      size_t, const float *, size_t, const float *, size_t,                   \
      kleidicv_interpolation_type_t, kleidicv_border_type_t, const type *)

KLEIDICV_INSTANTIATE_REMAP(uint8_t);
KLEIDICV_INSTANTIATE_REMAP(uint16_t);

#undef KLEIDICV_INSTANTIATE_REMAP

}  // namespace kleidicv::rvv
