// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include "kleidicv/analysis/standalone_lucas_kanade_alg.h"
#include "kleidicv/config.h"

#if KLEIDICV_ENABLE_RVV
#include <riscv_vector.h>
#endif

#include "standalone_lucas_kanade_alg_common.h"

namespace kleidicv::rvv {
namespace {

template <int kShift>
int16_t lerp(int32_t top_left, int32_t top_right, int32_t bottom_left,
             int32_t bottom_right, int16_t coeff_tl, int16_t coeff_tr,
             int16_t coeff_bl, int16_t coeff_br) {
  const int32_t sum = top_left * coeff_tl + top_right * coeff_tr +
                      bottom_left * coeff_bl + bottom_right * coeff_br;
  return static_cast<int16_t>(round_fixed_point<kShift>(sum));
}

class StandaloneLucasKanadeAlg {
 public:
  static void sample_patch_and_gradients(
      int16_t *window, int16_t *scharr_window, const uint8_t *prev_data,
      ptrdiff_t prev_data_stride, const int16_t *scharr_data,
      ptrdiff_t scharr_stride_elements, int channels, int window_corner_x,
      int window_corner_y, int window_width, int window_height,
      int16_t coeff_tl, int16_t coeff_tr, int16_t coeff_bl, int16_t coeff_br,
      float &sum_scharr_xx, float &sum_scharr_xy, float &sum_scharr_yy) {
    int64_t sum_xx = 0;
    int64_t sum_xy = 0;
    int64_t sum_yy = 0;
    const int row_elements = window_width * channels;
    for (int y = 0; y < window_height; ++y) {
      const uint8_t *prev_row0 =
          prev_data + (y + window_corner_y) * prev_data_stride +
          static_cast<ptrdiff_t>(window_corner_x) * channels;
      const uint8_t *prev_row1 = prev_row0 + prev_data_stride;
      const int16_t *scharr_row0 =
          scharr_data + (y + window_corner_y) * scharr_stride_elements +
          static_cast<ptrdiff_t>(window_corner_x) * channels * 2;
      const int16_t *scharr_row1 = scharr_row0 + scharr_stride_elements;
      int16_t *window_row = window + static_cast<ptrdiff_t>(y) * row_elements;
      int16_t *scharr_window_row =
          scharr_window + static_cast<ptrdiff_t>(y) * row_elements * 2;

      int x = 0;
#if KLEIDICV_ENABLE_RVV
      while (x < row_elements) {
        const size_t vl = __riscv_vsetvl_e8m1(row_elements - x);
        const vuint8m1_t prev_tl = __riscv_vle8_v_u8m1(prev_row0 + x, vl);
        const vuint8m1_t prev_tr =
            __riscv_vle8_v_u8m1(prev_row0 + x + channels, vl);
        const vuint8m1_t prev_bl = __riscv_vle8_v_u8m1(prev_row1 + x, vl);
        const vuint8m1_t prev_br =
            __riscv_vle8_v_u8m1(prev_row1 + x + channels, vl);
        const vint16m2_t prev_tl_w = __riscv_vreinterpret_v_u16m2_i16m2(
            __riscv_vzext_vf2_u16m2(prev_tl, vl));
        const vint16m2_t prev_tr_w = __riscv_vreinterpret_v_u16m2_i16m2(
            __riscv_vzext_vf2_u16m2(prev_tr, vl));
        const vint16m2_t prev_bl_w = __riscv_vreinterpret_v_u16m2_i16m2(
            __riscv_vzext_vf2_u16m2(prev_bl, vl));
        const vint16m2_t prev_br_w = __riscv_vreinterpret_v_u16m2_i16m2(
            __riscv_vzext_vf2_u16m2(prev_br, vl));
        vint32m4_t prev_sum = __riscv_vwmul_vx_i32m4(prev_tl_w, coeff_tl, vl);
        prev_sum = __riscv_vwmacc_vx_i32m4(prev_sum, coeff_tr, prev_tr_w, vl);
        prev_sum = __riscv_vwmacc_vx_i32m4(prev_sum, coeff_bl, prev_bl_w, vl);
        prev_sum = __riscv_vwmacc_vx_i32m4(prev_sum, coeff_br, prev_br_w, vl);
        const vint16m2_t prev_values = __riscv_vnclip_wx_i16m2(
            prev_sum, kLucasKanadeAlgFractionBits - 5, 0, vl);
        __riscv_vse16_v_i16m2(window_row + x, prev_values, vl);

        const vint16m2x2_t scharr_tl =
            __riscv_vlseg2e16_v_i16m2x2(scharr_row0 + x * 2, vl);
        const vint16m2x2_t scharr_tr =
            __riscv_vlseg2e16_v_i16m2x2(scharr_row0 + (x + channels) * 2, vl);
        const vint16m2x2_t scharr_bl =
            __riscv_vlseg2e16_v_i16m2x2(scharr_row1 + x * 2, vl);
        const vint16m2x2_t scharr_br =
            __riscv_vlseg2e16_v_i16m2x2(scharr_row1 + (x + channels) * 2, vl);
        const vint16m2_t tl_x = __riscv_vget_v_i16m2x2_i16m2(scharr_tl, 0);
        const vint16m2_t tl_y = __riscv_vget_v_i16m2x2_i16m2(scharr_tl, 1);
        vint32m4_t x_sum = __riscv_vwmul_vx_i32m4(tl_x, coeff_tl, vl);
        vint32m4_t y_sum = __riscv_vwmul_vx_i32m4(tl_y, coeff_tl, vl);
#define ACCUMULATE_SCHARR(sample, coefficient)                          \
  x_sum = __riscv_vwmacc_vx_i32m4(                                      \
      x_sum, coefficient, __riscv_vget_v_i16m2x2_i16m2(sample, 0), vl); \
  y_sum = __riscv_vwmacc_vx_i32m4(y_sum, coefficient,                   \
                                  __riscv_vget_v_i16m2x2_i16m2(sample, 1), vl)
        ACCUMULATE_SCHARR(scharr_tr, coeff_tr);
        ACCUMULATE_SCHARR(scharr_bl, coeff_bl);
        ACCUMULATE_SCHARR(scharr_br, coeff_br);
#undef ACCUMULATE_SCHARR
        const vint16m2_t scharr_x =
            __riscv_vnclip_wx_i16m2(x_sum, kLucasKanadeAlgFractionBits, 0, vl);
        const vint16m2_t scharr_y =
            __riscv_vnclip_wx_i16m2(y_sum, kLucasKanadeAlgFractionBits, 0, vl);
        __riscv_vsseg2e16_v_i16m2x2(
            scharr_window_row + x * 2,
            __riscv_vcreate_v_i16m2x2(scharr_x, scharr_y), vl);

        const vint32m4_t squares_x =
            __riscv_vwmul_vv_i32m4(scharr_x, scharr_x, vl);
        const vint32m4_t products_xy =
            __riscv_vwmul_vv_i32m4(scharr_x, scharr_y, vl);
        const vint32m4_t squares_y =
            __riscv_vwmul_vv_i32m4(scharr_y, scharr_y, vl);
        const vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, 1);
        sum_xx += __riscv_vmv_x_s_i32m1_i32(
            __riscv_vredsum_vs_i32m4_i32m1(squares_x, zero, vl));
        sum_xy += __riscv_vmv_x_s_i32m1_i32(
            __riscv_vredsum_vs_i32m4_i32m1(products_xy, zero, vl));
        sum_yy += __riscv_vmv_x_s_i32m1_i32(
            __riscv_vredsum_vs_i32m4_i32m1(squares_y, zero, vl));
        x += static_cast<int>(vl);
      }
#else
      for (; x < row_elements; ++x) {
        window_row[x] = lerp<kLucasKanadeAlgFractionBits - 5>(
            prev_row0[x], prev_row0[x + channels], prev_row1[x],
            prev_row1[x + channels], coeff_tl, coeff_tr, coeff_bl, coeff_br);
        const int index = x * 2;
        const int next_channel = (x + channels) * 2;
        const int16_t scharr_x = lerp<kLucasKanadeAlgFractionBits>(
            scharr_row0[index], scharr_row0[next_channel], scharr_row1[index],
            scharr_row1[next_channel], coeff_tl, coeff_tr, coeff_bl, coeff_br);
        const int16_t scharr_y = lerp<kLucasKanadeAlgFractionBits>(
            scharr_row0[index + 1], scharr_row0[next_channel + 1],
            scharr_row1[index + 1], scharr_row1[next_channel + 1], coeff_tl,
            coeff_tr, coeff_bl, coeff_br);
        scharr_window_row[index] = scharr_x;
        scharr_window_row[index + 1] = scharr_y;
        sum_xx += static_cast<int32_t>(scharr_x) * scharr_x;
        sum_xy += static_cast<int32_t>(scharr_x) * scharr_y;
        sum_yy += static_cast<int32_t>(scharr_y) * scharr_y;
      }
#endif
    }
    sum_scharr_xx =
        static_cast<float>(sum_xx) * kLucasKanadeAlgFixedPointDescale;
    sum_scharr_xy =
        static_cast<float>(sum_xy) * kLucasKanadeAlgFixedPointDescale;
    sum_scharr_yy =
        static_cast<float>(sum_yy) * kLucasKanadeAlgFixedPointDescale;
  }

  static void accumulate_mismatch_vector(
      const uint8_t *next_data, ptrdiff_t next_stride, const int16_t *window,
      const int16_t *scharr_window, int channels, int window_corner_x,
      int window_corner_y, int window_width, int window_height,
      int16_t coeff_tl, int16_t coeff_tr, int16_t coeff_bl, int16_t coeff_br,
      float &sum_diff_scharr_x, float &sum_diff_scharr_y) {
    int64_t sum_x = 0;
    int64_t sum_y = 0;
    const int row_elements = window_width * channels;
    for (int y = 0; y < window_height; ++y) {
      const uint8_t *row0 = next_data + (y + window_corner_y) * next_stride +
                            static_cast<ptrdiff_t>(window_corner_x) * channels;
      const uint8_t *row1 = row0 + next_stride;
      const int16_t *window_row =
          window + static_cast<ptrdiff_t>(y) * row_elements;
      const int16_t *scharr_row =
          scharr_window + static_cast<ptrdiff_t>(y) * row_elements * 2;
      int x = 0;
#if KLEIDICV_ENABLE_RVV
      while (x < row_elements) {
        const size_t vl = __riscv_vsetvl_e8m1(row_elements - x);
        const vint16m2_t tl = __riscv_vreinterpret_v_u16m2_i16m2(
            __riscv_vzext_vf2_u16m2(__riscv_vle8_v_u8m1(row0 + x, vl), vl));
        const vint16m2_t tr =
            __riscv_vreinterpret_v_u16m2_i16m2(__riscv_vzext_vf2_u16m2(
                __riscv_vle8_v_u8m1(row0 + x + channels, vl), vl));
        const vint16m2_t bl = __riscv_vreinterpret_v_u16m2_i16m2(
            __riscv_vzext_vf2_u16m2(__riscv_vle8_v_u8m1(row1 + x, vl), vl));
        const vint16m2_t br =
            __riscv_vreinterpret_v_u16m2_i16m2(__riscv_vzext_vf2_u16m2(
                __riscv_vle8_v_u8m1(row1 + x + channels, vl), vl));
        vint32m4_t next_sum = __riscv_vwmul_vx_i32m4(tl, coeff_tl, vl);
        next_sum = __riscv_vwmacc_vx_i32m4(next_sum, coeff_tr, tr, vl);
        next_sum = __riscv_vwmacc_vx_i32m4(next_sum, coeff_bl, bl, vl);
        next_sum = __riscv_vwmacc_vx_i32m4(next_sum, coeff_br, br, vl);
        const vint16m2_t next = __riscv_vnclip_wx_i16m2(
            next_sum, kLucasKanadeAlgFractionBits - 5, 0, vl);
        const vint16m2_t diff = __riscv_vsub_vv_i16m2(
            next, __riscv_vle16_v_i16m2(window_row + x, vl), vl);
        const vint16m2x2_t scharr =
            __riscv_vlseg2e16_v_i16m2x2(scharr_row + x * 2, vl);
        const vint32m4_t products_x = __riscv_vwmul_vv_i32m4(
            diff, __riscv_vget_v_i16m2x2_i16m2(scharr, 0), vl);
        const vint32m4_t products_y = __riscv_vwmul_vv_i32m4(
            diff, __riscv_vget_v_i16m2x2_i16m2(scharr, 1), vl);
        const vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, 1);
        sum_x += __riscv_vmv_x_s_i32m1_i32(
            __riscv_vredsum_vs_i32m4_i32m1(products_x, zero, vl));
        sum_y += __riscv_vmv_x_s_i32m1_i32(
            __riscv_vredsum_vs_i32m4_i32m1(products_y, zero, vl));
        x += static_cast<int>(vl);
      }
#else
      for (; x < row_elements; ++x) {
        const int16_t next = lerp<kLucasKanadeAlgFractionBits - 5>(
            row0[x], row0[x + channels], row1[x], row1[x + channels], coeff_tl,
            coeff_tr, coeff_bl, coeff_br);
        const int32_t diff = next - window_row[x];
        sum_x += diff * scharr_row[x * 2];
        sum_y += diff * scharr_row[x * 2 + 1];
      }
#endif
    }
    sum_diff_scharr_x =
        static_cast<float>(sum_x) * kLucasKanadeAlgFixedPointDescale;
    sum_diff_scharr_y =
        static_cast<float>(sum_y) * kLucasKanadeAlgFixedPointDescale;
  }
};

}  // namespace

kleidicv_error_t standalone_lucas_kanade_alg_u8(
    const uint8_t *prev_data, size_t prev_data_stride,
    const int16_t *prev_deriv_data, size_t prev_deriv_stride,
    const uint8_t *next_data, size_t next_data_stride, int width, int height,
    int channels, const float *prev_points, float *next_points,
    size_t point_count, uint8_t *status, float *err, int window_width,
    int window_height, int termination_count, double termination_epsilon,
    bool get_min_eigen_vals, float min_eigen_vals_threshold) {
  if (const kleidicv_error_t validation_error =
          validate_standalone_lucas_kanade_alg_u8_args(
              prev_data, prev_data_stride, prev_deriv_data, prev_deriv_stride,
              next_data, next_data_stride, width, height, channels, prev_points,
              next_points, point_count, window_width, window_height)) {
    return validation_error;
  }

  auto buffer_or_error =
      LucasKanadePatchBuffer<>::create(window_width, window_height, channels);
  if (!std::holds_alternative<LucasKanadePatchBuffer<>>(buffer_or_error)) {
    return std::get<kleidicv_error_t>(buffer_or_error);
  }
  auto &buffer = std::get<LucasKanadePatchBuffer<>>(buffer_or_error);
  return LucasKanadeLevelTracker<StandaloneLucasKanadeAlg>::compute(
      buffer.window(), buffer.deriv_window(), prev_data, prev_data_stride,
      prev_deriv_data, prev_deriv_stride, next_data, next_data_stride, width,
      height, channels, prev_points, next_points, point_count, status, err,
      window_width, window_height, termination_count, termination_epsilon,
      get_min_eigen_vals, min_eigen_vals_threshold);
}

}  // namespace kleidicv::rvv
