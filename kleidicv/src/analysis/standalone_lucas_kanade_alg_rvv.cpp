// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include "kleidicv/analysis/standalone_lucas_kanade_alg.h"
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

      for (int x = 0; x < row_elements; ++x) {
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
      for (int x = 0; x < row_elements; ++x) {
        const int16_t next = lerp<kLucasKanadeAlgFractionBits - 5>(
            row0[x], row0[x + channels], row1[x], row1[x + channels], coeff_tl,
            coeff_tr, coeff_bl, coeff_br);
        const int32_t diff = next - window_row[x];
        sum_x += diff * scharr_row[x * 2];
        sum_y += diff * scharr_row[x * 2 + 1];
      }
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
