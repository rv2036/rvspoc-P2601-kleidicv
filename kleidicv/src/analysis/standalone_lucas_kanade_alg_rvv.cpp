// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: 2026 P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

#include "standalone_lucas_kanade_alg_common.h"

namespace kleidicv::rvv {

// RVV implementation of the Lucas-Kanade primitives consumed by
// LucasKanadeLevelTracker.  The two hot functions (bilinear sampling of the
// previous frame plus Scharr gradients with structure-tensor accumulation,
// and the mismatch-vector accumulation against the next frame) are
// vectorised with VLEN-adaptive RVV intrinsics; the Newton iteration itself
// is shared scalar code in LucasKanadeLevelTracker.
//
// The vectorised kernels process `window_width * channels` samples per row
// with a runtime vector length (vsetvl).  Bilinear interpolation follows the
// scalar fixed-point scheme:  int32 accumulator, round-half-up via
// (acc + (1 << (shift-1))) >> shift, matching the Neon/SVE2 vqrshrn
// semantics for the non-negative coefficients produced by get_lerp_params.
struct StandaloneLucasKanadeAlg {
 private:
#if defined(__riscv_vector)
  // Load `vl` u8 samples and widen to i16 (m1 path: u8mf2 -> u16m1).
  static vint16m1_t load_u8_widen_i16(const uint8_t *ptr, size_t vl) {
    const auto narrow = __riscv_vle8_v_u8mf2(ptr, vl);
    return __riscv_vreinterpret_v_u16m1_i16m1(
        __riscv_vzext_vf2_u16m1(narrow, vl));
  }

  // Deinterleave `n` interleaved i16 pairs [x0,y0,x1,y1,...] into separate
  // x and y vectors, and the inverse store.  GCC 13 lacks vlseg2e16/vsseg2e16,
  // and vrgather on k1 is not bit-exact for this shape (OpenCV conformity
  // LK 2/3ch regression).  When the pointer is 4-byte aligned the pair is
  // loaded as one u32 (little-endian: low 16 bits = x, high 16 bits = y) and
  // split with two narrow shifts; this is exact and fast.  k1 faults on
  // unaligned vector loads, so a strided vlse16/vsse16 fallback (stride of
  // 4 bytes selects every other i16, verified on k1) covers the 2-byte-only
  // aligned case; measured ~23% faster than the byte-indexed vluxei32
  // alternative on k1.
  static void load_deinterleave_i16(const int16_t *ptr, size_t n,
                                    vint16m1_t &x, vint16m1_t &y) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3U) == 0) {
      const auto pair = __riscv_vle32_v_u32m2(
          reinterpret_cast<const uint32_t *>(ptr), n);
      x = __riscv_vreinterpret_v_u16m1_i16m1(
          __riscv_vnsrl_wx_u16m1(pair, 0, n));
      y = __riscv_vreinterpret_v_u16m1_i16m1(
          __riscv_vnsrl_wx_u16m1(pair, 16, n));
      return;
    }
    x = __riscv_vlse16_v_i16m1(ptr, 4, n);
    y = __riscv_vlse16_v_i16m1(ptr + 1, 4, n);
  }

  static void store_interleave_i16(int16_t *ptr, vint16m1_t x, vint16m1_t y,
                                   size_t n) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3U) == 0) {
      const auto ux = __riscv_vreinterpret_v_i16m1_u16m1(x);
      const auto uy = __riscv_vreinterpret_v_i16m1_u16m1(y);
      const auto pair = __riscv_vor_vv_u32m2(
          __riscv_vzext_vf2_u32m2(ux, n),
          __riscv_vsll_vx_u32m2(__riscv_vzext_vf2_u32m2(uy, n), 16, n), n);
      __riscv_vse32_v_u32m2(reinterpret_cast<uint32_t *>(ptr), pair, n);
      return;
    }
    __riscv_vsse16_v_i16m1(ptr, 4, x, n);
    __riscv_vsse16_v_i16m1(ptr + 1, 4, y, n);
  }

  // Fixed-point bilinear interpolation of four i16 sources with four scalar
  // i16 coefficients: widen-multiply-accumulate into i32, round-half-up at
  // `shift` bits, narrow back to i16.  Uses saturating vnclip (Neon
  // vqrshrn semantics, default vxrm=0 round-half-up matches): vnsra would
  // wrap around when the i32 accumulator exceeds int16 range (large Scharr
  // gradients x 14-bit coefficients reach 2^31), which broke OpenCV
  // conformity LK 2ch/3ch (rel err ~1.5e-3 > 1e-3).
  static vint16m1_t lerp_i16(vint16m1_t tl, vint16m1_t tr, vint16m1_t bl,
                             vint16m1_t br, int16_t coeff_tl, int16_t coeff_tr,
                             int16_t coeff_bl, int16_t coeff_br, int shift,
                             size_t vl) {
    vint32m2_t acc = __riscv_vwmul_vx_i32m2(tl, coeff_tl, vl);
    acc = __riscv_vwmacc_vx_i32m2(acc, coeff_tr, tr, vl);
    acc = __riscv_vwmacc_vx_i32m2(acc, coeff_bl, bl, vl);
    acc = __riscv_vwmacc_vx_i32m2(acc, coeff_br, br, vl);
    // GCC 14 (__riscv_v_intrinsic >= 12000) added the vxrm rounding-mode
    // argument to vnclip*; GCC 13 only has the 3-operand form.  Pass
    // __RISCV_VXRM_RNU (round-to-nearest-up, vxrm=0) explicitly so both
    // toolchains produce the Neon vqrshrn semantics required by LK
    // conformity.
#if __riscv_v_intrinsic >= 12000
    return __riscv_vnclip_wx_i16m1(acc, shift, __RISCV_VXRM_RNU, vl);
#else
    return __riscv_vnclip_wx_i16m1(acc, shift, vl);
#endif
  }
#endif  // defined(__riscv_vector)

 public:
  static int16_t lerp(const uint8_t *top_left, const uint8_t *top_right,
                      const uint8_t *bottom_left,
                      const uint8_t *bottom_right, int16_t coeff_tl,
                      int16_t coeff_tr, int16_t coeff_bl, int16_t coeff_br,
                      int shift) {
    const int value = static_cast<int>(*top_left) * coeff_tl +
                      static_cast<int>(*top_right) * coeff_tr +
                      static_cast<int>(*bottom_left) * coeff_bl +
                      static_cast<int>(*bottom_right) * coeff_br;
    return static_cast<int16_t>((value + (1 << (shift - 1))) >> shift);
  }

  static int16_t lerp_s16(const int16_t *top_left,
                          const int16_t *top_right,
                          const int16_t *bottom_left,
                          const int16_t *bottom_right, int16_t coeff_tl,
                          int16_t coeff_tr, int16_t coeff_bl, int16_t coeff_br,
                          int shift) {
    const int value = static_cast<int>(*top_left) * coeff_tl +
                      static_cast<int>(*top_right) * coeff_tr +
                      static_cast<int>(*bottom_left) * coeff_bl +
                      static_cast<int>(*bottom_right) * coeff_br;
    return static_cast<int16_t>((value + (1 << (shift - 1))) >> shift);
  }

  static void sample_patch_and_gradients(
      int16_t *window, int16_t *scharr_window, const uint8_t *prev_data,
      ptrdiff_t prev_data_stride, const int16_t *scharr_data,
      ptrdiff_t scharr_stride_elements, int channels, int window_corner_x,
      int window_corner_y, int window_width, int window_height,
      int16_t coeff_tl, int16_t coeff_tr, int16_t coeff_bl, int16_t coeff_br,
      float &sum_scharr_xx, float &sum_scharr_xy,
      float &sum_scharr_yy) {
    sum_scharr_xx = 0.0F;
    sum_scharr_xy = 0.0F;
    sum_scharr_yy = 0.0F;
#if defined(__riscv_vector)
    const int window_width_times_channels = window_width * channels;
    // For tiny windows the vector setup (vsetvl, widen loads, deinterleave,
    // lerp chains) costs more than it saves: measured 0.61-0.81x on K1 for
    // window widths 7/9/11 vs the scalar path.  Fall back to the scalar
    // implementation below (bit-identical, r31-aligned) below 16 elements
    // per row; window 21+ keeps the RVV path.
    if (window_width_times_channels >= 16) {
      for (int y = 0; y < window_height; ++y) {
        const auto *prev_row0 =
            prev_data + (window_corner_y + y) * prev_data_stride +
            window_corner_x * channels;
        const auto *prev_row1 = prev_row0 + prev_data_stride;
        const auto *scharr_row0 =
            scharr_data + (window_corner_y + y) * scharr_stride_elements +
            window_corner_x * channels * 2;
        const auto *scharr_row1 = scharr_row0 + scharr_stride_elements;
        int16_t *window_row = window + y * window_width_times_channels;
        int16_t *scharr_window_row =
            scharr_window + y * window_width_times_channels * 2;

        size_t x = 0;
        while (x < static_cast<size_t>(window_width_times_channels)) {
          const size_t vl =
              __riscv_vsetvl_e16m1(window_width_times_channels - x);
        // The deinterleave/interleave helpers process 2*n i16 values per
        // step (n interleaved pairs) in a single i16m1 register, so at most
        // VLMAX/2 elements per step; an odd remainder is handled by the
        // scalar tail below.
        const size_t n = vl / 2;
        if (n < 1) {
          break;
        }

        const auto prev_tl = load_u8_widen_i16(prev_row0 + x, n);
        const auto prev_tr =
            load_u8_widen_i16(prev_row0 + x + channels, n);
        const auto prev_bl = load_u8_widen_i16(prev_row1 + x, n);
        const auto prev_br =
            load_u8_widen_i16(prev_row1 + x + channels, n);
        const auto prev = lerp_i16(prev_tl, prev_tr, prev_bl, prev_br,
                                   coeff_tl, coeff_tr, coeff_bl, coeff_br,
                                   kLucasKanadeAlgFractionBits - 5, n);
        __riscv_vse16_v_i16m1(window_row + x, prev, n);

        vint16m1_t s_tl_x, s_tl_y, s_tr_x, s_tr_y, s_bl_x, s_bl_y, s_br_x,
            s_br_y;
        load_deinterleave_i16(scharr_row0 + x * 2, n, s_tl_x, s_tl_y);
        load_deinterleave_i16(scharr_row0 + (x + channels) * 2, n,
                              s_tr_x, s_tr_y);
        load_deinterleave_i16(scharr_row1 + x * 2, n, s_bl_x, s_bl_y);
        load_deinterleave_i16(scharr_row1 + (x + channels) * 2, n,
                              s_br_x, s_br_y);

        const auto scharr_x =
            lerp_i16(s_tl_x, s_tr_x, s_bl_x, s_br_x, coeff_tl, coeff_tr,
                     coeff_bl, coeff_br, kLucasKanadeAlgFractionBits, n);
        const auto scharr_y =
            lerp_i16(s_tl_y, s_tr_y, s_bl_y, s_br_y, coeff_tl, coeff_tr,
                     coeff_bl, coeff_br, kLucasKanadeAlgFractionBits, n);
        store_interleave_i16(scharr_window_row + x * 2, scharr_x, scharr_y,
                             n);
          x += n;
        }

        for (; x < static_cast<size_t>(window_width_times_channels); ++x) {
          const int16_t prev = lerp(
              prev_row0 + x, prev_row0 + x + channels, prev_row1 + x,
              prev_row1 + x + channels, coeff_tl, coeff_tr, coeff_bl,
              coeff_br, kLucasKanadeAlgFractionBits - 5);
          window_row[x] = prev;

          const int16_t *scharr_tl = scharr_row0 + x * 2;
          const int16_t *scharr_tr = scharr_tl + channels * 2;
          const int16_t *scharr_bl = scharr_row1 + x * 2;
          const int16_t *scharr_br = scharr_bl + channels * 2;
          const int16_t scharr_x = lerp_s16(
              scharr_tl, scharr_tr, scharr_bl, scharr_br, coeff_tl, coeff_tr,
              coeff_bl, coeff_br, kLucasKanadeAlgFractionBits);
          const int16_t scharr_y = lerp_s16(
              scharr_tl + 1, scharr_tr + 1, scharr_bl + 1, scharr_br + 1,
              coeff_tl, coeff_tr, coeff_bl, coeff_br,
              kLucasKanadeAlgFractionBits);
          int16_t *gradient = scharr_window_row + x * 2;
          gradient[0] = scharr_x;
          gradient[1] = scharr_y;
        }
      }
      // The structure tensor must match the scalar reference bit-for-bit:
      // OpenCV's RV64 LK accumulates each (int16 gradient)^2 product into a
      // float running sum in row-major order, and float addition is not
      // associative, so a vectorised int32 accumulation (even though exact
      // and overflow-free here) rounds differently once the running sum
      // exceeds 2^24 and breaks OpenCV conformity LK 2ch/3ch (rel err up to
      // ~6e-5).  Accumulate in the same order with the same expression as
      // the scalar fallback below, reading back the freshly written window
      // (L1-resident); the products are small enough that only the add order
      // matters.
      for (int y = 0; y < window_height; ++y) {
        const int16_t *gradient = scharr_window +
                                  static_cast<ptrdiff_t>(y) *
                                      window_width_times_channels * 2;
        for (int x = 0; x < window_width_times_channels; ++x, gradient += 2) {
          const int16_t gradient_x = gradient[0];
          const int16_t gradient_y = gradient[1];
          sum_scharr_xx += static_cast<float>(gradient_x) * gradient_x;
          sum_scharr_xy += static_cast<float>(gradient_x) * gradient_y;
          sum_scharr_yy += static_cast<float>(gradient_y) * gradient_y;
        }
      }
      sum_scharr_xx *= kLucasKanadeAlgFixedPointDescale;
      sum_scharr_xy *= kLucasKanadeAlgFixedPointDescale;
      sum_scharr_yy *= kLucasKanadeAlgFixedPointDescale;
      return;
    }
#endif
    for (int y = 0; y < window_height; ++y) {
      const auto *prev_row0 =
          prev_data + (window_corner_y + y) * prev_data_stride +
          window_corner_x * channels;
      const auto *prev_row1 = prev_row0 + prev_data_stride;
      const auto *scharr_row0 =
          scharr_data + (window_corner_y + y) * scharr_stride_elements +
          window_corner_x * channels * 2;
      const auto *scharr_row1 = scharr_row0 + scharr_stride_elements;
      for (int x = 0; x < window_width * channels; ++x) {
        const int16_t prev = lerp(
            prev_row0 + x, prev_row0 + x + channels, prev_row1 + x,
            prev_row1 + x + channels, coeff_tl, coeff_tr, coeff_bl, coeff_br,
            kLucasKanadeAlgFractionBits - 5);
        window[(y * window_width * channels) + x] = prev;

        const int16_t *scharr_tl = scharr_row0 + x * 2;
        const int16_t *scharr_tr = scharr_tl + channels * 2;
        const int16_t *scharr_bl = scharr_row1 + x * 2;
        const int16_t *scharr_br = scharr_bl + channels * 2;
        const int16_t scharr_x = lerp_s16(
            scharr_tl, scharr_tr, scharr_bl, scharr_br, coeff_tl, coeff_tr,
            coeff_bl, coeff_br, kLucasKanadeAlgFractionBits);
        const int16_t scharr_y = lerp_s16(
            scharr_tl + 1, scharr_tr + 1, scharr_bl + 1, scharr_br + 1,
            coeff_tl, coeff_tr, coeff_bl, coeff_br,
            kLucasKanadeAlgFractionBits);
        int16_t *gradient = scharr_window +
                            (y * window_width * channels + x) * 2;
        gradient[0] = scharr_x;
        gradient[1] = scharr_y;
        sum_scharr_xx += static_cast<float>(scharr_x) * scharr_x;
        sum_scharr_xy += static_cast<float>(scharr_x) * scharr_y;
        sum_scharr_yy += static_cast<float>(scharr_y) * scharr_y;
      }
    }
    sum_scharr_xx *= kLucasKanadeAlgFixedPointDescale;
    sum_scharr_xy *= kLucasKanadeAlgFixedPointDescale;
    sum_scharr_yy *= kLucasKanadeAlgFixedPointDescale;
  }

  static void accumulate_mismatch_vector(
      const uint8_t *next_data, ptrdiff_t next_stride, const int16_t *window,
      const int16_t *scharr_window, int channels, int window_corner_x,
      int window_corner_y, int window_width, int window_height,
      int16_t coeff_tl, int16_t coeff_tr, int16_t coeff_bl, int16_t coeff_br,
      float &sum_diff_scharr_x, float &sum_diff_scharr_y) {
    sum_diff_scharr_x = 0.0F;
    sum_diff_scharr_y = 0.0F;
#if defined(__riscv_vector)
    const int window_width_times_channels = window_width * channels;
    // Same tiny-window policy as sample_patch_and_gradients: below 16
    // elements per row the vector path (vsetvl, widen loads, deinterleave,
    // vwmacc) is slower than the scalar reference on K1 (measured 0.61-0.81x
    // for windows 7/9/11), so use the bit-identical scalar accumulation.
    if (window_width_times_channels >= 16) {
      const size_t vlmax32 = __riscv_vsetvlmax_e32m2();
      vint32m2_t sum_diff_scharr_x_v = __riscv_vmv_v_x_i32m2(0, vlmax32);
      vint32m2_t sum_diff_scharr_y_v = __riscv_vmv_v_x_i32m2(0, vlmax32);

      for (int y = 0; y < window_height; ++y) {
        const auto *next_row0 =
            next_data + (window_corner_y + y) * next_stride +
            window_corner_x * channels;
        const auto *next_row1 = next_row0 + next_stride;
        const int16_t *window_row = window + y * window_width_times_channels;
        const int16_t *scharr_window_row =
            scharr_window + y * window_width_times_channels * 2;

        size_t x = 0;
        while (x < static_cast<size_t>(window_width_times_channels)) {
          const size_t vl =
              __riscv_vsetvl_e16m1(window_width_times_channels - x);
          const size_t n = vl / 2;
          if (n < 1) {
            break;
          }

          const auto next_tl = load_u8_widen_i16(next_row0 + x, n);
          const auto next_tr =
              load_u8_widen_i16(next_row0 + x + channels, n);
          const auto next_bl = load_u8_widen_i16(next_row1 + x, n);
          const auto next_br =
              load_u8_widen_i16(next_row1 + x + channels, n);
          const auto next_v = lerp_i16(next_tl, next_tr, next_bl, next_br,
                                       coeff_tl, coeff_tr, coeff_bl, coeff_br,
                                       kLucasKanadeAlgFractionBits - 5, n);

          const auto win_v = __riscv_vle16_v_i16m1(window_row + x, n);
          const auto diff_v = __riscv_vsub_vv_i16m1(next_v, win_v, n);

          vint16m1_t sx, sy;
          load_deinterleave_i16(scharr_window_row + x * 2, n, sx, sy);
          sum_diff_scharr_x_v =
              __riscv_vwmacc_vv_i32m2(sum_diff_scharr_x_v, sx, diff_v, n);
          sum_diff_scharr_y_v =
              __riscv_vwmacc_vv_i32m2(sum_diff_scharr_y_v, sy, diff_v, n);
          x += n;
        }

        for (; x < static_cast<size_t>(window_width_times_channels); ++x) {
          const int16_t next = lerp(
              next_row0 + x, next_row0 + x + channels, next_row1 + x,
              next_row1 + x + channels, coeff_tl, coeff_tr, coeff_bl,
              coeff_br, kLucasKanadeAlgFractionBits - 5);
          const int diff = next - window_row[x];
          const int16_t *gradient = scharr_window_row + x * 2;
          sum_diff_scharr_x += static_cast<float>(diff) * gradient[0];
          sum_diff_scharr_y += static_cast<float>(diff) * gradient[1];
        }
      }
      const size_t vlmax2 = __riscv_vsetvlmax_e32m2();
      const size_t vlmax1 = __riscv_vsetvlmax_e32m1();
      const vint32m1_t zero32 = __riscv_vmv_v_x_i32m1(0, vlmax1);
      sum_diff_scharr_x += static_cast<float>(__riscv_vmv_x_s_i32m1_i32(
          __riscv_vredsum_vs_i32m2_i32m1(sum_diff_scharr_x_v, zero32,
                                         vlmax2)));
      sum_diff_scharr_y += static_cast<float>(__riscv_vmv_x_s_i32m1_i32(
          __riscv_vredsum_vs_i32m2_i32m1(sum_diff_scharr_y_v, zero32,
                                         vlmax2)));
      sum_diff_scharr_x *= kLucasKanadeAlgFixedPointDescale;
      sum_diff_scharr_y *= kLucasKanadeAlgFixedPointDescale;
      return;
    }
#endif
    for (int y = 0; y < window_height; ++y) {
      const auto *next_row0 =
          next_data + (window_corner_y + y) * next_stride +
          window_corner_x * channels;
      const auto *next_row1 = next_row0 + next_stride;
      for (int x = 0; x < window_width * channels; ++x) {
        const int16_t next = lerp(
            next_row0 + x, next_row0 + x + channels, next_row1 + x,
            next_row1 + x + channels, coeff_tl, coeff_tr, coeff_bl, coeff_br,
            kLucasKanadeAlgFractionBits - 5);
        const int diff = next - window[y * window_width * channels + x];
        const int16_t *gradient =
            scharr_window + (y * window_width * channels + x) * 2;
        sum_diff_scharr_x += static_cast<float>(diff) * gradient[0];
        sum_diff_scharr_y += static_cast<float>(diff) * gradient[1];
      }
    }
    sum_diff_scharr_x *= kLucasKanadeAlgFixedPointDescale;
    sum_diff_scharr_y *= kLucasKanadeAlgFixedPointDescale;
  }
};

kleidicv_error_t standalone_lucas_kanade_alg_u8(
    const uint8_t *prev_data, size_t prev_data_stride,
    const int16_t *prev_deriv_data, size_t prev_deriv_stride,
    const uint8_t *next_data, size_t next_data_stride, int width, int height,
    int channels, const float *prev_points, float *next_points,
    size_t point_count, uint8_t *status, float *err, int window_width,
    int window_height, int termination_count, double termination_epsilon,
    bool get_min_eigen_vals, float min_eigen_vals_threshold) {
  if (kleidicv_error_t validation_error =
          validate_standalone_lucas_kanade_alg_u8_args(
              prev_data, prev_data_stride, prev_deriv_data, prev_deriv_stride,
              next_data, next_data_stride, width, height, channels,
              prev_points, next_points, point_count, window_width,
              window_height)) {
    return validation_error;
  }
  auto window_buffer_or_error =
      LucasKanadePatchBuffer<>::create(window_width, window_height, channels);
  if (!std::holds_alternative<LucasKanadePatchBuffer<>>(
          window_buffer_or_error)) {
    return std::get<kleidicv_error_t>(window_buffer_or_error);
  }
  auto &window_buffer = std::get<LucasKanadePatchBuffer<>>(window_buffer_or_error);
  return LucasKanadeLevelTracker<StandaloneLucasKanadeAlg>::compute(
      window_buffer.window(), window_buffer.deriv_window(), prev_data,
      prev_data_stride, prev_deriv_data, prev_deriv_stride, next_data,
      next_data_stride, width, height, channels, prev_points, next_points,
      point_count, status, err, window_width, window_height, termination_count,
      termination_epsilon, get_min_eigen_vals, min_eigen_vals_threshold);
}

}  // namespace kleidicv::rvv
