// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: 2026 P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <cassert>
#include <cstdint>

#include "kleidicv/kleidicv.h"

int main() {
  const uint8_t src[9] = {0, 1, 2, 0, 1, 2, 0, 1, 2};

  uint8_t median[9]{};
  assert(kleidicv_median_blur_u8(src, 3, median, 3, 3, 3, 1, 3, 3,
                                 KLEIDICV_BORDER_TYPE_REPLICATE) ==
         KLEIDICV_OK);
  assert(median[4] == 1);

  int16_t sobel_x[9]{};
  int16_t sobel_y[9]{};
  assert(kleidicv_sobel_3x3_horizontal_s16_u8(src, 3, sobel_x, 3 * 2, 3, 3,
                                               1) == KLEIDICV_OK);
  assert(kleidicv_sobel_3x3_vertical_s16_u8(src, 3, sobel_y, 3 * 2, 3, 3,
                                             1) == KLEIDICV_OK);
  assert(sobel_x[1] == 8 && sobel_y[1] == 0);

  const uint8_t interleaved_sobel[18] = {
      0, 5, 1, 5, 2, 5,
      0, 5, 1, 5, 2, 5,
      0, 5, 1, 5, 2, 5,
  };
  int16_t interleaved_sobel_x[18]{};
  int16_t interleaved_sobel_y[18]{};
  assert(kleidicv_sobel_3x3_horizontal_s16_u8(
             interleaved_sobel, 6, interleaved_sobel_x, 12, 3, 3, 2) ==
         KLEIDICV_OK);
  assert(kleidicv_sobel_3x3_vertical_s16_u8(
             interleaved_sobel, 6, interleaved_sobel_y, 12, 3, 3, 2) ==
         KLEIDICV_OK);
  assert(interleaved_sobel_x[2] == 8 && interleaved_sobel_x[3] == 0 &&
         interleaved_sobel_y[2] == 0 && interleaved_sobel_y[3] == 0);

  int16_t scharr[4]{};
  assert(kleidicv_scharr_interleaved_s16_u8(src, 3, 3, 3, 1, scharr, 4) ==
         KLEIDICV_OK);
  assert(scharr[0] == 32 && scharr[1] == 0);

  int16_t interleaved_scharr[4]{};
  assert(kleidicv_scharr_interleaved_s16_u8(
             interleaved_sobel, 6, 3, 3, 2, interleaved_scharr, 8) ==
         KLEIDICV_OK);
  assert(interleaved_scharr[0] == 32 && interleaved_scharr[1] == 0 &&
         interleaved_scharr[2] == 0 && interleaved_scharr[3] == 0);

  const uint8_t flat[25] = {10, 10, 10, 10, 10, 10, 10, 10, 10,
                            10, 10, 10, 10, 10, 10, 10, 10, 10,
                            10, 10, 10, 10, 10, 10, 10};
  uint8_t gaussian[25]{};
  assert(kleidicv_gaussian_blur_u8(flat, 5, gaussian, 5, 5, 5, 1, 3, 3,
                                   0.0F, 0.0F,
                                   KLEIDICV_BORDER_TYPE_REPLICATE) ==
         KLEIDICV_OK);
  assert(gaussian[12] == 10);

  const uint8_t identity_kernel[5] = {0, 0, 1, 0, 0};
  uint8_t separable[25]{};
  assert(kleidicv_separable_filter_2d_u8(
             flat, 5, separable, 5, 5, 5, 1, identity_kernel, 5,
             identity_kernel, 5, KLEIDICV_BORDER_TYPE_REPLICATE) ==
         KLEIDICV_OK);
  assert(separable[12] == 10);

  uint8_t downsampled[9]{};
  assert(kleidicv_blur_and_downsample_u8(
             flat, 5, 5, 5, downsampled, 3, 1,
             KLEIDICV_BORDER_TYPE_REPLICATE) == KLEIDICV_OK);
  assert(downsampled[0] == 10 && downsampled[8] == 10);
  return 0;
}
