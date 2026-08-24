// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: 2026 P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "kleidicv/kleidicv.h"

extern "C" kleidicv_error_t (*kleidicv_resize_to_quarter_u8)(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    uint8_t *dst, size_t dst_stride);

int main() {
  uint8_t src_u8[4] = {0, 10, 20, 30};
  uint8_t dst_u8[16]{};
  assert(kleidicv_resize_linear_u8(src_u8, 2, 2, 2, dst_u8, 4, 4, 4, 1) ==
         KLEIDICV_OK);
  assert(dst_u8[0] == 0 && dst_u8[3] == 10 && dst_u8[12] == 20 &&
         dst_u8[15] == 30);

  const uint8_t src_u8_tail[24] = {
      0,  10, 20, 30, 40, 50, 60, 70, 80,  0, 0, 0,
      100, 110, 120, 130, 140, 150, 160, 170, 180, 0, 0, 0};
  uint8_t dst_u8_tail[96]{};
  assert(kleidicv_resize_linear_u8(src_u8_tail, 12, 9, 2, dst_u8_tail, 24,
                                   18, 4, 1) == KLEIDICV_OK);
  assert(dst_u8_tail[17] == 80 && dst_u8_tail[24] == 25 &&
         dst_u8_tail[24 + 16] == 103 && dst_u8_tail[24 + 17] == 105 &&
         dst_u8_tail[48 + 16] == 153 && dst_u8_tail[48 + 17] == 155 &&
         dst_u8_tail[72 + 17] == 180);

  const uint8_t quarter_src[16] = {0, 1, 2, 3, 4, 5, 6, 7,
                                   8, 9, 10, 11, 12, 13, 14, 15};
  uint8_t quarter_dst[4]{};
  assert(kleidicv_resize_to_quarter_u8(quarter_src, 4, 4, 4, quarter_dst,
                                       2) == KLEIDICV_OK);
  assert(quarter_dst[0] == 3 && quarter_dst[1] == 5 && quarter_dst[2] == 11 &&
         quarter_dst[3] == 13);

  float src_f32[4] = {0.0F, 10.0F, 20.0F, 30.0F};
  float dst_f32[16]{};
  assert(kleidicv_resize_linear_f32(src_f32, sizeof(float) * 2, 2, 2,
                                    dst_f32, sizeof(float) * 4, 4, 4, 1) ==
         KLEIDICV_OK);
  assert(dst_f32[0] == 0.0F && dst_f32[3] == 10.0F &&
         dst_f32[12] == 20.0F && dst_f32[15] == 30.0F);

  return 0;
}
