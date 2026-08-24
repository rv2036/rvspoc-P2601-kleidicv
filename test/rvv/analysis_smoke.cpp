// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: 2026 P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "kleidicv/kleidicv.h"

int main() {
  uint8_t src[10] = {4, 1, 9, 0, 0, 9, 2, 7, 0, 0};
  uint8_t minimum = 0;
  uint8_t maximum = 0;
  assert(kleidicv_min_max_u8(src, 5, 3, 2, &minimum, &maximum) ==
         KLEIDICV_OK);
  assert(minimum == 1 && maximum == 9);

  int16_t signed_src[6] = {-10, 4, 9, 2, -7, 8};
  int16_t signed_minimum = 0;
  int16_t signed_maximum = 0;
  assert(kleidicv_min_max_s16(signed_src, sizeof(int16_t) * 3, 3, 2,
                              &signed_minimum, &signed_maximum) == KLEIDICV_OK);
  assert(signed_minimum == -10 && signed_maximum == 9);

  uint16_t unsigned_src[6] = {1000, 4, 900, 2, 700, 800};
  uint16_t unsigned_minimum = 0;
  uint16_t unsigned_maximum = 0;
  assert(kleidicv_min_max_u16(unsigned_src, sizeof(uint16_t) * 3, 3, 2,
                              &unsigned_minimum, &unsigned_maximum) ==
         KLEIDICV_OK);
  assert(unsigned_minimum == 2 && unsigned_maximum == 1000);

  size_t min_offset = 0;
  size_t max_offset = 0;
  assert(kleidicv_min_max_loc_u8(src, 5, 3, 2, &min_offset, &max_offset) ==
         KLEIDICV_OK);
  assert(min_offset == 1 && max_offset == 2);

  uint8_t loc_wide[17] = {9, 4, 7, 4, 8, 2, 6, 1, 5,
                          3, 1, 9, 0, 8, 6, 7, 5};
  size_t wide_min_offset = 0;
  size_t wide_max_offset = 0;
  assert(kleidicv_min_max_loc_u8(
             loc_wide, sizeof(loc_wide), 17, 1, &wide_min_offset,
             &wide_max_offset) == KLEIDICV_OK);
  assert(wide_min_offset == 12 && wide_max_offset == 0);

  size_t count = 0;
  assert(kleidicv_count_nonzeros_u8(src, 5, 3, 2, &count) == KLEIDICV_OK);
  assert(count == 6);

  float float_src[4] = {1.0F, 2.5F, -1.5F, 4.0F};
  float sum = 0.0F;
  assert(kleidicv_sum_f32(float_src, sizeof(float_src), 4, 1, &sum) ==
         KLEIDICV_OK);
  assert(sum == 6.0F);

  float wide_sum_src[17]{};
  for (size_t i = 0; i != 17; ++i) {
    wide_sum_src[i] = static_cast<float>(static_cast<int>(i) - 8) * 0.25F;
  }
  float wide_sum = 0.0F;
  assert(kleidicv_sum_f32(wide_sum_src, sizeof(wide_sum_src), 17, 1,
                          &wide_sum) == KLEIDICV_OK);
  assert(wide_sum == 0.0F);

  return 0;
}
