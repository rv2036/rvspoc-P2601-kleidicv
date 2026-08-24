// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: 2026 P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <cassert>
#include <cstdint>

#include "kleidicv/kleidicv.h"

int main() {
  const uint8_t src[9] = {0, 1, 2, 3, 9, 4, 5, 6, 7};
  uint8_t dilated[9]{};
  const uint8_t constant = 0;
  assert(kleidicv_dilate_u8(src, 3, dilated, 3, 3, 3, 1, 3, 3, 1, 1,
                            KLEIDICV_BORDER_TYPE_REPLICATE, &constant, 1) ==
         KLEIDICV_OK);
  assert(dilated[4] == 9 && dilated[0] == 9 && dilated[8] == 9);

  uint8_t eroded[9]{};
  const uint8_t high_border = 255;
  assert(kleidicv_erode_u8(src, 3, eroded, 3, 3, 3, 1, 3, 3, 1, 1,
                           KLEIDICV_BORDER_TYPE_CONSTANT, &high_border, 1) ==
         KLEIDICV_OK);
  assert(eroded[4] == 0 && eroded[0] == 0 && eroded[8] == 4);

  uint8_t repeated[9]{};
  assert(kleidicv_dilate_u8(src, 3, repeated, 3, 3, 3, 1, 3, 3, 1, 1,
                            KLEIDICV_BORDER_TYPE_REPLICATE, &constant, 2) ==
         KLEIDICV_OK);
  assert(repeated[4] == 9);

  const uint8_t interleaved[24] = {
      0, 10, 1, 11, 2, 12, 3, 13,
      4, 14, 50, 15, 6, 60, 7, 17,
      8, 18, 9, 19, 10, 20, 11, 21,
  };
  uint8_t interleaved_dilated[24]{};
  assert(kleidicv_dilate_u8(
             interleaved, 8, interleaved_dilated, 8, 4, 3, 2, 3, 3, 1, 1,
             KLEIDICV_BORDER_TYPE_REPLICATE, &constant, 1) == KLEIDICV_OK);
  assert(interleaved_dilated[2 * 2 + 0] == 50 &&
         interleaved_dilated[2 * 2 + 1] == 60);
  assert(interleaved_dilated[0] == 50 && interleaved_dilated[1] == 15);

  uint8_t interleaved_eroded[24]{};
  assert(kleidicv_erode_u8(
             interleaved, 8, interleaved_eroded, 8, 4, 3, 2, 3, 3, 1, 1,
             KLEIDICV_BORDER_TYPE_REPLICATE, &constant, 1) == KLEIDICV_OK);
  assert(interleaved_eroded[2 * 1 + 0] == 0 &&
         interleaved_eroded[2 * 1 + 1] == 10);
  return 0;
}
