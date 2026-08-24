// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: 2026 P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "kleidicv/kleidicv.h"

int main() {
  uint8_t src_a[66]{};
  uint8_t src_b[66]{};
  uint8_t dst[66]{};
  for (size_t i = 0; i != 33; ++i) {
    src_a[i] = 250;
    src_b[i] = 10;
    src_a[33 + i] = 1;
    src_b[33 + i] = 2;
  }

  assert(kleidicv_saturating_add_u8(src_a, 33, src_b, 33, dst, 33, 33, 2) ==
         KLEIDICV_OK);
  for (size_t i = 0; i != 33; ++i) {
    assert(dst[i] == 255);
    assert(dst[33 + i] == 3);
  }

  int8_t signed_a[4] = {120, -120, 1, -1};
  int8_t signed_b[4] = {20, -20, -2, 2};
  int8_t signed_dst[4]{};
  assert(kleidicv_saturating_add_s8(signed_a, sizeof(signed_a), signed_b,
                                    sizeof(signed_b), signed_dst,
                                    sizeof(signed_dst), 4, 1) == KLEIDICV_OK);
  assert(signed_dst[0] == 127);
  assert(signed_dst[1] == -128);
  assert(signed_dst[2] == -1);
  assert(signed_dst[3] == 1);

  return 0;
}
