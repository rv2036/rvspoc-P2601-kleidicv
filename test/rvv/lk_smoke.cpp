// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: 2026 P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <cassert>
#include <cmath>
#include <cstdint>

#include "kleidicv/kleidicv.h"

int main() {
  constexpr int width = 9;
  constexpr int height = 9;
  uint8_t image[width * height]{};
  int16_t scharr[width * height * 2]{};
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      image[y * width + x] = static_cast<uint8_t>((x * y + x + y) & 255);
      scharr[(y * width + x) * 2] = static_cast<int16_t>(y * 8 + 1);
      scharr[(y * width + x) * 2 + 1] = static_cast<int16_t>(x * 8 + 1);
    }
  }

  const float previous_point[2] = {4.0F, 4.0F};
  float next_point[2] = {4.0F, 4.0F};
  uint8_t status = 1;
  float error = 0.0F;
  const kleidicv_error_t result = kleidicv_standalone_lucas_kanade_alg_u8(
      image, width, scharr, width * 2 * sizeof(int16_t), image, width,
      width, height, 1, previous_point, next_point, 1, &status, &error, 5, 5,
      5, 0.01, false, 0.0F);
  assert(result == KLEIDICV_OK);
  assert(status == 1);
  assert(std::abs(next_point[0] - previous_point[0]) < 0.01F);
  assert(std::abs(next_point[1] - previous_point[1]) < 0.01F);
  return 0;
}
