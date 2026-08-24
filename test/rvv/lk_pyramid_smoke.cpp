// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: 2026 P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <cassert>
#include <cmath>
#include <cstdint>

#include "kleidicv/kleidicv.h"

int main() {
  constexpr size_t width = 16;
  constexpr size_t height = 16;
  uint8_t image[width * height]{};
  for (size_t y = 0; y < height; ++y) {
    for (size_t x = 0; x < width; ++x) {
      image[y * width + x] = static_cast<uint8_t>((x * 13 + y * 7 +
                                                   x * y * 3) & 255);
    }
  }
  const float previous_point[2] = {8.0F, 8.0F};
  float next_point[2] = {8.0F, 8.0F};
  uint8_t status = 0;
  float error = -1.0F;
  const kleidicv_optflow_lk_context_t context = {
      5, 5, 0, 10, 0.01F, 0.0F, 0};
  assert(kleidicv_optical_flow_pyr_lk_u8(
             image, width, image, width, width, height, 1, previous_point,
             next_point, 1, &status, &error, context) == KLEIDICV_OK);
  assert(status == 1);
  assert(std::abs(next_point[0] - previous_point[0]) < 0.05F);
  assert(std::abs(next_point[1] - previous_point[1]) < 0.05F);
  return 0;
}
