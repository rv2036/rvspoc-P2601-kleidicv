// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: 2026 P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "kleidicv/kleidicv.h"

int main() {
  uint8_t matrix[6] = {1, 2, 3, 4, 5, 6};
  uint8_t transposed[6]{};
  assert(kleidicv_transpose(matrix, 3, transposed, 2, 3, 2, 1) ==
         KLEIDICV_OK);
  assert(transposed[0] == 1 && transposed[1] == 4 && transposed[2] == 2 &&
         transposed[3] == 5 && transposed[4] == 3 && transposed[5] == 6);

  uint16_t matrix16[6] = {10, 20, 30, 40, 50, 60};
  uint16_t transposed16[6]{};
  assert(kleidicv_transpose(matrix16, sizeof(uint16_t) * 3, transposed16,
                           sizeof(uint16_t) * 2, 3, 2, sizeof(uint16_t)) ==
         KLEIDICV_OK);
  assert(transposed16[0] == 10 && transposed16[1] == 40 &&
         transposed16[2] == 20 && transposed16[3] == 50 &&
         transposed16[4] == 30 && transposed16[5] == 60);

  uint32_t matrix32[6] = {100, 200, 300, 400, 500, 600};
  uint32_t transposed32[6]{};
  assert(kleidicv_transpose(matrix32, sizeof(uint32_t) * 3, transposed32,
                           sizeof(uint32_t) * 2, 3, 2, sizeof(uint32_t)) ==
         KLEIDICV_OK);
  assert(transposed32[0] == 100 && transposed32[1] == 400 &&
         transposed32[2] == 200 && transposed32[3] == 500 &&
         transposed32[4] == 300 && transposed32[5] == 600);

  uint64_t matrix64[6] = {1000, 2000, 3000, 4000, 5000, 6000};
  uint64_t transposed64[6]{};
  assert(kleidicv_transpose(matrix64, sizeof(uint64_t) * 3, transposed64,
                           sizeof(uint64_t) * 2, 3, 2, sizeof(uint64_t)) ==
         KLEIDICV_OK);
  assert(transposed64[0] == 1000 && transposed64[1] == 4000 &&
         transposed64[2] == 2000 && transposed64[3] == 5000 &&
         transposed64[4] == 3000 && transposed64[5] == 6000);

  uint8_t rotated[6]{};
  assert(kleidicv_rotate(matrix, 3, 3, 2, rotated, 2, 90, 1) == KLEIDICV_OK);
  assert(rotated[0] == 4 && rotated[1] == 1 && rotated[2] == 5 &&
         rotated[3] == 2 && rotated[4] == 6 && rotated[5] == 3);

  uint16_t rotated16[6]{};
  assert(kleidicv_rotate(matrix16, sizeof(uint16_t) * 3, 3, 2, rotated16,
                         sizeof(uint16_t) * 2, 90, sizeof(uint16_t)) ==
         KLEIDICV_OK);
  assert(rotated16[0] == 40 && rotated16[1] == 10 && rotated16[2] == 50 &&
         rotated16[3] == 20 && rotated16[4] == 60 && rotated16[5] == 30);

  uint32_t rotated32[6]{};
  assert(kleidicv_rotate(matrix32, sizeof(uint32_t) * 3, 3, 2, rotated32,
                         sizeof(uint32_t) * 2, 90, sizeof(uint32_t)) ==
         KLEIDICV_OK);
  assert(rotated32[0] == 400 && rotated32[1] == 100 &&
         rotated32[2] == 500 && rotated32[3] == 200 &&
         rotated32[4] == 600 && rotated32[5] == 300);

  uint64_t rotated64[6]{};
  assert(kleidicv_rotate(matrix64, sizeof(uint64_t) * 3, 3, 2, rotated64,
                         sizeof(uint64_t) * 2, 90, sizeof(uint64_t)) ==
         KLEIDICV_OK);
  assert(rotated64[0] == 4000 && rotated64[1] == 1000 &&
         rotated64[2] == 5000 && rotated64[3] == 2000 &&
         rotated64[4] == 6000 && rotated64[5] == 3000);

  uint8_t source[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  uint8_t remapped[8]{};
  int16_t mapxy[16]{};
  for (size_t x = 0; x != 8; ++x) {
    mapxy[2 * x] = static_cast<int16_t>(x);
    mapxy[2 * x + 1] = 0;
  }
  uint8_t border = 99;
  assert(kleidicv_remap_s16_u8(source, 8, 8, 1, remapped, 8, 8, 1, 1,
                               mapxy, sizeof(mapxy),
                               KLEIDICV_BORDER_TYPE_REPLICATE,
                               &border) == KLEIDICV_OK);
  for (size_t x = 0; x != 8; ++x) {
    assert(remapped[x] == source[x]);
  }

  uint8_t source_wide[17]{};
  int16_t mapxy_wide[34]{};
  uint8_t remapped_wide[17]{};
  for (size_t x = 0; x != 17; ++x) {
    source_wide[x] = static_cast<uint8_t>(x * 7);
    mapxy_wide[2 * x] = static_cast<int16_t>(x);
    mapxy_wide[2 * x + 1] = 0;
  }
  assert(kleidicv_remap_s16_u8(
             source_wide, sizeof(source_wide), 17, 1, remapped_wide,
             sizeof(remapped_wide), 17, 1, 1, mapxy_wide, sizeof(mapxy_wide),
             KLEIDICV_BORDER_TYPE_REPLICATE, &border) == KLEIDICV_OK);
  for (size_t x = 0; x != 17; ++x) {
    assert(remapped_wide[x] == source_wide[x]);
  }

  float mapx[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  float mapy[8]{};
  assert(kleidicv_remap_f32_u8(
             source, 8, 8, 1, remapped, 8, 8, 1, 1, mapx, sizeof(mapx),
             mapy, sizeof(mapy), KLEIDICV_INTERPOLATION_NEAREST,
             KLEIDICV_BORDER_TYPE_REPLICATE, &border) == KLEIDICV_OK);
  for (size_t x = 0; x != 8; ++x) {
    assert(remapped[x] == source[x]);
  }

  const float mapx_linear8[8] = {0.5F, -0.25F, 1.5F, 3.0F,
                                 4.0F, 5.0F, 6.0F, 7.0F};
  const float mapy_linear8[8]{};
  assert(kleidicv_remap_f32_u8(
             source, sizeof(source), 8, 1, remapped, sizeof(remapped), 8, 1,
             1, mapx_linear8, sizeof(mapx_linear8), mapy_linear8,
             sizeof(mapy_linear8), KLEIDICV_INTERPOLATION_LINEAR,
             KLEIDICV_BORDER_TYPE_REPLICATE, &border) == KLEIDICV_OK);
  const uint8_t expected_linear8[8] = {1, 0, 2, 3, 4, 5, 6, 7};
  for (size_t x = 0; x != 8; ++x) {
    assert(remapped[x] == expected_linear8[x]);
  }

  uint16_t source16[8] = {100, 200, 300, 400, 500, 600, 700, 800};
  uint16_t remapped16[8]{};
  const float mapx16[8] = {-1.0f, 0.49f, 1.51f, 3.0f,
                           4.49f, 6.51f, 8.0f, 100.0f};
  const float mapy16[8]{};
  uint16_t border16 = 999;
  assert(kleidicv_remap_f32_u16(
             source16, sizeof(source16), 8, 1, remapped16, sizeof(remapped16),
             8, 1, 1, mapx16, sizeof(mapx16), mapy16, sizeof(mapy16),
             KLEIDICV_INTERPOLATION_NEAREST,
             KLEIDICV_BORDER_TYPE_REPLICATE, &border16) == KLEIDICV_OK);
  const uint16_t expected16[8] = {100, 100, 300, 400,
                                  500, 800, 800, 800};
  for (size_t x = 0; x != 8; ++x) {
    assert(remapped16[x] == expected16[x]);
  }

  uint16_t remapped_fixed16[8]{};
  int16_t mapxy_fixed16[16]{};
  uint16_t mapfrac_fixed16[8]{};
  for (size_t x = 0; x != 8; ++x) {
    mapxy_fixed16[2 * x] = static_cast<int16_t>(x);
  }
  assert(kleidicv_remap_s16point5_u16(
             source16, sizeof(source16), 8, 1, remapped_fixed16,
             sizeof(remapped_fixed16), 8, 1, 1, mapxy_fixed16,
             sizeof(mapxy_fixed16), mapfrac_fixed16, sizeof(mapfrac_fixed16),
             KLEIDICV_BORDER_TYPE_REPLICATE, &border16) == KLEIDICV_OK);
  for (size_t x = 0; x != 8; ++x) {
    assert(remapped_fixed16[x] == source16[x]);
  }

  const uint16_t source_linear16[8] = {100, 200, 300, 400,
                                       500, 600, 700, 800};
  uint16_t remapped_linear16[4]{};
  const float mapx_linear16[4] = {0.5F, -0.25F, 1.0F, 2.0F};
  const float mapy_linear16[4] = {0.5F, -0.25F, 0.0F, 0.0F};
  assert(kleidicv_remap_f32_u16(
             source_linear16, sizeof(uint16_t) * 4, 4, 2, remapped_linear16,
             sizeof(uint16_t) * 4, 4, 1, 1, mapx_linear16,
             sizeof(mapx_linear16), mapy_linear16, sizeof(mapy_linear16),
             KLEIDICV_INTERPOLATION_LINEAR,
             KLEIDICV_BORDER_TYPE_REPLICATE, &border16) == KLEIDICV_OK);
  assert(remapped_linear16[0] == 350 && remapped_linear16[1] == 100 &&
         remapped_linear16[2] == 200 && remapped_linear16[3] == 300);

  uint8_t warped[8]{};
  const float identity[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  assert(kleidicv_warp_perspective_u8(
             source, 8, 8, 1, warped, 8, 8, 1, identity, 1,
             KLEIDICV_INTERPOLATION_NEAREST, KLEIDICV_BORDER_TYPE_REPLICATE,
             &border) == KLEIDICV_OK);
  for (size_t x = 0; x != 8; ++x) {
    assert(warped[x] == source[x]);
  }

  return 0;
}
