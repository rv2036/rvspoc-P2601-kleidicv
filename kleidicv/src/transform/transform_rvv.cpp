// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: 2026 P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "kleidicv/kleidicv.h"
#include "kleidicv/transform/remap.h"
#include "kleidicv/transform/rotate.h"
#include "kleidicv/transform/transpose.h"
#include "kleidicv/transform/warp_perspective.h"
#include "kleidicv/utils.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace kleidicv::rvv {

namespace {

template <typename T>
T *typed_row(T *data, size_t stride, size_t row) {
  return reinterpret_cast<T *>(reinterpret_cast<uint8_t *>(data) + row * stride);
}

template <typename T>
const T *typed_row(const T *data, size_t stride, size_t row) {
  return reinterpret_cast<const T *>(reinterpret_cast<const uint8_t *>(data) +
                                     row * stride);
}

template <typename T>
T border_sample(const T *src, size_t src_stride, size_t src_width,
                size_t src_height, size_t channels, int x, int y, size_t c,
                kleidicv_border_type_t border_type, const T *border_value) {
  if (border_type == KLEIDICV_BORDER_TYPE_REPLICATE) {
    x = std::clamp(x, 0, static_cast<int>(src_width) - 1);
    y = std::clamp(y, 0, static_cast<int>(src_height) - 1);
    return typed_row(src, src_stride, static_cast<size_t>(y))[
        static_cast<size_t>(x) * channels + c];
  }
  if (x < 0 || y < 0 || x >= static_cast<int>(src_width) ||
      y >= static_cast<int>(src_height)) {
    return border_value[c];
  }
  return typed_row(src, src_stride, static_cast<size_t>(y))[
      static_cast<size_t>(x) * channels + c];
}

int safe_floor_coordinate(float value) {
  if (std::isnan(value)) {
    return 0;
  }
  const double floored = std::floor(static_cast<double>(value));
  if (floored <= std::numeric_limits<int>::lowest()) {
    return std::numeric_limits<int>::lowest();
  }
  if (floored >= std::numeric_limits<int>::max() - 1.0) {
    return std::numeric_limits<int>::max() - 1;
  }
  return static_cast<int>(floored);
}

int safe_round_coordinate(float value) {
  if (std::isnan(value)) {
    return 0;
  }
  const double rounded = std::round(static_cast<double>(value));
  if (rounded <= std::numeric_limits<int>::lowest()) {
    return std::numeric_limits<int>::lowest();
  }
  if (rounded >= std::numeric_limits<int>::max()) {
    return std::numeric_limits<int>::max();
  }
  return static_cast<int>(rounded);
}

template <typename T>
T bilinear_sample(const T *src, size_t src_stride, size_t src_width,
                  size_t src_height, size_t channels, float x, float y,
                  size_t c, kleidicv_border_type_t border_type,
                  const T *border_value) {
  const int x0 = safe_floor_coordinate(x);
  const int y0 = safe_floor_coordinate(y);
  const float xfrac = std::isfinite(x) ? x - static_cast<float>(x0) : 0.0F;
  const float yfrac = std::isfinite(y) ? y - static_cast<float>(y0) : 0.0F;
  const T a = border_sample(src, src_stride, src_width, src_height, channels,
                            x0, y0, c, border_type, border_value);
  const T b = border_sample(src, src_stride, src_width, src_height, channels,
                            x0 + 1, y0, c, border_type, border_value);
  const T d = border_sample(src, src_stride, src_width, src_height, channels,
                            x0, y0 + 1, c, border_type, border_value);
  const T e = border_sample(src, src_stride, src_width, src_height, channels,
                            x0 + 1, y0 + 1, c, border_type, border_value);
  const double line0 = static_cast<double>(a) +
                       (static_cast<double>(b) - static_cast<double>(a)) *
                           xfrac;
  const double line1 = static_cast<double>(d) +
                       (static_cast<double>(e) - static_cast<double>(d)) *
                           xfrac;
  const double value = line0 + (line1 - line0) * yfrac;
  if constexpr (std::is_floating_point_v<T>) {
    return static_cast<T>(value);
  }
  const long rounded = std::lround(value);
  const long lower = static_cast<long>(std::numeric_limits<T>::lowest());
  const long upper = static_cast<long>(std::numeric_limits<T>::max());
  return static_cast<T>(std::clamp(rounded, lower, upper));
}

#if defined(__riscv_vector)

// Transpose for u16 with a wide-LMUL strided load.  Each source column is
// loaded with one vsetvl per vlmax-sized chunk (m8: VLEN/16 elements per
// chunk, i.e. 64 at VLEN=128), which reduces vsetvl and loop overhead ~8x
// versus the generic m1 path and measurably closes the gap to scalar
// (r21: transpose_u16 0.55x with the m1 path).
// 8x8 u16 tile transpose with a byte-indexed vluxei32 gather.  Each tile
// touches only 8 source rows x 16 bytes (2 cache lines at VLEN=128) instead
// of one strided column across the whole height.  NOTE: this toolchain's
// vluxei32 interprets indices in BYTES (verified on k1), so indices are
// i*src_stride + r*2 (byte offsets); element-unit indices would fault.
template <typename T>
void transpose_tile_rvv(const uint8_t *src, size_t src_stride,
                        uint8_t *dst, size_t dst_stride, size_t width,
                        size_t height) {
  // 8x8 tile transpose for T-sized pixels (u16/u32/u64), mirroring the
  // u16 tile.  The generic strided column path collapses on large images
  // (transpose_u32 measured 0.086x on FHD, r40), so every width uses tiles.
  const size_t col_blocks = width / 8;
  const size_t row_blocks = height / 8;
  const size_t remainder_cols = width % 8;
  const size_t remainder_rows = height % 8;
  const size_t vl = 8;
  constexpr size_t pixel_bytes = sizeof(T);
  const auto *src_base = reinterpret_cast<const T *>(src);
  // Byte offsets of source row i: i*src_stride (u32 indices).
  vuint32m2_t row_offsets;
  {
    const auto vid = __riscv_vid_v_u32m2(vl);
    row_offsets = __riscv_vmul_vx_u32m2(vid, src_stride, vl);
  }
  for (size_t row_block = 0; row_block != row_blocks; ++row_block) {
    for (size_t col_block = 0; col_block != col_blocks; ++col_block) {
      const auto *tile_src =
          src + row_block * 8 * src_stride + col_block * 8 * pixel_bytes;
      for (size_t r = 0; r != 8; ++r) {
        if constexpr (pixel_bytes == 2) {
          const auto index =
              __riscv_vadd_vx_u32m2(row_offsets, r * 2, vl);
          const auto out = __riscv_vluxei32_v_u16m1(
              reinterpret_cast<const uint16_t *>(tile_src), index, vl);
          __riscv_vse16_v_u16m1(
              reinterpret_cast<uint16_t *>(
                  dst + (col_block * 8 + r) * dst_stride) +
                  row_block * 8,
              out, vl);
        } else if constexpr (pixel_bytes == 4) {
          const auto index =
              __riscv_vadd_vx_u32m2(row_offsets, r * 4, vl);
          const auto out = __riscv_vluxei32_v_u32m2(
              reinterpret_cast<const uint32_t *>(tile_src), index, vl);
          __riscv_vse32_v_u32m2(
              reinterpret_cast<uint32_t *>(
                  dst + (col_block * 8 + r) * dst_stride) +
                  row_block * 8,
              out, vl);
        } else {
          const auto vid64 = __riscv_vid_v_u64m4(vl);
          const auto row_offsets64 =
              __riscv_vmul_vx_u64m4(vid64, src_stride, vl);
          const auto index =
              __riscv_vadd_vx_u64m4(row_offsets64, r * 8, vl);
          const auto out = __riscv_vluxei64_v_u64m4(
              reinterpret_cast<const uint64_t *>(tile_src), index, vl);
          __riscv_vse64_v_u64m4(
              reinterpret_cast<uint64_t *>(
                  dst + (col_block * 8 + r) * dst_stride) +
                  row_block * 8,
              out, vl);
        }
      }
    }
  }
  // Tail rows (< 8): strided columns with the generic m4 path.
  if (remainder_rows != 0) {
    const size_t row_base = row_blocks * 8;
    for (size_t x = 0; x != col_blocks * 8; ++x) {
      const auto *source = src + row_base * src_stride + x * pixel_bytes;
      auto *destination = dst + x * dst_stride + row_base * pixel_bytes;
      if constexpr (pixel_bytes == 2) {
        const size_t vlm = __riscv_vsetvl_e16m4(remainder_rows);
        const auto values = __riscv_vlse16_v_u16m4(
            reinterpret_cast<const uint16_t *>(source),
            static_cast<ptrdiff_t>(src_stride), vlm);
        __riscv_vse16_v_u16m4(reinterpret_cast<uint16_t *>(destination),
                              values, vlm);
      } else if constexpr (pixel_bytes == 4) {
        const size_t vlm = __riscv_vsetvl_e32m4(remainder_rows);
        const auto values = __riscv_vlse32_v_u32m4(
            reinterpret_cast<const uint32_t *>(source),
            static_cast<ptrdiff_t>(src_stride), vlm);
        __riscv_vse32_v_u32m4(reinterpret_cast<uint32_t *>(destination),
                              values, vlm);
      } else {
        size_t y = 0;
        while (y < remainder_rows) {
          const size_t vlm = __riscv_vsetvl_e64m8(remainder_rows - y);
          const auto values = __riscv_vlse64_v_u64m8(
              reinterpret_cast<const uint64_t *>(source + y * src_stride),
              static_cast<ptrdiff_t>(src_stride), vlm);
          __riscv_vse64_v_u64m8(
              reinterpret_cast<uint64_t *>(destination) + y, values, vlm);
          y += vlm;
        }
      }
    }
  }
  // Tail columns (< 8): strided columns.
  if (remainder_cols != 0) {
    for (size_t x = col_blocks * 8; x != width; ++x) {
      for (size_t y = 0; y < height;) {
        const auto *source = src + y * src_stride + x * pixel_bytes;
        auto *destination = dst + x * dst_stride + y * pixel_bytes;
        if constexpr (pixel_bytes == 2) {
          const size_t vlm = __riscv_vsetvl_e16m4(height - y);
          const auto values = __riscv_vlse16_v_u16m4(
              reinterpret_cast<const uint16_t *>(source),
              static_cast<ptrdiff_t>(src_stride), vlm);
          __riscv_vse16_v_u16m4(reinterpret_cast<uint16_t *>(destination),
                                values, vlm);
          y += vlm;
        } else if constexpr (pixel_bytes == 4) {
          const size_t vlm = __riscv_vsetvl_e32m4(height - y);
          const auto values = __riscv_vlse32_v_u32m4(
              reinterpret_cast<const uint32_t *>(source),
              static_cast<ptrdiff_t>(src_stride), vlm);
          __riscv_vse32_v_u32m4(reinterpret_cast<uint32_t *>(destination),
                                values, vlm);
          y += vlm;
        } else {
          const size_t vlm = __riscv_vsetvl_e64m8(height - y);
          const auto values = __riscv_vlse64_v_u64m8(
              reinterpret_cast<const uint64_t *>(source),
              static_cast<ptrdiff_t>(src_stride), vlm);
          __riscv_vse64_v_u64m8(reinterpret_cast<uint64_t *>(destination),
                                values, vlm);
          y += vlm;
        }
      }
    }
  }
}

template <typename T, typename SetVl8, typename Load8, typename Store8>
void transpose_rvv_wide(const uint8_t *src, size_t src_stride, uint8_t *dst,
                        size_t dst_stride, size_t width, size_t height,
                        SetVl8 set_vl8, Load8 load8, Store8 store8) {
  for (size_t x = 0; x != width; ++x) {
    for (size_t y = 0; y < height;) {
      const size_t vl = set_vl8(height - y);
      const auto values = load8(src + y * src_stride + x * sizeof(T),
                                src_stride, vl);
      store8(dst + x * dst_stride + y * sizeof(T), values, vl);
      y += vl;
    }
  }
}

bool transpose_rvv(const uint8_t *src, size_t src_stride, uint8_t *dst,
                   size_t dst_stride, size_t width, size_t height,
                   size_t pixel_size) {
  switch (pixel_size) {
    case 1:
      transpose_rvv_wide<uint8_t>(
          src, src_stride, dst, dst_stride, width, height,
          [](size_t length) { return __riscv_vsetvl_e8m8(length); },
          [](const uint8_t *p, size_t stride, size_t vl) {
            return __riscv_vlse8_v_u8m8(p, stride, vl);
          },
          [](uint8_t *p, vuint8m8_t values, size_t vl) {
            __riscv_vse8_v_u8m8(p, values, vl);
          });
      return true;
    case 2:
      transpose_tile_rvv<uint16_t>(src, src_stride, dst, dst_stride, width,
                                   height);
      return true;
    case 4:
      transpose_tile_rvv<uint32_t>(src, src_stride, dst, dst_stride, width,
                                   height);
      return true;
    case 8:
      transpose_tile_rvv<uint64_t>(src, src_stride, dst, dst_stride, width,
                                   height);
      return true;
    default:
      return false;
  }
}

template <typename T, typename SetVl, typename Load, typename Store>
void rotate_rvv_typed(const uint8_t *src, size_t src_stride, uint8_t *dst,
                      size_t dst_stride, size_t width, size_t height, int angle,
                      SetVl set_vl, Load load, Store store) {
  const ptrdiff_t source_step = angle == 90
                                    ? -static_cast<ptrdiff_t>(src_stride)
                                    : static_cast<ptrdiff_t>(src_stride);
  const size_t source_row = angle == 90 ? height - 1 : 0;
  for (size_t x = 0; x != width; ++x) {
    const size_t destination_row = angle == 90 ? x : width - 1 - x;
    const auto *source = src + source_row * src_stride + x * sizeof(T);
    auto *destination = dst + destination_row * dst_stride;
    for (size_t y = 0; y < height;) {
      const size_t vl = set_vl(height - y);
      const auto values = load(source + y * source_step, source_step, vl);
      store(destination + y * sizeof(T), values, vl);
      y += vl;
    }
  }
}

// 8x8 tile rotate (90/270 degrees) for u16, mirroring the transpose tile
// approach: byte-indexed vluxei32 touches 8 source rows x 16 bytes instead
// of one strided column across the whole height.
// u8 uses the same 8x8 tiling with byte indices (1 byte/pixel), which keeps
// the working set local on large images: the generic strided path touches
// `height` cache lines per column and collapses to 0.28x on 4K inputs,
// while the tiled path stays ~3x.
void rotate_u8_tile_rvv(const uint8_t *src, size_t src_stride, size_t width,
                        size_t height, uint8_t *dst, size_t dst_stride,
                        int angle) {
  const bool clockwise = (angle == 90);
  const size_t col_blocks = width / 8;
  const size_t row_blocks = height / 8;
  const size_t remainder_cols = width % 8;
  const size_t remainder_rows = height % 8;
  const size_t vl = 8;
  for (size_t row_block = 0; row_block != row_blocks; ++row_block) {
    for (size_t col_block = 0; col_block != col_blocks; ++col_block) {
      const size_t row_base = row_block * 8;
      const size_t col_base = col_block * 8;
      const auto vid = __riscv_vid_v_u32m4(vl);
      const auto row_offsets =
          __riscv_vmul_vx_u32m4(vid, src_stride, vl);
      for (size_t r = 0; r != 8; ++r) {
        const auto base_offset = static_cast<uint32_t>(col_base + r);
        if (clockwise) {
          const auto top = __riscv_vmv_v_x_u32m4(
              static_cast<uint32_t>((height - 1 - row_base) * src_stride +
                                    base_offset),
              vl);
          const auto idx = __riscv_vsub_vv_u32m4(top, row_offsets, vl);
          const auto out = __riscv_vluxei32_v_u8m1(src, idx, vl);
          const size_t dst_row = col_base + r;
          __riscv_vse8_v_u8m1(dst + dst_row * dst_stride + row_base, out, vl);
        } else {
          const auto bottom = __riscv_vmv_v_x_u32m4(
              static_cast<uint32_t>(row_base * src_stride + base_offset), vl);
          const auto idx = __riscv_vadd_vv_u32m4(bottom, row_offsets, vl);
          const auto out = __riscv_vluxei32_v_u8m1(src, idx, vl);
          const size_t dst_row = width - 1 - (col_base + r);
          __riscv_vse8_v_u8m1(dst + dst_row * dst_stride + row_base, out, vl);
        }
      }
    }
  }
  // Tail rows/columns: generic strided path.
  if (remainder_rows != 0 || remainder_cols != 0) {
    const ptrdiff_t source_step = clockwise
                                      ? -static_cast<ptrdiff_t>(src_stride)
                                      : static_cast<ptrdiff_t>(src_stride);
    const size_t source_row0 = clockwise ? height - 1 : 0;
    const size_t row_base = row_blocks * 8;
    const size_t col_base = col_blocks * 8;
    for (size_t x = 0; x != width; ++x) {
      if (x >= col_base && x < col_base + remainder_cols) {
        const size_t dst_row = clockwise ? x : width - 1 - x;
        const auto *source = src + source_row0 * src_stride + x;
        auto *destination = dst + dst_row * dst_stride;
        for (size_t y = 0; y < height;) {
          const size_t vl8 = __riscv_vsetvl_e8m8(height - y);
          const auto values = __riscv_vlse8_v_u8m8(source + y * source_step,
                                                   source_step, vl8);
          __riscv_vse8_v_u8m8(destination + y, values, vl8);
          y += vl8;
        }
      } else if (x < col_base) {
        const size_t dst_row = clockwise ? x : width - 1 - x;
        const auto *source =
            src + (clockwise ? height - 1 - row_base : row_base) * src_stride +
            x;
        auto *destination = dst + dst_row * dst_stride + row_base;
        if (remainder_rows != 0) {
          const size_t vl8 = __riscv_vsetvl_e8m8(remainder_rows);
          const auto values = __riscv_vlse8_v_u8m8(source, source_step, vl8);
          __riscv_vse8_v_u8m8(destination, values, vl8);
        }
      }
    }
  }
}

template <typename T>
void rotate_tile_rvv(const uint8_t *src, size_t src_stride,
                     size_t width, size_t height, uint8_t *dst,
                     size_t dst_stride, int angle) {
  // 8x8 tile rotate (90/270 degrees) for T-sized pixels, mirroring the
  // transpose tile approach.  u8/u16 used separate copies; this template
  // covers u16/u32/u64 (u8 keeps its own byte-oriented tile).  The generic
  // strided column path collapses on large images (u32 rotate measured
  // 0.12x on FHD, r40), so 90/270 must use tiles for every width.
  const bool clockwise = (angle == 90);
  const size_t col_blocks = width / 8;
  const size_t row_blocks = height / 8;
  const size_t remainder_cols = width % 8;
  const size_t remainder_rows = height % 8;
  const size_t vl = 8;
  const auto *src_base = reinterpret_cast<const T *>(src);
  constexpr size_t pixel_bytes = sizeof(T);
  for (size_t row_block = 0; row_block != row_blocks; ++row_block) {
    for (size_t col_block = 0; col_block != col_blocks; ++col_block) {
      const size_t row_base = row_block * 8;
      const size_t col_base = col_block * 8;
      // Byte offset of source row i from the image start.  Rebuilt inside
      // the loop: holding it across vsetvl/vtype changes triggered a GCC 13
      // register-reuse miscompile (the stride operand was replaced by the
      // angle argument in the generated vmul.vx).
      const auto vid = __riscv_vid_v_u32m2(vl);
      const auto row_offsets =
          __riscv_vmul_vx_u32m2(vid, src_stride, vl);
      for (size_t r = 0; r != 8; ++r) {
        // Output pixel (dst_row, row_base + y) with dst_row = col_base + r
        // (90) or width-1-col_base-r (270) reads source row
        // height-1-(row_base+y) (90) or row_base+y (270), source column
        // col_base + r.  Byte index = src_row*src_stride + (col_base+r)*sizeof(T).
        const auto base_offset =
            static_cast<uint32_t>((col_base + r) * pixel_bytes);
        const size_t dst_row = clockwise ? col_base + r
                                         : width - 1 - (col_base + r);
        auto *dst_p =
            reinterpret_cast<uint8_t *>(dst + dst_row * dst_stride) +
            row_base * pixel_bytes;
        if constexpr (pixel_bytes == 2) {
          if (clockwise) {
            const auto top = __riscv_vmv_v_x_u32m2(
                static_cast<uint32_t>((height - 1 - row_base) * src_stride +
                                      base_offset),
                vl);
            const auto idx = __riscv_vsub_vv_u32m2(top, row_offsets, vl);
            const auto out = __riscv_vluxei32_v_u16m1(src_base, idx, vl);
            __riscv_vse16_v_u16m1(reinterpret_cast<uint16_t *>(dst_p), out,
                                  vl);
          } else {
            const auto bottom = __riscv_vmv_v_x_u32m2(
                static_cast<uint32_t>(row_base * src_stride + base_offset),
                vl);
            const auto idx = __riscv_vadd_vv_u32m2(bottom, row_offsets, vl);
            const auto out = __riscv_vluxei32_v_u16m1(src_base, idx, vl);
            __riscv_vse16_v_u16m1(reinterpret_cast<uint16_t *>(dst_p), out,
                                  vl);
          }
        } else if constexpr (pixel_bytes == 4) {
          if (clockwise) {
            const auto top = __riscv_vmv_v_x_u32m2(
                static_cast<uint32_t>((height - 1 - row_base) * src_stride +
                                      base_offset),
                vl);
            const auto idx = __riscv_vsub_vv_u32m2(top, row_offsets, vl);
            const auto out = __riscv_vluxei32_v_u32m2(
                reinterpret_cast<const uint32_t *>(src_base), idx, vl);
            __riscv_vse32_v_u32m2(reinterpret_cast<uint32_t *>(dst_p), out,
                                  vl);
          } else {
            const auto bottom = __riscv_vmv_v_x_u32m2(
                static_cast<uint32_t>(row_base * src_stride + base_offset),
                vl);
            const auto idx = __riscv_vadd_vv_u32m2(bottom, row_offsets, vl);
            const auto out = __riscv_vluxei32_v_u32m2(
                reinterpret_cast<const uint32_t *>(src_base), idx, vl);
            __riscv_vse32_v_u32m2(reinterpret_cast<uint32_t *>(dst_p), out,
                                  vl);
          }
        } else {
          // u64: 8 elements need u64m4; byte offsets can exceed u32 range on
          // large strides, so use 64-bit gather indices.
          const auto vid64 = __riscv_vid_v_u64m4(vl);
          const auto row_offsets64 =
              __riscv_vmul_vx_u64m4(vid64, src_stride, vl);
          if (clockwise) {
            const auto top = __riscv_vmv_v_x_u64m4(
                static_cast<uint64_t>((height - 1 - row_base) * src_stride +
                                      base_offset),
                vl);
            const auto idx = __riscv_vsub_vv_u64m4(top, row_offsets64, vl);
            const auto out = __riscv_vluxei64_v_u64m4(
                reinterpret_cast<const uint64_t *>(src_base), idx, vl);
            __riscv_vse64_v_u64m4(reinterpret_cast<uint64_t *>(dst_p), out,
                                  vl);
          } else {
            const auto bottom = __riscv_vmv_v_x_u64m4(
                static_cast<uint64_t>(row_base * src_stride + base_offset),
                vl);
            const auto idx = __riscv_vadd_vv_u64m4(bottom, row_offsets64, vl);
            const auto out = __riscv_vluxei64_v_u64m4(
                reinterpret_cast<const uint64_t *>(src_base), idx, vl);
            __riscv_vse64_v_u64m4(reinterpret_cast<uint64_t *>(dst_p), out,
                                  vl);
          }
        }
      }
    }
  }
  // Tail rows/columns: generic strided path.
  if (remainder_rows != 0 || remainder_cols != 0) {
    const ptrdiff_t source_step = clockwise
                                      ? -static_cast<ptrdiff_t>(src_stride)
                                      : static_cast<ptrdiff_t>(src_stride);
    const size_t source_row0 = clockwise ? height - 1 : 0;
    const size_t row_base = row_blocks * 8;
    const size_t col_base = col_blocks * 8;
    for (size_t x = 0; x != width; ++x) {
      if (x >= col_base && x < col_base + remainder_cols) {
        // tail columns: full height
        const size_t dst_row = clockwise ? x : width - 1 - x;
        const auto *source = src + source_row0 * src_stride + x * pixel_bytes;
        auto *destination = dst + dst_row * dst_stride;
        for (size_t y = 0; y < height;) {
          if constexpr (pixel_bytes == 2) {
            const size_t vlm = __riscv_vsetvl_e16m4(height - y);
            const auto values = __riscv_vlse16_v_u16m4(
                reinterpret_cast<const uint16_t *>(source + y * source_step),
                source_step, vlm);
            __riscv_vse16_v_u16m4(
                reinterpret_cast<uint16_t *>(destination) + y, values, vlm);
            y += vlm;
          } else if constexpr (pixel_bytes == 4) {
            const size_t vlm = __riscv_vsetvl_e32m4(height - y);
            const auto values = __riscv_vlse32_v_u32m4(
                reinterpret_cast<const uint32_t *>(source + y * source_step),
                source_step, vlm);
            __riscv_vse32_v_u32m4(
                reinterpret_cast<uint32_t *>(destination) + y, values, vlm);
            y += vlm;
          } else {
            const size_t vlm = __riscv_vsetvl_e64m8(height - y);
            const auto values = __riscv_vlse64_v_u64m8(
                reinterpret_cast<const uint64_t *>(source + y * source_step),
                source_step, vlm);
            __riscv_vse64_v_u64m8(
                reinterpret_cast<uint64_t *>(destination) + y, values, vlm);
            y += vlm;
          }
        }
      } else if (x < col_base) {
        // main columns: only tail rows
        const size_t dst_row = clockwise ? x : width - 1 - x;
        const auto *source =
            src + (clockwise ? height - 1 - row_base : row_base) * src_stride +
            x * pixel_bytes;
        auto *destination =
            dst + dst_row * dst_stride + row_base * pixel_bytes;
        if (remainder_rows != 0) {
          if constexpr (pixel_bytes == 2) {
            const size_t vlm = __riscv_vsetvl_e16m4(remainder_rows);
            const auto values = __riscv_vlse16_v_u16m4(
                reinterpret_cast<const uint16_t *>(source), source_step, vlm);
            __riscv_vse16_v_u16m4(
                reinterpret_cast<uint16_t *>(destination), values, vlm);
          } else if constexpr (pixel_bytes == 4) {
            const size_t vlm = __riscv_vsetvl_e32m4(remainder_rows);
            const auto values = __riscv_vlse32_v_u32m4(
                reinterpret_cast<const uint32_t *>(source), source_step, vlm);
            __riscv_vse32_v_u32m4(
                reinterpret_cast<uint32_t *>(destination), values, vlm);
          } else {
            // e64m2 holds only 4 lanes at VLEN=128, so a single vsetvl can
            // leave up to 7 tail rows unwritten; loop instead (e64m8 covers
            // any remainder <= 7 in one pass at every VLEN, the loop just
            // guards future larger remainders).
            size_t y = 0;
            while (y < remainder_rows) {
              const size_t vlm = __riscv_vsetvl_e64m8(remainder_rows - y);
              const auto values = __riscv_vlse64_v_u64m8(
                  reinterpret_cast<const uint64_t *>(source +
                                                     y * source_step),
                  source_step, vlm);
              __riscv_vse64_v_u64m8(
                  reinterpret_cast<uint64_t *>(destination) + y, values, vlm);
              y += vlm;
            }
          }
        }
      }
    }
  }
}

bool rotate_rvv(const uint8_t *src, size_t src_stride, size_t width,
                size_t height, uint8_t *dst, size_t dst_stride, int angle,
                size_t pixel_size) {
  switch (pixel_size) {
    case 1:
      if (angle == 90 || angle == 270) {
        rotate_u8_tile_rvv(src, src_stride, width, height, dst, dst_stride,
                           angle);
        return true;
      }
      rotate_rvv_typed<uint8_t>(
          src, src_stride, dst, dst_stride, width, height, angle,
          [](size_t length) { return __riscv_vsetvl_e8m8(length); },
          [](const uint8_t *p, ptrdiff_t stride, size_t vl) {
            return __riscv_vlse8_v_u8m8(p, stride, vl);
          },
          [](uint8_t *p, vuint8m8_t values, size_t vl) {
            __riscv_vse8_v_u8m8(p, values, vl);
          });
      return true;
    case 2:
      if (angle == 90 || angle == 270) {
        rotate_tile_rvv<uint16_t>(src, src_stride, width, height, dst,
                                  dst_stride, angle);
        return true;
      }
      rotate_rvv_typed<uint16_t>(
          src, src_stride, dst, dst_stride, width, height, angle,
          [](size_t length) { return __riscv_vsetvl_e16m8(length); },
          [](const uint8_t *p, ptrdiff_t stride, size_t vl) {
            return __riscv_vlse16_v_u16m8(
                reinterpret_cast<const uint16_t *>(p), stride, vl);
          },
          [](uint8_t *p, vuint16m8_t values, size_t vl) {
            __riscv_vse16_v_u16m8(reinterpret_cast<uint16_t *>(p), values,
                                  vl);
          });
      return true;
    case 4:
      if (angle == 90 || angle == 270) {
        rotate_tile_rvv<uint32_t>(src, src_stride, width, height, dst,
                                  dst_stride, angle);
        return true;
      }
      rotate_rvv_typed<uint32_t>(
          src, src_stride, dst, dst_stride, width, height, angle,
          [](size_t length) { return __riscv_vsetvl_e32m8(length); },
          [](const uint8_t *p, ptrdiff_t stride, size_t vl) {
            return __riscv_vlse32_v_u32m8(
                reinterpret_cast<const uint32_t *>(p), stride, vl);
          },
          [](uint8_t *p, vuint32m8_t values, size_t vl) {
            __riscv_vse32_v_u32m8(reinterpret_cast<uint32_t *>(p), values,
                                  vl);
          });
      return true;
    case 8:
      if (angle == 90 || angle == 270) {
        rotate_tile_rvv<uint64_t>(src, src_stride, width, height, dst,
                                  dst_stride, angle);
        return true;
      }
      rotate_rvv_typed<uint64_t>(
          src, src_stride, dst, dst_stride, width, height, angle,
          [](size_t length) { return __riscv_vsetvl_e64m8(length); },
          [](const uint8_t *p, ptrdiff_t stride, size_t vl) {
            return __riscv_vlse64_v_u64m8(
                reinterpret_cast<const uint64_t *>(p), stride, vl);
          },
          [](uint8_t *p, vuint64m8_t values, size_t vl) {
            __riscv_vse64_v_u64m8(reinterpret_cast<uint64_t *>(p), values,
                                  vl);
          });
      return true;
    default:
      return false;
  }
}

#endif

#if defined(__riscv_vector)

bool gather_offsets_fit_u32(size_t src_stride, size_t src_width,
                            size_t src_height, uint64_t pixel_stride,
                            uint64_t pixel_bytes) {
  if (src_width == 0 || src_height == 0 || pixel_bytes == 0) {
    return false;
  }
  uint64_t row_offset = 0;
  uint64_t pixel_offset = 0;
  uint64_t last_pixel_offset = 0;
  uint64_t max_offset = 0;
  if (__builtin_mul_overflow(static_cast<uint64_t>(src_height - 1),
                             static_cast<uint64_t>(src_stride), &row_offset) ||
      __builtin_mul_overflow(static_cast<uint64_t>(src_width - 1),
                             pixel_stride, &pixel_offset) ||
      __builtin_add_overflow(pixel_offset, pixel_bytes - 1,
                             &last_pixel_offset) ||
      __builtin_add_overflow(row_offset, last_pixel_offset, &max_offset)) {
    return false;
  }
  return max_offset <= std::numeric_limits<uint32_t>::max();
}

bool remap_s16_u8_replicate_rvv(const uint8_t *src, size_t src_stride,
                                size_t src_width, size_t src_height,
                                uint8_t *dst, size_t dst_stride,
                                size_t dst_width, size_t dst_height,
                                const int16_t *mapxy, size_t mapxy_stride) {
  if (!gather_offsets_fit_u32(src_stride, src_width, src_height, 1, 1)) {
    return false;
  }
  for (size_t y = 0; y != dst_height; ++y) {
    const auto *map_row = reinterpret_cast<const int16_t *>(
        reinterpret_cast<const uint8_t *>(mapxy) + y * mapxy_stride);
    auto *dst_row = dst + y * dst_stride;
    for (size_t x = 0; x < dst_width;) {
      const size_t vl = __riscv_vsetvl_e8m2(dst_width - x);
      if (vl == 0) {
        return false;
      }
      // mapxy is an interleaved (sx, sy) int16 pair per destination pixel.
      // Load the two halves with strided loads (stride = 2 int16 = 4 bytes)
      // so sx and sy become two vectors, then clamp and build u32 offsets.
      const auto sx_raw = __riscv_vlse16_v_i16m4(
          map_row + 2 * x, static_cast<ptrdiff_t>(4), vl);
      const auto sy_raw = __riscv_vlse16_v_i16m4(
          map_row + 2 * x + 1, static_cast<ptrdiff_t>(4), vl);
      const auto sx = __riscv_vmax_vx_i32m8(
          __riscv_vsext_vf2_i32m8(sx_raw, vl),  // i16m4 -> i32m8
          0, vl);
      const auto sy = __riscv_vmax_vx_i32m8(
          __riscv_vsext_vf2_i32m8(sy_raw, vl),  // i16m4 -> i32m8
          0, vl);
      const auto sx_c = __riscv_vmin_vx_i32m8(
          sx, static_cast<int32_t>(src_width - 1), vl);
      const auto sy_c = __riscv_vmin_vx_i32m8(
          sy, static_cast<int32_t>(src_height - 1), vl);
      const auto row_off = __riscv_vmul_vx_u32m8(
          __riscv_vreinterpret_v_i32m8_u32m8(sy_c),
          static_cast<uint32_t>(src_stride), vl);
      const auto offs = __riscv_vadd_vv_u32m8(
          row_off, __riscv_vreinterpret_v_i32m8_u32m8(sx_c), vl);
      const auto values = __riscv_vluxei32_v_u8m2(src, offs, vl);
      __riscv_vse8_v_u8m2(dst_row + x, values, vl);
      x += vl;
    }
  }
  return true;
}

bool remap_s16_u16_replicate_rvv(
    const uint16_t *src, size_t src_stride, size_t src_width, size_t src_height,
    uint16_t *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    size_t channels, const int16_t *mapxy, size_t mapxy_stride) {
  const uint64_t pixel_stride =
      static_cast<uint64_t>(channels) * sizeof(uint16_t);
  if (!gather_offsets_fit_u32(src_stride, src_width, src_height,
                              pixel_stride, pixel_stride)) {
    return false;
  }
  for (size_t y = 0; y != dst_height; ++y) {
    const auto *map_row = reinterpret_cast<const int16_t *>(
        reinterpret_cast<const uint8_t *>(mapxy) + y * mapxy_stride);
    auto *dst_row = reinterpret_cast<uint16_t *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t channel = 0; channel < channels; ++channel) {
      for (size_t x = 0; x < dst_width;) {
        const size_t vl = __riscv_vsetvl_e16m2(dst_width - x);
        // Same vectorized offset build as the u8 path (r35): mapxy is an
        // interleaved (sx, sy) int16 pair per destination pixel.
        const auto sx_raw = __riscv_vlse16_v_i16m2(
            map_row + 2 * x, static_cast<ptrdiff_t>(4), vl);
        const auto sy_raw = __riscv_vlse16_v_i16m2(
            map_row + 2 * x + 1, static_cast<ptrdiff_t>(4), vl);
        const auto sx = __riscv_vmax_vx_i32m4(
            __riscv_vsext_vf2_i32m4(sx_raw, vl), 0, vl);
        const auto sy = __riscv_vmax_vx_i32m4(
            __riscv_vsext_vf2_i32m4(sy_raw, vl), 0, vl);
        const auto sx_c = __riscv_vmin_vx_i32m4(
            sx, static_cast<int32_t>(src_width - 1), vl);
        const auto sy_c = __riscv_vmin_vx_i32m4(
            sy, static_cast<int32_t>(src_height - 1), vl);
        // Byte offsets (k1/QEMU vluxei32 is byte-indexed; vluxei16 faults on
        // k1, so always gather through u32 byte offsets).
        const auto row_off = __riscv_vmul_vx_u32m4(
            __riscv_vreinterpret_v_i32m4_u32m4(sy_c),
            static_cast<uint32_t>(src_stride), vl);
        const auto col_off = __riscv_vmul_vx_u32m4(
            __riscv_vreinterpret_v_i32m4_u32m4(sx_c),
            static_cast<uint32_t>(pixel_stride), vl);
        const auto offs = __riscv_vadd_vx_u32m4(
            __riscv_vadd_vv_u32m4(row_off, col_off, vl),
            static_cast<uint32_t>(channel * sizeof(uint16_t)), vl);
        const auto values = __riscv_vluxei32_v_u16m2(src, offs, vl);
        if (channels == 1) {
          __riscv_vse16_v_u16m2(dst_row + x, values, vl);
        } else {
          __riscv_vsse16_v_u16m2(
              dst_row + x * channels + channel,
              static_cast<ptrdiff_t>(channels * sizeof(uint16_t)), values,
              vl);
        }
        x += vl;
      }
    }
  }
  return true;
}

bool warp_perspective_u8_nearest_replicate_rvv(
    const uint8_t *src, size_t src_stride, size_t src_width,
    size_t src_height, uint8_t *dst, size_t dst_stride, size_t dst_width,
    size_t y_begin, size_t y_end, const float transformation[9]) {
  if (!gather_offsets_fit_u32(src_stride, src_width, src_height, 1, 1)) {
    return false;
  }
  for (size_t y = y_begin; y != y_end; ++y) {
    auto *dst_row = dst + y * dst_stride;
    const float fy =
        transformation[3] * 0 + transformation[4] * static_cast<float>(y) +
        transformation[5];
    const float fx =
        transformation[0] * 0 + transformation[1] * static_cast<float>(y) +
        transformation[2];
    const float fw =
        transformation[6] * 0 + transformation[7] * static_cast<float>(y) +
        transformation[8];
    const float dx = transformation[0];
    const float dy = transformation[3];
    const float dw = transformation[6];
    for (size_t x = 0; x < dst_width;) {
      const size_t vl = __riscv_vsetvl_e8m1(dst_width - x);
      if (vl == 0) {
        return false;
      }
      const auto vid = __riscv_vid_v_u32m4(vl);
      const auto cur = __riscv_vadd_vx_u32m4(
          vid, static_cast<uint32_t>(x), vl);
      const auto curf = __riscv_vfcvt_f_xu_v_f32m4(cur, vl);
      const auto weight = __riscv_vfadd_vf_f32m4(
          __riscv_vfmul_vf_f32m4(curf, dw, vl), fw, vl);
      const auto sx_num = __riscv_vfadd_vf_f32m4(
          __riscv_vfmul_vf_f32m4(curf, dx, vl), fx, vl);
      const auto sy_num = __riscv_vfadd_vf_f32m4(
          __riscv_vfmul_vf_f32m4(curf, dy, vl), fy, vl);
      // Reference semantics (test_warp_perspective.cpp calculate_expected):
      // inv_w = 1/w rounded to float first, then fx = inv_w * tx — same as
      // the linear path.  A direct tx/w division rounds once instead of
      // twice and flips the lround boundary for some transforms.
      const auto ones = __riscv_vfmv_v_f_f32m4(1.0F, vl);
      const auto inv_w = __riscv_vfdiv_vv_f32m4(ones, weight, vl);
      const auto source_x = __riscv_vfmul_vv_f32m4(sx_num, inv_w, vl);
      const auto source_y = __riscv_vfmul_vv_f32m4(sy_num, inv_w, vl);
      // safe_round_coordinate: std::round (half away from zero), NaN -> 0.
      // Vector form: trunc(x + copysign(0.5, x)) with NaN lanes forced to 0
      // first.  Overflowing vfcvt saturates to INT_MAX, then the final
      // clamp to [0, w-1]/[0, h-1] matches the scalar path exactly.
      const auto not_nan_x = __riscv_vmfeq_vv_f32m4_b8(source_x, source_x, vl);
      const auto not_nan_y = __riscv_vmfeq_vv_f32m4_b8(source_y, source_y, vl);
      const auto zero = __riscv_vfmv_v_f_f32m4(0.0F, vl);
      // vmerge_vvm(op1, op2, mask): mask=1 selects op2, mask=0 selects op1.
      // not_nan lanes keep source_x; NaN lanes are replaced by 0.
      const auto sx_safe =
          __riscv_vmerge_vvm_f32m4(zero, source_x, not_nan_x, vl);
      const auto sy_safe =
          __riscv_vmerge_vvm_f32m4(zero, source_y, not_nan_y, vl);
      const auto half = __riscv_vfmv_v_f_f32m4(0.5F, vl);
      const auto sx_rounded = __riscv_vfcvt_rtz_x_f_v_i32m4(
          __riscv_vfadd_vv_f32m4(
              sx_safe, __riscv_vfsgnj_vv_f32m4(half, sx_safe, vl), vl),
          vl);
      const auto sy_rounded = __riscv_vfcvt_rtz_x_f_v_i32m4(
          __riscv_vfadd_vv_f32m4(
              sy_safe, __riscv_vfsgnj_vv_f32m4(half, sy_safe, vl), vl),
          vl);
      const auto sx = __riscv_vmax_vx_i32m4(
          __riscv_vmin_vx_i32m4(
              sx_rounded, static_cast<int32_t>(src_width - 1), vl),
          0, vl);
      const auto sy = __riscv_vmax_vx_i32m4(
          __riscv_vmin_vx_i32m4(
              sy_rounded, static_cast<int32_t>(src_height - 1), vl),
          0, vl);
      const auto row_off = __riscv_vmul_vx_u32m4(
          __riscv_vreinterpret_v_i32m4_u32m4(sy),
          static_cast<uint32_t>(src_stride), vl);
      const auto offs = __riscv_vadd_vv_u32m4(
          row_off, __riscv_vreinterpret_v_i32m4_u32m4(sx), vl);
      const auto values = __riscv_vluxei32_v_u8m1(src, offs, vl);
      __riscv_vse8_v_u8m1(dst_row + x, values, vl);
      x += vl;
    }
  }
  return true;
}

// Vectorised bilinear warp for u8 / 1 channel / replicate border.  The
// perspective coordinate (source_x, source_y) = (a*x + b*y + c) / (w) with
// w = m6*x + m7*y + m8 is evaluated in-vector per row using a vid ladder
// (x + lane), one vfdiv per coordinate, then rounded/clamped to u32 gather
// offsets.  Four gathers (x0y0/x1y0/x0y1/x1y1) feed the fixed-point
// bilinear blend.
bool warp_perspective_u8_linear_replicate_rvv(
    const uint8_t *src, size_t src_stride, size_t src_width,
    size_t src_height, uint8_t *dst, size_t dst_stride, size_t dst_width,
    size_t y_begin, size_t y_end, const float transformation[9]) {
  if (!gather_offsets_fit_u32(src_stride, src_width, src_height, 1, 1)) {
    return false;
  }
  constexpr size_t kFractionBits = 8;
  constexpr size_t kFractionScale = 1u << kFractionBits;
  for (size_t y = y_begin; y != y_end; ++y) {
    auto *dst_row = dst + y * dst_stride;
    const float fy =
        transformation[3] * 0 + transformation[4] * static_cast<float>(y) +
        transformation[5];
    const float fx =
        transformation[0] * 0 + transformation[1] * static_cast<float>(y) +
        transformation[2];
    const float fw =
        transformation[6] * 0 + transformation[7] * static_cast<float>(y) +
        transformation[8];
    const float dx = transformation[0];
    const float dy = transformation[3];
    const float dw = transformation[6];
    for (size_t x = 0; x < dst_width;) {
      const size_t vl = __riscv_vsetvl_e32m4(dst_width - x);
      if (vl == 0) {
        return false;
      }
      const auto vid = __riscv_vid_v_u32m4(vl);
      const auto cur = __riscv_vadd_vx_u32m4(vid, static_cast<uint32_t>(x), vl);
      const auto curf = __riscv_vfcvt_f_xu_v_f32m4(cur, vl);
      const auto weight = __riscv_vfadd_vf_f32m4(
          __riscv_vfmul_vf_f32m4(curf, dw, vl), fw, vl);
      const auto sx_num = __riscv_vfadd_vf_f32m4(
          __riscv_vfmul_vf_f32m4(curf, dx, vl), fx, vl);
      const auto sy_num = __riscv_vfadd_vf_f32m4(
          __riscv_vfmul_vf_f32m4(curf, dy, vl), fy, vl);
      // Reference semantics (test_warp_perspective.cpp):
      //   inv_w = 1.F / tw;  fx = inv_w * tx
      // i.e. the reciprocal is rounded to float first, then multiplied.
      // A direct tx/w division rounds once instead of twice and can flip
      // the lround boundary for random transforms, so mirror the reference:
      // inv = 1/w (correctly rounded), then sx = tx * inv.
      const auto ones = __riscv_vfmv_v_f_f32m4(1.0F, vl);
      const auto inv_w = __riscv_vfdiv_vv_f32m4(ones, weight, vl);
      const auto source_x = __riscv_vfmul_vv_f32m4(sx_num, inv_w, vl);
      const auto source_y = __riscv_vfmul_vv_f32m4(sy_num, inv_w, vl);
      // floor(x): truncate toward zero, then subtract 1 where frac < 0
      // (bilinear semantics: x0 = floor(x), frac = x - floor(x) in [0,1)).
      const auto sx_trunc =
          __riscv_vfcvt_x_f_v_i32m4(source_x, vl);
      const auto sy_trunc =
          __riscv_vfcvt_x_f_v_i32m4(source_y, vl);
      const auto sx_trunc_f = __riscv_vfcvt_f_x_v_f32m4(sx_trunc, vl);
      const auto sy_trunc_f = __riscv_vfcvt_f_x_v_f32m4(sy_trunc, vl);
      auto sx_frac = __riscv_vfsub_vv_f32m4(source_x, sx_trunc_f, vl);
      auto sy_frac = __riscv_vfsub_vv_f32m4(source_y, sy_trunc_f, vl);
      const auto sx_neg = __riscv_vmflt_vf_f32m4_b8(sx_frac, 0.0F, vl);
      const auto sy_neg = __riscv_vmflt_vf_f32m4_b8(sy_frac, 0.0F, vl);
      const auto sx_floor = __riscv_vmerge_vvm_i32m4(
          sx_trunc,
          __riscv_vadd_vx_i32m4(
              __riscv_vmax_vx_i32m4(
                  sx_trunc, std::numeric_limits<int>::lowest() + 1, vl),
              -1, vl),
          sx_neg, vl);
      const auto sy_floor = __riscv_vmerge_vvm_i32m4(
          sy_trunc,
          __riscv_vadd_vx_i32m4(
              __riscv_vmax_vx_i32m4(
                  sy_trunc, std::numeric_limits<int>::lowest() + 1, vl),
              -1, vl),
          sy_neg, vl);
      sx_frac = __riscv_vmerge_vvm_f32m4(
          sx_frac, __riscv_vfadd_vf_f32m4(sx_frac, 1.0F, vl), sx_neg, vl);
      sy_frac = __riscv_vmerge_vvm_f32m4(
          sy_frac, __riscv_vfadd_vf_f32m4(sy_frac, 1.0F, vl), sy_neg, vl);
      // Replicate border: keep the raw floor indices (they may be negative
      // or one past the edge) for the x1/y1 neighbours, and clamp only when
      // building the gather offsets.  This matches the reference semantics
      // where ix1 = ix0 + 1 is computed before border handling.
      const auto sx1_raw = __riscv_vadd_vx_i32m4(
          __riscv_vmin_vx_i32m4(sx_floor, std::numeric_limits<int>::max() - 1,
                                vl),
          1, vl);
      const auto sy1_raw = __riscv_vadd_vx_i32m4(
          __riscv_vmin_vx_i32m4(sy_floor, std::numeric_limits<int>::max() - 1,
                                vl),
          1, vl);
      const auto sx_clamped = __riscv_vmax_vx_i32m4(
          __riscv_vmin_vx_i32m4(sx_floor, static_cast<int32_t>(src_width - 1),
                                vl),
          0, vl);
      const auto sy_clamped = __riscv_vmax_vx_i32m4(
          __riscv_vmin_vx_i32m4(sy_floor, static_cast<int32_t>(src_height - 1),
                                vl),
          0, vl);
      const auto sx1 = __riscv_vmax_vx_i32m4(
          __riscv_vmin_vx_i32m4(sx1_raw, static_cast<int32_t>(src_width - 1),
                                vl),
          0, vl);
      const auto sy1 = __riscv_vmax_vx_i32m4(
          __riscv_vmin_vx_i32m4(sy1_raw, static_cast<int32_t>(src_height - 1),
                                vl),
          0, vl);
      const auto xfrac = __riscv_vfcvt_xu_f_v_u32m4(
          __riscv_vfmul_vf_f32m4(
              __riscv_vfmax_vf_f32m4(sx_frac, 0.0F, vl),
              static_cast<float>(kFractionScale), vl),
          vl);
      const auto yfrac = __riscv_vfcvt_xu_f_v_u32m4(
          __riscv_vfmul_vf_f32m4(
              __riscv_vfmax_vf_f32m4(sy_frac, 0.0F, vl),
              static_cast<float>(kFractionScale), vl),
          vl);
      const auto nxfrac = __riscv_vrsub_vx_u32m4(
          xfrac, kFractionScale, vl);
      const auto nyfrac = __riscv_vrsub_vx_u32m4(
          yfrac, kFractionScale, vl);
      const auto row0 = __riscv_vmul_vx_u32m4(
          __riscv_vreinterpret_v_i32m4_u32m4(sy_clamped),
          static_cast<uint32_t>(src_stride), vl);
      const auto row1 = __riscv_vmul_vx_u32m4(
          __riscv_vreinterpret_v_i32m4_u32m4(sy1),
          static_cast<uint32_t>(src_stride), vl);
      const auto col0 = __riscv_vreinterpret_v_i32m4_u32m4(sx_clamped);
      const auto col1 = __riscv_vreinterpret_v_i32m4_u32m4(sx1);
      const auto idx_a = __riscv_vadd_vv_u32m4(row0, col0, vl);
      const auto idx_b = __riscv_vadd_vv_u32m4(row0, col1, vl);
      const auto idx_c = __riscv_vadd_vv_u32m4(row1, col0, vl);
      const auto idx_d = __riscv_vadd_vv_u32m4(row1, col1, vl);
      const auto a = __riscv_vluxei32_v_u8m1(src, idx_a, vl);
      const auto b = __riscv_vluxei32_v_u8m1(src, idx_b, vl);
      const auto c = __riscv_vluxei32_v_u8m1(src, idx_c, vl);
      const auto d = __riscv_vluxei32_v_u8m1(src, idx_d, vl);
      const auto zero = __riscv_vmv_v_x_u8m1(0, vl);
      const auto a16 = __riscv_vwaddu_vv_u16m2(a, zero, vl);
      const auto b16 = __riscv_vwaddu_vv_u16m2(b, zero, vl);
      const auto c16 = __riscv_vwaddu_vv_u16m2(c, zero, vl);
      const auto d16 = __riscv_vwaddu_vv_u16m2(d, zero, vl);
      // GCC 14 (__riscv_v_intrinsic >= 12000) added the vxrm rounding-mode
      // argument to vnclip*; GCC 13 only has the 3-operand form.  Pass
      // __RISCV_VXRM_RNU (vxrm=0) explicitly; shift=0 means vxrm does not
      // affect the result, so both toolchains are identical here.
#if __riscv_v_intrinsic >= 12000
      const auto xfrac16 = __riscv_vnclipu_wx_u16m2(xfrac, 0, __RISCV_VXRM_RNU, vl);
      const auto yfrac16 = __riscv_vnclipu_wx_u16m2(yfrac, 0, __RISCV_VXRM_RNU, vl);
      const auto nxfrac16 = __riscv_vnclipu_wx_u16m2(nxfrac, 0, __RISCV_VXRM_RNU, vl);
      const auto nyfrac16 = __riscv_vnclipu_wx_u16m2(nyfrac, 0, __RISCV_VXRM_RNU, vl);
#else
      const auto xfrac16 = __riscv_vnclipu_wx_u16m2(xfrac, 0, vl);
      const auto yfrac16 = __riscv_vnclipu_wx_u16m2(yfrac, 0, vl);
      const auto nxfrac16 = __riscv_vnclipu_wx_u16m2(nxfrac, 0, vl);
      const auto nyfrac16 = __riscv_vnclipu_wx_u16m2(nyfrac, 0, vl);
#endif
      const auto line0 = __riscv_vadd_vv_u16m2(
          __riscv_vmul_vv_u16m2(nxfrac16, a16, vl),
          __riscv_vmul_vv_u16m2(xfrac16, b16, vl), vl);
      const auto line1 = __riscv_vadd_vv_u16m2(
          __riscv_vmul_vv_u16m2(nxfrac16, c16, vl),
          __riscv_vmul_vv_u16m2(xfrac16, d16, vl), vl);
      auto value = __riscv_vadd_vv_u32m4(
          __riscv_vwmulu_vv_u32m4(line0, nyfrac16, vl),
          __riscv_vwmulu_vv_u32m4(line1, yfrac16, vl), vl);
      value = __riscv_vadd_vx_u32m4(
          value, (kFractionScale * kFractionScale) / 2, vl);
      const auto value16 = __riscv_vnsrl_wx_u16m2(value, 2 * kFractionBits, vl);
      const auto value8 = __riscv_vnsrl_wx_u8m1(value16, 0, vl);
      __riscv_vse8_v_u8m1(dst_row + x, value8, vl);
      x += vl;
    }
  }
  return true;
}

bool remap_f32_u8_nearest_replicate_rvv(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    uint8_t *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    const float *mapx, size_t mapx_stride, const float *mapy,
    size_t mapy_stride) {
  if (!gather_offsets_fit_u32(src_stride, src_width, src_height, 1, 1)) {
    return false;
  }
  for (size_t y = 0; y != dst_height; ++y) {
    const auto *mapx_row = reinterpret_cast<const float *>(
        reinterpret_cast<const uint8_t *>(mapx) + y * mapx_stride);
    const auto *mapy_row = reinterpret_cast<const float *>(
        reinterpret_cast<const uint8_t *>(mapy) + y * mapy_stride);
    auto *dst_row = dst + y * dst_stride;
    for (size_t x = 0; x < dst_width;) {
      const size_t vl = __riscv_vsetvl_e8m1(
          std::min(dst_width - x, size_t{128}));
      const auto map_x = __riscv_vle32_v_f32m4(mapx_row + x, vl);
      const auto map_y = __riscv_vle32_v_f32m4(mapy_row + x, vl);
      const auto not_nan_x = __riscv_vmfeq_vv_f32m4_b8(map_x, map_x, vl);
      const auto not_nan_y = __riscv_vmfeq_vv_f32m4_b8(map_y, map_y, vl);
      const auto zero = __riscv_vfmv_v_f_f32m4(0.0F, vl);
      const auto safe_x = __riscv_vmerge_vvm_f32m4(
          zero, map_x, not_nan_x, vl);
      const auto safe_y = __riscv_vmerge_vvm_f32m4(
          zero, map_y, not_nan_y, vl);
      const auto half = __riscv_vfmv_v_f_f32m4(0.5F, vl);
      const auto rounded_x = __riscv_vfcvt_rtz_x_f_v_i32m4(
          __riscv_vfadd_vv_f32m4(
              safe_x, __riscv_vfsgnj_vv_f32m4(half, safe_x, vl), vl), vl);
      const auto rounded_y = __riscv_vfcvt_rtz_x_f_v_i32m4(
          __riscv_vfadd_vv_f32m4(
              safe_y, __riscv_vfsgnj_vv_f32m4(half, safe_y, vl), vl), vl);
      const auto sx = __riscv_vmax_vx_i32m4(
          __riscv_vmin_vx_i32m4(rounded_x,
                                static_cast<int32_t>(src_width - 1), vl),
          0, vl);
      const auto sy = __riscv_vmax_vx_i32m4(
          __riscv_vmin_vx_i32m4(rounded_y,
                                static_cast<int32_t>(src_height - 1), vl),
          0, vl);
      const auto row_offset = __riscv_vmul_vx_u32m4(
          __riscv_vreinterpret_v_i32m4_u32m4(sy),
          static_cast<uint32_t>(src_stride), vl);
      const auto indices = __riscv_vadd_vv_u32m4(
          row_offset, __riscv_vreinterpret_v_i32m4_u32m4(sx), vl);
      const auto values = __riscv_vluxei32_v_u8m1(src, indices, vl);
      __riscv_vse8_v_u8m1(dst_row + x, values, vl);
      x += vl;
    }
  }
  return true;
}

bool remap_f32_u16_nearest_replicate_rvv(
    const uint16_t *src, size_t src_stride, size_t src_width,
    size_t src_height, uint16_t *dst, size_t dst_stride, size_t dst_width,
    size_t dst_height, const float *mapx, size_t mapx_stride,
    const float *mapy, size_t mapy_stride) {
  if (!gather_offsets_fit_u32(src_stride, src_width, src_height,
                              sizeof(uint16_t), sizeof(uint16_t))) {
    return false;
  }
  for (size_t y = 0; y != dst_height; ++y) {
    const auto *mapx_row = reinterpret_cast<const float *>(
        reinterpret_cast<const uint8_t *>(mapx) + y * mapx_stride);
    const auto *mapy_row = reinterpret_cast<const float *>(
        reinterpret_cast<const uint8_t *>(mapy) + y * mapy_stride);
    auto *dst_row = reinterpret_cast<uint16_t *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t x = 0; x < dst_width;) {
      const size_t vl = __riscv_vsetvl_e16m1(
          std::min(dst_width - x, size_t{64}));
      const auto map_x = __riscv_vle32_v_f32m2(mapx_row + x, vl);
      const auto map_y = __riscv_vle32_v_f32m2(mapy_row + x, vl);
      const auto not_nan_x = __riscv_vmfeq_vv_f32m2_b16(map_x, map_x, vl);
      const auto not_nan_y = __riscv_vmfeq_vv_f32m2_b16(map_y, map_y, vl);
      const auto zero = __riscv_vfmv_v_f_f32m2(0.0F, vl);
      const auto safe_x = __riscv_vmerge_vvm_f32m2(
          zero, map_x, not_nan_x, vl);
      const auto safe_y = __riscv_vmerge_vvm_f32m2(
          zero, map_y, not_nan_y, vl);
      const auto half = __riscv_vfmv_v_f_f32m2(0.5F, vl);
      const auto rounded_x = __riscv_vfcvt_rtz_x_f_v_i32m2(
          __riscv_vfadd_vv_f32m2(
              safe_x, __riscv_vfsgnj_vv_f32m2(half, safe_x, vl), vl), vl);
      const auto rounded_y = __riscv_vfcvt_rtz_x_f_v_i32m2(
          __riscv_vfadd_vv_f32m2(
              safe_y, __riscv_vfsgnj_vv_f32m2(half, safe_y, vl), vl), vl);
      const auto sx = __riscv_vmax_vx_i32m2(
          __riscv_vmin_vx_i32m2(rounded_x,
                                static_cast<int32_t>(src_width - 1), vl),
          0, vl);
      const auto sy = __riscv_vmax_vx_i32m2(
          __riscv_vmin_vx_i32m2(rounded_y,
                                static_cast<int32_t>(src_height - 1), vl),
          0, vl);
      const auto row_offset = __riscv_vmul_vx_u32m2(
          __riscv_vreinterpret_v_i32m2_u32m2(sy),
          static_cast<uint32_t>(src_stride), vl);
      const auto col_offset = __riscv_vmul_vx_u32m2(
          __riscv_vreinterpret_v_i32m2_u32m2(sx), sizeof(uint16_t), vl);
      const auto indices = __riscv_vadd_vv_u32m2(row_offset, col_offset, vl);
      const auto values = __riscv_vluxei32_v_u16m1(src, indices, vl);
      __riscv_vse16_v_u16m1(dst_row + x, values, vl);
      x += vl;
    }
  }
  return true;
}

bool remap_f32_u16_linear_replicate_rvv(
    const uint16_t *src, size_t src_stride, size_t src_width,
    size_t src_height, uint16_t *dst, size_t dst_stride, size_t dst_width,
    size_t dst_height, const float *mapx, size_t mapx_stride,
    const float *mapy, size_t mapy_stride) {
  if (!gather_offsets_fit_u32(src_stride, src_width, src_height,
                              sizeof(uint16_t), sizeof(uint16_t))) {
    return false;
  }
  std::array<uint16_t, 64> values_a{};
  std::array<uint16_t, 64> values_b{};
  std::array<uint16_t, 64> values_c{};
  std::array<uint16_t, 64> values_d{};
  std::array<float, 64> xfrac{};
  std::array<float, 64> yfrac{};

  for (size_t y = 0; y != dst_height; ++y) {
    const auto *mapx_row = reinterpret_cast<const float *>(
        reinterpret_cast<const uint8_t *>(mapx) + y * mapx_stride);
    const auto *mapy_row = reinterpret_cast<const float *>(
        reinterpret_cast<const uint8_t *>(mapy) + y * mapy_stride);
    auto *dst_row = reinterpret_cast<uint16_t *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t x = 0; x < dst_width;) {
      const size_t vl = __riscv_vsetvl_e16m1(
          std::min(dst_width - x, size_t{64}));
      const auto map_x = __riscv_vle32_v_f32m2(mapx_row + x, vl);
      const auto map_y = __riscv_vle32_v_f32m2(mapy_row + x, vl);
      const auto not_nan_x = __riscv_vmfeq_vv_f32m2_b16(map_x, map_x, vl);
      const auto not_nan_y = __riscv_vmfeq_vv_f32m2_b16(map_y, map_y, vl);
      const auto zero = __riscv_vfmv_v_f_f32m2(0.0F, vl);
      const auto safe_x = __riscv_vmerge_vvm_f32m2(
          zero, map_x, not_nan_x, vl);
      const auto safe_y = __riscv_vmerge_vvm_f32m2(
          zero, map_y, not_nan_y, vl);
      const auto trunc_x = __riscv_vfcvt_rtz_x_f_v_i32m2(safe_x, vl);
      const auto trunc_y = __riscv_vfcvt_rtz_x_f_v_i32m2(safe_y, vl);
      const auto trunc_x_f = __riscv_vfcvt_f_x_v_f32m2(trunc_x, vl);
      const auto trunc_y_f = __riscv_vfcvt_f_x_v_f32m2(trunc_y, vl);
      const auto finite_x = __riscv_vmflt_vf_f32m2_b16(
          __riscv_vfsgnjx_vv_f32m2(map_x, map_x, vl),
          std::numeric_limits<float>::infinity(), vl);
      const auto finite_y = __riscv_vmflt_vf_f32m2_b16(
          __riscv_vfsgnjx_vv_f32m2(map_y, map_y, vl),
          std::numeric_limits<float>::infinity(), vl);
      auto frac_x = __riscv_vfsub_vv_f32m2(safe_x, trunc_x_f, vl);
      auto frac_y = __riscv_vfsub_vv_f32m2(safe_y, trunc_y_f, vl);
      frac_x = __riscv_vmerge_vvm_f32m2(zero, frac_x, finite_x, vl);
      frac_y = __riscv_vmerge_vvm_f32m2(zero, frac_y, finite_y, vl);
      const auto neg_x = __riscv_vmflt_vf_f32m2_b16(frac_x, 0.0F, vl);
      const auto neg_y = __riscv_vmflt_vf_f32m2_b16(frac_y, 0.0F, vl);
      auto raw_x = __riscv_vmerge_vvm_i32m2(
          trunc_x,
          __riscv_vadd_vx_i32m2(
              __riscv_vmax_vx_i32m2(
                  trunc_x, std::numeric_limits<int>::lowest() + 1, vl),
              -1, vl),
          neg_x, vl);
      auto raw_y = __riscv_vmerge_vvm_i32m2(
          trunc_y,
          __riscv_vadd_vx_i32m2(
              __riscv_vmax_vx_i32m2(
                  trunc_y, std::numeric_limits<int>::lowest() + 1, vl),
              -1, vl),
          neg_y, vl);
      frac_x = __riscv_vmerge_vvm_f32m2(
          frac_x, __riscv_vfadd_vf_f32m2(frac_x, 1.0F, vl), neg_x, vl);
      frac_y = __riscv_vmerge_vvm_f32m2(
          frac_y, __riscv_vfadd_vf_f32m2(frac_y, 1.0F, vl), neg_y, vl);
      raw_x = __riscv_vmin_vx_i32m2(raw_x, std::numeric_limits<int>::max() - 1,
                                    vl);
      raw_y = __riscv_vmin_vx_i32m2(raw_y, std::numeric_limits<int>::max() - 1,
                                    vl);
      const auto x0 = __riscv_vmin_vx_i32m2(
          __riscv_vmax_vx_i32m2(raw_x, 0, vl),
          static_cast<int32_t>(src_width - 1), vl);
      const auto y0 = __riscv_vmin_vx_i32m2(
          __riscv_vmax_vx_i32m2(raw_y, 0, vl),
          static_cast<int32_t>(src_height - 1), vl);
      const auto x1 = __riscv_vmin_vx_i32m2(
          __riscv_vmax_vx_i32m2(__riscv_vadd_vx_i32m2(raw_x, 1, vl), 0, vl),
          static_cast<int32_t>(src_width - 1), vl);
      const auto y1 = __riscv_vmin_vx_i32m2(
          __riscv_vmax_vx_i32m2(__riscv_vadd_vx_i32m2(raw_y, 1, vl), 0, vl),
          static_cast<int32_t>(src_height - 1), vl);
      const auto row0 = __riscv_vmul_vx_u32m2(
          __riscv_vreinterpret_v_i32m2_u32m2(y0),
          static_cast<uint32_t>(src_stride), vl);
      const auto row1 = __riscv_vmul_vx_u32m2(
          __riscv_vreinterpret_v_i32m2_u32m2(y1),
          static_cast<uint32_t>(src_stride), vl);
      const auto col0 = __riscv_vmul_vx_u32m2(
          __riscv_vreinterpret_v_i32m2_u32m2(x0), sizeof(uint16_t), vl);
      const auto col1 = __riscv_vmul_vx_u32m2(
          __riscv_vreinterpret_v_i32m2_u32m2(x1), sizeof(uint16_t), vl);
      const auto indices_a = __riscv_vadd_vv_u32m2(row0, col0, vl);
      const auto indices_b = __riscv_vadd_vv_u32m2(row0, col1, vl);
      const auto indices_c = __riscv_vadd_vv_u32m2(row1, col0, vl);
      const auto indices_d = __riscv_vadd_vv_u32m2(row1, col1, vl);
      __riscv_vse32_v_f32m2(xfrac.data(), frac_x, vl);
      __riscv_vse32_v_f32m2(yfrac.data(), frac_y, vl);
      __riscv_vse16_v_u16m1(
          values_a.data(), __riscv_vluxei32_v_u16m1(src, indices_a, vl), vl);
      __riscv_vse16_v_u16m1(
          values_b.data(), __riscv_vluxei32_v_u16m1(src, indices_b, vl), vl);
      __riscv_vse16_v_u16m1(
          values_c.data(), __riscv_vluxei32_v_u16m1(src, indices_c, vl), vl);
      __riscv_vse16_v_u16m1(
          values_d.data(), __riscv_vluxei32_v_u16m1(src, indices_d, vl), vl);
      for (size_t lane = 0; lane != vl; ++lane) {
        const double line0 = static_cast<double>(values_a[lane]) +
                             (static_cast<double>(values_b[lane]) -
                              static_cast<double>(values_a[lane])) *
                                 xfrac[lane];
        const double line1 = static_cast<double>(values_c[lane]) +
                             (static_cast<double>(values_d[lane]) -
                              static_cast<double>(values_c[lane])) *
                                 xfrac[lane];
        const long rounded = std::lround(
            line0 + (line1 - line0) * static_cast<double>(yfrac[lane]));
        dst_row[x + lane] = static_cast<uint16_t>(std::clamp<long>(
            rounded, 0, std::numeric_limits<uint16_t>::max()));
      }
      x += vl;
    }
  }
  return true;
}

bool remap_f32_u8_linear_replicate_rvv(
    const uint8_t *src, size_t src_stride, size_t src_width,
    size_t src_height, uint8_t *dst, size_t dst_stride, size_t dst_width,
    size_t dst_height, const float *mapx, size_t mapx_stride,
    const float *mapy, size_t mapy_stride) {
  if (!gather_offsets_fit_u32(src_stride, src_width, src_height, 1, 1)) {
    return false;
  }
  std::array<uint8_t, 128> values_a{};
  std::array<uint8_t, 128> values_b{};
  std::array<uint8_t, 128> values_c{};
  std::array<uint8_t, 128> values_d{};
  std::array<float, 128> xfrac{};
  std::array<float, 128> yfrac{};

  for (size_t y = 0; y != dst_height; ++y) {
    const auto *mapx_row = reinterpret_cast<const float *>(
        reinterpret_cast<const uint8_t *>(mapx) + y * mapx_stride);
    const auto *mapy_row = reinterpret_cast<const float *>(
        reinterpret_cast<const uint8_t *>(mapy) + y * mapy_stride);
    auto *dst_row = dst + y * dst_stride;
    for (size_t x = 0; x < dst_width;) {
      const size_t vl = __riscv_vsetvl_e8m1(
          std::min(dst_width - x, size_t{128}));
      const auto map_x = __riscv_vle32_v_f32m4(mapx_row + x, vl);
      const auto map_y = __riscv_vle32_v_f32m4(mapy_row + x, vl);
      const auto not_nan_x = __riscv_vmfeq_vv_f32m4_b8(map_x, map_x, vl);
      const auto not_nan_y = __riscv_vmfeq_vv_f32m4_b8(map_y, map_y, vl);
      const auto zero = __riscv_vfmv_v_f_f32m4(0.0F, vl);
      const auto safe_x = __riscv_vmerge_vvm_f32m4(
          zero, map_x, not_nan_x, vl);
      const auto safe_y = __riscv_vmerge_vvm_f32m4(
          zero, map_y, not_nan_y, vl);
      const auto trunc_x = __riscv_vfcvt_rtz_x_f_v_i32m4(safe_x, vl);
      const auto trunc_y = __riscv_vfcvt_rtz_x_f_v_i32m4(safe_y, vl);
      const auto trunc_x_f = __riscv_vfcvt_f_x_v_f32m4(trunc_x, vl);
      const auto trunc_y_f = __riscv_vfcvt_f_x_v_f32m4(trunc_y, vl);
      const auto finite_x = __riscv_vmflt_vf_f32m4_b8(
          __riscv_vfsgnjx_vv_f32m4(map_x, map_x, vl),
          std::numeric_limits<float>::infinity(), vl);
      const auto finite_y = __riscv_vmflt_vf_f32m4_b8(
          __riscv_vfsgnjx_vv_f32m4(map_y, map_y, vl),
          std::numeric_limits<float>::infinity(), vl);
      auto frac_x = __riscv_vfsub_vv_f32m4(safe_x, trunc_x_f, vl);
      auto frac_y = __riscv_vfsub_vv_f32m4(safe_y, trunc_y_f, vl);
      frac_x = __riscv_vmerge_vvm_f32m4(zero, frac_x, finite_x, vl);
      frac_y = __riscv_vmerge_vvm_f32m4(zero, frac_y, finite_y, vl);
      const auto neg_x = __riscv_vmflt_vf_f32m4_b8(frac_x, 0.0F, vl);
      const auto neg_y = __riscv_vmflt_vf_f32m4_b8(frac_y, 0.0F, vl);
      auto raw_x = __riscv_vmerge_vvm_i32m4(
          trunc_x,
          __riscv_vadd_vx_i32m4(
              __riscv_vmax_vx_i32m4(
                  trunc_x, std::numeric_limits<int>::lowest() + 1, vl),
              -1, vl),
          neg_x, vl);
      auto raw_y = __riscv_vmerge_vvm_i32m4(
          trunc_y,
          __riscv_vadd_vx_i32m4(
              __riscv_vmax_vx_i32m4(
                  trunc_y, std::numeric_limits<int>::lowest() + 1, vl),
              -1, vl),
          neg_y, vl);
      frac_x = __riscv_vmerge_vvm_f32m4(
          frac_x, __riscv_vfadd_vf_f32m4(frac_x, 1.0F, vl), neg_x, vl);
      frac_y = __riscv_vmerge_vvm_f32m4(
          frac_y, __riscv_vfadd_vf_f32m4(frac_y, 1.0F, vl), neg_y, vl);
      raw_x = __riscv_vmin_vx_i32m4(
          raw_x, std::numeric_limits<int>::max() - 1, vl);
      raw_y = __riscv_vmin_vx_i32m4(
          raw_y, std::numeric_limits<int>::max() - 1, vl);
      const auto x0 = __riscv_vmin_vx_i32m4(
          __riscv_vmax_vx_i32m4(raw_x, 0, vl),
          static_cast<int32_t>(src_width - 1), vl);
      const auto y0 = __riscv_vmin_vx_i32m4(
          __riscv_vmax_vx_i32m4(raw_y, 0, vl),
          static_cast<int32_t>(src_height - 1), vl);
      const auto x1 = __riscv_vmin_vx_i32m4(
          __riscv_vmax_vx_i32m4(__riscv_vadd_vx_i32m4(raw_x, 1, vl), 0, vl),
          static_cast<int32_t>(src_width - 1), vl);
      const auto y1 = __riscv_vmin_vx_i32m4(
          __riscv_vmax_vx_i32m4(__riscv_vadd_vx_i32m4(raw_y, 1, vl), 0, vl),
          static_cast<int32_t>(src_height - 1), vl);
      const auto row0 = __riscv_vmul_vx_u32m4(
          __riscv_vreinterpret_v_i32m4_u32m4(y0),
          static_cast<uint32_t>(src_stride), vl);
      const auto row1 = __riscv_vmul_vx_u32m4(
          __riscv_vreinterpret_v_i32m4_u32m4(y1),
          static_cast<uint32_t>(src_stride), vl);
      const auto indices_a = __riscv_vadd_vv_u32m4(
          row0, __riscv_vreinterpret_v_i32m4_u32m4(x0), vl);
      const auto indices_b = __riscv_vadd_vv_u32m4(
          row0, __riscv_vreinterpret_v_i32m4_u32m4(x1), vl);
      const auto indices_c = __riscv_vadd_vv_u32m4(
          row1, __riscv_vreinterpret_v_i32m4_u32m4(x0), vl);
      const auto indices_d = __riscv_vadd_vv_u32m4(
          row1, __riscv_vreinterpret_v_i32m4_u32m4(x1), vl);
      __riscv_vse32_v_f32m4(xfrac.data(), frac_x, vl);
      __riscv_vse32_v_f32m4(yfrac.data(), frac_y, vl);
      __riscv_vse8_v_u8m1(
          values_a.data(), __riscv_vluxei32_v_u8m1(src, indices_a, vl), vl);
      __riscv_vse8_v_u8m1(
          values_b.data(), __riscv_vluxei32_v_u8m1(src, indices_b, vl), vl);
      __riscv_vse8_v_u8m1(
          values_c.data(), __riscv_vluxei32_v_u8m1(src, indices_c, vl), vl);
      __riscv_vse8_v_u8m1(
          values_d.data(), __riscv_vluxei32_v_u8m1(src, indices_d, vl), vl);
      for (size_t lane = 0; lane != vl; ++lane) {
        const double line0 = static_cast<double>(values_a[lane]) +
                             (static_cast<double>(values_b[lane]) -
                              static_cast<double>(values_a[lane])) *
                                 xfrac[lane];
        const double line1 = static_cast<double>(values_c[lane]) +
                             (static_cast<double>(values_d[lane]) -
                              static_cast<double>(values_c[lane])) *
                                 xfrac[lane];
        const long rounded = std::lround(
            line0 + (line1 - line0) * static_cast<double>(yfrac[lane]));
        dst_row[x + lane] = static_cast<uint8_t>(std::clamp<long>(
            rounded, 0, std::numeric_limits<uint8_t>::max()));
      }
      x += vl;
    }
  }
  return true;
}

bool remap_s16point5_u8_replicate_rvv(
    const uint8_t *src, size_t src_stride, size_t src_width,
    size_t src_height, uint8_t *dst, size_t dst_stride, size_t dst_width,
    size_t dst_height, const int16_t *mapxy, size_t mapxy_stride,
    const uint16_t *mapfrac, size_t mapfrac_stride) {
  if (!gather_offsets_fit_u32(src_stride, src_width, src_height, 1, 1)) {
    return false;
  }
  for (size_t y = 0; y != dst_height; ++y) {
    const auto *mapxy_row = reinterpret_cast<const int16_t *>(
        reinterpret_cast<const uint8_t *>(mapxy) + y * mapxy_stride);
    const auto *mapfrac_row = reinterpret_cast<const uint16_t *>(
        reinterpret_cast<const uint8_t *>(mapfrac) + y * mapfrac_stride);
    auto *dst_row = dst + y * dst_stride;
    for (size_t x = 0; x < dst_width;) {
      const size_t vl = __riscv_vsetvl_e8m1(
          std::min(dst_width - x, size_t{128}));
      const auto map_x = __riscv_vlse16_v_i16m2(
          mapxy_row + 2 * x, static_cast<ptrdiff_t>(4), vl);
      const auto map_y = __riscv_vlse16_v_i16m2(
          mapxy_row + 2 * x + 1, static_cast<ptrdiff_t>(4), vl);
      const auto frac = __riscv_vle16_v_u16m2(mapfrac_row + x, vl);
      const auto zero16 = __riscv_vmv_v_x_u16m2(0, vl);
      const auto xfrac_raw = __riscv_vand_vx_u16m2(
          frac, REMAP16POINT5_FRAC_MAX - 1, vl);
      const auto yfrac_raw = __riscv_vand_vx_u16m2(
          __riscv_vsrl_vx_u16m2(frac, REMAP16POINT5_FRAC_BITS, vl),
          REMAP16POINT5_FRAC_MAX - 1, vl);
      const auto xfrac16 = __riscv_vmerge_vvm_u16m2(
          xfrac_raw, zero16,
          __riscv_vmslt_vx_i16m2_b8(map_x, 0, vl), vl);
      const auto yfrac16 = __riscv_vmerge_vvm_u16m2(
          yfrac_raw, zero16,
          __riscv_vmslt_vx_i16m2_b8(map_y, 0, vl), vl);
      const auto nxfrac16 = __riscv_vrsub_vx_u16m2(
          xfrac16, REMAP16POINT5_FRAC_MAX, vl);
      const auto nyfrac16 = __riscv_vrsub_vx_u16m2(
          yfrac16, REMAP16POINT5_FRAC_MAX, vl);
      const auto x0 = __riscv_vmin_vx_i32m4(
          __riscv_vmax_vx_i32m4(__riscv_vsext_vf2_i32m4(map_x, vl), 0, vl),
          static_cast<int32_t>(src_width - 1), vl);
      const auto y0 = __riscv_vmin_vx_i32m4(
          __riscv_vmax_vx_i32m4(__riscv_vsext_vf2_i32m4(map_y, vl), 0, vl),
          static_cast<int32_t>(src_height - 1), vl);
      const auto x1 = __riscv_vmin_vx_i32m4(
          __riscv_vadd_vx_i32m4(x0, 1, vl),
          static_cast<int32_t>(src_width - 1), vl);
      const auto y1 = __riscv_vmin_vx_i32m4(
          __riscv_vadd_vx_i32m4(y0, 1, vl),
          static_cast<int32_t>(src_height - 1), vl);
      const auto row0 = __riscv_vmul_vx_u32m4(
          __riscv_vreinterpret_v_i32m4_u32m4(y0),
          static_cast<uint32_t>(src_stride), vl);
      const auto row1 = __riscv_vmul_vx_u32m4(
          __riscv_vreinterpret_v_i32m4_u32m4(y1),
          static_cast<uint32_t>(src_stride), vl);
      const auto indices_a = __riscv_vadd_vv_u32m4(
          row0, __riscv_vreinterpret_v_i32m4_u32m4(x0), vl);
      const auto indices_b = __riscv_vadd_vv_u32m4(
          row0, __riscv_vreinterpret_v_i32m4_u32m4(x1), vl);
      const auto indices_c = __riscv_vadd_vv_u32m4(
          row1, __riscv_vreinterpret_v_i32m4_u32m4(x0), vl);
      const auto indices_d = __riscv_vadd_vv_u32m4(
          row1, __riscv_vreinterpret_v_i32m4_u32m4(x1), vl);
      const auto a = __riscv_vluxei32_v_u8m1(src, indices_a, vl);
      const auto b = __riscv_vluxei32_v_u8m1(src, indices_b, vl);
      const auto c = __riscv_vluxei32_v_u8m1(src, indices_c, vl);
      const auto d = __riscv_vluxei32_v_u8m1(src, indices_d, vl);
      const auto zero8 = __riscv_vmv_v_x_u8m1(0, vl);
      const auto a16 = __riscv_vwaddu_vv_u16m2(a, zero8, vl);
      const auto b16 = __riscv_vwaddu_vv_u16m2(b, zero8, vl);
      const auto c16 = __riscv_vwaddu_vv_u16m2(c, zero8, vl);
      const auto d16 = __riscv_vwaddu_vv_u16m2(d, zero8, vl);
      const auto line0 = __riscv_vadd_vv_u16m2(
          __riscv_vmul_vv_u16m2(nxfrac16, a16, vl),
          __riscv_vmul_vv_u16m2(xfrac16, b16, vl), vl);
      const auto line1 = __riscv_vadd_vv_u16m2(
          __riscv_vmul_vv_u16m2(nxfrac16, c16, vl),
          __riscv_vmul_vv_u16m2(xfrac16, d16, vl), vl);
      auto value = __riscv_vadd_vv_u32m4(
          __riscv_vwmulu_vv_u32m4(line0, nyfrac16, vl),
          __riscv_vwmulu_vv_u32m4(line1, yfrac16, vl), vl);
      value = __riscv_vadd_vx_u32m4(
          value, REMAP16POINT5_FRAC_MAX_SQUARE / 2, vl);
      const auto value16 = __riscv_vnsrl_wx_u16m2(
          value, 2 * REMAP16POINT5_FRAC_BITS, vl);
      __riscv_vse8_v_u8m1(
          dst_row + x, __riscv_vnsrl_wx_u8m1(value16, 0, vl), vl);
      x += vl;
    }
  }
  return true;
}

bool remap_s16point5_u16_replicate_rvv(
    const uint16_t *src, size_t src_stride, size_t src_width,
    size_t src_height, uint16_t *dst, size_t dst_stride, size_t dst_width,
    size_t dst_height, const int16_t *mapxy, size_t mapxy_stride,
    const uint16_t *mapfrac, size_t mapfrac_stride) {
  if (!gather_offsets_fit_u32(src_stride, src_width, src_height,
                              sizeof(uint16_t), sizeof(uint16_t))) {
    return false;
  }
  for (size_t y = 0; y != dst_height; ++y) {
    const auto *mapxy_row = reinterpret_cast<const int16_t *>(
        reinterpret_cast<const uint8_t *>(mapxy) + y * mapxy_stride);
    const auto *mapfrac_row = reinterpret_cast<const uint16_t *>(
        reinterpret_cast<const uint8_t *>(mapfrac) + y * mapfrac_stride);
    auto *dst_row = reinterpret_cast<uint16_t *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t x = 0; x < dst_width;) {
      const size_t vl = __riscv_vsetvl_e16m2(
          std::min(dst_width - x, size_t{64}));
      const auto map_x = __riscv_vlse16_v_i16m2(
          mapxy_row + 2 * x, static_cast<ptrdiff_t>(4), vl);
      const auto map_y = __riscv_vlse16_v_i16m2(
          mapxy_row + 2 * x + 1, static_cast<ptrdiff_t>(4), vl);
      const auto frac = __riscv_vle16_v_u16m2(mapfrac_row + x, vl);
      const auto zero = __riscv_vmv_v_x_u16m2(0, vl);
      const auto xfrac_raw = __riscv_vand_vx_u16m2(
          frac, REMAP16POINT5_FRAC_MAX - 1, vl);
      const auto yfrac_raw = __riscv_vand_vx_u16m2(
          __riscv_vsrl_vx_u16m2(frac, REMAP16POINT5_FRAC_BITS, vl),
          REMAP16POINT5_FRAC_MAX - 1, vl);
      const auto xfrac16 = __riscv_vmerge_vvm_u16m2(
          xfrac_raw, zero,
          __riscv_vmslt_vx_i16m2_b8(map_x, 0, vl), vl);
      const auto yfrac16 = __riscv_vmerge_vvm_u16m2(
          yfrac_raw, zero,
          __riscv_vmslt_vx_i16m2_b8(map_y, 0, vl), vl);
      const auto nxfrac16 = __riscv_vrsub_vx_u16m2(
          xfrac16, REMAP16POINT5_FRAC_MAX, vl);
      const auto nyfrac16 = __riscv_vrsub_vx_u16m2(
          yfrac16, REMAP16POINT5_FRAC_MAX, vl);

      const auto x0 = __riscv_vmin_vx_i32m4(
          __riscv_vmax_vx_i32m4(__riscv_vsext_vf2_i32m4(map_x, vl), 0, vl),
          static_cast<int32_t>(src_width - 1), vl);
      const auto y0 = __riscv_vmin_vx_i32m4(
          __riscv_vmax_vx_i32m4(__riscv_vsext_vf2_i32m4(map_y, vl), 0, vl),
          static_cast<int32_t>(src_height - 1), vl);
      const auto x1 = __riscv_vmin_vx_i32m4(
          __riscv_vadd_vx_i32m4(x0, 1, vl),
          static_cast<int32_t>(src_width - 1), vl);
      const auto y1 = __riscv_vmin_vx_i32m4(
          __riscv_vadd_vx_i32m4(y0, 1, vl),
          static_cast<int32_t>(src_height - 1), vl);
      const auto row0 = __riscv_vmul_vx_u32m4(
          __riscv_vreinterpret_v_i32m4_u32m4(y0),
          static_cast<uint32_t>(src_stride), vl);
      const auto row1 = __riscv_vmul_vx_u32m4(
          __riscv_vreinterpret_v_i32m4_u32m4(y1),
          static_cast<uint32_t>(src_stride), vl);
      const auto col0 = __riscv_vmul_vx_u32m4(
          __riscv_vreinterpret_v_i32m4_u32m4(x0), sizeof(uint16_t), vl);
      const auto col1 = __riscv_vmul_vx_u32m4(
          __riscv_vreinterpret_v_i32m4_u32m4(x1), sizeof(uint16_t), vl);
      const auto indices_a = __riscv_vadd_vv_u32m4(row0, col0, vl);
      const auto indices_b = __riscv_vadd_vv_u32m4(row0, col1, vl);
      const auto indices_c = __riscv_vadd_vv_u32m4(row1, col0, vl);
      const auto indices_d = __riscv_vadd_vv_u32m4(row1, col1, vl);
      const auto a = __riscv_vluxei32_v_u16m2(src, indices_a, vl);
      const auto b = __riscv_vluxei32_v_u16m2(src, indices_b, vl);
      const auto c = __riscv_vluxei32_v_u16m2(src, indices_c, vl);
      const auto d = __riscv_vluxei32_v_u16m2(src, indices_d, vl);
      const auto yfrac32 = __riscv_vwaddu_vv_u32m4(yfrac16, zero, vl);
      const auto nyfrac32 = __riscv_vwaddu_vv_u32m4(nyfrac16, zero, vl);
      const auto line0 = __riscv_vadd_vv_u32m4(
          __riscv_vwmulu_vv_u32m4(nxfrac16, a, vl),
          __riscv_vwmulu_vv_u32m4(xfrac16, b, vl), vl);
      const auto line1 = __riscv_vadd_vv_u32m4(
          __riscv_vwmulu_vv_u32m4(nxfrac16, c, vl),
          __riscv_vwmulu_vv_u32m4(xfrac16, d, vl), vl);
      auto value = __riscv_vadd_vv_u64m8(
          __riscv_vwmulu_vv_u64m8(line0, nyfrac32, vl),
          __riscv_vwmulu_vv_u64m8(line1, yfrac32, vl), vl);
      value = __riscv_vadd_vx_u64m8(
          value, REMAP16POINT5_FRAC_MAX_SQUARE / 2, vl);
      const auto value16 = __riscv_vnsrl_wx_u16m2(
          __riscv_vnsrl_wx_u32m4(value, 2 * REMAP16POINT5_FRAC_BITS, vl), 0,
          vl);
      __riscv_vse16_v_u16m2(dst_row + x, value16, vl);
      x += vl;
    }
  }
  return true;
}

#endif

template <typename T>
kleidicv_error_t remap_s16_impl(
    const T *src, size_t src_stride, size_t src_width, size_t src_height,
    T *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    size_t channels, const int16_t *mapxy, size_t mapxy_stride,
    kleidicv_border_type_t border_type, const T *border_value) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, src_height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, dst_height);
  CHECK_POINTER_AND_STRIDE(mapxy, mapxy_stride, dst_height);
  CHECK_IMAGE_SIZE(src_width, src_height);
  CHECK_IMAGE_SIZE(dst_width, dst_height);
  if (border_type == KLEIDICV_BORDER_TYPE_CONSTANT && border_value == nullptr) {
    return KLEIDICV_ERROR_NULL_POINTER;
  }
  if (!remap_s16_is_implemented<T>(src_stride, src_width, src_height,
                                   dst_width, border_type, channels)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

#if defined(__riscv_vector)
  if constexpr (std::is_same_v<T, uint8_t>) {
    if (border_type == KLEIDICV_BORDER_TYPE_REPLICATE) {
      if (remap_s16_u8_replicate_rvv(
              src, src_stride, src_width, src_height, dst, dst_stride,
              dst_width, dst_height, mapxy, mapxy_stride)) {
        return KLEIDICV_OK;
      }
    }
  } else if constexpr (std::is_same_v<T, uint16_t>) {
    if (border_type == KLEIDICV_BORDER_TYPE_REPLICATE) {
      if (remap_s16_u16_replicate_rvv(
              src, src_stride, src_width, src_height, dst, dst_stride,
              dst_width, dst_height, channels, mapxy, mapxy_stride)) {
        return KLEIDICV_OK;
      }
    }
  }
#endif

  for (size_t y = 0; y != dst_height; ++y) {
    const int16_t *map_row = typed_row(mapxy, mapxy_stride, y);
    T *dst_row = typed_row(dst, dst_stride, y);
    for (size_t x = 0; x != dst_width; ++x) {
      const int16_t map_x = map_row[2 * x];
      const int16_t map_y = map_row[2 * x + 1];
      for (size_t c = 0; c != channels; ++c) {
        dst_row[x * channels + c] = border_sample(
            src, src_stride, src_width, src_height, channels, map_x, map_y, c,
            border_type, border_value);
      }
    }
  }
  return KLEIDICV_OK;
}

template <typename T>
kleidicv_error_t remap_s16point5_impl(
    const T *src, size_t src_stride, size_t src_width, size_t src_height,
    T *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    size_t channels, const int16_t *mapxy, size_t mapxy_stride,
    const uint16_t *mapfrac, size_t mapfrac_stride,
    kleidicv_border_type_t border_type, const T *border_value) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, src_height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, dst_height);
  CHECK_POINTER_AND_STRIDE(mapxy, mapxy_stride, dst_height);
  CHECK_POINTER_AND_STRIDE(mapfrac, mapfrac_stride, dst_height);
  CHECK_IMAGE_SIZE(src_width, src_height);
  CHECK_IMAGE_SIZE(dst_width, dst_height);
  if (border_type == KLEIDICV_BORDER_TYPE_CONSTANT && border_value == nullptr) {
    return KLEIDICV_ERROR_NULL_POINTER;
  }
  if (!remap_s16point5_is_implemented<T>(
          src_stride, src_width, src_height, dst_width, border_type, channels)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

#if defined(__riscv_vector)
  if constexpr (std::is_same_v<T, uint8_t>) {
    if (channels == 1 && border_type == KLEIDICV_BORDER_TYPE_REPLICATE &&
        remap_s16point5_u8_replicate_rvv(
            src, src_stride, src_width, src_height, dst, dst_stride, dst_width,
            dst_height, mapxy, mapxy_stride, mapfrac, mapfrac_stride)) {
      return KLEIDICV_OK;
    }
  } else if constexpr (std::is_same_v<T, uint16_t>) {
    if (channels == 1 && border_type == KLEIDICV_BORDER_TYPE_REPLICATE &&
        remap_s16point5_u16_replicate_rvv(
            src, src_stride, src_width, src_height, dst, dst_stride, dst_width,
            dst_height, mapxy, mapxy_stride, mapfrac, mapfrac_stride)) {
      return KLEIDICV_OK;
    }
  }
#endif

  for (size_t y = 0; y != dst_height; ++y) {
    const int16_t *map_row = typed_row(mapxy, mapxy_stride, y);
    const uint16_t *frac_row = typed_row(mapfrac, mapfrac_stride, y);
    T *dst_row = typed_row(dst, dst_stride, y);
    for (size_t x = 0; x != dst_width; ++x) {
      const int x0 = map_row[2 * x];
      const int y0 = map_row[2 * x + 1];
      const float xfrac = static_cast<float>(frac_row[x] & 31) / 32.0F;
      const float yfrac = static_cast<float>((frac_row[x] >> 5) & 31) / 32.0F;
      for (size_t c = 0; c != channels; ++c) {
        dst_row[x * channels + c] = bilinear_sample(
            src, src_stride, src_width, src_height, channels,
            static_cast<float>(x0) + xfrac, static_cast<float>(y0) + yfrac, c,
            border_type, border_value);
      }
    }
  }
  return KLEIDICV_OK;
}

template <typename T>
kleidicv_error_t remap_f32_impl(
    const T *src, size_t src_stride, size_t src_width, size_t src_height,
    T *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    size_t channels, const float *mapx, size_t mapx_stride, const float *mapy,
    size_t mapy_stride, kleidicv_interpolation_type_t interpolation,
    kleidicv_border_type_t border_type, const T *border_value) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, src_height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, dst_height);
  CHECK_POINTER_AND_STRIDE(mapx, mapx_stride, dst_height);
  CHECK_POINTER_AND_STRIDE(mapy, mapy_stride, dst_height);
  CHECK_IMAGE_SIZE(src_width, src_height);
  CHECK_IMAGE_SIZE(dst_width, dst_height);
  if (border_type == KLEIDICV_BORDER_TYPE_CONSTANT && border_value == nullptr) {
    return KLEIDICV_ERROR_NULL_POINTER;
  }
  if (!remap_f32_is_implemented<T>(src_stride, src_width, src_height, dst_width,
                                   dst_height, border_type, channels,
                                   interpolation)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

#if defined(__riscv_vector)
  if constexpr (std::is_same_v<T, uint8_t>) {
    if (channels == 1 && interpolation == KLEIDICV_INTERPOLATION_NEAREST &&
        border_type == KLEIDICV_BORDER_TYPE_REPLICATE) {
      if (remap_f32_u8_nearest_replicate_rvv(
              src, src_stride, src_width, src_height, dst, dst_stride,
              dst_width, dst_height, mapx, mapx_stride, mapy, mapy_stride)) {
        return KLEIDICV_OK;
      }
    } else if (channels == 1 && interpolation == KLEIDICV_INTERPOLATION_LINEAR &&
               border_type == KLEIDICV_BORDER_TYPE_REPLICATE) {
      if (remap_f32_u8_linear_replicate_rvv(
              src, src_stride, src_width, src_height, dst, dst_stride,
              dst_width, dst_height, mapx, mapx_stride, mapy, mapy_stride)) {
        return KLEIDICV_OK;
      }
    }
  } else if constexpr (std::is_same_v<T, uint16_t>) {
    if (channels == 1 && interpolation == KLEIDICV_INTERPOLATION_NEAREST &&
        border_type == KLEIDICV_BORDER_TYPE_REPLICATE) {
      if (remap_f32_u16_nearest_replicate_rvv(
              src, src_stride, src_width, src_height, dst, dst_stride,
              dst_width, dst_height, mapx, mapx_stride, mapy, mapy_stride)) {
        return KLEIDICV_OK;
      }
    } else if (channels == 1 && interpolation == KLEIDICV_INTERPOLATION_LINEAR &&
               border_type == KLEIDICV_BORDER_TYPE_REPLICATE) {
      if (remap_f32_u16_linear_replicate_rvv(
              src, src_stride, src_width, src_height, dst, dst_stride,
              dst_width, dst_height, mapx, mapx_stride, mapy, mapy_stride)) {
        return KLEIDICV_OK;
      }
    }
  }
#endif

  for (size_t y = 0; y != dst_height; ++y) {
    const float *mapx_row = typed_row(mapx, mapx_stride, y);
    const float *mapy_row = typed_row(mapy, mapy_stride, y);
    T *dst_row = typed_row(dst, dst_stride, y);
    for (size_t x = 0; x != dst_width; ++x) {
      const float mapped_x = mapx_row[x];
      const float mapped_y = mapy_row[x];
      for (size_t c = 0; c != channels; ++c) {
        if (interpolation == KLEIDICV_INTERPOLATION_NEAREST) {
          dst_row[x * channels + c] = border_sample(
              src, src_stride, src_width, src_height, channels,
              safe_round_coordinate(mapped_x), safe_round_coordinate(mapped_y),
              c, border_type,
              border_value);
        } else {
          dst_row[x * channels + c] = bilinear_sample(
              src, src_stride, src_width, src_height, channels, mapped_x,
              mapped_y, c, border_type, border_value);
        }
      }
    }
  }
  return KLEIDICV_OK;
}

template <typename T>
T warp_sample(const T *src, size_t src_stride, size_t src_width,
              size_t src_height, size_t channels, float x, float y, size_t c,
              kleidicv_interpolation_type_t interpolation,
              kleidicv_border_type_t border_type, const T *border_value) {
  if (interpolation == KLEIDICV_INTERPOLATION_NEAREST) {
    return border_sample(src, src_stride, src_width, src_height, channels,
                         safe_round_coordinate(x), safe_round_coordinate(y), c,
                         border_type,
                         border_value);
  }
  return bilinear_sample(src, src_stride, src_width, src_height, channels, x,
                         y, c, border_type, border_value);
}

}  // namespace

kleidicv_error_t transpose(const void *src_void, size_t src_stride,
                           void *dst_void, size_t dst_stride, size_t width,
                           size_t height, size_t pixel_size) {
  if (src_void == nullptr || dst_void == nullptr) {
    return KLEIDICV_ERROR_NULL_POINTER;
  }
  if (pixel_size != 1 && pixel_size != 2 && pixel_size != 4 && pixel_size != 8) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  if (reinterpret_cast<std::uintptr_t>(src_void) % pixel_size != 0 ||
      reinterpret_cast<std::uintptr_t>(dst_void) % pixel_size != 0) {
    return KLEIDICV_ERROR_ALIGNMENT;
  }
  CHECK_IMAGE_SIZE(width, height);
  if ((height > 1 && src_stride % pixel_size != 0) ||
      (width > 1 && dst_stride % pixel_size != 0)) {
    return KLEIDICV_ERROR_ALIGNMENT;
  }
  if (width == 0 || height == 0) {
    return KLEIDICV_OK;
  }

  auto *src = static_cast<const uint8_t *>(src_void);
  auto *dst = static_cast<uint8_t *>(dst_void);
  if (src == dst) {
    if (width != height) {
      return KLEIDICV_ERROR_NOT_IMPLEMENTED;
    }
    std::array<uint8_t, 8> temporary{};
    for (size_t y = 0; y != height; ++y) {
      for (size_t x = y + 1; x != width; ++x) {
        std::memcpy(temporary.data(), src + y * src_stride + x * pixel_size,
                    pixel_size);
        std::memcpy(dst + y * dst_stride + x * pixel_size,
                    src + x * src_stride + y * pixel_size, pixel_size);
        std::memcpy(dst + x * dst_stride + y * pixel_size, temporary.data(),
                    pixel_size);
      }
    }
    return KLEIDICV_OK;
  }
#if defined(__riscv_vector)
  if (transpose_rvv(src, src_stride, dst, dst_stride, width, height,
                    pixel_size)) {
    return KLEIDICV_OK;
  }
#endif
  for (size_t y = 0; y != height; ++y) {
    for (size_t x = 0; x != width; ++x) {
      std::memcpy(dst + x * dst_stride + y * pixel_size,
                  src + y * src_stride + x * pixel_size, pixel_size);
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t rotate(const void *src_void, size_t src_stride, size_t width,
                        size_t height, void *dst_void, size_t dst_stride,
                        int angle, size_t pixel_size) {
  if (!rotate_is_implemented(src_void, dst_void, angle, pixel_size)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  if (src_void == nullptr || dst_void == nullptr) {
    return KLEIDICV_ERROR_NULL_POINTER;
  }
  if (reinterpret_cast<std::uintptr_t>(src_void) % pixel_size != 0 ||
      reinterpret_cast<std::uintptr_t>(dst_void) % pixel_size != 0) {
    return KLEIDICV_ERROR_ALIGNMENT;
  }
  CHECK_IMAGE_SIZE(width, height);
  if ((height > 1 && src_stride % pixel_size != 0) ||
      (width > 1 && dst_stride % pixel_size != 0)) {
    return KLEIDICV_ERROR_ALIGNMENT;
  }
  if (width == 0 || height == 0) {
    return KLEIDICV_OK;
  }
  const auto *src = static_cast<const uint8_t *>(src_void);
  auto *dst = static_cast<uint8_t *>(dst_void);
#if defined(__riscv_vector)
  if (src != dst && rotate_rvv(src, src_stride, width, height, dst, dst_stride,
                               angle, pixel_size)) {
    return KLEIDICV_OK;
  }
#endif
  for (size_t y = 0; y != height; ++y) {
    for (size_t x = 0; x != width; ++x) {
      const size_t dst_x = angle == 90 ? height - 1 - y : y;
      const size_t dst_y = angle == 90 ? x : width - 1 - x;
      std::memcpy(dst + dst_y * dst_stride + dst_x * pixel_size,
                  src + y * src_stride + x * pixel_size, pixel_size);
    }
  }
  return KLEIDICV_OK;
}

template <typename T>
kleidicv_error_t warp_perspective_stripe(
    const T *src, size_t src_stride, size_t src_width, size_t src_height,
    T *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    size_t y_begin, size_t y_end, const float transformation[9],
    size_t channels, kleidicv_interpolation_type_t interpolation,
    kleidicv_border_type_t border_type, const T *border_value) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, src_height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, dst_height);
  CHECK_POINTERS(transformation);
  CHECK_IMAGE_SIZE(src_width, src_height);
  CHECK_IMAGE_SIZE(dst_width, dst_height);
  if (y_begin > y_end || y_end > dst_height || channels == 0) {
    return KLEIDICV_ERROR_RANGE;
  }
  if (src_width >= (1ULL << 24) || src_height >= (1ULL << 24) ||
      dst_width >= (1ULL << 24) || dst_height >= (1ULL << 24) ||
      src_stride >= (1ULL << 32) || src_width == 0 || src_height == 0) {
    return KLEIDICV_ERROR_RANGE;
  }
  if (border_type == KLEIDICV_BORDER_TYPE_CONSTANT && border_value == nullptr) {
    return KLEIDICV_ERROR_NULL_POINTER;
  }
  if (!warp_perspective_is_implemented<T>(dst_width, channels, interpolation,
                                          border_type)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

#if defined(__riscv_vector)
  if constexpr (std::is_same_v<T, uint8_t>) {
    if (channels == 1 && interpolation == KLEIDICV_INTERPOLATION_NEAREST &&
        border_type == KLEIDICV_BORDER_TYPE_REPLICATE) {
      if (warp_perspective_u8_nearest_replicate_rvv(
              src, src_stride, src_width, src_height, dst, dst_stride,
              dst_width, y_begin, y_end, transformation)) {
        return KLEIDICV_OK;
      }
    }
    if (channels == 1 && interpolation == KLEIDICV_INTERPOLATION_LINEAR &&
        border_type == KLEIDICV_BORDER_TYPE_REPLICATE) {
      if (warp_perspective_u8_linear_replicate_rvv(
              src, src_stride, src_width, src_height, dst, dst_stride,
              dst_width, y_begin, y_end, transformation)) {
        return KLEIDICV_OK;
      }
    }
  }
#endif

  for (size_t y = y_begin; y != y_end; ++y) {
    T *dst_row = typed_row(dst, dst_stride, y);
    for (size_t x = 0; x != dst_width; ++x) {
      const float weight = transformation[6] * x + transformation[7] * y +
                           transformation[8];
      const float source_x =
          (transformation[0] * x + transformation[1] * y + transformation[2]) /
          weight;
      const float source_y =
          (transformation[3] * x + transformation[4] * y + transformation[5]) /
          weight;
      for (size_t c = 0; c != channels; ++c) {
        dst_row[x * channels + c] = warp_sample(
            src, src_stride, src_width, src_height, channels, source_x,
            source_y, c, interpolation, border_type, border_value);
      }
    }
  }
  return KLEIDICV_OK;
}

template <typename T>
kleidicv_error_t remap_s16(const T *src, size_t src_stride, size_t src_width,
                           size_t src_height, T *dst, size_t dst_stride,
                           size_t dst_width, size_t dst_height, size_t channels,
                           const int16_t *mapxy, size_t mapxy_stride,
                           kleidicv_border_type_t border_type,
                           const T *border_value) {
  return remap_s16_impl(src, src_stride, src_width, src_height, dst,
                        dst_stride, dst_width, dst_height, channels, mapxy,
                        mapxy_stride, border_type, border_value);
}

template <typename T>
kleidicv_error_t remap_s16point5(
    const T *src, size_t src_stride, size_t src_width, size_t src_height,
    T *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    size_t channels, const int16_t *mapxy, size_t mapxy_stride,
    const uint16_t *mapfrac, size_t mapfrac_stride,
    kleidicv_border_type_t border_type, const T *border_value) {
  return remap_s16point5_impl(
      src, src_stride, src_width, src_height, dst, dst_stride, dst_width,
      dst_height, channels, mapxy, mapxy_stride, mapfrac, mapfrac_stride,
      border_type, border_value);
}

template <typename T>
kleidicv_error_t remap_f32(
    const T *src, size_t src_stride, size_t src_width, size_t src_height,
    T *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    size_t channels, const float *mapx, size_t mapx_stride, const float *mapy,
    size_t mapy_stride, kleidicv_interpolation_type_t interpolation,
    kleidicv_border_type_t border_type, const T *border_value) {
  return remap_f32_impl(
      src, src_stride, src_width, src_height, dst, dst_stride, dst_width,
      dst_height, channels, mapx, mapx_stride, mapy, mapy_stride, interpolation,
      border_type, border_value);
}

#define KLEIDICV_INSTANTIATE_REMAP_S16(type)                                \
  template KLEIDICV_TARGET_FN_ATTRS kleidicv_error_t remap_s16<type>(         \
      const type *, size_t, size_t, size_t, type *, size_t, size_t, size_t,  \
      size_t, const int16_t *, size_t, kleidicv_border_type_t, const type *)

#define KLEIDICV_INSTANTIATE_REMAP_S16POINT5(type)                           \
  template KLEIDICV_TARGET_FN_ATTRS kleidicv_error_t remap_s16point5<type>(   \
      const type *, size_t, size_t, size_t, type *, size_t, size_t, size_t,  \
      size_t, const int16_t *, size_t, const uint16_t *, size_t,             \
      kleidicv_border_type_t, const type *)

#define KLEIDICV_INSTANTIATE_REMAP_F32(type)                                \
  template KLEIDICV_TARGET_FN_ATTRS kleidicv_error_t remap_f32<type>(         \
      const type *, size_t, size_t, size_t, type *, size_t, size_t, size_t,  \
      size_t, const float *, size_t, const float *, size_t,                  \
      kleidicv_interpolation_type_t, kleidicv_border_type_t, const type *)

KLEIDICV_INSTANTIATE_REMAP_S16(uint8_t);
KLEIDICV_INSTANTIATE_REMAP_S16(uint16_t);
KLEIDICV_INSTANTIATE_REMAP_S16POINT5(uint8_t);
KLEIDICV_INSTANTIATE_REMAP_S16POINT5(uint16_t);
KLEIDICV_INSTANTIATE_REMAP_F32(uint8_t);
KLEIDICV_INSTANTIATE_REMAP_F32(uint16_t);

template KLEIDICV_TARGET_FN_ATTRS kleidicv_error_t
warp_perspective_stripe<uint8_t>(
    const uint8_t *, size_t, size_t, size_t, uint8_t *, size_t, size_t, size_t,
    size_t, size_t, const float *, size_t, kleidicv_interpolation_type_t,
    kleidicv_border_type_t, const uint8_t *);

#undef KLEIDICV_INSTANTIATE_REMAP_S16
#undef KLEIDICV_INSTANTIATE_REMAP_S16POINT5
#undef KLEIDICV_INSTANTIATE_REMAP_F32

}  // namespace kleidicv::rvv
