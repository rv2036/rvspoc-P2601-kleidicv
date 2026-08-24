// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: 2026 P2601 contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <type_traits>

#include "kleidicv/conversions/float_conversion.h"
#include "kleidicv/kleidicv.h"
#include "kleidicv/utils.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace kleidicv::rvv {

namespace {

#if defined(__riscv_vector)
template <size_t Channels>
void split_u8_rvv(const uint8_t *src, uint8_t **dst, size_t width);

template <size_t Channels>
void merge_u8_rvv(const uint8_t **src, uint8_t *dst, size_t width);

template <typename T>
struct RvvInterleaved;

#define KLEIDICV_DEFINE_RVV_INTERLEAVED(                                      \
    type, vector_type, setvl, load_intrinsic, load_strided_intrinsic,         \
    store_strided_intrinsic)                                                  \
  template <>                                                                 \
  struct RvvInterleaved<type> {                                               \
    using VectorType = vector_type;                                           \
    static size_t set_vl(size_t length) { return __riscv_##setvl(length); }    \
    static VectorType load(const type *src, size_t vl) {                      \
      return __riscv_##load_intrinsic(src, vl);                               \
    }                                                                         \
    static VectorType load_strided(const type *src, ptrdiff_t stride,         \
                                   size_t vl) {                                \
      return __riscv_##load_strided_intrinsic(src, stride, vl);               \
    }                                                                         \
    static void store_strided(type *dst, ptrdiff_t stride, VectorType value,  \
                              size_t vl) {                                    \
      __riscv_##store_strided_intrinsic(dst, stride, value, vl);              \
    }                                                                         \
  };

// m8 for every width (u8 has its own specialized e8m8 path): m1 leaves the
// strided channel loops iteration-bound (FHD split_u64_4ch measured 0.55x
// with e64m1 = 2 elements/iter at VLEN=128, r41).
KLEIDICV_DEFINE_RVV_INTERLEAVED(uint16_t, vuint16m8_t, vsetvl_e16m8,
                                vle16_v_u16m8, vlse16_v_u16m8,
                                vsse16_v_u16m8);
KLEIDICV_DEFINE_RVV_INTERLEAVED(uint32_t, vuint32m8_t, vsetvl_e32m8,
                                vle32_v_u32m8, vlse32_v_u32m8,
                                vsse32_v_u32m8);
KLEIDICV_DEFINE_RVV_INTERLEAVED(uint64_t, vuint64m8_t, vsetvl_e64m8,
                                vle64_v_u64m8, vlse64_v_u64m8,
                                vsse64_v_u64m8);

#undef KLEIDICV_DEFINE_RVV_INTERLEAVED

template <typename T>
void split_typed_rvv(const uint8_t *src, uint8_t **dst, size_t width,
                     size_t channels) {
  const auto *src_values = reinterpret_cast<const T *>(src);
  for (size_t channel = 0; channel != channels; ++channel) {
    auto *dst_values = reinterpret_cast<T *>(dst[channel]);
    for (size_t x = 0; x < width;) {
      const size_t vl = RvvInterleaved<T>::set_vl(width - x);
      const auto values = RvvInterleaved<T>::load_strided(
          src_values + x * channels + channel,
          static_cast<ptrdiff_t>(channels * sizeof(T)), vl);
      RvvInterleaved<T>::store_strided(dst_values + x, sizeof(T), values, vl);
      x += vl;
    }
  }
}

template <typename T>
void merge_typed_rvv(const uint8_t **src, uint8_t *dst, size_t width,
                     size_t channels) {
  auto *dst_values = reinterpret_cast<T *>(dst);
  for (size_t channel = 0; channel != channels; ++channel) {
    const auto *src_values = reinterpret_cast<const T *>(src[channel]);
    for (size_t x = 0; x < width;) {
      const size_t vl = RvvInterleaved<T>::set_vl(width - x);
      const auto values = RvvInterleaved<T>::load(src_values + x, vl);
      RvvInterleaved<T>::store_strided(
          dst_values + x * channels + channel,
          static_cast<ptrdiff_t>(channels * sizeof(T)), values, vl);
      x += vl;
    }
  }
}
#endif

template <typename Src, typename Dst>
kleidicv_error_t validate_conversion(const Src *src, size_t src_stride,
                                     Dst *dst, size_t dst_stride, size_t width,
                                     size_t height) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);
  return KLEIDICV_OK;
}

template <typename T>
T rounded_saturated_cast(float value) {
  if (std::isnan(value)) {
    return 0;
  }
  const float rounded = std::nearbyint(value);
  const float bounded = std::clamp(
      rounded, static_cast<float>(std::numeric_limits<T>::lowest()),
      static_cast<float>(std::numeric_limits<T>::max()));
  return static_cast<T>(bounded);
}

template <typename T>
kleidicv_error_t split_typed(const void *src_void, size_t src_stride,
                             void **dst_data, const size_t *dst_strides,
                             size_t width, size_t height, size_t channels) {
  if (channels < 2) {
    return KLEIDICV_ERROR_RANGE;
  }
  if (channels > 4) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  if (src_void == nullptr || dst_data == nullptr || dst_strides == nullptr) {
    return KLEIDICV_ERROR_NULL_POINTER;
  }
  if (src_stride % sizeof(T) != 0) {
    return KLEIDICV_ERROR_ALIGNMENT;
  }
  if constexpr (alignof(T) > 1) {
    if (is_misaligned<T>(reinterpret_cast<uintptr_t>(src_void))) {
      return KLEIDICV_ERROR_ALIGNMENT;
    }
  }
  const auto *src = static_cast<const uint8_t *>(src_void);
  for (size_t c = 0; c != channels; ++c) {
    if (dst_data[c] == nullptr) {
      return KLEIDICV_ERROR_NULL_POINTER;
    }
    if (dst_strides[c] % sizeof(T) != 0) {
      return KLEIDICV_ERROR_ALIGNMENT;
    }
    if constexpr (alignof(T) > 1) {
      if (is_misaligned<T>(reinterpret_cast<uintptr_t>(dst_data[c]))) {
        return KLEIDICV_ERROR_ALIGNMENT;
      }
    }
  }
  CHECK_IMAGE_SIZE(width, height);

#if defined(__riscv_vector)
  if constexpr (std::is_same_v<T, uint8_t>) {
    for (size_t y = 0; y != height; ++y) {
      uint8_t *rows[4]{};
      for (size_t c = 0; c != channels; ++c) {
        rows[c] = static_cast<uint8_t *>(dst_data[c]) + y * dst_strides[c];
      }
      const auto *src_row = src + y * src_stride;
      switch (channels) {
        case 2:
          split_u8_rvv<2>(src_row, rows, width);
          break;
        case 3:
          split_u8_rvv<3>(src_row, rows, width);
          break;
        case 4:
          split_u8_rvv<4>(src_row, rows, width);
          break;
        default:
          break;
      }
    }
    return KLEIDICV_OK;
  } else if constexpr (std::is_same_v<T, uint16_t> ||
                       std::is_same_v<T, uint32_t> ||
                       std::is_same_v<T, uint64_t>) {
    for (size_t y = 0; y != height; ++y) {
      uint8_t *rows[4]{};
      for (size_t c = 0; c != channels; ++c) {
        rows[c] = static_cast<uint8_t *>(dst_data[c]) + y * dst_strides[c];
      }
      const auto *src_row = src + y * src_stride;
      split_typed_rvv<T>(src_row, rows, width, channels);
    }
    return KLEIDICV_OK;
  }
#endif

  for (size_t y = 0; y != height; ++y) {
    const auto *src_row = src + y * src_stride;
    for (size_t c = 0; c != channels; ++c) {
      auto *dst_row = static_cast<uint8_t *>(dst_data[c]) + y * dst_strides[c];
      for (size_t x = 0; x != width; ++x) {
        std::memcpy(dst_row + x * sizeof(T),
                    src_row + (x * channels + c) * sizeof(T), sizeof(T));
      }
    }
  }
  return KLEIDICV_OK;
}

template <typename T>
kleidicv_error_t merge_typed(const void **srcs, const size_t *src_strides,
                             void *dst_void, size_t dst_stride, size_t width,
                             size_t height, size_t channels) {
  if (channels < 2) {
    return KLEIDICV_ERROR_RANGE;
  }
  if (channels > 4) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  if (srcs == nullptr || src_strides == nullptr || dst_void == nullptr) {
    return KLEIDICV_ERROR_NULL_POINTER;
  }
  if (dst_stride % sizeof(T) != 0) {
    return KLEIDICV_ERROR_ALIGNMENT;
  }
  for (size_t c = 0; c != channels; ++c) {
    if (srcs[c] == nullptr) {
      return KLEIDICV_ERROR_NULL_POINTER;
    }
    if (src_strides[c] % sizeof(T) != 0) {
      return KLEIDICV_ERROR_ALIGNMENT;
    }
    if constexpr (alignof(T) > 1) {
      if (is_misaligned<T>(reinterpret_cast<uintptr_t>(srcs[c]))) {
        return KLEIDICV_ERROR_ALIGNMENT;
      }
    }
  }
  if constexpr (alignof(T) > 1) {
    if (is_misaligned<T>(reinterpret_cast<uintptr_t>(dst_void))) {
      return KLEIDICV_ERROR_ALIGNMENT;
    }
  }
  CHECK_IMAGE_SIZE(width, height);

#if defined(__riscv_vector)
  if constexpr (std::is_same_v<T, uint8_t>) {
    for (size_t y = 0; y != height; ++y) {
      const uint8_t *rows[4]{};
      for (size_t c = 0; c != channels; ++c) {
        rows[c] = static_cast<const uint8_t *>(srcs[c]) +
                  y * src_strides[c];
      }
      auto *dst_row = static_cast<uint8_t *>(dst_void) + y * dst_stride;
      switch (channels) {
        case 2:
          merge_u8_rvv<2>(rows, dst_row, width);
          break;
        case 3:
          merge_u8_rvv<3>(rows, dst_row, width);
          break;
        case 4:
          merge_u8_rvv<4>(rows, dst_row, width);
          break;
        default:
          break;
      }
    }
    return KLEIDICV_OK;
  } else if constexpr (std::is_same_v<T, uint16_t> ||
                       std::is_same_v<T, uint32_t> ||
                       std::is_same_v<T, uint64_t>) {
    for (size_t y = 0; y != height; ++y) {
      const uint8_t *rows[4]{};
      for (size_t c = 0; c != channels; ++c) {
        rows[c] = static_cast<const uint8_t *>(srcs[c]) +
                  y * src_strides[c];
      }
      auto *dst_row = static_cast<uint8_t *>(dst_void) + y * dst_stride;
      merge_typed_rvv<T>(rows, dst_row, width, channels);
    }
    return KLEIDICV_OK;
  }
#endif

  auto *dst = static_cast<uint8_t *>(dst_void);
  for (size_t y = 0; y != height; ++y) {
    auto *dst_row = dst + y * dst_stride;
    for (size_t c = 0; c != channels; ++c) {
      const auto *src_row = static_cast<const uint8_t *>(srcs[c]) +
                            y * src_strides[c];
      for (size_t x = 0; x != width; ++x) {
        std::memcpy(dst_row + (x * channels + c) * sizeof(T),
                    src_row + x * sizeof(T), sizeof(T));
      }
    }
  }
  return KLEIDICV_OK;
}

#if defined(__riscv_vector)

// Gray (1 byte/pixel) -> RGB/RGBA: contiguous load of gray values, expand
// each to 3/4 output bytes with a loop-invariant vrgather index, store
// contiguously.  The previous strided vsse broadcast (3/4-byte stride) wastes
// most of each store transaction on K1 (gray_to_rgba measured 1.11x vs the
// scalar build); gather+merge writes every byte of the store.
template <bool AddAlpha>
void gray_to_rgb_rvv_impl(const uint8_t *src, uint8_t *dst, size_t width) {
  constexpr size_t out_per_iter = AddAlpha ? 4 : 3;
  const size_t vlmax = __riscv_vsetvlmax_e8m8();
  const size_t pixels_per_iter = vlmax / out_per_iter;
  // gather_index maps output lane i -> input gray byte index.  The source
  // vector only holds pixels_per_iter gray bytes, so the index wraps modulo
  // pixels_per_iter; vrgather with indices beyond vl_in are masked off by the
  // output vl.  Cache the table across calls (rebuilding per call dominates
  // small images).
  static const auto gather_index = [vlmax, pixels_per_iter, out_per_iter] {
    std::array<uint8_t, 512> table{};
    for (size_t i = 0; i != pixels_per_iter * out_per_iter; ++i) {
      table[i] = static_cast<uint8_t>(i / out_per_iter);
    }
    return table;
  }();
  const size_t full_blocks = width / pixels_per_iter;
  const size_t full_pixels = full_blocks * pixels_per_iter;
  const size_t vl_out_full = pixels_per_iter * out_per_iter;
  if (full_blocks != 0) {
    const auto full_index =
        __riscv_vle8_v_u8m8(gather_index.data(), vl_out_full);
    if constexpr (AddAlpha) {
      const auto vid_full = __riscv_vid_v_u8m8(vl_out_full);
      const auto three_full = __riscv_vmv_v_x_u8m8(3, vl_out_full);
      const auto lane_mod_full =
          __riscv_vand_vv_u8m8(vid_full, three_full, vl_out_full);
      const auto is_alpha_full =
          __riscv_vmseq_vx_u8m8_b1(lane_mod_full, 3, vl_out_full);
      const auto alpha_full = __riscv_vmv_v_x_u8m8(0xff, vl_out_full);
      for (size_t x = 0; x != full_pixels; x += pixels_per_iter) {
        const auto gray = __riscv_vle8_v_u8m8(src + x, pixels_per_iter);
        auto out = __riscv_vrgather_vv_u8m8(gray, full_index, vl_out_full);
        out = __riscv_vmerge_vvm_u8m8(out, alpha_full, is_alpha_full,
                                      vl_out_full);
        __riscv_vse8_v_u8m8(dst + out_per_iter * x, out, vl_out_full);
      }
    } else {
      for (size_t x = 0; x != full_pixels; x += pixels_per_iter) {
        const auto gray = __riscv_vle8_v_u8m8(src + x, pixels_per_iter);
        const auto out = __riscv_vrgather_vv_u8m8(gray, full_index, vl_out_full);
        __riscv_vse8_v_u8m8(dst + out_per_iter * x, out, vl_out_full);
      }
    }
  }
  if (full_pixels != width) {
    const size_t pixels = width - full_pixels;
    const size_t vl_out = pixels * out_per_iter;
    const auto gray = __riscv_vle8_v_u8m8(src + full_pixels, pixels);
    const auto index_vector =
        __riscv_vle8_v_u8m8(gather_index.data(), vl_out);
    if constexpr (AddAlpha) {
      auto out = __riscv_vrgather_vv_u8m8(gray, index_vector, vl_out);
      const auto vid = __riscv_vid_v_u8m8(vl_out);
      const auto three = __riscv_vmv_v_x_u8m8(3, vl_out);
      const auto lane_mod = __riscv_vand_vv_u8m8(vid, three, vl_out);
      const auto is_alpha = __riscv_vmseq_vx_u8m8_b1(lane_mod, 3, vl_out);
      out = __riscv_vmerge_vvm_u8m8(
          out, __riscv_vmv_v_x_u8m8(0xff, vl_out), is_alpha, vl_out);
      __riscv_vse8_v_u8m8(dst + out_per_iter * full_pixels, out, vl_out);
    } else {
      const auto out = __riscv_vrgather_vv_u8m8(gray, index_vector, vl_out);
      __riscv_vse8_v_u8m8(dst + out_per_iter * full_pixels, out, vl_out);
    }
  }
}

void gray_to_rgb_u8_rvv(const uint8_t *src, uint8_t *dst, size_t width) {
  gray_to_rgb_rvv_impl<false>(src, dst, width);
}

void gray_to_rgba_u8_rvv(const uint8_t *src, uint8_t *dst, size_t width) {
  // Pack 4 output bytes per pixel as one u32: R=G=B=gray, A=0xFF.
  // On little-endian RISC-V, lane value = g | g<<8 | g<<16 | 0xFF000000 =
  // g * 0x00010101 | 0xFF000000.  This avoids the vrgather index table and
  // the alpha merge of gray_to_rgb_rvv_impl<true> (measured 0.945x vs the
  // scalar build on K1) -- 5 vector ops per iteration instead of 9.
  //
  // vse32 requires the store address to be u32-aligned; the API tests use
  // dst strides with padding (e.g. +1), so fall back to the byte-store
  // vrgather path when the row base is not 4-byte aligned (K1 raises a bus
  // error on misaligned vector stores; QEMU tolerates them).
  if ((reinterpret_cast<uintptr_t>(dst) & 0x3u) != 0) {
    gray_to_rgb_rvv_impl<true>(src, dst, width);
    return;
  }
  const size_t vlmax = __riscv_vsetvlmax_e32m8();
  size_t x = 0;
  for (; x + vlmax <= width; x += vlmax) {
    const auto gray = __riscv_vle8_v_u8m2(src + x, vlmax);
    auto word = __riscv_vzext_vf4_u32m8(gray, vlmax);
    word = __riscv_vmul_vx_u32m8(word, 0x00010101u, vlmax);
    word = __riscv_vor_vx_u32m8(word, 0xFF000000u, vlmax);
    __riscv_vse32_v_u32m8(reinterpret_cast<uint32_t *>(dst + 4 * x), word,
                          vlmax);
  }
  if (x != width) {
    const size_t vl = __riscv_vsetvl_e32m8(width - x);
    const auto gray = __riscv_vle8_v_u8m2(src + x, vl);
    auto word = __riscv_vzext_vf4_u32m8(gray, vl);
    word = __riscv_vmul_vx_u32m8(word, 0x00010101u, vl);
    word = __riscv_vor_vx_u32m8(word, 0xFF000000u, vl);
    __riscv_vse32_v_u32m8(reinterpret_cast<uint32_t *>(dst + 4 * x), word, vl);
  }
}

template <bool SwapRedBlue, bool AddAlpha>
void rgb3_to_rgb_rvv(const uint8_t *src, uint8_t *dst, size_t width) {
  // Contiguous-load + vrgather + contiguous-store path.  Strided vsse with a
  // 3/4-byte stride scales poorly with LMUL (r22: rgb_to_bgr 0.71x,
  // rgb_to_bgra 0.72x with the m8 vsse path), so instead load 3 bytes per
  // pixel contiguously, permute in-register and store contiguously.
  const size_t vlmax = __riscv_vsetvlmax_e8m8();
  const size_t out_per_iter = AddAlpha ? 4 : 3;
  const size_t pixels_per_iter = vlmax / out_per_iter;
  // vlmax can be 512 at VLEN=512 with LMUL=8; the table needs up to
  // pixels_per_iter * out_per_iter <= vlmax entries, so size it dynamically
  // instead of assuming a fixed 256-byte stack array (a fixed array overflowed
  // and triggered stack smashing at VLEN=512).
  // Cache the table across calls: rebuilding it per call dominates small
  // images (FHD rgb_to_bgr was 0.96x; the vector gather itself is fast, the
  // per-call fill was not).  Each template instantiation (SwapRedBlue x
  // AddAlpha) gets its own function-local static.
  static const auto gather_index = [vlmax, pixels_per_iter, out_per_iter,
                                    swap_red_blue = SwapRedBlue] {
    std::array<uint8_t, 512> table{};
    for (size_t i = 0; i != pixels_per_iter * out_per_iter; ++i) {
      const size_t pixel = i / out_per_iter;
      const size_t channel = i % out_per_iter;
      if constexpr (AddAlpha) {
        table[i] = (channel == 3)
                       ? 0
                       : pixel * 3 +
                             (swap_red_blue ? (2 - channel) : channel);
      } else {
        table[i] =
            pixel * 3 + (swap_red_blue ? (2 - channel) : channel);
      }
    }
    return table;
  }();
  // Full blocks: index vector is loop-invariant, load it once outside the
  // loop (GCC 13 does not hoist the per-iteration vle8 of gather_index).
  const size_t full_blocks = width / pixels_per_iter;
  const size_t full_pixels = full_blocks * pixels_per_iter;
  const size_t vl_out_full = pixels_per_iter * out_per_iter;
  const size_t vl_in_full = pixels_per_iter * 3;
  if (full_blocks != 0) {
    const auto full_index = __riscv_vle8_v_u8m8(gather_index.data(), vl_out_full);
    size_t x = 0;
    if constexpr (AddAlpha) {
      const auto vid_full = __riscv_vid_v_u8m8(vl_out_full);
      // Use vand.vv with a splat instead of vand.vx: QEMU 10.0.8 (Debian 13)
      // mis-simulates vand.vx and returns all-zero lanes (true on k1 hardware
      // and on the container QEMU, but not on this QEMU build).
      const auto three_full =
          __riscv_vmv_v_x_u8m8(3, vl_out_full);
      const auto lane_mod_full =
          __riscv_vand_vv_u8m8(vid_full, three_full, vl_out_full);
      const auto is_alpha_full =
          __riscv_vmseq_vx_u8m8_b1(lane_mod_full, 3, vl_out_full);
      for (; x != full_pixels; x += pixels_per_iter) {
        const auto packed = __riscv_vle8_v_u8m8(src + 3 * x, vl_in_full);
        auto out =
            __riscv_vrgather_vv_u8m8(packed, full_index, vl_out_full);
        out = __riscv_vmerge_vvm_u8m8(
            out, __riscv_vmv_v_x_u8m8(0xff, vl_out_full), is_alpha_full,
            vl_out_full);
        __riscv_vse8_v_u8m8(dst + out_per_iter * x, out, vl_out_full);
      }
    } else {
      for (; x != full_pixels; x += pixels_per_iter) {
        const auto packed = __riscv_vle8_v_u8m8(src + 3 * x, vl_in_full);
        const auto out =
            __riscv_vrgather_vv_u8m8(packed, full_index, vl_out_full);
        __riscv_vse8_v_u8m8(dst + out_per_iter * x, out, vl_out_full);
      }
    }
  }
  // Remainder pixels: one vector iteration with the actual vl.  Must stay
  // block-wise (load whole block, gather, store) because the API supports
  // in-place operation (src == dst).
  if (full_pixels != width) {
    const size_t pixels = width - full_pixels;
    const size_t vl_in = pixels * 3;
    const size_t vl_out = pixels * out_per_iter;
    const auto packed = __riscv_vle8_v_u8m8(src + 3 * full_pixels, vl_in);
    const auto index_vector =
        __riscv_vle8_v_u8m8(gather_index.data(), vl_out);
    if constexpr (AddAlpha) {
      auto out = __riscv_vrgather_vv_u8m8(packed, index_vector, vl_out);
      const auto vid = __riscv_vid_v_u8m8(vl_out);
      const auto three = __riscv_vmv_v_x_u8m8(3, vl_out);
      const auto lane_mod = __riscv_vand_vv_u8m8(vid, three, vl_out);
      const auto is_alpha = __riscv_vmseq_vx_u8m8_b1(lane_mod, 3, vl_out);
      out = __riscv_vmerge_vvm_u8m8(
          out, __riscv_vmv_v_x_u8m8(0xff, vl_out), is_alpha, vl_out);
      __riscv_vse8_v_u8m8(dst + out_per_iter * full_pixels, out, vl_out);
    } else {
      const auto out =
          __riscv_vrgather_vv_u8m8(packed, index_vector, vl_out);
      __riscv_vse8_v_u8m8(dst + out_per_iter * full_pixels, out, vl_out);
    }
  }
}

// Contiguous-load + vrgather + contiguous-store for rgba inputs (4 bytes per
// pixel).  The strided vsse path with a 4-byte stride scales poorly with LMUL
// (FHD rgba_to_bgra was 0.64x, r41), the same issue rgb3_to_rgb fixed for
// 3-channel inputs; gather in-register instead.
template <bool SwapRedBlue, size_t OutChannels>
void rgba4_convert_rvv(const uint8_t *src, uint8_t *dst, size_t width) {
  constexpr size_t out_per_iter = OutChannels;
  const size_t vlmax = __riscv_vsetvlmax_e8m8();
  // Input is 4 bytes/pixel and output out_per_iter bytes/pixel; both must
  // fit in one vector (4->3: vlmax/3=42 pixels needs 168 input bytes > 128
  // at VLEN=128, so cap by the wider of the two).
  const size_t pixels_per_iter = vlmax / (out_per_iter > 4 ? out_per_iter : 4);
  static const auto gather_index = [vlmax, pixels_per_iter, out_per_iter,
                                    swap_red_blue = SwapRedBlue] {
    std::array<uint8_t, 512> table{};
    for (size_t i = 0; i != pixels_per_iter * out_per_iter; ++i) {
      const size_t pixel = i / out_per_iter;
      const size_t channel = i % out_per_iter;
      if constexpr (out_per_iter == 4) {
        // Swap R/B only: 0<->2, keep alpha (3) in place.  (2-channel)
        // underflows for the alpha lane.
        const size_t src_channel =
            swap_red_blue ? ((channel == 3) ? 3 : (2 - channel)) : channel;
        table[i] = pixel * 4 + src_channel;
      } else {
        // 3 output channels: drop alpha.
        const size_t src_channel = swap_red_blue ? (2 - channel) : channel;
        table[i] = pixel * 4 + src_channel;
      }
    }
    return table;
  }();
  const size_t full_blocks = width / pixels_per_iter;
  const size_t full_pixels = full_blocks * pixels_per_iter;
  const size_t vl_out_full = pixels_per_iter * out_per_iter;
  const size_t vl_in_full = pixels_per_iter * 4;
  if (full_blocks != 0) {
    const auto full_index =
        __riscv_vle8_v_u8m8(gather_index.data(), vl_out_full);
    for (size_t x = 0; x != full_pixels; x += pixels_per_iter) {
      const auto packed = __riscv_vle8_v_u8m8(src + 4 * x, vl_in_full);
      const auto out =
          __riscv_vrgather_vv_u8m8(packed, full_index, vl_out_full);
      __riscv_vse8_v_u8m8(dst + out_per_iter * x, out, vl_out_full);
    }
  }
  if (full_pixels != width) {
    const size_t pixels = width - full_pixels;
    const size_t vl_in = pixels * 4;
    const size_t vl_out = pixels * out_per_iter;
    const auto packed = __riscv_vle8_v_u8m8(src + 4 * full_pixels, vl_in);
    const auto index_vector =
        __riscv_vle8_v_u8m8(gather_index.data(), vl_out);
    const auto out =
        __riscv_vrgather_vv_u8m8(packed, index_vector, vl_out);
    __riscv_vse8_v_u8m8(dst + out_per_iter * full_pixels, out, vl_out);
  }
}

template <size_t Channels>
void split_u8_rvv(const uint8_t *src, uint8_t **dst, size_t width) {
  for (size_t x = 0; x < width;) {
    const size_t vl = __riscv_vsetvl_e8m8(width - x);
    if constexpr (Channels == 2) {
      __riscv_vse8_v_u8m8(
          dst[0] + x, __riscv_vlse8_v_u8m8(src + 2 * x, 2, vl), vl);
      __riscv_vse8_v_u8m8(
          dst[1] + x, __riscv_vlse8_v_u8m8(src + 2 * x + 1, 2, vl), vl);
    } else if constexpr (Channels == 3) {
      __riscv_vse8_v_u8m8(
          dst[0] + x, __riscv_vlse8_v_u8m8(src + 3 * x, 3, vl), vl);
      __riscv_vse8_v_u8m8(
          dst[1] + x, __riscv_vlse8_v_u8m8(src + 3 * x + 1, 3, vl), vl);
      __riscv_vse8_v_u8m8(
          dst[2] + x, __riscv_vlse8_v_u8m8(src + 3 * x + 2, 3, vl), vl);
    } else {
      __riscv_vse8_v_u8m8(
          dst[0] + x, __riscv_vlse8_v_u8m8(src + 4 * x, 4, vl), vl);
      __riscv_vse8_v_u8m8(
          dst[1] + x, __riscv_vlse8_v_u8m8(src + 4 * x + 1, 4, vl), vl);
      __riscv_vse8_v_u8m8(
          dst[2] + x, __riscv_vlse8_v_u8m8(src + 4 * x + 2, 4, vl), vl);
      __riscv_vse8_v_u8m8(
          dst[3] + x, __riscv_vlse8_v_u8m8(src + 4 * x + 3, 4, vl), vl);
    }
    x += vl;
  }
}

template <size_t Channels>
void merge_u8_rvv(const uint8_t **src, uint8_t *dst, size_t width) {
  for (size_t x = 0; x < width;) {
    const size_t vl = __riscv_vsetvl_e8m8(width - x);
    if constexpr (Channels == 2) {
      __riscv_vsse8_v_u8m8(dst + 2 * x, 2,
                           __riscv_vle8_v_u8m8(src[0] + x, vl), vl);
      __riscv_vsse8_v_u8m8(dst + 2 * x + 1, 2,
                           __riscv_vle8_v_u8m8(src[1] + x, vl), vl);
    } else if constexpr (Channels == 3) {
      __riscv_vsse8_v_u8m8(dst + 3 * x, 3,
                           __riscv_vle8_v_u8m8(src[0] + x, vl), vl);
      __riscv_vsse8_v_u8m8(dst + 3 * x + 1, 3,
                           __riscv_vle8_v_u8m8(src[1] + x, vl), vl);
      __riscv_vsse8_v_u8m8(dst + 3 * x + 2, 3,
                           __riscv_vle8_v_u8m8(src[2] + x, vl), vl);
    } else {
      __riscv_vsse8_v_u8m8(dst + 4 * x, 4,
                           __riscv_vle8_v_u8m8(src[0] + x, vl), vl);
      __riscv_vsse8_v_u8m8(dst + 4 * x + 1, 4,
                           __riscv_vle8_v_u8m8(src[1] + x, vl), vl);
      __riscv_vsse8_v_u8m8(dst + 4 * x + 2, 4,
                           __riscv_vle8_v_u8m8(src[2] + x, vl), vl);
      __riscv_vsse8_v_u8m8(dst + 4 * x + 3, 4,
                           __riscv_vle8_v_u8m8(src[3] + x, vl), vl);
    }
    x += vl;
  }
}

#endif

}  // namespace

kleidicv_error_t f32_to_s8(const float *src, size_t src_stride, int8_t *dst,
                           size_t dst_stride, size_t width, size_t height) {
  if (kleidicv_error_t error = validate_conversion(src, src_stride, dst,
                                                   dst_stride, width, height)) {
    return error;
  }
#if defined(__riscv_vector)
  for (size_t y = 0; y != height; ++y) {
    const auto *src_row = reinterpret_cast<const float *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    auto *dst_row = reinterpret_cast<int8_t *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t x = 0; x < width;) {
      const size_t vl = __riscv_vsetvl_e32m4(width - x);
      auto values = __riscv_vle32_v_f32m4(src_row + x, vl);
      // The standalone KleidiCV API maps NaN to zero; vfmax/vfmin would
      // otherwise fold NaN into the clamp bounds.
      const auto is_nan = __riscv_vmfne_vv_f32m4_b8(values, values, vl);
      values = __riscv_vmerge_vvm_f32m4(values, __riscv_vfmv_v_f_f32m4(0.0F, vl),
                                        is_nan, vl);
      values = __riscv_vfmax_vf_f32m4(values, -128.0F, vl);
      values = __riscv_vfmin_vf_f32m4(values, 127.0F, vl);
      const auto integers = __riscv_vfcvt_x_f_v_i32m4(values, vl);
      const auto narrowed16 = __riscv_vnsra_wx_i16m2(integers, 0, vl);
      const auto narrowed8 = __riscv_vnsra_wx_i8m1(narrowed16, 0, vl);
      __riscv_vse8_v_i8m1(dst_row + x, narrowed8, vl);
      x += vl;
    }
  }
  return KLEIDICV_OK;
#endif
  for (size_t y = 0; y != height; ++y) {
    const auto *src_row = reinterpret_cast<const float *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    auto *dst_row = reinterpret_cast<int8_t *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t x = 0; x != width; ++x) {
      dst_row[x] = rounded_saturated_cast<int8_t>(src_row[x]);
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t f32_to_u8(const float *src, size_t src_stride, uint8_t *dst,
                           size_t dst_stride, size_t width, size_t height) {
  if (kleidicv_error_t error = validate_conversion(src, src_stride, dst,
                                                   dst_stride, width, height)) {
    return error;
  }
#if defined(__riscv_vector)
  for (size_t y = 0; y != height; ++y) {
    const auto *src_row = reinterpret_cast<const float *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    auto *dst_row = dst + y * dst_stride;
    for (size_t x = 0; x < width;) {
      const size_t vl = __riscv_vsetvl_e32m4(width - x);
      auto values = __riscv_vle32_v_f32m4(src_row + x, vl);
      const auto is_nan = __riscv_vmfne_vv_f32m4_b8(values, values, vl);
      values = __riscv_vmerge_vvm_f32m4(values, __riscv_vfmv_v_f_f32m4(0.0F, vl),
                                        is_nan, vl);
      values = __riscv_vfmax_vf_f32m4(values, 0.0F, vl);
      values = __riscv_vfmin_vf_f32m4(values, 255.0F, vl);
      const auto integers = __riscv_vfcvt_xu_f_v_u32m4(values, vl);
      const auto narrowed16 = __riscv_vnsrl_wx_u16m2(integers, 0, vl);
      const auto narrowed8 = __riscv_vnsrl_wx_u8m1(narrowed16, 0, vl);
      __riscv_vse8_v_u8m1(dst_row + x, narrowed8, vl);
      x += vl;
    }
  }
  return KLEIDICV_OK;
#endif
  for (size_t y = 0; y != height; ++y) {
    const auto *src_row = reinterpret_cast<const float *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    auto *dst_row = dst + y * dst_stride;
    for (size_t x = 0; x != width; ++x) {
      dst_row[x] = rounded_saturated_cast<uint8_t>(src_row[x]);
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t s8_to_f32(const int8_t *src, size_t src_stride, float *dst,
                           size_t dst_stride, size_t width, size_t height) {
  if (kleidicv_error_t error = validate_conversion(src, src_stride, dst,
                                                   dst_stride, width, height)) {
    return error;
  }
#if defined(__riscv_vector)
  for (size_t y = 0; y != height; ++y) {
    const auto *src_row = reinterpret_cast<const int8_t *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    auto *dst_row = reinterpret_cast<float *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t x = 0; x < width;) {
      const size_t vl = __riscv_vsetvl_e8m2(width - x);
      const auto values = __riscv_vle8_v_i8m2(src_row + x, vl);
      const auto widened = __riscv_vwadd_vx_i16m4(values, 0, vl);
      const auto converted = __riscv_vfwcvt_f_x_v_f32m8(widened, vl);
      __riscv_vse32_v_f32m8(dst_row + x, converted, vl);
      x += vl;
    }
  }
  return KLEIDICV_OK;
#endif
  for (size_t y = 0; y != height; ++y) {
    const auto *src_row = reinterpret_cast<const int8_t *>(
        reinterpret_cast<const uint8_t *>(src) + y * src_stride);
    auto *dst_row = reinterpret_cast<float *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t x = 0; x != width; ++x) {
      dst_row[x] = static_cast<float>(src_row[x]);
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t u8_to_f32(const uint8_t *src, size_t src_stride, float *dst,
                           size_t dst_stride, size_t width, size_t height) {
  if (kleidicv_error_t error = validate_conversion(src, src_stride, dst,
                                                   dst_stride, width, height)) {
    return error;
  }
#if defined(__riscv_vector)
  for (size_t y = 0; y != height; ++y) {
    const auto *src_row = src + y * src_stride;
    auto *dst_row = reinterpret_cast<float *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t x = 0; x < width;) {
      const size_t vl = __riscv_vsetvl_e8m2(width - x);
      const auto values = __riscv_vle8_v_u8m2(src_row + x, vl);
      const auto widened = __riscv_vwaddu_vx_u16m4(values, 0, vl);
      const auto converted = __riscv_vfwcvt_f_xu_v_f32m8(widened, vl);
      __riscv_vse32_v_f32m8(dst_row + x, converted, vl);
      x += vl;
    }
  }
  return KLEIDICV_OK;
#endif
  for (size_t y = 0; y != height; ++y) {
    const auto *src_row = src + y * src_stride;
    auto *dst_row = reinterpret_cast<float *>(
        reinterpret_cast<uint8_t *>(dst) + y * dst_stride);
    for (size_t x = 0; x != width; ++x) {
      dst_row[x] = static_cast<float>(src_row[x]);
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t gray_to_rgb_u8(const uint8_t *src, size_t src_stride,
                                uint8_t *dst, size_t dst_stride, size_t width,
                                size_t height) {
  if (kleidicv_error_t error = validate_conversion(src, src_stride, dst,
                                                   dst_stride, width, height)) {
    return error;
  }
#if defined(__riscv_vector)
  for (size_t y = 0; y != height; ++y) {
    gray_to_rgb_u8_rvv(src + y * src_stride, dst + y * dst_stride, width);
  }
  return KLEIDICV_OK;
#endif
  for (size_t y = 0; y != height; ++y) {
    const auto *src_row = src + y * src_stride;
    auto *dst_row = dst + y * dst_stride;
    for (size_t x = 0; x != width; ++x) {
      const uint8_t value = src_row[x];
      dst_row[3 * x] = value;
      dst_row[3 * x + 1] = value;
      dst_row[3 * x + 2] = value;
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t gray_to_rgba_u8(const uint8_t *src, size_t src_stride,
                                 uint8_t *dst, size_t dst_stride, size_t width,
                                 size_t height) {
  if (kleidicv_error_t error = validate_conversion(src, src_stride, dst,
                                                   dst_stride, width, height)) {
    return error;
  }
#if defined(__riscv_vector)
  for (size_t y = 0; y != height; ++y) {
    gray_to_rgba_u8_rvv(src + y * src_stride, dst + y * dst_stride, width);
  }
  return KLEIDICV_OK;
#endif
  for (size_t y = 0; y != height; ++y) {
    const auto *src_row = src + y * src_stride;
    auto *dst_row = dst + y * dst_stride;
    for (size_t x = 0; x != width; ++x) {
      const uint8_t value = src_row[x];
      dst_row[4 * x] = value;
      dst_row[4 * x + 1] = value;
      dst_row[4 * x + 2] = value;
      dst_row[4 * x + 3] = 0xff;
    }
  }
  return KLEIDICV_OK;
}

template <size_t SrcChannels, size_t DstChannels, bool SwapRedBlue,
          bool AddAlpha>
kleidicv_error_t rgb_convert(const uint8_t *src, size_t src_stride,
                             uint8_t *dst, size_t dst_stride, size_t width,
                             size_t height) {
  if (kleidicv_error_t error = validate_conversion(src, src_stride, dst,
                                                   dst_stride, width, height)) {
    return error;
  }
#if defined(__riscv_vector)
  if constexpr (SrcChannels == 3 && DstChannels == 3) {
    for (size_t y = 0; y != height; ++y) {
      rgb3_to_rgb_rvv<SwapRedBlue, false>(src + y * src_stride,
                                          dst + y * dst_stride, width);
    }
    return KLEIDICV_OK;
  }
  if constexpr (SrcChannels == 3 && DstChannels == 4) {
    for (size_t y = 0; y != height; ++y) {
      rgb3_to_rgb_rvv<SwapRedBlue, true>(src + y * src_stride,
                                         dst + y * dst_stride, width);
    }
    return KLEIDICV_OK;
  }
#endif
  for (size_t y = 0; y != height; ++y) {
    const auto *src_row = src + y * src_stride;
    auto *dst_row = dst + y * dst_stride;
    for (size_t x = 0; x != width; ++x) {
      const auto *pixel = src_row + x * SrcChannels;
      auto *output = dst_row + x * DstChannels;
      const uint8_t red_value = pixel[0];
      const uint8_t green_value = pixel[1];
      const uint8_t blue_value = pixel[2];
      output[0] = SwapRedBlue ? blue_value : red_value;
      output[1] = green_value;
      output[2] = SwapRedBlue ? red_value : blue_value;
      if constexpr (AddAlpha) {
        output[3] = 0xff;
      }
      if constexpr (SrcChannels == 4 && DstChannels == 3) {
        (void)pixel;
      }
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t rgb_to_bgr_u8(const uint8_t *src, size_t src_stride,
                               uint8_t *dst, size_t dst_stride, size_t width,
                               size_t height) {
  return rgb_convert<3, 3, true, false>(src, src_stride, dst, dst_stride,
                                        width, height);
}

kleidicv_error_t rgba_to_bgra_u8(const uint8_t *src, size_t src_stride,
                                 uint8_t *dst, size_t dst_stride, size_t width,
                                 size_t height) {
  if (kleidicv_error_t error = validate_conversion(src, src_stride, dst,
                                                   dst_stride, width, height)) {
    return error;
  }
#if defined(__riscv_vector)
  for (size_t y = 0; y != height; ++y) {
    rgba4_convert_rvv<true, 4>(src + y * src_stride, dst + y * dst_stride,
                               width);
  }
  return KLEIDICV_OK;
#endif
  for (size_t y = 0; y != height; ++y) {
    const auto *src_row = src + y * src_stride;
    auto *dst_row = dst + y * dst_stride;
    for (size_t x = 0; x != width; ++x) {
      const auto *pixel = src_row + 4 * x;
      auto *output = dst_row + 4 * x;
      const uint8_t red_value = pixel[0];
      const uint8_t green_value = pixel[1];
      const uint8_t blue_value = pixel[2];
      output[0] = blue_value;
      output[1] = green_value;
      output[2] = red_value;
      output[3] = pixel[3];
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t rgb_to_bgra_u8(const uint8_t *src, size_t src_stride,
                                uint8_t *dst, size_t dst_stride, size_t width,
                                size_t height) {
  return rgb_convert<3, 4, true, true>(src, src_stride, dst, dst_stride,
                                       width, height);
}

kleidicv_error_t rgb_to_rgba_u8(const uint8_t *src, size_t src_stride,
                                uint8_t *dst, size_t dst_stride, size_t width,
                                size_t height) {
  return rgb_convert<3, 4, false, true>(src, src_stride, dst, dst_stride,
                                        width, height);
}

kleidicv_error_t rgba_to_bgr_u8(const uint8_t *src, size_t src_stride,
                                uint8_t *dst, size_t dst_stride, size_t width,
                                size_t height) {
  if (kleidicv_error_t error = validate_conversion(src, src_stride, dst,
                                                   dst_stride, width, height)) {
    return error;
  }
#if defined(__riscv_vector)
  for (size_t y = 0; y != height; ++y) {
    rgba4_convert_rvv<true, 3>(src + y * src_stride, dst + y * dst_stride,
                               width);
  }
  return KLEIDICV_OK;
#endif
  for (size_t y = 0; y != height; ++y) {
    const auto *src_row = src + y * src_stride;
    auto *dst_row = dst + y * dst_stride;
    for (size_t x = 0; x != width; ++x) {
      const auto *pixel = src_row + 4 * x;
      auto *output = dst_row + 3 * x;
      output[0] = pixel[2];
      output[1] = pixel[1];
      output[2] = pixel[0];
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t rgba_to_rgb_u8(const uint8_t *src, size_t src_stride,
                                uint8_t *dst, size_t dst_stride, size_t width,
                                size_t height) {
  if (kleidicv_error_t error = validate_conversion(src, src_stride, dst,
                                                   dst_stride, width, height)) {
    return error;
  }
#if defined(__riscv_vector)
  for (size_t y = 0; y != height; ++y) {
    rgba4_convert_rvv<false, 3>(src + y * src_stride, dst + y * dst_stride,
                                width);
  }
  return KLEIDICV_OK;
#endif
  for (size_t y = 0; y != height; ++y) {
    const auto *src_row = src + y * src_stride;
    auto *dst_row = dst + y * dst_stride;
    for (size_t x = 0; x != width; ++x) {
      std::memcpy(dst_row + 3 * x, src_row + 4 * x, 3);
    }
  }
  return KLEIDICV_OK;
}

kleidicv_error_t split(const void *src_data, size_t src_stride, void **dst_data,
                       const size_t *dst_strides, size_t width, size_t height,
                       size_t channels, size_t element_size) {
  switch (element_size) {
    case sizeof(uint8_t):
      return split_typed<uint8_t>(src_data, src_stride, dst_data, dst_strides,
                                  width, height, channels);
    case sizeof(uint16_t):
      return split_typed<uint16_t>(src_data, src_stride, dst_data, dst_strides,
                                   width, height, channels);
    case sizeof(uint32_t):
      return split_typed<uint32_t>(src_data, src_stride, dst_data, dst_strides,
                                   width, height, channels);
    case sizeof(uint64_t):
      return split_typed<uint64_t>(src_data, src_stride, dst_data, dst_strides,
                                   width, height, channels);
    default:
      return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
}

kleidicv_error_t merge(const void **srcs, const size_t *src_strides, void *dst,
                       size_t dst_stride, size_t width, size_t height,
                       size_t channels, size_t element_size) {
  switch (element_size) {
    case sizeof(uint8_t):
      return merge_typed<uint8_t>(srcs, src_strides, dst, dst_stride, width,
                                  height, channels);
    case sizeof(uint16_t):
      return merge_typed<uint16_t>(srcs, src_strides, dst, dst_stride, width,
                                   height, channels);
    case sizeof(uint32_t):
      return merge_typed<uint32_t>(srcs, src_strides, dst, dst_stride, width,
                                   height, channels);
    case sizeof(uint64_t):
      return merge_typed<uint64_t>(srcs, src_strides, dst, dst_stride, width,
                                   height, channels);
    default:
      return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
}

}  // namespace kleidicv::rvv
