// SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#include "kleidicv_thread/kleidicv_thread.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

#include "kleidicv/arithmetics/rotate.h"
#include "kleidicv/arithmetics/scale.h"
#include "kleidicv/conversions/rgb_to_yuv_420.h"
#include "kleidicv/conversions/yuv_420_to_rgb.h"
#include "kleidicv/ctypes.h"
#include "kleidicv/filters/blur_and_downsample.h"
#include "kleidicv/filters/gaussian_blur.h"
#include "kleidicv/filters/median_blur.h"
#include "kleidicv/filters/scharr.h"
#include "kleidicv/filters/separable_filter_2d.h"
#include "kleidicv/filters/sobel.h"
#include "kleidicv/kleidicv.h"
#include "kleidicv/resize/resize.h"
#include "kleidicv/resize/resize_linear.h"
#include "kleidicv/transform/remap.h"
#include "kleidicv/transform/warp_perspective.h"
#if KLEIDICV_ENABLE_SME
#include "kleidicv/dispatch.h"
#endif  // KLEIDICV_ENABLE_SME

typedef std::function<kleidicv_error_t(unsigned, unsigned)> FunctionCallback;

static kleidicv_error_t kleidicv_thread_std_function_callback(
    unsigned task_begin, unsigned task_end, void *data) {
  auto *callback = reinterpret_cast<FunctionCallback *>(data);
  return (*callback)(task_begin, task_end);
}

// Operations in the Neon backend have both a vector path and a scalar path.
// The vector path is used to process most data and the scalar path is used to
// process the parts of the data that don't fit into the vector width.
// For floating point operations in particular, the results may be very slightly
// different between vector and scalar paths.
// When using multithreading, images are divided into parts to be processed by
// each thread, and this could change which parts of the data end up being
// processed by the vector and scalar paths. Since the threading may be
// non-deterministic in how it divides up the image, this non-determinism could
// leak through in the values of the output. This could cause subtle bugs.
//
// To avoid this problem, this function passes data to each thread in batches
// that are a multiple of the Neon vector width in size (16 bytes). The
// exception is the last batch, which may be longer in order to extend to the
// end of the data. No batch can be shorter than vector length as this could
// cause different behaviour for operations that try to avoid the tail loop (see
// the TryToAvoidTailLoop class) - this technique only works if the data is
// longer than vector length.
//
// Typically with how this function is used, batches will be 16 image rows or
// row pairs, which is likely to be far coarser alignment than is needed.
// However it's unlikely that threading on a finer-grained level would provide a
// performance benefit.
template <typename Callback>
inline kleidicv_error_t parallel_batches(Callback callback,
                                         kleidicv_thread_multithreading mt,
                                         unsigned count,
                                         unsigned min_batch_size = 16) {
  const unsigned task_count = std::max(1U, (count) / min_batch_size);
  FunctionCallback f = [=](unsigned task_begin, unsigned task_end) {
    unsigned begin = task_begin * min_batch_size,
             end = task_end * min_batch_size;
    if (task_end == task_count) {
      end = count;
    }
    return callback(begin, end);
  };
  return mt.parallel(kleidicv_thread_std_function_callback, &f,
                     mt.parallel_data, task_count);
}

template <typename SrcT, typename DstT, typename F, typename... Args>
inline kleidicv_error_t kleidicv_thread_unary_op_impl(
    F f, kleidicv_thread_multithreading mt, const SrcT *src, size_t src_stride,
    DstT *dst, size_t dst_stride, size_t width, size_t height, Args... args) {
  auto callback = [=](unsigned begin, unsigned end) {
    return f(src + static_cast<ptrdiff_t>(begin * src_stride / sizeof(SrcT)),
             src_stride,
             dst + static_cast<ptrdiff_t>(begin * dst_stride / sizeof(DstT)),
             dst_stride, width, end - begin, args...);
  };
  return parallel_batches(callback, mt, height);
}

#if KLEIDICV_ENABLE_SME
const bool kHwCapsHasSme = kleidicv::hwcaps_has_sme(kleidicv::get_hwcaps());

class SmeThreadLimiter {
 public:
  static std::pair<bool, kleidicv_error_t> try_to_run_sme_thread(
      const std::function<kleidicv_error_t()> &callback) {
    static SmeThreadLimiter sme_thread_limiter;

    return sme_thread_limiter.try_to_run_sme_thread_(callback);
  }

 private:
  SmeThreadLimiter() : available_sme_thread_num_{KLEIDICV_MAX_SME_THREADS} {};

  std::pair<bool, kleidicv_error_t> try_to_run_sme_thread_(
      const std::function<kleidicv_error_t()> &callback) {
    int thread_num_local = available_sme_thread_num_.load();
    // Attempt to atomically decrement available_sme_thread_num_ if we think we
    // have more than zero threads, else update the local value.
    while (thread_num_local > 0 &&
           !available_sme_thread_num_.compare_exchange_strong(
               thread_num_local, thread_num_local - 1)) {
    }

    if (thread_num_local > 0) {
      // As exceptions are turned off at build time it is fine to run the
      // callback and plainly increase the thread counter afterwards.
      kleidicv_error_t r = callback();
      available_sme_thread_num_++;
      return std::make_pair(true, r);
    }

    return std::make_pair(false, kleidicv_error_t{});
  }

  std::atomic<int> available_sme_thread_num_;

 public:
  // These are not strictly needed as an object reference cannot be get outside
  // the class, but as this class is a Singleton the reader might expect these.
  SmeThreadLimiter(SmeThreadLimiter const &) = delete;
  void operator=(SmeThreadLimiter const &) = delete;
};  // end of class SmeThreadLimiter

#endif  // KLEIDICV_ENABLE_SME

template <typename SrcT, typename DstT, typename F, typename... Args>
inline kleidicv_error_t kleidicv_thread_binary_op_impl(
    F f, kleidicv_thread_multithreading mt, const SrcT *src_a,
    size_t src_a_stride, const SrcT *src_b, size_t src_b_stride, DstT *dst,
    size_t dst_stride, size_t width, size_t height, Args... args) {
  auto callback = [=](unsigned begin, unsigned end) {
    return f(
        src_a + static_cast<ptrdiff_t>(begin * src_a_stride / sizeof(SrcT)),
        src_a_stride,
        src_b + static_cast<ptrdiff_t>(begin * src_b_stride / sizeof(SrcT)),
        src_b_stride,
        dst + static_cast<ptrdiff_t>(begin * dst_stride / sizeof(DstT)),
        dst_stride, width, end - begin, args...);
  };
  return parallel_batches(callback, mt, height);
}

#define KLEIDICV_THREAD_UNARY_OP_IMPL(suffix, src_type, dst_type)            \
  kleidicv_error_t kleidicv_thread_##suffix(                                 \
      const src_type *src, size_t src_stride, dst_type *dst,                 \
      size_t dst_stride, size_t width, size_t height,                        \
      kleidicv_thread_multithreading mt) {                                   \
    return kleidicv_thread_unary_op_impl(kleidicv_##suffix, mt, src,         \
                                         src_stride, dst, dst_stride, width, \
                                         height);                            \
  }

KLEIDICV_THREAD_UNARY_OP_IMPL(gray_to_rgb_u8, uint8_t, uint8_t);
KLEIDICV_THREAD_UNARY_OP_IMPL(gray_to_rgba_u8, uint8_t, uint8_t);
KLEIDICV_THREAD_UNARY_OP_IMPL(rgb_to_bgr_u8, uint8_t, uint8_t);
KLEIDICV_THREAD_UNARY_OP_IMPL(rgb_to_rgb_u8, uint8_t, uint8_t);
KLEIDICV_THREAD_UNARY_OP_IMPL(rgba_to_bgra_u8, uint8_t, uint8_t);
KLEIDICV_THREAD_UNARY_OP_IMPL(rgba_to_rgba_u8, uint8_t, uint8_t);
KLEIDICV_THREAD_UNARY_OP_IMPL(rgb_to_bgra_u8, uint8_t, uint8_t);
KLEIDICV_THREAD_UNARY_OP_IMPL(rgb_to_rgba_u8, uint8_t, uint8_t);
KLEIDICV_THREAD_UNARY_OP_IMPL(rgba_to_bgr_u8, uint8_t, uint8_t);
KLEIDICV_THREAD_UNARY_OP_IMPL(rgba_to_rgb_u8, uint8_t, uint8_t);
KLEIDICV_THREAD_UNARY_OP_IMPL(yuv_to_bgr_u8, uint8_t, uint8_t);
KLEIDICV_THREAD_UNARY_OP_IMPL(yuv_to_bgra_u8, uint8_t, uint8_t);
KLEIDICV_THREAD_UNARY_OP_IMPL(yuv_to_rgb_u8, uint8_t, uint8_t);
KLEIDICV_THREAD_UNARY_OP_IMPL(yuv_to_rgba_u8, uint8_t, uint8_t);
KLEIDICV_THREAD_UNARY_OP_IMPL(bgr_to_yuv_u8, uint8_t, uint8_t);
KLEIDICV_THREAD_UNARY_OP_IMPL(rgb_to_yuv_u8, uint8_t, uint8_t);
KLEIDICV_THREAD_UNARY_OP_IMPL(bgra_to_yuv_u8, uint8_t, uint8_t);
KLEIDICV_THREAD_UNARY_OP_IMPL(rgba_to_yuv_u8, uint8_t, uint8_t);
KLEIDICV_THREAD_UNARY_OP_IMPL(exp_f32, float, float);
KLEIDICV_THREAD_UNARY_OP_IMPL(f32_to_s8, float, int8_t);
KLEIDICV_THREAD_UNARY_OP_IMPL(f32_to_u8, float, uint8_t);
KLEIDICV_THREAD_UNARY_OP_IMPL(s8_to_f32, int8_t, float);
KLEIDICV_THREAD_UNARY_OP_IMPL(u8_to_f32, uint8_t, float);

#define KLEIDICV_THREAD_INRANGE_OP_IMPL(suffix, src_type, dst_type)          \
  kleidicv_error_t kleidicv_thread_##suffix(                                 \
      const src_type *src, size_t src_stride, dst_type *dst,                 \
      size_t dst_stride, size_t width, size_t height, src_type lower_bound,  \
      src_type upper_bound, kleidicv_thread_multithreading mt) {             \
    return kleidicv_thread_unary_op_impl(kleidicv_##suffix, mt, src,         \
                                         src_stride, dst, dst_stride, width, \
                                         height, lower_bound, upper_bound);  \
  }

KLEIDICV_THREAD_INRANGE_OP_IMPL(in_range_u8, uint8_t, uint8_t);
KLEIDICV_THREAD_INRANGE_OP_IMPL(in_range_f32, float, uint8_t);

kleidicv_error_t kleidicv_thread_threshold_binary_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, uint8_t threshold, uint8_t value,
    kleidicv_thread_multithreading mt) {
  return kleidicv_thread_unary_op_impl(kleidicv_threshold_binary_u8, mt, src,
                                       src_stride, dst, dst_stride, width,
                                       height, threshold, value);
}

kleidicv_error_t kleidicv_thread_scale_u8(const uint8_t *src, size_t src_stride,
                                          uint8_t *dst, size_t dst_stride,
                                          size_t width, size_t height,
                                          float scale, float shift,
                                          kleidicv_thread_multithreading mt) {
  CHECK_POINTER_AND_STRIDE(src, src_stride, height);
  CHECK_POINTER_AND_STRIDE(dst, dst_stride, height);
  CHECK_IMAGE_SIZE(width, height);

  const std::array<uint8_t, 256> precalculated_table =
      kleidicv::neon::precalculate_scale_table_u8(scale, shift);
  return kleidicv_thread_unary_op_impl(
      kleidicv::neon::scale_with_precalculated_table, mt, src, src_stride, dst,
      dst_stride, width, height, scale, shift, precalculated_table);
}

kleidicv_error_t kleidicv_thread_scale_f32(const float *src, size_t src_stride,
                                           float *dst, size_t dst_stride,
                                           size_t width, size_t height,
                                           float scale, float shift,
                                           kleidicv_thread_multithreading mt) {
  return kleidicv_thread_unary_op_impl(kleidicv_scale_f32, mt, src, src_stride,
                                       dst, dst_stride, width, height, scale,
                                       shift);
}

#define KLEIDICV_THREAD_BINARY_OP_IMPL(suffix, type)                         \
  kleidicv_error_t kleidicv_thread_##suffix(                                 \
      const type *src_a, size_t src_a_stride, const type *src_b,             \
      size_t src_b_stride, type *dst, size_t dst_stride, size_t width,       \
      size_t height, kleidicv_thread_multithreading mt) {                    \
    return kleidicv_thread_binary_op_impl(kleidicv_##suffix, mt, src_a,      \
                                          src_a_stride, src_b, src_b_stride, \
                                          dst, dst_stride, width, height);   \
  }

#define KLEIDICV_THREAD_BINARY_OP_SCALE_IMPL(suffix, type, scaletype)         \
  kleidicv_error_t kleidicv_thread_##suffix(                                  \
      const type *src_a, size_t src_a_stride, const type *src_b,              \
      size_t src_b_stride, type *dst, size_t dst_stride, size_t width,        \
      size_t height, scaletype scale, kleidicv_thread_multithreading mt) {    \
    return kleidicv_thread_binary_op_impl(                                    \
        kleidicv_##suffix, mt, src_a, src_a_stride, src_b, src_b_stride, dst, \
        dst_stride, width, height, scale);                                    \
  }

KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_add_s8, int8_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_add_u8, uint8_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_add_s16, int16_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_add_u16, uint16_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_add_s32, int32_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_add_u32, uint32_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_add_s64, int64_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_add_u64, uint64_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_sub_s8, int8_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_sub_u8, uint8_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_sub_s16, int16_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_sub_u16, uint16_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_sub_s32, int32_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_sub_u32, uint32_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_sub_s64, int64_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_sub_u64, uint64_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_absdiff_u8, uint8_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_absdiff_s8, int8_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_absdiff_u16, uint16_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_absdiff_s16, int16_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(saturating_absdiff_s32, int32_t);
KLEIDICV_THREAD_BINARY_OP_SCALE_IMPL(saturating_multiply_u8, uint8_t, double);
KLEIDICV_THREAD_BINARY_OP_SCALE_IMPL(saturating_multiply_s8, int8_t, double);
KLEIDICV_THREAD_BINARY_OP_SCALE_IMPL(saturating_multiply_u16, uint16_t, double);
KLEIDICV_THREAD_BINARY_OP_SCALE_IMPL(saturating_multiply_s16, int16_t, double);
KLEIDICV_THREAD_BINARY_OP_SCALE_IMPL(saturating_multiply_s32, int32_t, double);
KLEIDICV_THREAD_BINARY_OP_IMPL(bitwise_and, uint8_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(compare_equal_u8, uint8_t);
KLEIDICV_THREAD_BINARY_OP_IMPL(compare_greater_u8, uint8_t);

kleidicv_error_t kleidicv_thread_saturating_add_abs_with_threshold_s16(
    const int16_t *src_a, size_t src_a_stride, const int16_t *src_b,
    size_t src_b_stride, int16_t *dst, size_t dst_stride, size_t width,
    size_t height, int16_t threshold, kleidicv_thread_multithreading mt) {
  return kleidicv_thread_binary_op_impl(
      kleidicv_saturating_add_abs_with_threshold_s16, mt, src_a, src_a_stride,
      src_b, src_b_stride, dst, dst_stride, width, height, threshold);
}

kleidicv_error_t kleidicv_thread_rotate(const void *src, size_t src_stride,
                                        size_t width, size_t height, void *dst,
                                        size_t dst_stride, int angle,
                                        size_t element_size,
                                        kleidicv_thread_multithreading mt) {
  if (!kleidicv::rotate_is_implemented(src, dst, angle, element_size)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  // reading in columns and writing out rows tends to perform better
  auto callback = [=](unsigned begin, unsigned end) {
    return kleidicv_rotate(
        static_cast<const uint8_t *>(src) + begin * element_size, src_stride,
        end - begin, height, static_cast<uint8_t *>(dst) + begin * dst_stride,
        dst_stride, angle, element_size);
  };
  return parallel_batches(callback, mt, width, 64);
}

kleidicv_error_t kleidicv_thread_yuv_p_to_bgr_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, bool is_yv12,
    kleidicv_thread_multithreading mt) {
  auto callback = [=](unsigned begin, unsigned end) {
    return kleidicv_yuv_p_to_bgr_stripe_u8(
        src, src_stride, dst, dst_stride, width, height, is_yv12,
        static_cast<size_t>(begin), static_cast<size_t>(end));
  };
  return parallel_batches(callback, mt, (height + 1) / 2);
}

kleidicv_error_t kleidicv_thread_yuv_p_to_bgra_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, bool is_yv12,
    kleidicv_thread_multithreading mt) {
  auto callback = [=](unsigned begin, unsigned end) {
    return kleidicv_yuv_p_to_bgra_stripe_u8(
        src, src_stride, dst, dst_stride, width, height, is_yv12,
        static_cast<size_t>(begin), static_cast<size_t>(end));
  };
  return parallel_batches(callback, mt, (height + 1) / 2);
}

kleidicv_error_t kleidicv_thread_yuv_p_to_rgb_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, bool is_yv12,
    kleidicv_thread_multithreading mt) {
  auto callback = [=](unsigned begin, unsigned end) {
    return kleidicv_yuv_p_to_rgb_stripe_u8(
        src, src_stride, dst, dst_stride, width, height, is_yv12,
        static_cast<size_t>(begin), static_cast<size_t>(end));
  };
  return parallel_batches(callback, mt, (height + 1) / 2);
}

kleidicv_error_t kleidicv_thread_yuv_p_to_rgba_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, bool is_yv12,
    kleidicv_thread_multithreading mt) {
  auto callback = [=](unsigned begin, unsigned end) {
    return kleidicv_yuv_p_to_rgba_stripe_u8(
        src, src_stride, dst, dst_stride, width, height, is_yv12,
        static_cast<size_t>(begin), static_cast<size_t>(end));
  };
  return parallel_batches(callback, mt, (height + 1) / 2);
}

kleidicv_error_t kleidicv_thread_rgb_to_yuv420_p_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, bool is_yv12,
    kleidicv_thread_multithreading mt) {
  auto callback = [=](unsigned begin, unsigned end) {
    return kleidicv_rgb_to_yuv420_p_stripe_u8(
        src, src_stride, dst, dst_stride, width, height, is_yv12,
        static_cast<size_t>(begin), static_cast<size_t>(end));
  };
  return parallel_batches(callback, mt, (height + 1) / 2);
}

kleidicv_error_t kleidicv_thread_rgba_to_yuv420_p_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, bool is_yv12,
    kleidicv_thread_multithreading mt) {
  auto callback = [=](unsigned begin, unsigned end) {
    return kleidicv_rgba_to_yuv420_p_stripe_u8(
        src, src_stride, dst, dst_stride, width, height, is_yv12,
        static_cast<size_t>(begin), static_cast<size_t>(end));
  };
  return parallel_batches(callback, mt, (height + 1) / 2);
}

kleidicv_error_t kleidicv_thread_bgr_to_yuv420_p_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, bool is_yv12,
    kleidicv_thread_multithreading mt) {
  auto callback = [=](unsigned begin, unsigned end) {
    return kleidicv_bgr_to_yuv420_p_stripe_u8(
        src, src_stride, dst, dst_stride, width, height, is_yv12,
        static_cast<size_t>(begin), static_cast<size_t>(end));
  };
  return parallel_batches(callback, mt, (height + 1) / 2);
}

kleidicv_error_t kleidicv_thread_bgra_to_yuv420_p_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, bool is_yv12,
    kleidicv_thread_multithreading mt) {
  auto callback = [=](unsigned begin, unsigned end) {
    return kleidicv_bgra_to_yuv420_p_stripe_u8(
        src, src_stride, dst, dst_stride, width, height, is_yv12,
        static_cast<size_t>(begin), static_cast<size_t>(end));
  };
  return parallel_batches(callback, mt, (height + 1) / 2);
}

kleidicv_error_t kleidicv_thread_rgb_to_yuv420_sp_u8(
    const uint8_t *src, size_t src_stride, uint8_t *y_dst, size_t y_stride,
    uint8_t *uv_dst, size_t uv_stride, size_t width, size_t height,
    bool is_nv21, kleidicv_thread_multithreading mt) {
  auto callback = [=](unsigned begin, unsigned end) {
    return kleidicv_rgb_to_yuv420_sp_stripe_u8(
        src, src_stride, y_dst, y_stride, uv_dst, uv_stride, width, height,
        is_nv21, static_cast<size_t>(begin), static_cast<size_t>(end));
  };
  return parallel_batches(callback, mt, (height + 1) / 2);
}

kleidicv_error_t kleidicv_thread_rgba_to_yuv420_sp_u8(
    const uint8_t *src, size_t src_stride, uint8_t *y_dst, size_t y_stride,
    uint8_t *uv_dst, size_t uv_stride, size_t width, size_t height,
    bool is_nv21, kleidicv_thread_multithreading mt) {
  auto callback = [=](unsigned begin, unsigned end) {
    return kleidicv_rgba_to_yuv420_sp_stripe_u8(
        src, src_stride, y_dst, y_stride, uv_dst, uv_stride, width, height,
        is_nv21, static_cast<size_t>(begin), static_cast<size_t>(end));
  };
  return parallel_batches(callback, mt, (height + 1) / 2);
}

kleidicv_error_t kleidicv_thread_bgr_to_yuv420_sp_u8(
    const uint8_t *src, size_t src_stride, uint8_t *y_dst, size_t y_stride,
    uint8_t *uv_dst, size_t uv_stride, size_t width, size_t height,
    bool is_nv21, kleidicv_thread_multithreading mt) {
  auto callback = [=](unsigned begin, unsigned end) {
    return kleidicv_bgr_to_yuv420_sp_stripe_u8(
        src, src_stride, y_dst, y_stride, uv_dst, uv_stride, width, height,
        is_nv21, static_cast<size_t>(begin), static_cast<size_t>(end));
  };
  return parallel_batches(callback, mt, (height + 1) / 2);
}

kleidicv_error_t kleidicv_thread_bgra_to_yuv420_sp_u8(
    const uint8_t *src, size_t src_stride, uint8_t *y_dst, size_t y_stride,
    uint8_t *uv_dst, size_t uv_stride, size_t width, size_t height,
    bool is_nv21, kleidicv_thread_multithreading mt) {
  auto callback = [=](unsigned begin, unsigned end) {
    return kleidicv_bgra_to_yuv420_sp_stripe_u8(
        src, src_stride, y_dst, y_stride, uv_dst, uv_stride, width, height,
        is_nv21, static_cast<size_t>(begin), static_cast<size_t>(end));
  };
  return parallel_batches(callback, mt, (height + 1) / 2);
}

template <typename F>
inline kleidicv_error_t kleidicv_thread_yuv_sp_to_rgb_u8_impl(
    F f, const uint8_t *src_y, size_t src_y_stride, const uint8_t *src_uv,
    size_t src_uv_stride, uint8_t *dst, size_t dst_stride, size_t width,
    size_t height, bool is_nv21, kleidicv_thread_multithreading mt) {
  auto callback = [=](unsigned begin, unsigned end) {
    size_t row_begin = size_t{begin} * 2;
    size_t row_end = std::min<size_t>(height, size_t{end} * 2);
    size_t row_uv = begin;
    return f(src_y + row_begin * src_y_stride, src_y_stride,
             src_uv + row_uv * src_uv_stride, src_uv_stride,
             dst + row_begin * dst_stride, dst_stride, width,
             row_end - row_begin, is_nv21);
  };
  return parallel_batches(callback, mt, (height + 1) / 2);
}

#define YUV_SP_TO_RGB(suffix)                                               \
  kleidicv_error_t kleidicv_thread_##suffix(                                \
      const uint8_t *src_y, size_t src_y_stride, const uint8_t *src_uv,     \
      size_t src_uv_stride, uint8_t *dst, size_t dst_stride, size_t width,  \
      size_t height, bool is_nv21, kleidicv_thread_multithreading mt) {     \
    return kleidicv_thread_yuv_sp_to_rgb_u8_impl(                           \
        kleidicv_##suffix, src_y, src_y_stride, src_uv, src_uv_stride, dst, \
        dst_stride, width, height, is_nv21, mt);                            \
  }

YUV_SP_TO_RGB(yuv_sp_to_bgr_u8);
YUV_SP_TO_RGB(yuv_sp_to_bgra_u8);
YUV_SP_TO_RGB(yuv_sp_to_rgb_u8);
YUV_SP_TO_RGB(yuv_sp_to_rgba_u8);

template <typename ScalarType, typename FunctionType>
kleidicv_error_t parallel_min_max(FunctionType min_max_func,
                                  const ScalarType *src, size_t src_stride,
                                  size_t width, size_t height,
                                  ScalarType *p_min_value,
                                  ScalarType *p_max_value,
                                  kleidicv_thread_multithreading mt) {
  std::vector<ScalarType> min_values(height,
                                     std::numeric_limits<ScalarType>::max());
  std::vector<ScalarType> max_values(height,
                                     std::numeric_limits<ScalarType>::lowest());

  auto callback = [&](unsigned begin, unsigned end) {
    return min_max_func(src + begin * (src_stride / sizeof(ScalarType)),
                        src_stride, width, end - begin,
                        p_min_value ? min_values.data() + begin : nullptr,
                        p_max_value ? max_values.data() + begin : nullptr);
  };

  auto return_val = parallel_batches(callback, mt, height);

  if (p_min_value) {
    *p_min_value = std::numeric_limits<ScalarType>::max();
    for (ScalarType m : min_values) {
      if (m < *p_min_value) {
        *p_min_value = m;
      }
    }
  }
  if (p_max_value) {
    *p_max_value = std::numeric_limits<ScalarType>::lowest();
    for (ScalarType m : max_values) {
      if (m > *p_max_value) {
        *p_max_value = m;
      }
    }
  }
  return return_val;
}

#define DEFINE_KLEIDICV_THREAD_MIN_MAX(suffix, type)                           \
  kleidicv_error_t kleidicv_thread_min_max_##suffix(                           \
      const type *src, size_t src_stride, size_t width, size_t height,         \
      type *p_min_value, type *p_max_value,                                    \
      kleidicv_thread_multithreading mt) {                                     \
    return parallel_min_max(kleidicv_min_max_##suffix, src, src_stride, width, \
                            height, p_min_value, p_max_value, mt);             \
  }

DEFINE_KLEIDICV_THREAD_MIN_MAX(u8, uint8_t);
DEFINE_KLEIDICV_THREAD_MIN_MAX(s8, int8_t);
DEFINE_KLEIDICV_THREAD_MIN_MAX(u16, uint16_t);
DEFINE_KLEIDICV_THREAD_MIN_MAX(s16, int16_t);
DEFINE_KLEIDICV_THREAD_MIN_MAX(s32, int32_t);
DEFINE_KLEIDICV_THREAD_MIN_MAX(f32, float);

template <typename ScalarType, typename FunctionType>
kleidicv_error_t parallel_min_max_loc(FunctionType min_max_loc_func,
                                      const ScalarType *src, size_t src_stride,
                                      size_t width, size_t height,
                                      size_t *p_min_offset,
                                      size_t *p_max_offset,
                                      kleidicv_thread_multithreading mt) {
  std::vector<size_t> min_offsets(height, 0);
  std::vector<size_t> max_offsets(height, 0);

  auto callback = [&](unsigned begin, unsigned end) {
    return min_max_loc_func(
        src + begin * (src_stride / sizeof(ScalarType)), src_stride, width,
        end - begin, p_min_offset ? min_offsets.data() + begin : nullptr,
        p_max_offset ? max_offsets.data() + begin : nullptr);
  };
  auto return_val = parallel_batches(callback, mt, height);

  if (p_min_offset) {
    *p_min_offset = 0;
    for (size_t i = 0; i < min_offsets.size(); ++i) {
      size_t offs = min_offsets[i] + i * src_stride;
      if (src[offs / sizeof(ScalarType)] <
          src[*p_min_offset / sizeof(ScalarType)]) {
        *p_min_offset = offs;
      }
    }
  }
  if (p_max_offset) {
    *p_max_offset = 0;
    for (size_t i = 0; i < max_offsets.size(); ++i) {
      size_t offs = max_offsets[i] + i * src_stride;
      if (src[offs / sizeof(ScalarType)] >
          src[*p_max_offset / sizeof(ScalarType)]) {
        *p_max_offset = offs;
      }
    }
  }
  return return_val;
}

#define DEFINE_KLEIDICV_THREAD_MIN_MAX_LOC(suffix, type)                 \
  kleidicv_error_t kleidicv_thread_min_max_loc_##suffix(                 \
      const type *src, size_t src_stride, size_t width, size_t height,   \
      size_t *p_min_offset, size_t *p_max_offset,                        \
      kleidicv_thread_multithreading mt) {                               \
    return parallel_min_max_loc(kleidicv_min_max_loc_##suffix, src,      \
                                src_stride, width, height, p_min_offset, \
                                p_max_offset, mt);                       \
  }

DEFINE_KLEIDICV_THREAD_MIN_MAX_LOC(u8, uint8_t);

template <typename F>
kleidicv_error_t kleidicv_thread_filter(F filter, size_t width, size_t height,
                                        size_t channels, size_t kernel_width,
                                        size_t kernel_height,
                                        kleidicv_filter_context_t *context,
                                        kleidicv_thread_multithreading mt) {
  auto callback = [=](unsigned y_begin, unsigned y_end) {
    // The context contains a buffer that can only fit a single row, so can't be
    // shared between threads. Since we don't know how many threads there are,
    // create and destroy a context every time this callback is called. Only use
    // the context argument for the first thread.
    bool create_context = 0 != y_begin;
    kleidicv_filter_context_t *thread_context = context;
    if (create_context) {
      kleidicv_error_t context_create_result = kleidicv_filter_context_create(
          &thread_context, channels, kernel_width, kernel_height, width,
          height);
      // Excluded from coverage because it's impractical to test this.
      // MockMallocToFail can't be used because malloc is used in thread setup.
      // GCOVR_EXCL_START
      if (KLEIDICV_OK != context_create_result) {
        return context_create_result;
      }
      // GCOVR_EXCL_STOP
    }

    kleidicv_error_t result = filter(y_begin, y_end, thread_context);

    if (create_context) {
      kleidicv_error_t context_release_result =
          kleidicv_filter_context_release(thread_context);
      if (KLEIDICV_OK == result) {
        result = context_release_result;
      }
    }
    return result;
  };
  return parallel_batches(callback, mt, height);
}

kleidicv_error_t kleidicv_thread_gaussian_blur_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t channels, size_t kernel_width,
    size_t kernel_height, float sigma_x, float sigma_y,
    kleidicv_border_type_t border_type, kleidicv_filter_context_t *context,
    kleidicv_thread_multithreading mt) {
  auto fixed_border_type = kleidicv::get_fixed_border_type(border_type);
  if (!fixed_border_type) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

  if (!kleidicv::gaussian_blur_is_implemented(width, height, kernel_width,
                                              kernel_height, sigma_x, sigma_y,
                                              channels, *fixed_border_type)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

  if (kernel_width <= 7 || kernel_width == 15 || kernel_width == 21) {
#if KLEIDICV_ENABLE_SME
    if (kHwCapsHasSme) {
      auto callback = [=](unsigned y_begin, unsigned y_end,
                          kleidicv_filter_context_t *thread_context) {
        auto sme_callback = [=]() {
          return kleidicv::sme::gaussian_blur_fixed_stripe_u8(
              src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
              channels, kernel_width, kernel_height, sigma_x, sigma_y,
              *fixed_border_type, thread_context);
        };

        auto sme_call_result_pair =
            SmeThreadLimiter::try_to_run_sme_thread(sme_callback);
        if (sme_call_result_pair.first) {
          return sme_call_result_pair.second;
        }

        // Reimplementing the dispatcher's decision.
#if KLEIDICV_ENABLE_SVE2 && KLEIDICV_ALWAYS_ENABLE_SVE2
        return kleidicv::sve2::gaussian_blur_fixed_stripe_u8(
            src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
            channels, kernel_width, kernel_height, sigma_x, sigma_y,
            *fixed_border_type, thread_context);
#else
        return kleidicv::neon::gaussian_blur_fixed_stripe_u8(
            src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
            channels, kernel_width, kernel_height, sigma_x, sigma_y,
            *fixed_border_type, thread_context);
#endif
      };
      return kleidicv_thread_filter(callback, width, height, channels,
                                    kernel_width, kernel_height, context, mt);
    }
#endif
    auto callback = [=](size_t y_begin, size_t y_end,
                        kleidicv_filter_context_t *thread_context) {
      return kleidicv_gaussian_blur_fixed_stripe_u8(
          src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
          channels, kernel_width, kernel_height, sigma_x, sigma_y,
          *fixed_border_type, thread_context);
    };
    return kleidicv_thread_filter(callback, width, height, channels,
                                  kernel_width, kernel_height, context, mt);
  }

  auto callback = [=](size_t y_begin, size_t y_end,
                      kleidicv_filter_context_t *thread_context) {
    return kleidicv_gaussian_blur_arbitrary_stripe_u8(
        src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
        channels, kernel_width, kernel_height, sigma_x, sigma_y,
        *fixed_border_type, thread_context);
  };
  return kleidicv_thread_filter(callback, width, height, channels, kernel_width,
                                kernel_height, context, mt);
}

kleidicv_error_t kleidicv_thread_separable_filter_2d_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t channels, const uint8_t *kernel_x,
    size_t kernel_width, const uint8_t *kernel_y, size_t kernel_height,
    kleidicv_border_type_t border_type, kleidicv_filter_context_t *context,
    kleidicv_thread_multithreading mt) {
  if (!kleidicv::separable_filter_2d_is_implemented(width, height, kernel_width,
                                                    kernel_height)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

  auto fixed_border_type = kleidicv::get_fixed_border_type(border_type);
  if (!fixed_border_type) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

  auto callback = [=](size_t y_begin, size_t y_end,
                      kleidicv_filter_context_t *thread_context) {
    return kleidicv_separable_filter_2d_stripe_u8(
        src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
        channels, kernel_x, kernel_width, kernel_y, kernel_height,
        *fixed_border_type, thread_context);
  };
  return kleidicv_thread_filter(callback, width, height, channels, kernel_width,
                                kernel_height, context, mt);
}

kleidicv_error_t kleidicv_thread_separable_filter_2d_u16(
    const uint16_t *src, size_t src_stride, uint16_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t channels, const uint16_t *kernel_x,
    size_t kernel_width, const uint16_t *kernel_y, size_t kernel_height,
    kleidicv_border_type_t border_type, kleidicv_filter_context_t *context,
    kleidicv_thread_multithreading mt) {
  if (!kleidicv::separable_filter_2d_is_implemented(width, height, kernel_width,
                                                    kernel_height)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

  auto fixed_border_type = kleidicv::get_fixed_border_type(border_type);
  if (!fixed_border_type) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

  auto callback = [=](size_t y_begin, size_t y_end,
                      kleidicv_filter_context_t *thread_context) {
    return kleidicv_separable_filter_2d_stripe_u16(
        src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
        channels, kernel_x, kernel_width, kernel_y, kernel_height,
        *fixed_border_type, thread_context);
  };
  return kleidicv_thread_filter(callback, width, height, channels, kernel_width,
                                kernel_height, context, mt);
}

kleidicv_error_t kleidicv_thread_separable_filter_2d_s16(
    const int16_t *src, size_t src_stride, int16_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t channels, const int16_t *kernel_x,
    size_t kernel_width, const int16_t *kernel_y, size_t kernel_height,
    kleidicv_border_type_t border_type, kleidicv_filter_context_t *context,
    kleidicv_thread_multithreading mt) {
  if (!kleidicv::separable_filter_2d_is_implemented(width, height, kernel_width,
                                                    kernel_height)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

  auto fixed_border_type = kleidicv::get_fixed_border_type(border_type);
  if (!fixed_border_type) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

  auto callback = [=](size_t y_begin, size_t y_end,
                      kleidicv_filter_context_t *thread_context) {
    return kleidicv_separable_filter_2d_stripe_s16(
        src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
        channels, kernel_x, kernel_width, kernel_y, kernel_height,
        *fixed_border_type, thread_context);
  };
  return kleidicv_thread_filter(callback, width, height, channels, kernel_width,
                                kernel_height, context, mt);
}

kleidicv_error_t kleidicv_thread_blur_and_downsample_u8(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    uint8_t *dst, size_t dst_stride, size_t channels,
    kleidicv_border_type_t border_type, kleidicv_filter_context_t *context,
    kleidicv_thread_multithreading mt) {
  if (!kleidicv::blur_and_downsample_is_implemented(src_width, src_height,
                                                    channels)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

  auto fixed_border_type = kleidicv::get_fixed_border_type(border_type);
  if (!fixed_border_type) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

  auto callback = [=](unsigned y_begin, unsigned y_end,
                      kleidicv_filter_context_t *thread_context) {
    return kleidicv_blur_and_downsample_stripe_u8(
        src, src_stride, src_width, src_height, dst, dst_stride, y_begin, y_end,
        channels, *fixed_border_type, thread_context);
  };
  return kleidicv_thread_filter(callback, src_width, src_height, channels, 5, 5,
                                context, mt);
}

kleidicv_error_t kleidicv_thread_sobel_3x3_horizontal_s16_u8(
    const uint8_t *src, size_t src_stride, int16_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t channels,
    kleidicv_thread_multithreading mt) {
  if (!kleidicv::sobel_is_implemented(width, height, 3)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

#if KLEIDICV_ENABLE_SME
  if (kHwCapsHasSme) {
    auto callback = [=](unsigned y_begin, unsigned y_end) {
      auto sme_callback = [=]() {
        return kleidicv::sme::sobel_3x3_horizontal_stripe_s16_u8(
            src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
            channels);
      };

      auto sme_call_result_pair =
          SmeThreadLimiter::try_to_run_sme_thread(sme_callback);
      if (sme_call_result_pair.first) {
        return sme_call_result_pair.second;
      }

      // Reimplementing the dispatcher's decision.
#if KLEIDICV_ENABLE_SVE2 && KLEIDICV_ALWAYS_ENABLE_SVE2
      return kleidicv::sve2::sobel_3x3_horizontal_stripe_s16_u8(
          src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
          channels);
#else
      return kleidicv::neon::sobel_3x3_horizontal_stripe_s16_u8(
          src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
          channels);
#endif
    };
    return parallel_batches(callback, mt, height);
  }
#endif

  auto callback = [=](unsigned y_begin, unsigned y_end) {
    return kleidicv_sobel_3x3_horizontal_stripe_s16_u8(
        src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
        channels);
  };
  return parallel_batches(callback, mt, height);
}

kleidicv_error_t kleidicv_thread_median_blur_u8(
    const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t channels, size_t kernel_width,
    size_t kernel_height, kleidicv_border_type_t border_type,
    kleidicv_thread_multithreading mt) {
  auto result_pair = kleidicv::median_blur_is_implemented(
      src, src_stride, dst, dst_stride, width, height, channels, kernel_width,
      kernel_height, border_type);

  auto checks_result = result_pair.first;
  auto fixed_border_type = result_pair.second;
  if (checks_result != KLEIDICV_OK) {
    return checks_result;
  }

  if (kernel_width <= 7) {
#if KLEIDICV_ENABLE_SME
    if (kHwCapsHasSme) {
      auto callback = [=](unsigned y_begin, unsigned y_end) {
        auto sme_callback = [=]() {
          return kleidicv::sme::median_blur_sorting_network_stripe<uint8_t>(
              src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
              channels, kernel_width, kernel_height, fixed_border_type);
        };

        auto sme_call_result_pair =
            SmeThreadLimiter::try_to_run_sme_thread(sme_callback);
        if (sme_call_result_pair.first) {
          return sme_call_result_pair.second;
        }

        // Reimplementing the dispatcher's decision.
#if KLEIDICV_ENABLE_SVE2 && KLEIDICV_ALWAYS_ENABLE_SVE2
        return kleidicv::sve2::median_blur_sorting_network_stripe<uint8_t>(
            src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
            channels, kernel_width, kernel_height, fixed_border_type);
#else
        return kleidicv::neon::median_blur_sorting_network_stripe<uint8_t>(
            src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
            channels, kernel_width, kernel_height, fixed_border_type);
#endif
      };
      return parallel_batches(callback, mt, height);
    }
#endif

    auto callback = [=](unsigned y_begin, unsigned y_end) {
      return kleidicv_median_blur_sorting_network_stripe_u8(
          src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
          channels, kernel_width, kernel_height, fixed_border_type);
    };
    return parallel_batches(callback, mt, height);
  }

  if (kernel_width > 7 && kernel_width <= 15) {
    auto callback = [=](unsigned y_begin, unsigned y_end) {
      return kleidicv_median_blur_small_hist_stripe_u8(
          src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
          channels, kernel_width, kernel_height, fixed_border_type);
    };
    return parallel_batches(callback, mt, height);
  }

  auto callback = [=](unsigned y_begin, unsigned y_end) {
    return kleidicv_median_blur_large_hist_stripe_u8(
        src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
        channels, kernel_width, kernel_height, fixed_border_type);
  };
  return parallel_batches(callback, mt, height);
}

kleidicv_error_t kleidicv_thread_median_blur_s16(
    const int16_t *src, size_t src_stride, int16_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t channels, size_t kernel_width,
    size_t kernel_height, kleidicv_border_type_t border_type,
    kleidicv_thread_multithreading mt) {
  auto result_pair = kleidicv::median_blur_is_implemented(
      src, src_stride, dst, dst_stride, width, height, channels, kernel_width,
      kernel_height, border_type);

  auto checks_result = result_pair.first;
  auto fixed_border_type = result_pair.second;
  if (checks_result != KLEIDICV_OK) {
    return checks_result;
  }

#if KLEIDICV_ENABLE_SME
  if (kHwCapsHasSme) {
    auto callback = [=](unsigned y_begin, unsigned y_end) {
      auto sme_callback = [=]() {
        return kleidicv::sme::median_blur_sorting_network_stripe<int16_t>(
            src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
            channels, kernel_width, kernel_height, fixed_border_type);
      };

      auto sme_call_result_pair =
          SmeThreadLimiter::try_to_run_sme_thread(sme_callback);
      if (sme_call_result_pair.first) {
        return sme_call_result_pair.second;
      }

      // Reimplementing the dispatcher's decision.
#if KLEIDICV_ENABLE_SVE2 && KLEIDICV_ALWAYS_ENABLE_SVE2
      return kleidicv::sve2::median_blur_sorting_network_stripe<int16_t>(
          src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
          channels, kernel_width, kernel_height, fixed_border_type);
#else
      return kleidicv::neon::median_blur_sorting_network_stripe<int16_t>(
          src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
          channels, kernel_width, kernel_height, fixed_border_type);
#endif
    };
    return parallel_batches(callback, mt, height);
  }
#endif

  auto callback = [=](unsigned y_begin, unsigned y_end) {
    return kleidicv_median_blur_sorting_network_stripe_s16(
        src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
        channels, kernel_width, kernel_height, fixed_border_type);
  };
  return parallel_batches(callback, mt, height);
}

kleidicv_error_t kleidicv_thread_median_blur_u16(
    const uint16_t *src, size_t src_stride, uint16_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t channels, size_t kernel_width,
    size_t kernel_height, kleidicv_border_type_t border_type,
    kleidicv_thread_multithreading mt) {
  auto result_pair = kleidicv::median_blur_is_implemented(
      src, src_stride, dst, dst_stride, width, height, channels, kernel_width,
      kernel_height, border_type);

  auto checks_result = result_pair.first;
  auto fixed_border_type = result_pair.second;
  if (checks_result != KLEIDICV_OK) {
    return checks_result;
  }

#if KLEIDICV_ENABLE_SME
  if (kHwCapsHasSme) {
    auto callback = [=](unsigned y_begin, unsigned y_end) {
      auto sme_callback = [=]() {
        return kleidicv::sme::median_blur_sorting_network_stripe<uint16_t>(
            src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
            channels, kernel_width, kernel_height, fixed_border_type);
      };

      auto sme_call_result_pair =
          SmeThreadLimiter::try_to_run_sme_thread(sme_callback);
      if (sme_call_result_pair.first) {
        return sme_call_result_pair.second;
      }

      // Reimplementing the dispatcher's decision.
#if KLEIDICV_ENABLE_SVE2 && KLEIDICV_ALWAYS_ENABLE_SVE2
      return kleidicv::sve2::median_blur_sorting_network_stripe<uint16_t>(
          src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
          channels, kernel_width, kernel_height, fixed_border_type);
#else
      return kleidicv::neon::median_blur_sorting_network_stripe<uint16_t>(
          src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
          channels, kernel_width, kernel_height, fixed_border_type);
#endif
    };
    return parallel_batches(callback, mt, height);
  }
#endif

  auto callback = [=](unsigned y_begin, unsigned y_end) {
    return kleidicv_median_blur_sorting_network_stripe_u16(
        src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
        channels, kernel_width, kernel_height, fixed_border_type);
  };
  return parallel_batches(callback, mt, height);
}

kleidicv_error_t kleidicv_thread_median_blur_f32(
    const float *src, size_t src_stride, float *dst, size_t dst_stride,
    size_t width, size_t height, size_t channels, size_t kernel_width,
    size_t kernel_height, kleidicv_border_type_t border_type,
    kleidicv_thread_multithreading mt) {
  auto result_pair = kleidicv::median_blur_is_implemented(
      src, src_stride, dst, dst_stride, width, height, channels, kernel_width,
      kernel_height, border_type);

  auto checks_result = result_pair.first;
  auto fixed_border_type = result_pair.second;
  if (checks_result != KLEIDICV_OK) {
    return checks_result;
  }

#if KLEIDICV_ENABLE_SME
  if (kHwCapsHasSme) {
    auto callback = [=](unsigned y_begin, unsigned y_end) {
      auto sme_callback = [=]() {
        return kleidicv::sme::median_blur_sorting_network_stripe<float>(
            src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
            channels, kernel_width, kernel_height, fixed_border_type);
      };

      auto sme_call_result_pair =
          SmeThreadLimiter::try_to_run_sme_thread(sme_callback);
      if (sme_call_result_pair.first) {
        return sme_call_result_pair.second;
      }

      // Reimplementing the dispatcher's decision.
#if KLEIDICV_ENABLE_SVE2 && KLEIDICV_ALWAYS_ENABLE_SVE2
      return kleidicv::sve2::median_blur_sorting_network_stripe<float>(
          src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
          channels, kernel_width, kernel_height, fixed_border_type);
#else
      return kleidicv::neon::median_blur_sorting_network_stripe<float>(
          src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
          channels, kernel_width, kernel_height, fixed_border_type);
#endif
    };
    return parallel_batches(callback, mt, height);
  }
#endif
  auto callback = [=](unsigned y_begin, unsigned y_end) {
    return kleidicv_median_blur_sorting_network_stripe_f32(
        src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
        channels, kernel_width, kernel_height, fixed_border_type);
  };
  return parallel_batches(callback, mt, height);
}

kleidicv_error_t kleidicv_thread_sobel_3x3_vertical_s16_u8(
    const uint8_t *src, size_t src_stride, int16_t *dst, size_t dst_stride,
    size_t width, size_t height, size_t channels,
    kleidicv_thread_multithreading mt) {
  if (!kleidicv::sobel_is_implemented(width, height, 3)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

#if KLEIDICV_ENABLE_SME
  if (kHwCapsHasSme) {
    auto callback = [=](unsigned y_begin, unsigned y_end) {
      auto sme_callback = [=]() {
        return kleidicv::sme::sobel_3x3_vertical_stripe_s16_u8(
            src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
            channels);
      };

      auto sme_call_result_pair =
          SmeThreadLimiter::try_to_run_sme_thread(sme_callback);
      if (sme_call_result_pair.first) {
        return sme_call_result_pair.second;
      }

      // Reimplementing the dispatcher's decision.
#if KLEIDICV_ENABLE_SVE2 && KLEIDICV_ALWAYS_ENABLE_SVE2
      return kleidicv::sve2::sobel_3x3_vertical_stripe_s16_u8(
          src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
          channels);
#else
      return kleidicv::neon::sobel_3x3_vertical_stripe_s16_u8(
          src, src_stride, dst, dst_stride, width, height, y_begin, y_end,
          channels);
#endif
    };
    return parallel_batches(callback, mt, height);
  }
#endif

  auto callback = [=](unsigned y_begin, unsigned y_end) {
    return kleidicv_sobel_3x3_vertical_stripe_s16_u8(src, src_stride, dst,
                                                     dst_stride, width, height,
                                                     y_begin, y_end, channels);
  };
  return parallel_batches(callback, mt, height);
}

kleidicv_error_t kleidicv_thread_scharr_interleaved_s16_u8(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    size_t src_channels, int16_t *dst, size_t dst_stride,
    kleidicv_thread_multithreading mt) {
  if (!kleidicv::scharr_interleaved_is_implemented(src_width, src_height,
                                                   src_channels)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

  auto callback = [=](unsigned y_begin, unsigned y_end) {
    return kleidicv_scharr_interleaved_stripe_s16_u8(
        src, src_stride, src_width, src_height, src_channels, dst, dst_stride,
        y_begin, y_end);
  };

  // height is decremented by 2 as the result has less rows.
  return parallel_batches(callback, mt, src_height - 2);
}

kleidicv_error_t kleidicv_thread_resize_to_quarter_u8(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    uint8_t *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    kleidicv_thread_multithreading mt) {
  auto callback = [=](unsigned begin, unsigned end) {
    size_t src_begin = size_t{begin} * 2;
    size_t src_end = std::min<size_t>(src_height, size_t{end} * 2);
    size_t dst_begin = begin;
    size_t dst_end = std::min<size_t>(dst_height, end);

    // half of odd height is rounded towards zero?
    if (dst_begin == dst_end) {
      return KLEIDICV_OK;
    }

#if KLEIDICV_ENABLE_SME
    if (kHwCapsHasSme) {
      auto sme_callback = [=]() {
        return kleidicv::sme::resize_to_quarter_u8(
            src + src_begin * src_stride, src_stride, src_width,
            src_end - src_begin, dst + dst_begin * dst_stride, dst_stride,
            dst_width, dst_end - dst_begin);
      };

      auto sme_call_result_pair =
          SmeThreadLimiter::try_to_run_sme_thread(sme_callback);
      if (sme_call_result_pair.first) {
        return sme_call_result_pair.second;
      }

      // Reimplementing the dispatcher's decision.
#if KLEIDICV_ENABLE_SVE2 && KLEIDICV_ALWAYS_ENABLE_SVE2
      return kleidicv::sve2::resize_to_quarter_u8(
          src + src_begin * src_stride, src_stride, src_width,
          src_end - src_begin, dst + dst_begin * dst_stride, dst_stride,
          dst_width, dst_end - dst_begin);
#else
      return kleidicv::neon::resize_to_quarter_u8(
          src + src_begin * src_stride, src_stride, src_width,
          src_end - src_begin, dst + dst_begin * dst_stride, dst_stride,
          dst_width, dst_end - dst_begin);
#endif
    }
#endif

    return kleidicv_resize_to_quarter_u8(
        src + src_begin * src_stride, src_stride, src_width,
        src_end - src_begin, dst + dst_begin * dst_stride, dst_stride,
        dst_width, dst_end - dst_begin);
  };
  return parallel_batches(callback, mt, (src_height + 1) / 2);
}

kleidicv_error_t kleidicv_thread_resize_linear_u8(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    uint8_t *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    kleidicv_thread_multithreading mt) {
  if (!kleidicv::resize_linear_u8_is_implemented(src_width, src_height,
                                                 dst_width, dst_height)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

#if KLEIDICV_ENABLE_SME
  if (kHwCapsHasSme) {
    auto callback = [=](unsigned y_begin, unsigned y_end) {
      auto sme_callback = [=]() {
        return kleidicv::sme::resize_linear_stripe_u8(
            src, src_stride, src_width, src_height, y_begin,
            std::min<size_t>(src_height, y_end + 1), dst, dst_stride, dst_width,
            dst_height);
      };

      auto sme_call_result_pair =
          SmeThreadLimiter::try_to_run_sme_thread(sme_callback);
      if (sme_call_result_pair.first) {
        return sme_call_result_pair.second;
      }

      // Reimplementing the dispatcher's decision.
#if KLEIDICV_ENABLE_SVE2 && KLEIDICV_ALWAYS_ENABLE_SVE2
      return kleidicv::sve2::resize_linear_stripe_u8(
          src, src_stride, src_width, src_height, y_begin,
          std::min<size_t>(src_height, y_end + 1), dst, dst_stride, dst_width,
          dst_height);
#else
      return kleidicv::neon::resize_linear_stripe_u8(
          src, src_stride, src_width, src_height, y_begin,
          std::min<size_t>(src_height, y_end + 1), dst, dst_stride, dst_width,
          dst_height);
#endif
    };
    return parallel_batches(callback, mt, std::max<size_t>(1, src_height - 1));
  }
#endif

  auto callback = [=](unsigned y_begin, unsigned y_end) {
    return kleidicv_resize_linear_stripe_u8(
        src, src_stride, src_width, src_height, y_begin,
        std::min<size_t>(src_height, y_end + 1), dst, dst_stride, dst_width,
        dst_height);
  };
  return parallel_batches(callback, mt, std::max<size_t>(1, src_height - 1));
}

kleidicv_error_t kleidicv_thread_resize_linear_f32(
    const float *src, size_t src_stride, size_t src_width, size_t src_height,
    float *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    kleidicv_thread_multithreading mt) {
  if (!kleidicv::resize_linear_f32_is_implemented(src_width, src_height,
                                                  dst_width, dst_height)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

#if KLEIDICV_ENABLE_SME
  if (kHwCapsHasSme) {
    auto callback = [=](unsigned y_begin, unsigned y_end) {
      auto sme_callback = [=]() {
        return kleidicv::sme::resize_linear_stripe_f32(
            src, src_stride, src_width, src_height, y_begin,
            std::min<size_t>(src_height, y_end + 1), dst, dst_stride, dst_width,
            dst_height);
      };

      auto sme_call_result_pair =
          SmeThreadLimiter::try_to_run_sme_thread(sme_callback);
      if (sme_call_result_pair.first) {
        return sme_call_result_pair.second;
      }

      // Reimplementing the dispatcher's decision.
#if KLEIDICV_ENABLE_SVE2 && KLEIDICV_ALWAYS_ENABLE_SVE2
      return kleidicv::sve2::resize_linear_stripe_f32(
          src, src_stride, src_width, src_height, y_begin,
          std::min<size_t>(src_height, y_end + 1), dst, dst_stride, dst_width,
          dst_height);
#else
      return kleidicv::neon::resize_linear_stripe_f32(
          src, src_stride, src_width, src_height, y_begin,
          std::min<size_t>(src_height, y_end + 1), dst, dst_stride, dst_width,
          dst_height);
#endif
    };
    return parallel_batches(callback, mt, std::max<size_t>(1, src_height - 1));
  }
#endif

  auto callback = [=](unsigned y_begin, unsigned y_end) {
    return kleidicv_resize_linear_stripe_f32(
        src, src_stride, src_width, src_height, y_begin,
        std::min<size_t>(src_height, y_end + 1), dst, dst_stride, dst_width,
        dst_height);
  };
  return parallel_batches(callback, mt, std::max<size_t>(1, src_height - 1));
}

kleidicv_error_t kleidicv_thread_remap_s16_u8(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    uint8_t *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    size_t channels, const int16_t *mapxy, size_t mapxy_stride,
    kleidicv_border_type_t border_type, const uint8_t *border_value,
    kleidicv_thread_multithreading mt) {
  if (!kleidicv::remap_s16_is_implemented<uint8_t>(src_stride, src_width,
                                                   src_height, dst_width,
                                                   border_type, channels)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  auto callback = [=](unsigned begin, unsigned end) {
    return kleidicv_remap_s16_u8(
        src, src_stride, src_width, src_height,
        dst + begin * dst_stride / sizeof(uint8_t), dst_stride, dst_width,
        end - begin, channels,
        mapxy + static_cast<ptrdiff_t>(begin * mapxy_stride / sizeof(int16_t)),
        mapxy_stride, border_type, border_value);
  };
  return parallel_batches(callback, mt, dst_height);
}

kleidicv_error_t kleidicv_thread_remap_s16_u16(
    const uint16_t *src, size_t src_stride, size_t src_width, size_t src_height,
    uint16_t *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    size_t channels, const int16_t *mapxy, size_t mapxy_stride,
    kleidicv_border_type_t border_type, const uint16_t *border_value,
    kleidicv_thread_multithreading mt) {
  if (!kleidicv::remap_s16_is_implemented<uint16_t>(src_stride, src_width,
                                                    src_height, dst_width,
                                                    border_type, channels)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  auto callback = [=](unsigned begin, unsigned end) {
    return kleidicv_remap_s16_u16(
        src, src_stride, src_width, src_height,
        dst + static_cast<ptrdiff_t>(begin * dst_stride / sizeof(uint16_t)),
        dst_stride, dst_width, end - begin, channels,
        mapxy + static_cast<ptrdiff_t>(begin * mapxy_stride / sizeof(int16_t)),
        mapxy_stride, border_type, border_value);
  };
  return parallel_batches(callback, mt, dst_height);
}

kleidicv_error_t kleidicv_thread_remap_s16point5_u8(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    uint8_t *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    size_t channels, const int16_t *mapxy, size_t mapxy_stride,
    const uint16_t *mapfrac, size_t mapfrac_stride,
    kleidicv_border_type_t border_type, const uint8_t *border_value,
    kleidicv_thread_multithreading mt) {
  if (!kleidicv::remap_s16point5_is_implemented<uint8_t>(
          src_stride, src_width, src_height, dst_width, border_type,
          channels)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  auto callback = [=](unsigned begin, unsigned end) {
    return kleidicv_remap_s16point5_u8(
        src, src_stride, src_width, src_height,
        dst + begin * dst_stride / sizeof(uint8_t), dst_stride, dst_width,
        end - begin, channels,
        mapxy + static_cast<ptrdiff_t>(begin * mapxy_stride / sizeof(int16_t)),
        mapxy_stride,
        mapfrac +
            static_cast<ptrdiff_t>(begin * mapfrac_stride / sizeof(uint16_t)),
        mapfrac_stride, border_type, border_value);
  };
  return parallel_batches(callback, mt, dst_height);
}

kleidicv_error_t kleidicv_thread_remap_s16point5_u16(
    const uint16_t *src, size_t src_stride, size_t src_width, size_t src_height,
    uint16_t *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    size_t channels, const int16_t *mapxy, size_t mapxy_stride,
    const uint16_t *mapfrac, size_t mapfrac_stride,
    kleidicv_border_type_t border_type, const uint16_t *border_value,
    kleidicv_thread_multithreading mt) {
  if (!kleidicv::remap_s16point5_is_implemented<uint16_t>(
          src_stride, src_width, src_height, dst_width, border_type,
          channels)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  auto callback = [=](unsigned begin, unsigned end) {
    return kleidicv_remap_s16point5_u16(
        src, src_stride, src_width, src_height,
        dst + static_cast<ptrdiff_t>(begin * dst_stride / sizeof(uint16_t)),
        dst_stride, dst_width, end - begin, channels,
        mapxy + static_cast<ptrdiff_t>(begin * mapxy_stride / sizeof(int16_t)),
        mapxy_stride,
        mapfrac +
            static_cast<ptrdiff_t>(begin * mapfrac_stride / sizeof(uint16_t)),
        mapfrac_stride, border_type, border_value);
  };
  return parallel_batches(callback, mt, dst_height);
}

kleidicv_error_t kleidicv_thread_remap_f32_u8(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    uint8_t *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    size_t channels, const float *mapx, size_t mapx_stride, const float *mapy,
    size_t mapy_stride, kleidicv_interpolation_type_t interpolation,
    kleidicv_border_type_t border_type, const uint8_t *border_value,
    kleidicv_thread_multithreading mt) {
  if (!kleidicv::remap_f32_is_implemented<uint8_t>(
          src_stride, src_width, src_height, dst_width, dst_height, border_type,
          channels, interpolation)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  auto callback = [=](unsigned begin, unsigned end) {
    return kleidicv_remap_f32_u8(
        src, src_stride, src_width, src_height,
        dst + static_cast<ptrdiff_t>(begin * dst_stride / sizeof(uint8_t)),
        dst_stride, dst_width, end - begin, channels,
        mapx + static_cast<ptrdiff_t>(begin * mapx_stride / sizeof(float)),
        mapx_stride,
        mapy + static_cast<ptrdiff_t>(begin * mapy_stride / sizeof(float)),
        mapy_stride, interpolation, border_type, border_value);
  };
  return parallel_batches(callback, mt, dst_height);
}

kleidicv_error_t kleidicv_thread_remap_f32_u16(
    const uint16_t *src, size_t src_stride, size_t src_width, size_t src_height,
    uint16_t *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    size_t channels, const float *mapx, size_t mapx_stride, const float *mapy,
    size_t mapy_stride, kleidicv_interpolation_type_t interpolation,
    kleidicv_border_type_t border_type, const uint16_t *border_value,
    kleidicv_thread_multithreading mt) {
  if (!kleidicv::remap_f32_is_implemented<uint16_t>(
          src_stride, src_width, src_height, dst_width, dst_height, border_type,
          channels, interpolation)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }
  auto callback = [=](unsigned begin, unsigned end) {
    return kleidicv_remap_f32_u16(
        src, src_stride, src_width, src_height,
        dst + static_cast<ptrdiff_t>(begin * dst_stride / sizeof(uint16_t)),
        dst_stride, dst_width, end - begin, channels,
        mapx + static_cast<ptrdiff_t>(begin * mapx_stride / sizeof(float)),
        mapx_stride,
        mapy + static_cast<ptrdiff_t>(begin * mapy_stride / sizeof(float)),
        mapy_stride, interpolation, border_type, border_value);
  };
  return parallel_batches(callback, mt, dst_height);
}

kleidicv_error_t kleidicv_thread_warp_perspective_u8(
    const uint8_t *src, size_t src_stride, size_t src_width, size_t src_height,
    uint8_t *dst, size_t dst_stride, size_t dst_width, size_t dst_height,
    const float transformation[9], size_t channels,
    kleidicv_interpolation_type_t interpolation,
    kleidicv_border_type_t border_type, const uint8_t *border_value,
    kleidicv_thread_multithreading mt) {
  if (!kleidicv::warp_perspective_is_implemented<uint8_t>(
          dst_width, channels, interpolation, border_type)) {
    return KLEIDICV_ERROR_NOT_IMPLEMENTED;
  }

  auto callback = [=](unsigned y_begin, unsigned y_end) {
    return kleidicv_warp_perspective_stripe_u8(
        src, src_stride, src_width, src_height, dst, dst_stride, dst_width,
        dst_height, y_begin, std::min<size_t>(dst_height, y_end + 1),
        transformation, channels, interpolation, border_type, border_value);
  };
  return parallel_batches(callback, mt, dst_height);
}
