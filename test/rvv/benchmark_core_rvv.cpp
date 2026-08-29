// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "kleidicv/kleidicv.h"
#include "kleidicv/resize/resize_linear.h"

namespace {

constexpr size_t kElements = 4 * 1024 * 1024;
constexpr size_t kIterations = 20;

template <typename Callback>
double measure_ns_per_element(Callback callback) {
  const auto begin = std::chrono::steady_clock::now();
  for (size_t iteration = 0; iteration < kIterations; ++iteration) {
    if (callback() != KLEIDICV_OK) {
      return -1.0;
    }
  }
  const auto end = std::chrono::steady_clock::now();
  const double nanoseconds =
      std::chrono::duration<double, std::nano>(end - begin).count();
  return nanoseconds / static_cast<double>(kElements * kIterations);
}

}  // namespace

int main() {
  std::vector<uint8_t> src_a(kElements);
  std::vector<uint8_t> src_b(kElements);
  std::vector<uint8_t> dst(kElements);
  for (size_t i = 0; i < kElements; ++i) {
    src_a[i] = static_cast<uint8_t>(i * 17 + 3);
    src_b[i] = static_cast<uint8_t>(i * 29 + 11);
  }

  const double add_ns = measure_ns_per_element([&] {
    return kleidicv_saturating_add_u8(
        src_a.data(), kElements, src_b.data(), kElements, dst.data(),
        kElements, kElements, 1);
  });
  const uint8_t add_checksum = dst[kElements / 3];

  const double threshold_ns = measure_ns_per_element([&] {
    return kleidicv_threshold_binary_u8(src_a.data(), kElements, dst.data(),
                                        kElements, kElements, 1, 127, 255);
  });
  const uint8_t threshold_checksum = dst[kElements / 5];

  size_t nonzero_count = 0;
  const double count_ns = measure_ns_per_element([&] {
    return kleidicv_count_nonzeros_u8(src_a.data(), kElements, kElements, 1,
                                      &nonzero_count);
  });

  uint8_t minimum = 0;
  uint8_t maximum = 0;
  const double min_max_ns = measure_ns_per_element([&] {
    return kleidicv_min_max_u8(src_a.data(), kElements, kElements, 1,
                               &minimum, &maximum);
  });

  size_t minimum_offset = 0;
  size_t maximum_offset = 0;
  const double min_max_loc_ns = measure_ns_per_element([&] {
    return kleidicv_min_max_loc_u8(src_a.data(), kElements, kElements, 1,
                                   &minimum_offset, &maximum_offset);
  });

  std::vector<uint8_t> rgba(kElements * 4);
  const double gray_to_rgba_ns = measure_ns_per_element([&] {
    return kleidicv_gray_to_rgba_u8(src_a.data(), kElements, rgba.data(),
                                     kElements * 4, kElements, 1);
  });
  const uint8_t rgba_checksum = rgba[kElements + 3];

  std::vector<uint8_t> interleaved(kElements * 3);
  std::vector<uint8_t> channel0(kElements);
  std::vector<uint8_t> channel1(kElements);
  std::vector<uint8_t> channel2(kElements);
  void *channels[3] = {channel0.data(), channel1.data(), channel2.data()};
  const size_t channel_strides[3] = {kElements, kElements, kElements};
  const double split_ns = measure_ns_per_element([&] {
    return kleidicv_split(interleaved.data(), kElements * 3, channels,
                           channel_strides, kElements, 1, 3, 1);
  });
  const uint8_t split_checksum = channel2[kElements / 7];

  std::vector<uint8_t> bgr(kElements * 3);
  const double rgba_to_bgr_ns = measure_ns_per_element([&] {
    return kleidicv_rgba_to_bgr_u8(rgba.data(), kElements * 4, bgr.data(),
                                    kElements * 3, kElements, 1);
  });
  const uint8_t bgr_checksum = bgr[kElements / 11];

  std::vector<float> floats(kElements);
  const double u8_to_f32_ns = measure_ns_per_element([&] {
    return kleidicv_u8_to_f32(src_a.data(), kElements, floats.data(),
                               kElements * sizeof(float), kElements, 1);
  });
  const float float_checksum = floats[kElements / 13];

  std::vector<float> exp_input(kElements);
  std::vector<float> exp_output(kElements);
  for (size_t i = 0; i < kElements; ++i) {
    exp_input[i] = static_cast<float>(static_cast<int>(i % 2001) - 1000) /
                   100.0F;
  }
  const double exp_ns = measure_ns_per_element([&] {
    return kleidicv_exp_f32(exp_input.data(), kElements * sizeof(float),
                            exp_output.data(), kElements * sizeof(float),
                            kElements, 1);
  });
  const float exp_checksum = exp_output[kElements / 17];

  float sum = 0.0F;
  const double sum_ns = measure_ns_per_element([&] {
    return kleidicv_sum_f32(floats.data(), kElements * sizeof(float),
                            kElements, 1, &sum);
  });

  const double f32_to_u8_ns = measure_ns_per_element([&] {
    return kleidicv_f32_to_u8(floats.data(), kElements * sizeof(float),
                               dst.data(), kElements, kElements, 1);
  });
  const uint8_t converted_checksum = dst[kElements / 13];

  constexpr size_t kMatrixSide = 2048;
  const double transpose_ns = measure_ns_per_element([&] {
    return kleidicv_transpose(src_a.data(), kMatrixSide, dst.data(),
                              kMatrixSide, kMatrixSide, kMatrixSide, 1);
  });
  const uint8_t transpose_checksum = dst[kElements / 17];

  const double multiply_ns = measure_ns_per_element([&] {
    return kleidicv_saturating_multiply_u8(
        src_a.data(), kElements, src_b.data(), kElements, dst.data(),
        kElements, kElements, 1, 1.0);
  });
  const uint8_t multiply_checksum = dst[kElements / 19];

  const double scale_u8_ns = measure_ns_per_element([&] {
    return kleidicv_scale_u8(src_a.data(), kElements, dst.data(), kElements,
                             kElements, 1, 1.25, -7.5);
  });
  const uint8_t scale_u8_checksum = dst[kElements / 23];

  std::vector<float> scaled_floats(kElements);
  const double scale_f32_ns = measure_ns_per_element([&] {
    return kleidicv_scale_f32(
        floats.data(), kElements * sizeof(float), scaled_floats.data(),
        kElements * sizeof(float), kElements, 1, 1.125, -3.5);
  });
  const float scale_f32_checksum = scaled_floats[kElements / 29];

  const double dilate_ns = measure_ns_per_element([&] {
    return kleidicv_dilate_u8(
        src_a.data(), kMatrixSide, dst.data(), kMatrixSide, kMatrixSide,
        kMatrixSide, 1, 3, 3, 1, 1, KLEIDICV_BORDER_TYPE_REPLICATE, nullptr,
        1);
  });
  const uint8_t dilate_checksum = dst[kElements / 31];

  std::vector<int16_t> sobel(kElements);
  const double sobel_ns = measure_ns_per_element([&] {
    return kleidicv_sobel_3x3_horizontal_s16_u8(
        src_a.data(), kMatrixSide, sobel.data(),
        kMatrixSide * sizeof(int16_t), kMatrixSide, kMatrixSide, 1);
  });
  const int16_t sobel_checksum = sobel[kElements / 37];

  std::vector<int16_t> scharr(kElements * 2);
  const double scharr_ns = measure_ns_per_element([&] {
    return kleidicv_scharr_interleaved_s16_u8(
        src_a.data(), kMatrixSide, kMatrixSide, kMatrixSide, 1, scharr.data(),
        (kMatrixSide - 2) * 2 * sizeof(int16_t));
  });
  const int16_t scharr_checksum = scharr[kElements / 41];

  const double resize_quarter_ns = measure_ns_per_element([&] {
    return kleidicv_resize_linear_u8(
        src_a.data(), kMatrixSide, kMatrixSide, kMatrixSide, dst.data(),
        kMatrixSide / 2, kMatrixSide / 2, kMatrixSide / 2, 1);
  });
  const uint8_t resize_quarter_checksum = dst[kElements / 43];

  if (add_ns < 0.0 || threshold_ns < 0.0 || count_ns < 0.0 ||
      min_max_ns < 0.0 || min_max_loc_ns < 0.0 || sum_ns < 0.0 ||
      gray_to_rgba_ns < 0.0 || split_ns < 0.0 || rgba_to_bgr_ns < 0.0 ||
      u8_to_f32_ns < 0.0 || exp_ns < 0.0 || f32_to_u8_ns < 0.0 ||
      transpose_ns < 0.0 ||
      multiply_ns < 0.0 || scale_u8_ns < 0.0 || scale_f32_ns < 0.0 ||
      dilate_ns < 0.0 || sobel_ns < 0.0 || scharr_ns < 0.0 ||
      resize_quarter_ns < 0.0) {
    std::fputs("benchmark operation failed\n", stderr);
    return 1;
  }
  std::printf("saturating_add_u8 %.4f ns/element checksum=%u\n", add_ns,
              static_cast<unsigned>(add_checksum));
  std::printf("threshold_binary_u8 %.4f ns/element checksum=%u\n",
              threshold_ns, static_cast<unsigned>(threshold_checksum));
  std::printf("count_nonzeros_u8 %.4f ns/element count=%zu\n", count_ns,
              nonzero_count);
  std::printf("min_max_u8 %.4f ns/element values=%u/%u\n", min_max_ns,
              static_cast<unsigned>(minimum), static_cast<unsigned>(maximum));
  std::printf("min_max_loc_u8 %.4f ns/element offsets=%zu/%zu\n",
              min_max_loc_ns, minimum_offset, maximum_offset);
  std::printf("gray_to_rgba_u8 %.4f ns/pixel checksum=%u\n", gray_to_rgba_ns,
              static_cast<unsigned>(rgba_checksum));
  std::printf("split_u8_c3 %.4f ns/pixel checksum=%u\n", split_ns,
              static_cast<unsigned>(split_checksum));
  std::printf("rgba_to_bgr_u8 %.4f ns/pixel checksum=%u\n", rgba_to_bgr_ns,
              static_cast<unsigned>(bgr_checksum));
  std::printf("u8_to_f32 %.4f ns/element checksum=%.1f\n", u8_to_f32_ns,
              static_cast<double>(float_checksum));
  std::printf("exp_f32 %.4f ns/element checksum=%.6g\n", exp_ns,
              static_cast<double>(exp_checksum));
  std::printf("sum_f32 %.4f ns/element sum=%.1f\n", sum_ns,
              static_cast<double>(sum));
  std::printf("f32_to_u8 %.4f ns/element checksum=%u\n", f32_to_u8_ns,
              static_cast<unsigned>(converted_checksum));
  std::printf("transpose_u8 %.4f ns/pixel checksum=%u\n", transpose_ns,
              static_cast<unsigned>(transpose_checksum));
  std::printf("saturating_multiply_u8 %.4f ns/element checksum=%u\n",
              multiply_ns, static_cast<unsigned>(multiply_checksum));
  std::printf("scale_u8 %.4f ns/element checksum=%u\n", scale_u8_ns,
              static_cast<unsigned>(scale_u8_checksum));
  std::printf("scale_f32 %.4f ns/element checksum=%.1f\n", scale_f32_ns,
              static_cast<double>(scale_f32_checksum));
  std::printf("dilate_u8_3x3 %.4f ns/pixel checksum=%u\n", dilate_ns,
              static_cast<unsigned>(dilate_checksum));
  std::printf("sobel_horizontal_u8 %.4f ns/pixel checksum=%d\n", sobel_ns,
              static_cast<int>(sobel_checksum));
  std::printf("scharr_interleaved_u8 %.4f ns/source-pixel checksum=%d\n",
              scharr_ns, static_cast<int>(scharr_checksum));
  std::printf("resize_to_quarter_u8 %.4f ns/source-pixel checksum=%u\n",
              resize_quarter_ns,
              static_cast<unsigned>(resize_quarter_checksum));
  return 0;
}
