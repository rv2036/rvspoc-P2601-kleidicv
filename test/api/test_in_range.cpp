// SPDX-FileCopyrightText: 2024 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include "framework/operation.h"
#include "kleidicv/kleidicv.h"
#include "test_config.h"

#define KLEIDICV_IN_RANGE(type, suffix) \
  KLEIDICV_API(in_range, kleidicv_in_range_##suffix, type)

KLEIDICV_IN_RANGE(uint8_t, u8);
KLEIDICV_IN_RANGE(float, f32);

template <typename ElementType>
class InRangeTestBase : public UnaryOperationTest<ElementType> {
 protected:
  using UnaryOperationTest<ElementType>::min;
  using UnaryOperationTest<ElementType>::max;

  // Calls the API-under-test in the appropriate way.
  kleidicv_error_t call_api() override {
    return in_range<ElementType>()(
        this->inputs_[0].data(), this->inputs_[0].stride(),
        this->actual_[0].data(), this->actual_[0].stride(), this->width(),
        this->height(), this->lowerb(), this->upperb());
  }

  virtual ElementType lowerb() = 0;
  virtual ElementType upperb() = 0;

  // Prepares expected outputs for the operation.
  void setup() override {
    ElementType expected;
    if (lowerb() == 0 || upperb() == 0) {
      expected = 255;
    } else {
      expected = 0;
    }
    this->expected_[0].fill(expected);
    UnaryOperationTest<ElementType>::setup();
  }
};  // end of class InRangeTestBase<ElementType>

template <typename ElementType>
class InRangeTestCustom final {
 private:
  template <typename T>
  static constexpr T min() {
    return std::numeric_limits<T>::min();
  }

  template <typename T>
  static constexpr T max() {
    return std::numeric_limits<T>::max();
  }

  struct Elements {
    size_t width;
    size_t height;
    ElementType lowerb;
    ElementType upperb;

    std::vector<std::vector<ElementType>> source_rows;
    std::vector<std::vector<ElementType>> expected_rows;

    Elements(size_t _width, size_t _height, ElementType _lowerb,
             ElementType _upperb,
             std::vector<std::vector<ElementType>>&& _source_rows,
             std::vector<std::vector<ElementType>>&& _expected_rows)
        : width(_width),
          height(_height),
          lowerb(_lowerb),
          upperb(_upperb),
          source_rows(std::move(_source_rows)),
          expected_rows(std::move(_expected_rows)) {}
  };

  static float floatval(uint32_t v) {
    float result;  // Avoid cppcoreguidelines-init-variables. NOLINT
    static_assert(sizeof(result) == sizeof(v));
    memcpy(&result, &v, sizeof(result));
    return result;
  }

  const float quietNaN = std::numeric_limits<float>::quiet_NaN();
  const float signalingNaN = std::numeric_limits<float>::signaling_NaN();
  const float posInfinity = std::numeric_limits<float>::infinity();
  const float negInfinity = -std::numeric_limits<float>::infinity();

  const float minusNaN = floatval(0xFF800001);
  const float plusNaN = floatval(0x7F800001);
  const float plusZero = 0.0F;
  const float minusZero = -0.0F;

  const float oneNaN = floatval(0x7FC00001);
  const float zeroDivZero = -std::numeric_limits<float>::quiet_NaN();
  const float floatMin = std::numeric_limits<float>::min();
  const float floatMax = std::numeric_limits<float>::max();

  const float posSubnormalMin = std::numeric_limits<float>::denorm_min();
  const float posSubnormalMax = floatval(0x007FFFFF);
  const float negSubnormalMin = -std::numeric_limits<float>::denorm_min();
  const float negSubnormalMax = floatval(0x807FFFFF);

  template <typename T, std::enable_if_t<std::is_same_v<float, T>, bool> = true>
  const Elements& get_custom_elements() {
    static const Elements kTestElements = {
        // clang-format off
        4, 6,
        -11.4, 1111.10,
        {{
          { quietNaN, signalingNaN, posInfinity, negInfinity },
          { minusNaN, plusNaN, plusZero, minusZero },
          { oneNaN, zeroDivZero, floatMin, floatMax },
          { posSubnormalMin, posSubnormalMax, negSubnormalMin, negSubnormalMax },
          { 1111.11, -1112.22, 113.33, 114.44 },
          { 11.5, 12.5, -11.5, -12.5 }
        }},
        {{
          { 0, 0, 0, 0 },
          { 0, 0, 255, 255 },
          { 0, 0, 255, 0 },
          { 255, 255, 255, 255 },
          { 0, 0, 255, 255 },
          { 255, 255, 0, 0 }
        }}
        // clang-format on
    };
    return kTestElements;
  }

  template <typename T,
            std::enable_if_t<std::is_same_v<uint8_t, T>, bool> = true>
  const Elements& get_custom_elements() {
    static const Elements kTestElements = {
        // clang-format off
        9, 1,
        13, 111,
        {{
          { min<T>(), min<T>() + 1, 12, 13, 110, 111, 112, max<T>() - 1,  max<T>()}
        }},
        {{
          { 0, 0, 0, 255, 255, 255, 0, 0, 0}
        }}
        // clang-format on
    };
    return kTestElements;
  }

 public:
  void test_custom() {
    auto elements_list = get_custom_elements<ElementType>();
    const size_t& width = elements_list.width;
    const size_t& height = elements_list.height;
    const ElementType& lowerb = elements_list.lowerb;
    const ElementType& upperb = elements_list.upperb;

    test::Array2D<ElementType> source(width, height);
    test::Array2D<ElementType> expected(width, height);
    test::Array2D<ElementType> actual(width, height);

    expected.fill(0);

    for (size_t i = 0; i < height; i++) {
      source.set(i, 0, elements_list.source_rows[i]);
      expected.set(i, 0, elements_list.expected_rows[i]);
    }

    ASSERT_EQ(KLEIDICV_OK,
              (in_range<ElementType>()(source.data(), source.stride(),
                                       actual.data(), actual.stride(), width,
                                       height, lowerb, upperb)));

    EXPECT_EQ_ARRAY2D(expected, actual);
  }
};

template <typename ElementType>
class InRangeTestSame final : public InRangeTestBase<ElementType> {
  using Elements = typename UnaryOperationTest<ElementType>::Elements;

  ElementType lowerb() override { return 13; }
  ElementType upperb() override { return 13; }

  const std::vector<Elements>& test_elements() override {
    static const std::vector<Elements> kTestElements = {
        // clang-format off
      { 12,   0},
      { 13, 255},
      { 14,   0},
        // clang-format on
    };
    return kTestElements;
  }
};

template <typename ElementType>
class InRangeTestMin final : public InRangeTestBase<ElementType> {
  using Elements = typename UnaryOperationTest<ElementType>::Elements;
  using UnaryOperationTest<ElementType>::min;

  ElementType lowerb() override { return min(); }
  ElementType upperb() override { return min() + 1; }

  const std::vector<Elements>& test_elements() override {
    static const std::vector<Elements> kTestElements = {
        // clang-format off
      {    min(), 255},
      {min() + 1, 255},
      {min() + 2,   0},
        // clang-format on
    };
    return kTestElements;
  }
};

template <typename ElementType>
class InRangeTestZero final : public InRangeTestBase<ElementType> {
  using Elements = typename UnaryOperationTest<ElementType>::Elements;

  ElementType lowerb() override { return 0; }
  ElementType upperb() override { return 1; }

  const std::vector<Elements>& test_elements() override {
    static const std::vector<Elements> kTestElements = {
        // clang-format off
      { 0, 255},
      { 1, 255},
      { 2,   0},
        // clang-format on
    };
    return kTestElements;
  }
};

template <typename ElementType>
class InRangeTestMax final : public InRangeTestBase<ElementType> {
  using Elements = typename UnaryOperationTest<ElementType>::Elements;
  using UnaryOperationTest<ElementType>::max;

  ElementType lowerb() override { return max() - 100; }
  ElementType upperb() override { return max(); }

  const std::vector<Elements>& test_elements() override {
    static const std::vector<Elements> kTestElements = {
        // clang-format off
      {0,   0},
      {10,  0},
      {15,  0},
        // clang-format on
    };
    return kTestElements;
  }
};

template <typename ElementType>
class InRange : public testing::Test {};

using ElementTypes = ::testing::Types<uint8_t, float>;

TYPED_TEST_SUITE(InRange, ElementTypes);

// Tests various padding combinations.
TYPED_TEST(InRange, Padding) {
  InRangeTestSame<TypeParam>{}.with_paddings({0}, {0}).test();
  InRangeTestSame<TypeParam>{}.with_paddings({0}, {1}).test();
  InRangeTestSame<TypeParam>{}.with_paddings({1}, {0}).test();
  InRangeTestSame<TypeParam>{}.with_paddings({1}, {1}).test();
}

TYPED_TEST(InRange, TestSame) { InRangeTestSame<TypeParam>{}.test(); }

TYPED_TEST(InRange, TestCustom) {
  InRangeTestCustom<TypeParam>{}.test_custom();
}

TYPED_TEST(InRange, TestMin) { InRangeTestMin<TypeParam>{}.test(); }

TYPED_TEST(InRange, TestZero) { InRangeTestZero<TypeParam>{}.test(); }

TYPED_TEST(InRange, TestMax) { InRangeTestMax<TypeParam>{}.test(); }

TYPED_TEST(InRange, NullPointer) {
  const TypeParam src[1] = {};
  TypeParam dst[1];
  test::test_null_args(in_range<TypeParam>(), src, sizeof(TypeParam), dst,
                       sizeof(TypeParam), 1, 1, 1, 1);
}

TYPED_TEST(InRange, Misalignment) {
  if (sizeof(TypeParam) == 1) {
    // misalignment impossible
    return;
  }
  TypeParam src[2] = {}, dst[2];
  EXPECT_EQ(KLEIDICV_ERROR_ALIGNMENT,
            in_range<TypeParam>()(src, sizeof(TypeParam) + 1, dst,
                                  sizeof(TypeParam), 2, 2, 1, 1));
  EXPECT_EQ(KLEIDICV_ERROR_ALIGNMENT,
            in_range<TypeParam>()(src, sizeof(TypeParam), dst,
                                  sizeof(TypeParam) + 1, 2, 2, 1, 1));
}

TYPED_TEST(InRange, ZeroImageSize) {
  TypeParam src[1] = {}, dst[1];
  EXPECT_EQ(KLEIDICV_OK, in_range<TypeParam>()(src, sizeof(TypeParam), dst,
                                               sizeof(TypeParam), 0, 1, 1, 1));
  EXPECT_EQ(KLEIDICV_OK, in_range<TypeParam>()(src, sizeof(TypeParam), dst,
                                               sizeof(TypeParam), 1, 0, 1, 1));
}

TYPED_TEST(InRange, OversizeImage) {
  TypeParam src[1] = {}, dst[1];
  EXPECT_EQ(
      KLEIDICV_ERROR_RANGE,
      in_range<TypeParam>()(src, sizeof(TypeParam), dst, sizeof(TypeParam),
                            KLEIDICV_MAX_IMAGE_PIXELS + 1, 1, 1, 1));
  EXPECT_EQ(KLEIDICV_ERROR_RANGE,
            in_range<TypeParam>()(src, sizeof(TypeParam), dst,
                                  sizeof(TypeParam), KLEIDICV_MAX_IMAGE_PIXELS,
                                  KLEIDICV_MAX_IMAGE_PIXELS, 1, 1));
}
