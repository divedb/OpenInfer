// BFloat16: exhaustive widening and round trips over all 2^16 patterns,
// rounding at the tie and overflow edges, NaN handling and comparisons.

#include <gtest/gtest.h>

#include <bit>
#include <compare>
#include <cstdint>
#include <limits>

#include "openinfer/base/bfloat16.h"

namespace openinfer::base {
namespace {

constexpr std::uint32_t kAllPatterns = 1U << 16;

bool IsNanBits(std::uint16_t bits) { return (bits & 0x7fffU) > 0x7f80U; }

std::uint16_t FromFloatBits(std::uint32_t f32_bits) {
  return BFloat16::FromFloat(std::bit_cast<float>(f32_bits)).ToBits();
}

TEST(BFloat16Test, WideningIsExactForEveryPattern) {
  for (std::uint32_t i = 0; i < kAllPatterns; ++i) {
    const auto bits = static_cast<std::uint16_t>(i);
    const std::uint32_t quiet = IsNanBits(bits) ? (bits | 0x0040U) : bits;

    const auto widened =
        std::bit_cast<std::uint32_t>(BFloat16::FromBits(bits).ToFloat());

    ASSERT_EQ(widened, quiet << 16) << "bits 0x" << std::hex << bits;
  }
}

TEST(BFloat16Test, RoundTripsEveryPattern) {
  for (std::uint32_t i = 0; i < kAllPatterns; ++i) {
    const auto bits = static_cast<std::uint16_t>(i);
    const auto expected =
        static_cast<std::uint16_t>(IsNanBits(bits) ? (bits | 0x0040U) : bits);

    const auto back =
        BFloat16::FromFloat(BFloat16::FromBits(bits).ToFloat()).ToBits();

    ASSERT_EQ(back, expected) << "bits 0x" << std::hex << bits;
  }
}

TEST(BFloat16Test, IsNanMatchesFloat) {
  for (std::uint32_t i = 0; i < kAllPatterns; ++i) {
    const auto value = BFloat16::FromBits(static_cast<std::uint16_t>(i));
    const float widened = value.ToFloat();

    // NOLINTNEXTLINE(misc-redundant-expression): the NaN self-comparison test
    ASSERT_EQ(value.IsNan(), widened != widened) << "bits 0x" << std::hex << i;
  }
}

TEST(BFloat16Test, RoundsTiesToEven) {
  EXPECT_EQ(FromFloatBits(0x3f80'8000U), 0x3f80U);  // tie, even: down
  EXPECT_EQ(FromFloatBits(0x3f81'8000U), 0x3f82U);  // tie, odd: up
  EXPECT_EQ(FromFloatBits(0x3f80'8001U), 0x3f81U);  // above the tie
  EXPECT_EQ(FromFloatBits(0x3f80'7fffU), 0x3f80U);  // below the tie
  EXPECT_EQ(FromFloatBits(0xbf81'8000U), 0xbf82U);  // sign is symmetric
}

TEST(BFloat16Test, RoundsPastLargestFiniteToInfinity) {
  EXPECT_EQ(FromFloatBits(0x7f7f'7fffU), 0x7f7fU);
  EXPECT_EQ(FromFloatBits(0x7f7f'8000U), 0x7f80U);
  EXPECT_EQ(BFloat16::FromFloat(std::numeric_limits<float>::max()).ToBits(),
            0x7f80U);
  EXPECT_EQ(BFloat16::FromFloat(-std::numeric_limits<float>::max()).ToBits(),
            0xff80U);
}

TEST(BFloat16Test, KeepsSignedZerosAndInfinities) {
  EXPECT_EQ(BFloat16::FromFloat(0.0F).ToBits(), 0x0000U);
  EXPECT_EQ(BFloat16::FromFloat(-0.0F).ToBits(), 0x8000U);
  EXPECT_EQ(
      BFloat16::FromFloat(std::numeric_limits<float>::infinity()).ToBits(),
      0x7f80U);
  EXPECT_EQ(
      BFloat16::FromFloat(-std::numeric_limits<float>::infinity()).ToBits(),
      0xff80U);
}

TEST(BFloat16Test, RoundsSubnormals) {
  EXPECT_EQ(FromFloatBits(0x0000'0001U), 0x0000U);
  EXPECT_EQ(FromFloatBits(0x0000'8000U), 0x0000U);
  EXPECT_EQ(FromFloatBits(0x0000'8001U), 0x0001U);
  EXPECT_EQ(FromFloatBits(0x0001'8000U), 0x0002U);
  EXPECT_EQ(FromFloatBits(0x007f'ffffU), 0x0080U);  // into the normals
}

TEST(BFloat16Test, QuietsNanAndKeepsSignAndPayload) {
  EXPECT_EQ(FromFloatBits(0x7f80'0001U), 0x7fc0U);  // payload below bf16
  EXPECT_EQ(FromFloatBits(0xff80'0001U), 0xffc0U);
  EXPECT_EQ(FromFloatBits(0x7f81'0000U), 0x7fc1U);  // signalling: quieted
  EXPECT_EQ(FromFloatBits(0x7fff'ffffU), 0x7fffU);  // no rounding carry
  EXPECT_TRUE(BFloat16::FromBits(0x7f81U).IsNan());
  EXPECT_FALSE(BFloat16::FromBits(0x7f80U).IsNan());
}

TEST(BFloat16Test, DefaultIsPositiveZero) {
  constexpr BFloat16 kZero;

  EXPECT_EQ(kZero.ToBits(), 0x0000U);
}

TEST(BFloat16Test, ConvertsAtCompileTime) {
  static_assert(BFloat16::FromFloat(1.0F).ToBits() == 0x3f80U);
  static_assert(BFloat16::FromBits(0xc000U).ToFloat() == -2.0F);
  static_assert(BFloat16::FromBits(0x7fc0U).IsNan());
}

TEST(BFloat16Test, ComparesSignedZerosEqual) {
  const auto positive = BFloat16::FromBits(0x0000U);
  const auto negative = BFloat16::FromBits(0x8000U);

  EXPECT_EQ(positive, negative);
  EXPECT_EQ(positive <=> negative, std::partial_ordering::equivalent);
}

TEST(BFloat16Test, NanIsUnordered) {
  const auto nan = BFloat16::FromBits(0x7fc0U);
  const auto one = BFloat16::FromFloat(1.0F);

  EXPECT_FALSE(nan == nan);
  EXPECT_TRUE(nan != nan);
  EXPECT_EQ(nan <=> one, std::partial_ordering::unordered);
  EXPECT_FALSE(nan < one);
  EXPECT_FALSE(nan >= one);
}

TEST(BFloat16Test, OrdersAcrossSigns) {
  const auto minus_two = BFloat16::FromFloat(-2.0F);
  const auto minus_one = BFloat16::FromFloat(-1.0F);
  const auto one = BFloat16::FromFloat(1.0F);
  const auto infinity = BFloat16::FromBits(0x7f80U);

  EXPECT_LT(minus_two, minus_one);
  EXPECT_LT(minus_one, one);
  EXPECT_LT(one, infinity);
  EXPECT_GT(one, minus_two);
  EXPECT_LE(one, one);
}

}  // namespace
}  // namespace openinfer::base
