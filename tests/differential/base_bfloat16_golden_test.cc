// BFloat16 against the reference's `half::bf16`: f32 -> bf16 vectors, the
// widening and round trip of all 2^16 patterns, and the comparison matrix,
// from tests/golden/bf16/half_bf16.json.

#include <gtest/gtest.h>

#include <bit>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "openinfer/base/bfloat16.h"

namespace openinfer::base {
namespace {

nlohmann::json LoadFixture() {
  std::ifstream in(std::string(OPENINFER_GOLDEN_DIR) + "/bf16/half_bf16.json");
  EXPECT_TRUE(in.good()) << "missing fixture under " << OPENINFER_GOLDEN_DIR;
  return nlohmann::json::parse(in);
}

const nlohmann::json& Fixture() {
  static const nlohmann::json fixture = LoadFixture();
  return fixture;
}

// Concatenates an array of fixed-width lowercase hex strings into values of
// `digits` hex digits each.
template <typename T>
std::vector<T> ParseHex(const nlohmann::json& chunks, std::size_t digits) {
  std::vector<T> values;
  for (const auto& chunk : chunks) {
    const auto text = chunk.get<std::string>();
    EXPECT_EQ(text.size() % digits, 0U) << text;
    for (std::size_t pos = 0; pos + digits <= text.size(); pos += digits) {
      values.push_back(
          static_cast<T>(std::stoul(text.substr(pos, digits), nullptr, 16)));
    }
  }
  return values;
}

char OrderingChar(std::partial_ordering ordering) {
  if (ordering == std::partial_ordering::less) {
    return '<';
  }
  if (ordering == std::partial_ordering::equivalent) {
    return '=';
  }
  if (ordering == std::partial_ordering::greater) {
    return '>';
  }
  return '?';
}

// Checks every comparison operator against one matrix entry.
void ExpectOrdering(BFloat16 lhs, BFloat16 rhs, char expected) {
  EXPECT_EQ(OrderingChar(lhs <=> rhs), expected);
  EXPECT_EQ(lhs == rhs, expected == '=');
  EXPECT_EQ(lhs < rhs, expected == '<');
  EXPECT_EQ(lhs > rhs, expected == '>');
  EXPECT_EQ(lhs <= rhs, expected == '<' || expected == '=');
  EXPECT_EQ(lhs >= rhs, expected == '>' || expected == '=');
}

TEST(BFloat16GoldenTest, FixtureSchema) {
  EXPECT_EQ(Fixture().at("schema"), "infire.golden.bf16/1");
}

TEST(BFloat16GoldenTest, FromFloatMatchesHalf) {
  const auto& cases = Fixture().at("from_f32");
  const auto inputs = ParseHex<std::uint32_t>(cases.at("f32_bits"), 8);
  const auto expected = ParseHex<std::uint16_t>(cases.at("bf16_bits"), 4);
  ASSERT_EQ(inputs.size(), expected.size());
  ASSERT_GT(inputs.size(), 20'000U);

  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const auto actual =
        BFloat16::FromFloat(std::bit_cast<float>(inputs[i])).ToBits();

    ASSERT_EQ(actual, expected[i])
        << "case " << i << ": f32 bits 0x" << std::hex << inputs[i];
  }
}

TEST(BFloat16GoldenTest, ToFloatMatchesHalfForEveryPattern) {
  const auto expected = ParseHex<std::uint32_t>(Fixture().at("to_f32_all"), 8);
  ASSERT_EQ(expected.size(), 1U << 16);

  for (std::size_t i = 0; i < expected.size(); ++i) {
    const auto bits = static_cast<std::uint16_t>(i);

    const auto actual =
        std::bit_cast<std::uint32_t>(BFloat16::FromBits(bits).ToFloat());

    ASSERT_EQ(actual, expected[i]) << "bf16 bits 0x" << std::hex << bits;
  }
}

TEST(BFloat16GoldenTest, RoundTripMatchesHalfForEveryPattern) {
  const auto expected =
      ParseHex<std::uint16_t>(Fixture().at("round_trip_all"), 4);
  ASSERT_EQ(expected.size(), 1U << 16);

  for (std::size_t i = 0; i < expected.size(); ++i) {
    const auto bits = static_cast<std::uint16_t>(i);

    const auto actual =
        BFloat16::FromFloat(BFloat16::FromBits(bits).ToFloat()).ToBits();

    ASSERT_EQ(actual, expected[i]) << "bf16 bits 0x" << std::hex << bits;
  }
}

TEST(BFloat16GoldenTest, ComparisonsMatchHalf) {
  const auto& compare = Fixture().at("compare");
  const auto values = ParseHex<std::uint16_t>(compare.at("values"), 4);
  const auto& matrix = compare.at("matrix");
  ASSERT_EQ(matrix.size(), values.size());

  for (std::size_t row = 0; row < values.size(); ++row) {
    const auto expected_row = matrix[row].get<std::string>();
    ASSERT_EQ(expected_row.size(), values.size());
    const auto lhs = BFloat16::FromBits(values[row]);
    for (std::size_t column = 0; column < values.size(); ++column) {
      SCOPED_TRACE(testing::Message() << std::hex << "0x" << values[row]
                                      << " vs 0x" << values[column]);
      ExpectOrdering(lhs, BFloat16::FromBits(values[column]),
                     expected_row[column]);
    }
  }
}

}  // namespace
}  // namespace openinfer::base
