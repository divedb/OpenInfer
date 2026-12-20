// ChaCha20Rng and RandomRangeInclusiveF32 against the reference's
// rand_chacha 0.9 / rand 0.9 streams in tests/golden/rng/chacha20.json:
// seed expansion, 10 000 sampler draws per seed, raw words and u64 values,
// word skipping, byte fills and explicit keys.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include "absl/numeric/int128.h"
#include "absl/strings/numbers.h"
#include "nlohmann/json.hpp"
#include "openinfer/base/chacha_rng.h"
#include "openinfer/base/rust_rand.h"

namespace openinfer::base {
namespace {

nlohmann::json LoadFixture() {
  std::ifstream in(std::string(OPENINFER_GOLDEN_DIR) + "/rng/chacha20.json");
  EXPECT_TRUE(in.good()) << "missing fixture under " << OPENINFER_GOLDEN_DIR;
  return nlohmann::json::parse(in);
}

const nlohmann::json& Fixture() {
  static const nlohmann::json fixture = LoadFixture();
  return fixture;
}

// Concatenated fixed-width lowercase hex: one string or an array of them.
template <typename T>
std::vector<T> ParseHex(const nlohmann::json& text_or_chunks) {
  constexpr std::size_t kDigits = 2 * sizeof(T);
  std::string text;
  if (text_or_chunks.is_string()) {
    text = text_or_chunks.get<std::string>();
  } else {
    for (const auto& chunk : text_or_chunks) {
      text += chunk.get<std::string>();
    }
  }
  EXPECT_EQ(text.size() % kDigits, 0U) << text;
  std::vector<T> values;
  for (std::size_t pos = 0; pos + kDigits <= text.size(); pos += kDigits) {
    values.push_back(
        static_cast<T>(std::stoull(text.substr(pos, kDigits), nullptr, 16)));
  }
  return values;
}

ChaCha20Rng::Seed ParseSeed(const nlohmann::json& hex) {
  const auto bytes = ParseHex<std::uint8_t>(hex);
  ChaCha20Rng::Seed seed{};
  EXPECT_EQ(bytes.size(), seed.size());
  if (bytes.size() == seed.size()) {
    std::ranges::copy(bytes, seed.begin());
  }
  return seed;
}

absl::uint128 ParseWordPos(const nlohmann::json& decimal) {
  absl::uint128 value = 0;
  EXPECT_TRUE(absl::SimpleAtoi(decimal.get<std::string>(), &value)) << decimal;
  return value;
}

std::uint32_t DrawBits(ChaCha20Rng& rng) {
  return std::bit_cast<std::uint32_t>(RandomRangeInclusiveF32(rng, 0.0F, 1.0F));
}

// GetParam() is static in GoogleTest, so the accessors are too.
class ChaChaSeedTest : public testing::TestWithParam<std::size_t> {
 protected:
  [[nodiscard]] static const nlohmann::json& Vector() {
    return Fixture().at("vectors").at(GetParam());
  }
  [[nodiscard]] static std::uint64_t SeedValue() {
    return Vector().at("seed_u64").get<std::uint64_t>();
  }
};

TEST_P(ChaChaSeedTest, SeedExpansionMatches) {
  const auto& expansion = Vector().at("seed_from_u64");

  const auto rng = ChaCha20Rng::SeedFromU64(SeedValue());

  EXPECT_EQ(rng.GetSeed(), ParseSeed(expansion.at("chacha_seed_hex")));
  EXPECT_EQ(rng.GetWordPos(), ParseWordPos(expansion.at("word_pos")));
  EXPECT_EQ(expansion.at("stream"), 0);
}

TEST_P(ChaChaSeedTest, SamplerDrawsMatch) {
  const auto& draws = Vector().at("random_range_0_1_inclusive_f32");
  const auto expected = ParseHex<std::uint32_t>(draws.at("bits_hex"));
  ASSERT_EQ(expected.size(), draws.at("draws").get<std::size_t>());
  ASSERT_GE(expected.size(), 10'000U);
  auto rng = ChaCha20Rng::SeedFromU64(SeedValue());

  for (std::size_t i = 0; i < expected.size(); ++i) {
    ASSERT_EQ(DrawBits(rng), expected[i]) << "draw " << i;
  }
  EXPECT_EQ(rng.GetWordPos(), ParseWordPos(draws.at("word_pos_after")));
}

TEST_P(ChaChaSeedTest, RawWordsMatch) {
  const auto& raw = Vector().at("raw_u32");
  const auto expected = ParseHex<std::uint32_t>(raw.at("words_hex"));
  ASSERT_EQ(expected.size(), raw.at("count").get<std::size_t>());
  auto rng = ChaCha20Rng::SeedFromU64(SeedValue());

  for (std::size_t i = 0; i < expected.size(); ++i) {
    ASSERT_EQ(rng.NextU32(), expected[i]) << "word " << i;
  }
  EXPECT_EQ(rng.GetWordPos(), ParseWordPos(raw.at("word_pos_after")));
}

TEST_P(ChaChaSeedTest, U64ValuesMatch) {
  const auto& raw = Vector().at("raw_u64");
  const auto expected = ParseHex<std::uint64_t>(raw.at("values_hex"));
  ASSERT_EQ(expected.size(), raw.at("count").get<std::size_t>());
  auto rng = ChaCha20Rng::SeedFromU64(SeedValue());

  for (std::size_t i = 0; i < expected.size(); ++i) {
    ASSERT_EQ(rng.NextU64(), expected[i]) << "value " << i;
  }
  EXPECT_EQ(rng.GetWordPos(), ParseWordPos(raw.at("word_pos_after")));
}

INSTANTIATE_TEST_SUITE_P(Fixture, ChaChaSeedTest,
                         testing::Range<std::size_t>(0, 16));

TEST(ChaChaGoldenTest, FixtureHasAllSeeds) {
  EXPECT_EQ(Fixture().at("schema"), "infire.golden.rng.chacha20/1");
  EXPECT_EQ(Fixture().at("vectors").size(), 16U);
}

// One skip_ahead entry: seed, skip, then eight words and, from a second
// generator, eight sampler draws.
void ExpectSkipAheadCase(const nlohmann::json& entry) {
  const auto seed = entry.at("seed_u64").get<std::uint64_t>();
  const auto pos = entry.at("set_word_pos").get<std::uint64_t>();
  SCOPED_TRACE(testing::Message() << "seed " << seed << " pos " << pos);
  auto skipped = ChaCha20Rng::SeedFromU64(seed);
  auto float_rng = ChaCha20Rng::SeedFromU64(seed);

  skipped.SetWordPos(pos);
  float_rng.SetWordPos(pos);

  EXPECT_EQ(skipped.GetWordPos(), absl::uint128(pos));
  for (const std::uint32_t word :
       ParseHex<std::uint32_t>(entry.at("next_u32"))) {
    EXPECT_EQ(skipped.NextU32(), word);
  }
  for (const std::uint32_t draw : ParseHex<std::uint32_t>(
           entry.at("random_range_0_1_inclusive_f32_bits"))) {
    EXPECT_EQ(DrawBits(float_rng), draw);
  }
  EXPECT_EQ(skipped.GetWordPos(), ParseWordPos(entry.at("word_pos_after")));
}

TEST(ChaChaGoldenTest, SkipAheadMatches) {
  const auto& cases = Fixture().at("skip_ahead");
  ASSERT_EQ(cases.size(), 48U);

  for (const auto& entry : cases) {
    ExpectSkipAheadCase(entry);
  }
}

TEST(ChaChaGoldenTest, FillBytesMatches) {
  for (const auto& entry : Fixture().at("fill_bytes")) {
    const auto len = entry.at("len").get<std::size_t>();
    SCOPED_TRACE(testing::Message() << "len " << len);
    std::vector<std::uint8_t> bytes(len);
    auto rng = ChaCha20Rng::SeedFromU64(7);

    rng.FillBytes(absl::MakeSpan(bytes));

    EXPECT_EQ(bytes, ParseHex<std::uint8_t>(entry.at("bytes_hex")));
    EXPECT_EQ(rng.GetWordPos(), ParseWordPos(entry.at("word_pos_after")));
  }
}

// One from_seed entry: an explicit key, then words and sampler draws from
// two generators.
void ExpectFromSeedCase(const nlohmann::json& entry) {
  SCOPED_TRACE(entry.at("name").get<std::string>());
  const auto seed = ParseSeed(entry.at("seed_hex"));
  auto rng = ChaCha20Rng::FromSeed(seed);
  auto float_rng = ChaCha20Rng::FromSeed(seed);

  for (const std::uint32_t word :
       ParseHex<std::uint32_t>(entry.at("next_u32"))) {
    EXPECT_EQ(rng.NextU32(), word);
  }
  for (const std::uint32_t draw : ParseHex<std::uint32_t>(
           entry.at("random_range_0_1_inclusive_f32_bits"))) {
    EXPECT_EQ(DrawBits(float_rng), draw);
  }
  EXPECT_EQ(rng.GetSeed(), seed);
}

TEST(ChaChaGoldenTest, FromSeedMatches) {
  const auto& cases = Fixture().at("from_seed");
  ASSERT_EQ(cases.size(), 4U);

  for (const auto& entry : cases) {
    ExpectFromSeedCase(entry);
  }
}

}  // namespace
}  // namespace openinfer::base
