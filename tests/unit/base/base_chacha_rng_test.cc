// ChaCha20Rng and RandomRangeInclusiveF32 without the golden fixtures: the
// published ChaCha20 keystream, word positions, buffer-boundary behaviour of
// NextU64 and FillBytes, OS seeding and the float range contract.

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "absl/numeric/int128.h"
#include "openinfer/base/chacha_rng.h"
#include "openinfer/base/rust_rand.h"

namespace openinfer::base {
namespace {

constexpr std::size_t kBufferWords = 64;

std::vector<std::uint32_t> Words(ChaCha20Rng& rng, std::size_t count) {
  std::vector<std::uint32_t> words(count);
  for (auto& word : words) {
    word = rng.NextU32();
  }
  return words;
}

TEST(ChaCha20RngTest, ZeroKeyMatchesPublishedKeystream) {
  // RFC 7539 appendix A.1, test vectors 1 and 2: all-zero key and nonce,
  // block counters 0 and 1, first four words of each (little-endian bytes
  // 76 b8 e0 ad ... and 9f 07 e7 be ...).
  auto rng = ChaCha20Rng::FromSeed({});

  const auto words = Words(rng, 32);

  EXPECT_EQ(words[0], 0xade0b876U);
  EXPECT_EQ(words[1], 0x903df1a0U);
  EXPECT_EQ(words[2], 0xe56a5d40U);
  EXPECT_EQ(words[3], 0x28bd8653U);
  EXPECT_EQ(words[16], 0xbee7079fU);
  EXPECT_EQ(words[17], 0x7a385155U);
  EXPECT_EQ(words[18], 0x7c97ba98U);
  EXPECT_EQ(words[19], 0x0d082d73U);
}

TEST(ChaCha20RngTest, FreshGeneratorIsAtWordZero) {
  const auto rng = ChaCha20Rng::SeedFromU64(42);

  EXPECT_EQ(rng.GetWordPos(), 0);
}

TEST(ChaCha20RngTest, WordPositionCountsWordsAcrossRefills) {
  auto rng = ChaCha20Rng::SeedFromU64(42);

  for (std::size_t drawn = 1; drawn <= 3 * kBufferWords; ++drawn) {
    rng.NextU32();

    ASSERT_EQ(rng.GetWordPos(), drawn);
  }
}

TEST(ChaCha20RngTest, SkippingEqualsDrawing) {
  constexpr std::array<std::uint64_t, 9> kPositions = {0,  1,  15,  16,  63,
                                                       64, 65, 200, 1000};
  for (const std::uint64_t pos : kPositions) {
    SCOPED_TRACE(pos);
    auto drawn = ChaCha20Rng::SeedFromU64(9);
    auto skipped = ChaCha20Rng::SeedFromU64(9);
    Words(drawn, pos);

    skipped.SetWordPos(pos);

    EXPECT_EQ(skipped, drawn);
    EXPECT_EQ(Words(skipped, 70), Words(drawn, 70));
  }
}

TEST(ChaCha20RngTest, SetWordPosCanMoveBackwards) {
  auto rng = ChaCha20Rng::SeedFromU64(3);
  const auto first = Words(rng, 10);

  rng.SetWordPos(0);

  EXPECT_EQ(Words(rng, 10), first);
}

TEST(ChaCha20RngTest, SetWordPosHandlesLargePositions) {
  const absl::uint128 pos = absl::MakeUint128(0, 1) << 40;
  auto rng = ChaCha20Rng::SeedFromU64(5);

  rng.SetWordPos(pos);
  rng.NextU32();

  EXPECT_EQ(rng.GetWordPos(), pos + 1);
}

TEST(ChaCha20RngTest, NextU64JoinsTwoWordsLowFirst) {
  auto words = ChaCha20Rng::SeedFromU64(11);
  auto values = ChaCha20Rng::SeedFromU64(11);

  // Odd offset: the 32nd value straddles the refill at word 64.
  words.NextU32();
  values.NextU32();
  for (std::size_t i = 0; i < kBufferWords; ++i) {
    const std::uint64_t low = words.NextU32();
    const std::uint64_t high = words.NextU32();

    ASSERT_EQ(values.NextU64(), (high << 32) | low) << "value " << i;
  }
  EXPECT_EQ(values.GetWordPos(), words.GetWordPos());
}

TEST(ChaCha20RngTest, FillBytesIsLittleEndianAndDiscardsTail) {
  auto words = ChaCha20Rng::SeedFromU64(13);
  auto bytes = ChaCha20Rng::SeedFromU64(13);
  std::array<std::uint8_t, 6> out{};

  bytes.FillBytes(absl::MakeSpan(out));

  const std::uint32_t first = words.NextU32();
  const std::uint32_t second = words.NextU32();
  EXPECT_EQ(out[0], first & 0xffU);
  EXPECT_EQ(out[3], first >> 24);
  EXPECT_EQ(out[4], second & 0xffU);
  EXPECT_EQ(out[5], (second >> 8) & 0xffU);
  EXPECT_EQ(bytes.GetWordPos(), 2);
}

TEST(ChaCha20RngTest, FillBytesWithEmptySpanConsumesNothing) {
  auto rng = ChaCha20Rng::SeedFromU64(13);

  rng.FillBytes({});

  EXPECT_EQ(rng.GetWordPos(), 0);
}

TEST(ChaCha20RngTest, CopiesContinueIndependently) {
  auto original = ChaCha20Rng::SeedFromU64(17);
  Words(original, 5);
  auto copy = original;

  const auto from_copy = Words(copy, 3);

  EXPECT_EQ(original.GetWordPos(), 5);
  EXPECT_EQ(Words(original, 3), from_copy);
}

TEST(ChaCha20RngTest, EqualityComparesKeyAndPosition) {
  auto a = ChaCha20Rng::SeedFromU64(1);
  auto b = ChaCha20Rng::SeedFromU64(1);
  const auto other_key = ChaCha20Rng::SeedFromU64(2);

  EXPECT_EQ(a, b);
  EXPECT_FALSE(a == other_key);
  a.NextU32();
  EXPECT_FALSE(a == b);
  b.NextU32();
  EXPECT_EQ(a, b);
}

TEST(ChaCha20RngTest, SeedFromU64DependsOnTheSeed) {
  EXPECT_NE(ChaCha20Rng::SeedFromU64(0).GetSeed(),
            ChaCha20Rng::SeedFromU64(1).GetSeed());
}

TEST(ChaCha20RngTest, FromOsRngGivesDistinctKeys) {
  const auto first = ChaCha20Rng::FromOsRng();
  const auto second = ChaCha20Rng::FromOsRng();

  ASSERT_TRUE(first.ok()) << first.status();
  ASSERT_TRUE(second.ok()) << second.status();
  EXPECT_NE(first->GetSeed(), second->GetSeed());
  EXPECT_EQ(first->GetWordPos(), 0);
}

TEST(RandomRangeInclusiveF32Test, UnitRangeUsesTopMantissaBits) {
  auto words = ChaCha20Rng::SeedFromU64(100);
  auto draws = ChaCha20Rng::SeedFromU64(100);

  for (int i = 0; i < 1000; ++i) {
    const std::uint32_t word = words.NextU32();
    const float expected =
        std::bit_cast<float>((word >> 9) | 0x3f80'0000U) - 1.0F;

    ASSERT_EQ(std::bit_cast<std::uint32_t>(
                  RandomRangeInclusiveF32(draws, 0.0F, 1.0F)),
              std::bit_cast<std::uint32_t>(expected));
  }
}

TEST(RandomRangeInclusiveF32Test, ConsumesOneWordPerDraw) {
  auto rng = ChaCha20Rng::SeedFromU64(100);

  static_cast<void>(RandomRangeInclusiveF32(rng, -3.0F, 5.0F));
  static_cast<void>(RandomRangeInclusiveF32(rng, -3.0F, 5.0F));

  EXPECT_EQ(rng.GetWordPos(), 2);
}

TEST(RandomRangeInclusiveF32Test, StaysInsideTheRange) {
  auto rng = ChaCha20Rng::SeedFromU64(7);

  for (int i = 0; i < 10'000; ++i) {
    const float value = RandomRangeInclusiveF32(rng, -3.0F, 5.0F);

    ASSERT_GE(value, -3.0F);
    ASSERT_LE(value, 5.0F);
  }
}

TEST(RandomRangeInclusiveF32Test, DegenerateRangeReturnsTheBound) {
  auto rng = ChaCha20Rng::SeedFromU64(7);

  EXPECT_EQ(RandomRangeInclusiveF32(rng, 2.5F, 2.5F), 2.5F);
  EXPECT_EQ(rng.GetWordPos(), 1);
}

TEST(RandomRangeInclusiveF32DeathTest, RejectsEmptyRange) {
  auto rng = ChaCha20Rng::SeedFromU64(7);

  EXPECT_DEATH(static_cast<void>(RandomRangeInclusiveF32(rng, 1.0F, 0.0F)),
               "empty range");
}

TEST(RandomRangeInclusiveF32DeathTest, RejectsNonFiniteBounds) {
  auto rng = ChaCha20Rng::SeedFromU64(7);
  constexpr float kInfinity = std::numeric_limits<float>::infinity();
  constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

  EXPECT_DEATH(static_cast<void>(RandomRangeInclusiveF32(rng, 0.0F, kInfinity)),
               "non-finite");
  EXPECT_DEATH(static_cast<void>(RandomRangeInclusiveF32(rng, kNan, 1.0F)),
               "non-finite");
}

TEST(RandomRangeInclusiveF32DeathTest, RejectsOverflowingWidth) {
  auto rng = ChaCha20Rng::SeedFromU64(7);
  constexpr float kMax = std::numeric_limits<float>::max();

  EXPECT_DEATH(static_cast<void>(RandomRangeInclusiveF32(rng, -kMax, kMax)),
               "overflows");
}

}  // namespace
}  // namespace openinfer::base
