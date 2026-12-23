#include "openinfer/tokenizer/hf_tokenizer.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "support/identity_tokenizer.h"

namespace openinfer::tokenizer {
namespace {

using openinfer::testing::MarkerTokenizerJson;

}  // namespace

class HfTokenizerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto tokenizer = HfTokenizer::FromBytes(MarkerTokenizerJson());
    ASSERT_TRUE(tokenizer.ok()) << tokenizer.status();
    tokenizer_ = std::move(tokenizer).value();
  }

  HfTokenizer& tokenizer() { return tokenizer_; }

 private:
  HfTokenizer tokenizer_;
};

TEST(HfTokenizerConstructorTest, MalformedJsonIsInvalidArgument) {
  auto tokenizer = HfTokenizer::FromBytes("not json at all");
  ASSERT_FALSE(tokenizer.ok());
  EXPECT_EQ(tokenizer.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_FALSE(tokenizer.status().message().empty());
}

TEST(HfTokenizerConstructorTest, WrongSchemaIsInvalidArgument) {
  auto tokenizer = HfTokenizer::FromBytes(R"({"model": {"type": "Nope"}})");
  ASSERT_FALSE(tokenizer.ok());
  EXPECT_EQ(tokenizer.status().code(), absl::StatusCode::kInvalidArgument);
}

TEST_F(HfTokenizerTest, EmptyViewsCrossTheRustAbi) {
  EXPECT_FALSE(HfTokenizer::FromBytes({}).ok());
  const auto ids = tokenizer().Encode({});
  ASSERT_TRUE(ids.ok()) << ids.status();
  EXPECT_TRUE(ids->empty());
  const auto text = tokenizer().Decode({}, false);
  ASSERT_TRUE(text.ok()) << text.status();
  EXPECT_TRUE(text->empty());
  EXPECT_EQ(tokenizer().TokenToId({}), std::nullopt);
}

TEST_F(HfTokenizerTest, VocabSizeCountsAddedTokens) {
  EXPECT_EQ(tokenizer().VocabSize(), std::size_t(257));
}

TEST_F(HfTokenizerTest, IdAndTokenRoundTrip) {
  EXPECT_EQ(tokenizer().TokenToId("<|special|>"), std::uint32_t(256));
  EXPECT_EQ(tokenizer().IdToToken(256),
            std::optional<std::string>("<|special|>"));
  EXPECT_EQ(tokenizer().IdToToken(999), std::nullopt);
  EXPECT_EQ(tokenizer().TokenToId("no such token"), std::nullopt);
}

TEST_F(HfTokenizerTest, EncodeDecodeRoundTripsEveryByte) {
  const std::string text = "hello \xE4\xB8\x96\xE7\x95\x8C! \xF0\x9F\x8C\x8D";
  const auto ids = tokenizer().Encode(text);
  ASSERT_TRUE(ids.ok()) << ids.status();
  EXPECT_EQ(ids->size(), text.size());

  const auto decoded = tokenizer().Decode(*ids, /*skip_special_tokens=*/false);
  ASSERT_TRUE(decoded.ok()) << decoded.status();
  EXPECT_EQ(*decoded, text);
}

TEST_F(HfTokenizerTest, EncodeRejectsInvalidUtf8) {
  const std::string bad = std::string("ok") + std::string(1, '\xFF');
  const auto ids = tokenizer().Encode(bad);
  ASSERT_FALSE(ids.ok());
  EXPECT_EQ(ids.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_NE(ids.status().message().find("not valid UTF-8"), std::string::npos)
      << ids.status().message();
  EXPECT_EQ(tokenizer().TokenToId(bad), std::nullopt);
  EXPECT_TRUE(tokenizer().Encode("ok").ok());
}

TEST_F(HfTokenizerTest, EmbeddedNulSurvivesRoundTrip) {
  const std::string input("a\0b", 3);
  const auto ids = tokenizer().Encode(input);
  ASSERT_TRUE(ids.ok()) << ids.status();
  EXPECT_EQ(tokenizer().Decode(*ids, false).value(), input);
}

TEST(HfTokenizerConstructorTest, DistinguishesEmptyTokenFromMissingId) {
  auto tokenizer = HfTokenizer::FromBytes(
      R"({"model":{"type":"WordLevel","vocab":{"":0},"unk_token":"?"}})");
  ASSERT_TRUE(tokenizer.ok()) << tokenizer.status();
  EXPECT_EQ(tokenizer->IdToToken(0), "");
  EXPECT_EQ(tokenizer->IdToToken(1), std::nullopt);
  EXPECT_EQ(tokenizer->TokenToId({}), 0U);
}

TEST_F(HfTokenizerTest, SpecialTokensMatchedByDefault) {
  // The crate default: special added tokens are extracted atomically, which
  // is what prompt encoding needs.
  const auto ids = tokenizer().Encode("<|special|>abc");
  ASSERT_TRUE(ids.ok()) << ids.status();
  ASSERT_EQ(ids->size(), std::size_t(4));
  EXPECT_EQ((*ids)[0], std::uint32_t(256));
}

TEST_F(HfTokenizerTest, SpecialTokensAsTextWhenFlagSet) {
  ASSERT_TRUE(tokenizer().SetEncodeSpecialTokens(true).ok());
  const auto ids = tokenizer().Encode("<|special|>abc");
  ASSERT_TRUE(ids.ok()) << ids.status();
  // As plain text the marker is eleven ordinary bytes plus "abc", and no id
  // 256 appears.
  ASSERT_EQ(ids->size(), std::size_t(14));
  EXPECT_EQ(std::find(ids->begin(), ids->end(), std::uint32_t(256)),
            ids->end());

  const auto decoded = tokenizer().Decode(*ids, /*skip_special_tokens=*/false);
  ASSERT_TRUE(decoded.ok()) << decoded.status();
  EXPECT_EQ(*decoded, "<|special|>abc");
}

TEST_F(HfTokenizerTest, DecodeSkipSpecialTokensDropsAddedTokens) {
  const std::vector<std::uint32_t> ids = {256};
  const auto kept = tokenizer().Decode(ids, /*skip_special_tokens=*/false);
  ASSERT_TRUE(kept.ok()) << kept.status();
  EXPECT_EQ(*kept, "<|special|>");

  const auto skipped = tokenizer().Decode(ids, /*skip_special_tokens=*/true);
  ASSERT_TRUE(skipped.ok()) << skipped.status();
  EXPECT_EQ(*skipped, "");
}

TEST_F(HfTokenizerTest, MovedFromTokenizerFailsClosed) {
  const HfTokenizer moved = std::move(tokenizer());
  EXPECT_EQ(tokenizer().Encode("x").status().code(),
            absl::StatusCode::kInternal);
  EXPECT_EQ(tokenizer().IdToToken(0), std::nullopt);
  EXPECT_EQ(tokenizer().TokenToId("x"), std::nullopt);
  EXPECT_EQ(tokenizer().VocabSize(), std::size_t(0));

  // The moved-to instance owns the handle exactly once.
  EXPECT_EQ(moved.VocabSize(), std::size_t(257));
  EXPECT_TRUE(moved.Encode("x").ok());
}

void CheckSharedHandle(const HfTokenizer& tokenizer) {
  const auto ids = tokenizer.Encode("hello");
  ASSERT_TRUE(ids.ok()) << ids.status();
  const auto decoded = tokenizer.Decode(*ids, true);
  ASSERT_TRUE(decoded.ok()) << decoded.status();
  EXPECT_EQ(*decoded, "hello");
  EXPECT_EQ(tokenizer.IdToToken(256), "<|special|>");
}

TEST_F(HfTokenizerTest, ConcurrentUseIsSound) {
  // Ordinary text has the same encoding under either special-token setting.
  std::vector<std::thread> threads;
  threads.reserve(5);
  threads.emplace_back([this] {
    for (int i = 0; i < 64; ++i) {
      ASSERT_TRUE(tokenizer().SetEncodeSpecialTokens(i % 2 == 0).ok());
    }
  });
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([this] {
      for (int i = 0; i < 64; ++i) {
        CheckSharedHandle(tokenizer());
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
}

}  // namespace openinfer::tokenizer
