#include "openinfer/tokenizer/stream_decoder.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "openinfer/tokenizer/hf_tokenizer.h"
#include "support/identity_tokenizer.h"

namespace openinfer::tokenizer {
namespace {

using openinfer::testing::MarkerTokenizerJson;

}  // namespace

class StreamDecoderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto tokenizer = HfTokenizer::FromBytes(MarkerTokenizerJson());
    ASSERT_TRUE(tokenizer.ok()) << tokenizer.status();
    tokenizer_ = std::move(tokenizer).value();
  }

  const HfTokenizer& tokenizer() const { return tokenizer_; }

 private:
  HfTokenizer tokenizer_;
};

TEST_F(StreamDecoderTest, EmitsOneChunkPerByteToken) {
  StreamDecoder decoder;
  for (const auto& [id, chunk] :
       std::vector<std::pair<std::uint32_t, std::string>>{{104, "h"},
                                                          {101, "e"}}) {
    auto emitted = decoder.DecodeStep(tokenizer(), id);
    ASSERT_TRUE(emitted.ok()) << emitted.status();
    ASSERT_TRUE(emitted->has_value()) << "token " << id;
    EXPECT_EQ(*emitted, chunk);
  }
}

TEST_F(StreamDecoderTest, SkippedSpecialTokenEmitsNothing) {
  // StreamDecoder decodes with skip_special_tokens=true: the special id
  // drops out of the text, so the decode does not grow and no chunk is
  // emitted.
  StreamDecoder decoder;
  auto first = decoder.DecodeStep(tokenizer(), 104);
  ASSERT_TRUE(first.ok()) << first.status();
  ASSERT_TRUE(first->has_value());

  auto special = decoder.DecodeStep(tokenizer(), 256);
  ASSERT_TRUE(special.ok()) << special.status();
  EXPECT_EQ(*special, std::optional<std::string>());
}

TEST_F(StreamDecoderTest, KeepsSpecialTokensWhenAsked) {
  std::vector<std::uint32_t> ids;
  std::string prefix;
  std::size_t prefix_index = 0;

  auto emitted = StepDecodeStream(tokenizer(), /*id=*/256,
                                  /*skip_special_tokens=*/false, ids, prefix,
                                  prefix_index);
  ASSERT_TRUE(emitted.ok()) << emitted.status();
  ASSERT_TRUE(emitted->has_value());
  EXPECT_EQ(*emitted, "<|special|>");
  EXPECT_EQ(prefix, "<|special|>");
  EXPECT_EQ(ids, std::vector<std::uint32_t>({256}));
  EXPECT_EQ(prefix_index, std::size_t(1));
}

TEST_F(StreamDecoderTest, RejectsAnOutOfBoundsPrefixIndex) {
  std::vector<std::uint32_t> ids;
  std::string prefix;
  std::size_t index = 2;
  const auto result =
      StepDecodeStream(tokenizer(), 1, true, ids, prefix, index);
  EXPECT_FALSE(result.ok());
  EXPECT_TRUE(ids.empty());
}

TEST_F(StreamDecoderTest, InvalidPrefixIsAnError) {
  // A decoder state whose prefix is not the decode of the pending ids: the
  // next step must refuse instead of emitting text that contradicts the
  // already-streamed prefix.
  std::vector<std::uint32_t> ids = {97, 98};  // "ab"
  std::string prefix = "xy";
  std::size_t prefix_index = 0;

  auto emitted =
      StepDecodeStream(tokenizer(), /*id=*/99,  // "c"
                       /*skip_special_tokens=*/true, ids, prefix, prefix_index);
  ASSERT_FALSE(emitted.ok());
  EXPECT_EQ(emitted.status().message(), "Invalid prefix encountered");
}

TEST_F(StreamDecoderTest, PartialUtf8IsWithheldUntilComplete) {
  // The identity tokenizer has one token per byte, so the first bytes of
  // "世" decode to the replacement character; the step withholds (the
  // crate's `!string.ends_with('�')` guard) and the completing byte emits
  // the whole character.
  std::vector<std::uint32_t> ids;
  std::string prefix;
  std::size_t prefix_index = 0;

  const auto withhold = [&](std::uint32_t id) {
    const auto emitted =
        StepDecodeStream(tokenizer(), id, true, ids, prefix, prefix_index);
    EXPECT_EQ(emitted.value(), std::nullopt);
  };
  withhold(0xE4U);
  withhold(0xB8U);
  EXPECT_TRUE(prefix.empty());

  auto completed =
      StepDecodeStream(tokenizer(), /*id=*/0x96, /*skip_special_tokens=*/true,
                       ids, prefix, prefix_index);
  EXPECT_EQ(completed.value(), "\xE4\xB8\x96");
  EXPECT_EQ(prefix, "\xE4\xB8\x96");
  EXPECT_EQ(prefix_index, std::size_t(3));
}

TEST_F(StreamDecoderTest, FreshStateReplaysTheSameSequence) {
  const std::vector<std::uint32_t> ids = {104, 101, 108, 108, 111};
  for (int round = 0; round < 2; ++round) {
    StreamDecoder decoder;
    std::string reassembled;
    for (const std::uint32_t id : ids) {
      auto emitted = decoder.DecodeStep(tokenizer(), id);
      ASSERT_TRUE(emitted.ok()) << emitted.status();
      reassembled += emitted->value_or("");
    }
    EXPECT_EQ(reassembled, "hello");
  }
}

}  // namespace openinfer::tokenizer
