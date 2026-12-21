#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"
#include "openinfer/chat/prompt.h"
#include "openinfer/tokenizer/hf_tokenizer.h"
#include "openinfer/tokenizer/stream_decoder.h"
#include "support/qwen_checkpoints.h"
#include "support/tokenizer_files.h"

namespace openinfer::tokenizer {
namespace {

using Json = nlohmann::json;

using testing::LoadJson;
using testing::LoadTokenizer;
using testing::ReadFile;
using testing::TokenizerFile;
using testing::TokenizerFileFor;

std::optional<std::string> OptionalText(const Json& value) {
  if (value.is_null()) {
    return std::nullopt;
  }
  return value.get<std::string>();
}

void ExpectDecodes(const HfTokenizer& tokenizer,
                   absl::Span<const std::uint32_t> ids, const Json& record) {
  const auto check = [&](bool skip, const Json& want) {
    auto decoded = tokenizer.Decode(ids, skip);
    if (want.contains("error")) {
      EXPECT_FALSE(decoded.ok());
      return;
    }
    ASSERT_TRUE(decoded.ok()) << decoded.status();
    const auto& text = want.is_string() ? want : want.at("text");
    EXPECT_EQ(*decoded, text.get<std::string>());
  };
  check(false, record.at("decode_skip_special_false"));
  check(true, record.at("decode_skip_special_true"));
}

void ExpectTokens(const HfTokenizer& tokenizer,
                  absl::Span<const std::uint32_t> ids, const Json& tokens) {
  if (tokens.is_null()) {
    return;
  }
  ASSERT_EQ(tokens.size(), ids.size());
  for (std::size_t i = 0; i < ids.size(); ++i) {
    EXPECT_EQ(tokenizer.IdToToken(ids[i]), OptionalText(tokens[i])) << ids[i];
  }
}

/// Replays one `encode.json` record (one setting) against its tokenizer.
void ExpectEncodeRecord(const HfTokenizer& tokenizer, const std::string& text,
                        const Json& expected) {
  const auto ids = tokenizer.Encode(text);
  if (expected.contains("error")) {
    ASSERT_FALSE(ids.ok());
    return;
  }
  ASSERT_TRUE(ids.ok()) << ids.status();

  ASSERT_EQ(Json(*ids), expected.at("ids"));

  ExpectTokens(tokenizer, *ids, expected.at("tokens"));
  ExpectDecodes(tokenizer, *ids, expected);
  const auto roundtrip = tokenizer.Decode(*ids, /*skip_special_tokens=*/false);
  ASSERT_TRUE(roundtrip.ok()) << roundtrip.status();
  EXPECT_EQ(*roundtrip == text, expected.at("roundtrip").get<bool>());
}

void ExpectVocab(const HfTokenizer& tokenizer, const Json& vocab) {
  EXPECT_EQ(tokenizer.VocabSize(), vocab.at("vocab_size").get<std::size_t>());
  const Json& by_id = vocab.at("tokens_by_id");
  ASSERT_EQ(by_id.size(), tokenizer.VocabSize());
  for (std::size_t id = 0; id < by_id.size(); ++id) {
    const auto token = tokenizer.IdToToken(static_cast<std::uint32_t>(id));
    EXPECT_EQ(token, OptionalText(by_id[id])) << id;
  }
}

void ExpectSingleIdDecodes(const HfTokenizer& tokenizer, const Json& single) {
  for (const auto& row : single.at("results")) {
    const auto id = row.at("id").get<std::uint32_t>();
    SCOPED_TRACE(id);
    ExpectDecodes(tokenizer, {id}, row);
  }
}

/// Replays one `stream_decode.json` sequence: a fresh decoder per sequence,
/// one step per id, the chunks joined must reassemble to the fixture text.
void ExpectStreamSequence(const HfTokenizer& tokenizer, const Json& sequence) {
  StreamDecoder decoder;
  std::string reassembled;
  ASSERT_TRUE(sequence.at("error").is_null());
  const Json& steps = sequence.at("steps");
  const Json& ids = sequence.at("ids");
  ASSERT_EQ(steps.size(), ids.size());

  for (std::size_t i = 0; i < ids.size(); ++i) {
    const std::uint32_t id = ids[i].get<std::uint32_t>();
    const Json& step = steps[i];
    const auto emitted = decoder.DecodeStep(tokenizer, id);
    SCOPED_TRACE(i);
    ASSERT_TRUE(emitted.ok()) << emitted.status();
    EXPECT_EQ(*emitted, OptionalText(step.at("chunk")));
    reassembled += emitted->value_or("");
  }
  EXPECT_EQ(reassembled, sequence.at("reassembled").get<std::string>());
}

void CheckEncodings(const HfTokenizer& bundle, const HfTokenizer& raw,
                    const std::string& dir) {
  // The encode records reference the corpus texts by id.
  const Json corpus =
      LoadJson(absl::StrCat(OPENINFER_GOLDEN_DIR, "/tokenizer/corpus.json"));
  absl::flat_hash_map<std::string, std::string> texts;
  for (const Json& entry : corpus.at("texts")) {
    texts[entry.at("id").get<std::string>()] =
        entry.at("text").get<std::string>();
  }

  const Json encode = LoadJson(absl::StrCat(dir, "/encode.json"));
  for (const Json& result : encode.at("results")) {
    const auto text = texts.find(result.at("id").get<std::string>());
    ASSERT_NE(text, texts.end()) << result.at("id");
    ExpectEncodeRecord(bundle, text->second,
                       result.at("special_tokens_encoded"));
    ExpectEncodeRecord(raw, text->second, result.at("special_tokens_ignored"));
  }
}

class HfTokenizerGoldenTest : public ::testing::TestWithParam<std::string> {};

TEST_P(HfTokenizerGoldenTest, MatchesReferenceFixtures) {
  const std::string name = GetParam();
  const std::string dir =
      absl::StrCat(OPENINFER_GOLDEN_DIR, "/tokenizer/", name);

  const Json meta = LoadJson(absl::StrCat(dir, "/meta.json")).at("tokenizer");
  ASSERT_EQ(meta.at("name").get<std::string>(), name);

  const TokenizerFile file = TokenizerFileFor(name);
  if (!file.available) {
    GTEST_SKIP() << file.unavailable_reason;
  }

  // A tokenizer.json with the same content as another one has no fixtures
  // of its own (identical_content_to); the twin's fixtures cover it.
  if (!meta.at("identical_content_to").is_null()) {
    const auto tokenizer = HfTokenizer::FromBytes(ReadFile(file.path));
    ASSERT_TRUE(tokenizer.ok()) << tokenizer.status();
    EXPECT_EQ(tokenizer->VocabSize(),
              meta.at("vocab_size_with_added_tokens").get<std::size_t>());
    return;
  }

  SCOPED_TRACE(name);

  // Two instances, exactly as the reference: the decode-side tokenizer
  // with special tokens matched, and the raw prompt tokenizer without.
  const HfTokenizer bundle = LoadTokenizer(file.path, /*encode_special=*/true);
  const HfTokenizer raw = LoadTokenizer(file.path, /*encode_special=*/false);
  ASSERT_EQ(bundle.VocabSize(),
            meta.at("vocab_size_with_added_tokens").get<std::size_t>());

  CheckEncodings(bundle, raw, dir);
  ExpectVocab(bundle, LoadJson(absl::StrCat(dir, "/vocab.json")));
  ExpectSingleIdDecodes(bundle,
                        LoadJson(absl::StrCat(dir, "/single_id_decode.json")));

  const Json stream = LoadJson(absl::StrCat(dir, "/stream_decode.json"));
  for (const Json& sequence : stream.at("sequences")) {
    ExpectStreamSequence(bundle, sequence);
  }
}

INSTANTIATE_TEST_SUITE_P(ReferenceTokenizers, HfTokenizerGoldenTest,
                         ::testing::Values("llama3-mock", "llama4-mock",
                                           "llama3_1_8b", "llama4_scout",
                                           "kimi_k2"),
                         [](const auto& param_info) {
                           std::string name = param_info.param;
                           std::replace(name.begin(), name.end(), '-', '_');
                           return name;
                         });

// The pinned Qwen corpora (M03-T06): the ids recorded per text, per
// special-token setting, as continuation and as rendered chat prompts.
class QwenPromptsGoldenTest
    : public ::testing::TestWithParam<std::string_view> {};

using Ordered = nlohmann::ordered_json;

// Qwen fixtures contain ids but no per-step chunks. Decode each entire
// prefix independently of the stream's sliding window. A trailing U+FFFD
// marks a possibly incomplete character, so that step must emit nothing.
void CheckQwenStream(const HfTokenizer& tokenizer,
                     absl::Span<const std::uint32_t> ids) {
  StreamDecoder decoder;
  std::string emitted;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    SCOPED_TRACE(i);
    const auto full = tokenizer.Decode(ids.first(i + 1), true).value();
    const auto chunk = decoder.DecodeStep(tokenizer, ids[i]).value();
    if (full.ends_with("\xEF\xBF\xBD") || full == emitted) {
      EXPECT_EQ(chunk, std::nullopt);
      continue;
    }
    ASSERT_TRUE(full.starts_with(emitted));
    EXPECT_EQ(chunk, full.substr(emitted.size()));
    emitted = full;
  }
}

void CheckIds(const HfTokenizer& tokenizer, const std::string& text,
              const Json& expected) {
  auto ids = tokenizer.Encode(text);
  ASSERT_TRUE(ids.ok()) << ids.status();
  EXPECT_EQ(Json(*ids), expected);
  CheckQwenStream(tokenizer, *ids);
}

void CheckQwenChat(const chat::ChatTemplate& tmpl, const HfTokenizer& raw,
                   const Ordered& input, const Json& expected) {
  Ordered body = input.value("kwargs", Ordered::object());
  body["messages"] = input.at("messages");
  if (input.contains("tools")) {
    body["tools"] = input.at("tools");
  }
  auto prompt = chat::Prompt::Parse(body.dump(), tmpl.model_type());
  ASSERT_TRUE(prompt.ok()) << prompt.status();
  const auto& request = std::get<chat::ChatPrompt>(prompt->kind);
  const auto rendered =
      tmpl.Apply(request.messages, request.tools, prompt->enable_thinking);
  ASSERT_TRUE(rendered.ok()) << rendered.status();
  EXPECT_EQ(*rendered, expected.at("rendered").get<std::string>());
  auto result = prompt->Tokenize(tmpl, raw, std::nullopt);
  const auto* ids = std::get_if<std::vector<std::uint32_t>>(&result);
  ASSERT_NE(ids, nullptr);
  EXPECT_EQ(Json(*ids), expected.at("ids"));
  CheckQwenStream(raw, *ids);
}

void CheckQwenChats(const HfTokenizer& raw, const Ordered& corpus,
                    const Json& prompts, std::string_view checkpoint,
                    const std::string& dir) {
  const auto config = config::ModelConfig::ParseFile(dir + "/config.json");
  ASSERT_TRUE(config.ok()) << config.status();
  const std::string model =
      absl::StrCat(testing::ModelsDir(), "/", checkpoint, "/");
  const auto meta = LoadJson(dir + "/meta.json");
  const auto source =
      meta.at("chat_template").at("effective") == "chat_template.jinja"
          ? ReadFile(model + "chat_template.jinja")
          : LoadJson(model + "tokenizer_config.json")
                .at("chat_template")
                .get<std::string>();
  const auto tmpl = chat::ChatTemplate::Create(source, "", config->model_type);
  ASSERT_TRUE(tmpl.ok()) << tmpl.status();
  ASSERT_EQ(corpus.at("chats").size(), prompts.at("chats").size());
  for (const Ordered& input : corpus.at("chats")) {
    SCOPED_TRACE(input.at("name").get<std::string>());
    const auto& chats = prompts.at("chats");
    const auto expected = std::ranges::find_if(chats, [&](const Json& item) {
      return item.at("name").get<std::string>() ==
             input.at("name").get<std::string>();
    });
    ASSERT_NE(expected, chats.end());
    CheckQwenChat(*tmpl, raw, input, *expected);
  }
}

TEST_P(QwenPromptsGoldenTest, IdsMatchPinnedTokenizers) {
  // Tool property order affects the prompt bytes and token IDs.
  const auto corpus = Ordered::parse(
      ReadFile(absl::StrCat(OPENINFER_QWEN_DIR, "/corpus.json")));
  const std::string_view checkpoint = GetParam();
  const std::string dir = absl::StrCat(OPENINFER_QWEN_DIR, "/", checkpoint);
  const auto file = TokenizerFileFor(checkpoint);
  if (!file.available) {
    GTEST_SKIP() << file.unavailable_reason;
  }

  const HfTokenizer raw = LoadTokenizer(file.path, /*encode_special=*/false);
  const HfTokenizer as_text = LoadTokenizer(file.path, /*encode_special=*/true);
  const Json prompts = LoadJson(absl::StrCat(dir, "/prompts.json"));

  for (const Json& text : prompts.at("texts")) {
    const std::string content = text.at("text").get<std::string>();
    SCOPED_TRACE(text.at("name").get<std::string>());
    CheckIds(raw, content, text.at("ids"));
    CheckIds(as_text, content, text.at("ids_special_as_text"));
  }
  for (const auto& item : prompts.at("continuation_ids").items()) {
    SCOPED_TRACE(item.key());
    CheckIds(raw, corpus.at("continuations").at(item.key()).get<std::string>(),
             item.value());
  }
  CheckQwenChats(raw, corpus, prompts, checkpoint, dir);
}

INSTANTIATE_TEST_SUITE_P(PinnedCheckpoints, QwenPromptsGoldenTest,
                         ::testing::ValuesIn(testing::kQwenCheckpoints),
                         [](const auto& param_info) {
                           return std::string(param_info.param);
                         });

}  // namespace
}  // namespace openinfer::tokenizer
