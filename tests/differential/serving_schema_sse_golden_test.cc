#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"
#include "openinfer/chat/chat_template.h"
#include "openinfer/chat/prompt.h"
#include "openinfer/serving/schema.h"
#include "openinfer/serving/sse.h"
#include "support/identity_tokenizer.h"
#include "support/tokenizer_files.h"

namespace openinfer::serving {
namespace {
using Json = nlohmann::json;
using OrderedJson = nlohmann::ordered_json;

// --- response_shapes.json: the reference's serialisation bytes ----------

PromptResponse ResponseFromJson(const Json& json) {
  PromptResponse response;
  response.response = json.at("response").get<std::string>();
  const Json& usage = json.at("usage");
  response.usage = Usage{
      .prompt_tokens = usage.at("prompt_tokens").get<std::size_t>(),
      .completion_tokens = usage.at("completion_tokens").get<std::size_t>(),
      .total_tokens = usage.at("total_tokens").get<std::size_t>(),
  };
  for (const auto& call : json.value("tool_calls", Json::array())) {
    response.tool_calls.push_back(
        ToolCall{.name = call.at("name").get<std::string>(),
                 .parameters = call.at("parameters")});
  }
  return response;
}

// The JSON member of one SSE frame, without the "data: " prefix and the
// trailing blank line.
OrderedJson EventPayload(const std::string& event) {
  const std::string_view json = std::string_view(event).substr(6);
  return OrderedJson::parse(json.substr(0, json.size() - 2));
}

TEST(ResponseShapesGoldenTest, SerialisesResponsesByteForByte) {
  const auto fixture = testing::LoadJson(
      absl::StrCat(OPENINFER_GOLDEN_DIR, "/schema/response_shapes.json"));
  for (const auto& row : fixture.at("frames")) {
    SCOPED_TRACE(row.at("name").get<std::string>());
    const std::string expected = row.at("json").get<std::string>();
    const auto serialized = Serialize(ResponseFromJson(Json::parse(expected)));
    ASSERT_TRUE(serialized.ok()) << serialized.status();
    EXPECT_EQ(*serialized, expected);
  }
}

TEST(ResponseShapesGoldenTest, UsageBytes) {
  const auto fixture = testing::LoadJson(
      absl::StrCat(OPENINFER_GOLDEN_DIR, "/schema/response_shapes.json"));
  EXPECT_EQ(
      ToJson(
          Usage{.prompt_tokens = 3, .completion_tokens = 4, .total_tokens = 7})
          .dump(),
      fixture.at("usage").get<std::string>());
}

TEST(ResponseShapesGoldenTest, EventFramesMatchWithoutPadding) {
  const auto fixture = testing::LoadJson(
      absl::StrCat(OPENINFER_GOLDEN_DIR, "/schema/response_shapes.json"));
  const std::string_view charset =
      fixture.at("padding_charset").get_ref<const std::string&>();
  ASSERT_EQ(charset, sse::kPaddingCharset);
  for (const auto& row : fixture.at("frames")) {
    SCOPED_TRACE(row.at("name").get<std::string>());
    const std::string payload = row.at("json").get<std::string>();
    const auto event = sse::Event(OrderedJson::parse(payload));
    ASSERT_TRUE(event.ok()) << event.status();
    ASSERT_TRUE(event->starts_with("data: "));
    ASSERT_TRUE(event->ends_with("\n\n"));

    OrderedJson parsed = EventPayload(*event);
    ASSERT_TRUE(parsed.contains("p"));
    const std::string padding = parsed.at("p").get<std::string>();
    ASSERT_LE(padding.size(), charset.size());
    ASSERT_EQ(charset.substr(0, padding.size()), padding);
    parsed.erase("p");
    EXPECT_EQ(parsed.dump(), payload);
    EXPECT_EQ(sse::EventRaw(payload),
              row.at("frame_without_padding").get<std::string>());
  }
}

TEST(ResponseShapesGoldenTest, PaddingLengthCoversTheRange) {
  std::map<std::size_t, int> lengths;
  for (int i = 0; i < 4000; ++i) {
    const auto event = sse::Event(OrderedJson{{"response", "x"}});
    ASSERT_TRUE(event.ok());
    const std::string padding = EventPayload(*event).at("p").get<std::string>();
    ASSERT_LE(padding.size(), 49U);
    ++lengths[padding.size()];
  }
  // 0..49 is 50 possible lengths; with 4000 draws almost all appear.
  EXPECT_GE(lengths.size(), 45U);
}

TEST(ResponseShapesGoldenTest, TerminalFrames) {
  const auto fixture = testing::LoadJson(
      absl::StrCat(OPENINFER_GOLDEN_DIR, "/schema/response_shapes.json"));
  EXPECT_EQ(sse::Done(), fixture.at("done_frame").get<std::string>());
  EXPECT_EQ(sse::EventRaw("{\"a\": 1}"),
            fixture.at("raw_frame").get<std::string>());
}

// --- prompt_tokenize.json: the tokenisation the handler performs --------

// A wordlevel tokenizer with an empty vocabulary and `"<unk>"` as its unk
// token: the reference's `Tokenizer::new(WordLevel::default())`. Every
// word misses the vocabulary and the unk token is not in it either, so
// encoding errors with "Missing [UNK] token from the Vocabulary".
std::string WordLevelDefaultJson() {
  return R"({
    "version": "1.0",
    "truncation": null,
    "padding": null,
    "added_tokens": [],
    "normalizer": null,
    "pre_tokenizer": null,
    "post_processor": null,
    "decoder": null,
    "model": {"type": "WordLevel", "vocab": {}, "unk_token": "<unk>"}
  })";
}

struct TokenizerEntry {
  std::string name;
  std::optional<tokenizer::HfTokenizer> tokenizer;
  std::string unavailable;
};

std::vector<TokenizerEntry> LoadTokenizers() {
  std::vector<TokenizerEntry> tokenizers;
  auto byte = tokenizer::HfTokenizer::FromBytes(
      testing::IdentityTokenizerJson(nlohmann::json::array()));
  auto wordlevel = tokenizer::HfTokenizer::FromBytes(WordLevelDefaultJson());
  EXPECT_TRUE(byte.ok()) << byte.status();
  EXPECT_TRUE(wordlevel.ok()) << wordlevel.status();
  if (byte.ok()) {
    tokenizers.push_back({"byte-identity", std::move(*byte), {}});
  }
  if (wordlevel.ok()) {
    tokenizers.push_back({"wordlevel-default", std::move(*wordlevel), {}});
  }
  for (std::string_view name : {"llama3-mock", "llama4-mock", "llama3_1_8b",
                                "llama4_scout", "kimi_k2"}) {
    testing::TokenizerFile file = testing::TokenizerFileFor(name);
    if (!file.available) {
      tokenizers.push_back(
          {std::string(name), std::nullopt, file.unavailable_reason});
      continue;
    }
    auto loaded =
        tokenizer::HfTokenizer::FromBytes(testing::ReadFile(file.path));
    EXPECT_TRUE(loaded.ok()) << name << ": " << loaded.status();
    if (loaded.ok()) {
      tokenizers.push_back({std::string(name), std::move(*loaded), {}});
    }
  }
  return tokenizers;
}

// The harness's four in-source templates plus the real Llama 3 testdata
// template, whose bytes the renders fixture embeds.
std::map<std::string, chat::ChatTemplate> LoadTemplates() {
  std::map<std::string, chat::ChatTemplate> templates;
  const std::vector<std::pair<std::string, std::string>> harness_templates = {
      {"bos_only", "{{ bos_token }}"},
      {"messages_json", "{{ messages | tojson }}"},
      {"tools_or_bos",
       "{% if custom_tools is not none %}TOOLS:{{ custom_tools | tojson }}"
       "{% else %}{{ bos_token }}{% endif %}"},
      {"missing_function", "{{ missing_function() }}"},
  };
  for (const auto& [name, source] : harness_templates) {
    // A template that fails to create here fails its fixture case below.
    auto created =
        chat::ChatTemplate::Create(source, "<s>", config::ModelType::kLlama);
    EXPECT_TRUE(created.ok()) << name << ": " << created.status();
    templates.emplace(name, std::move(*created));
  }
  const auto renders = testing::LoadJson(
      absl::StrCat(OPENINFER_GOLDEN_DIR, "/chat/renders.json"));
  for (const auto& source : renders.at("template_sources")) {
    if (source.at("name").get<std::string>() != "testdata_llama3") {
      continue;
    }
    auto created =
        chat::ChatTemplate::Create(source.at("source").get<std::string>(),
                                   "<s>", config::ModelType::kLlama);
    EXPECT_TRUE(created.ok()) << created.status();
    templates.emplace("testdata_llama3", std::move(*created));
  }
  return templates;
}

std::string_view KindName(chat::PromptTokenizeErrorKind kind) {
  switch (kind) {
    case chat::PromptTokenizeErrorKind::kEmptyPrompt:
      return "EmptyPrompt";
    case chat::PromptTokenizeErrorKind::kMaxTokensZero:
      return "MaxTokensZero";
    case chat::PromptTokenizeErrorKind::kExceededContextWindow:
      return "ExceededContextWindow";
    case chat::PromptTokenizeErrorKind::kProcessing:
      return "Processing";
  }
  return "Processing";
}

TEST(PromptTokenizeGoldenTest, MatchesAllTokenizersAndTemplates) {
  const auto fixture = testing::LoadJson(
      absl::StrCat(OPENINFER_GOLDEN_DIR, "/schema/prompt_tokenize.json"));
  const std::vector<TokenizerEntry> tokenizers = LoadTokenizers();
  const std::map<std::string, chat::ChatTemplate> templates = LoadTemplates();
  int checked = 0;
  int skipped = 0;
  for (const auto& row : fixture.at("cases")) {
    const std::string tokenizer_name = row.at("tokenizer");
    const std::string template_name = row.at("template");
    const std::string name = row.at("name");
    SCOPED_TRACE(absl::StrCat(tokenizer_name, "/", template_name, "/", name));
    const auto tokenizer = std::find_if(tokenizers.begin(), tokenizers.end(),
                                        [&](const TokenizerEntry& entry) {
                                          return entry.name == tokenizer_name;
                                        });
    ASSERT_NE(tokenizer, tokenizers.end());
    if (!tokenizer->tokenizer.has_value()) {
      // External model files that were not downloaded: their cases skip
      // (the local tokenizers alone keep the test meaningful).
      ++skipped;
      continue;
    }
    ASSERT_TRUE(templates.contains(template_name))
        << "template missing for a fixture case";
    const auto prompt = chat::Prompt::Parse(row.at("body").get<std::string>());
    ASSERT_TRUE(prompt.ok()) << prompt.status();
    const auto outcome =
        prompt->Tokenize(templates.at(template_name), *tokenizer->tokenizer,
                         row.at("max_context_window").is_null()
                             ? std::optional<std::size_t>()
                             : row.at("max_context_window").get<std::size_t>());
    const Json expected = row.at("outcome");
    if (expected.at("ok").get<bool>()) {
      const auto* ids = std::get_if<std::vector<std::uint32_t>>(&outcome);
      ASSERT_NE(ids, nullptr);
      EXPECT_EQ(Json(*ids), expected.at("ids"));
      const auto decoded =
          tokenizer->tokenizer->Decode(*ids, /*skip_special_tokens=*/false);
      ASSERT_TRUE(decoded.ok()) << decoded.status();
      EXPECT_EQ(*decoded, expected.at("text").get<std::string>());
    } else {
      const auto* error = std::get_if<chat::PromptTokenizeError>(&outcome);
      ASSERT_NE(error, nullptr);
      EXPECT_EQ(std::string(KindName(error->kind())),
                expected.at("kind").get<std::string>());
      if (expected.contains("message")) {
        EXPECT_EQ(error->message(), expected.at("message").get<std::string>());
      }
      if (expected.contains("prompt_len")) {
        EXPECT_EQ(error->prompt_len(),
                  expected.at("prompt_len").get<std::size_t>());
      }
      if (expected.at("client_message").is_null()) {
        EXPECT_FALSE(error->ClientMessage().has_value());
      } else {
        ASSERT_TRUE(error->ClientMessage().has_value());
        EXPECT_EQ(*error->ClientMessage(),
                  expected.at("client_message").get<std::string>());
      }
    }
    ++checked;
  }
  // The local tokenizers alone cover 4 of 7 columns; the external model
  // files only add the rest when downloaded.
  EXPECT_GE(checked, 420);
  EXPECT_LE(skipped, 315);
}

}  // namespace
}  // namespace openinfer::serving
