#include "openinfer/chat/prompt.h"

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "openinfer/tokenizer/hf_tokenizer.h"
#include "support/identity_tokenizer.h"

namespace openinfer::chat {
namespace {

using openinfer::testing::WordLevelTokenizerJson;

/// The empty WordLevel tokenizer of the reference's unit tests: every
/// encode of real text fails.
tokenizer::HfTokenizer WordLevelTokenizer() {
  auto tokenizer = tokenizer::HfTokenizer::FromBytes(WordLevelTokenizerJson());
  EXPECT_TRUE(tokenizer.ok()) << tokenizer.status();
  return std::move(tokenizer).value();
}

/// The error of a failed tokenize, for the tests that follow.
const PromptTokenizeError* TokenizeError(const TokenizeResult& result) {
  return std::get_if<PromptTokenizeError>(&result);
}

}  // namespace

// Ported from schema.rs::test::basic_prompt — the untagged PromptKind
// rules: a `messages` body is the chat variant, a string `prompt` body the
// text one with `raw` false.
TEST(PromptParseTest, BasicPrompt) {
  auto chat = Prompt::Parse(R"(
        {
            "messages": [
                { "role": "system", "content": "You are a helpful assistant." },
                { "role": "user", "content": "Who won the world series in 2020?" }
            ]
        })");
  ASSERT_TRUE(chat.ok()) << chat.status();
  const auto* chat_kind = std::get_if<ChatPrompt>(&chat->kind);
  ASSERT_NE(chat_kind, nullptr);
  ASSERT_EQ(chat_kind->messages.size(), std::size_t(2));
  EXPECT_EQ(chat_kind->messages[0].role, Role::kSystem);
  EXPECT_EQ(chat_kind->messages[0].content, "You are a helpful assistant.");
  EXPECT_EQ(chat_kind->messages[1].role, Role::kUser);
  EXPECT_EQ(chat_kind->messages[1].content,
            "Who won the world series in 2020?");
  EXPECT_TRUE(chat_kind->tools.empty());
  EXPECT_EQ(chat->stream, false);
  EXPECT_EQ(chat->max_tokens, std::size_t(256));
  EXPECT_EQ(chat->ignore_eos, false);
  EXPECT_EQ(chat->temperature, 0.6F);
  EXPECT_EQ(chat->top_p, std::nullopt);
  EXPECT_EQ(chat->top_k, std::nullopt);
  EXPECT_EQ(chat->seed, std::nullopt);

  auto text = Prompt::Parse(R"(
        {
            "prompt": "What is the meaning of life?"
        })");
  ASSERT_TRUE(text.ok()) << text.status();
  const auto* text_kind = std::get_if<TextPrompt>(&text->kind);
  ASSERT_NE(text_kind, nullptr);
  EXPECT_EQ(text_kind->prompt, "What is the meaning of life?");
  EXPECT_EQ(text_kind->raw, false);
  EXPECT_TRUE(text_kind->tools.empty());
}

// Ported from schema.rs::test::ignore_eos_defaults_false_and_parses_true.
TEST(PromptParseTest, DisaggregationControls) {
  auto paired = Prompt::Parse(
      R"({"prompt":"test","request_id":"id","prefill_host":"host","prefill_port":65535})");
  ASSERT_TRUE(paired.ok()) << paired.status();
  EXPECT_EQ(paired->request_id, "id");
  EXPECT_EQ(paired->prefill_host, "host");
  EXPECT_EQ(paired->prefill_port, 65535);
  EXPECT_TRUE(paired->ValidateDisaggregation().ok());

  auto standalone = Prompt::Parse(
      R"({"prompt":"test","request_id":null,"prefill_host":null,"prefill_port":null})");
  ASSERT_TRUE(standalone.ok());
  EXPECT_FALSE(standalone->request_id);
  EXPECT_FALSE(standalone->prefill_host);
  EXPECT_FALSE(standalone->prefill_port);
  EXPECT_TRUE(standalone->ValidateDisaggregation().ok());

  for (const auto* field :
       {R"("request_id":1)", R"("prefill_host":false)",
        R"("prefill_port":"80")", R"("prefill_port":1.5)",
        R"("prefill_port":-1)", R"("prefill_port":65536)"}) {
    EXPECT_FALSE(
        Prompt::Parse(absl::StrCat(R"({"prompt":"test",)", field, "}")).ok())
        << field;
  }
}

TEST(PromptParseTest, IgnoreEosDefaultsFalseAndParsesTrue) {
  auto defaults = Prompt::Parse(R"({"prompt":"test"})");
  ASSERT_TRUE(defaults.ok()) << defaults.status();
  EXPECT_FALSE(defaults->ignore_eos);

  auto ignored = Prompt::Parse(R"({"prompt":"test","ignore_eos":true})");
  ASSERT_TRUE(ignored.ok()) << ignored.status();
  EXPECT_TRUE(ignored->ignore_eos);
}

// Ported from schema.rs::test::tool_calling — the tools member parses into
// the chat variant.
TEST(PromptParseTest, ToolCalling) {
  auto parsed = Prompt::Parse(R"({
    "messages": [
        {
            "role": "user",
            "content": "What's the weather in Strasbourg, France?"
        }
    ],
    "tools": [
        {
            "name": "getWeather",
            "description": "Return the weather for a latitude and longitude",
            "parameters": {
                "type": "object",
                "properties": {
                    "latitude": {
                        "type": "string",
                        "description": "The latitude for the given location"
                    },
                    "longitude": {
                        "type": "string",
                        "description": "The longitude for the given location"
                    }
                },
                "required": [
                    "latitude",
                    "longitude"
                ]
            }
        }
    ]
})");
  ASSERT_TRUE(parsed.ok()) << parsed.status();
  const auto* chat = std::get_if<ChatPrompt>(&parsed->kind);
  ASSERT_NE(chat, nullptr);
  ASSERT_EQ(chat->tools.size(), std::size_t(1));
  EXPECT_EQ(chat->tools[0].name, "getWeather");
  EXPECT_EQ(chat->tools[0].description,
            "Return the weather for a latitude and longitude");
  EXPECT_EQ(chat->tools[0].parameters.type, "object");
  ASSERT_TRUE(chat->tools[0].parameters.required.has_value());
  EXPECT_EQ(chat->tools[0].parameters.required,
            (std::vector<std::string>{"latitude", "longitude"}));
  EXPECT_EQ(chat->tools[0].parameters.properties,
            nlohmann::json(
                {{"latitude", nlohmann::json{{"type", "string"},
                                             {"description",
                                              "The latitude for the given "
                                              "location"}}},
                 {"longitude", nlohmann::json{{"type", "string"},
                                              {"description",
                                               "The longitude for the given "
                                               "location"}}}}));
}

// Ported from schema.rs::test::
// request_edges_reject_raw_empty_and_zero_max_tokens_before_tokenization.
TEST(PromptTokenizeTest,
     RequestEdgesRejectRawEmptyAndZeroMaxTokensBeforeTokenization) {
  const tokenizer::HfTokenizer tokenizer = WordLevelTokenizer();
  auto template_ =
      ChatTemplate::Create("{{ bos_token }}", "<s>", config::ModelType::kLlama);
  ASSERT_TRUE(template_.ok()) << template_.status();

  auto raw_empty = Prompt::Parse(R"({"prompt":"","raw":true})");
  ASSERT_TRUE(raw_empty.ok()) << raw_empty.status();
  auto outcome = raw_empty->Tokenize(*template_, tokenizer, std::nullopt);
  const auto* error = TokenizeError(outcome);
  ASSERT_NE(error, nullptr);
  EXPECT_EQ(error->kind(), PromptTokenizeErrorKind::kEmptyPrompt);
  EXPECT_EQ(error->ClientMessage(),
            std::optional<std::string_view>(
                "prompt must contain at least one effective token"));

  for (const bool stream : {false, true}) {
    auto request = Prompt::Parse(
        absl::StrCat(R"({"prompt":"not tokenized","raw":true,"stream":)",
                     stream ? "true" : "false", R"(,"max_tokens":0})"));
    ASSERT_TRUE(request.ok()) << request.status();
    auto result = request->Tokenize(*template_, tokenizer, std::nullopt);
    const auto* failure = TokenizeError(result);
    ASSERT_NE(failure, nullptr) << "stream=" << stream;
    EXPECT_EQ(failure->kind(), PromptTokenizeErrorKind::kMaxTokensZero)
        << "stream=" << stream;
    EXPECT_EQ(
        failure->ClientMessage(),
        std::optional<std::string_view>("max_tokens must be greater than zero"))
        << "stream=" << stream;
  }
}

// Ported from
// schema.rs::test::invalid_chat_template_render_returns_prompt_error.
TEST(PromptTokenizeTest, InvalidChatTemplateRenderReturnsPromptError) {
  const tokenizer::HfTokenizer tokenizer = WordLevelTokenizer();
  auto template_ = ChatTemplate::Create("{{ missing_function() }}", "<s>",
                                        config::ModelType::kLlama);
  ASSERT_TRUE(template_.ok()) << template_.status();

  auto prompt =
      Prompt::Parse(R"({"messages": [{"role": "user", "content": "hello"}]})");
  ASSERT_TRUE(prompt.ok()) << prompt.status();
  auto outcome = prompt->Tokenize(*template_, tokenizer, std::nullopt);
  const auto* error = TokenizeError(outcome);
  ASSERT_NE(error, nullptr);
  EXPECT_EQ(error->kind(), PromptTokenizeErrorKind::kProcessing);
  EXPECT_NE(error->message().find("missing_function"), std::string::npos)
      << error->message();
}

// Ported from schema.rs::test::tokenizer_failure_returns_prompt_error.
TEST(PromptTokenizeTest, TokenizerFailureReturnsPromptError) {
  const tokenizer::HfTokenizer tokenizer = WordLevelTokenizer();
  auto template_ =
      ChatTemplate::Create("{{ bos_token }}", "<s>", config::ModelType::kLlama);
  ASSERT_TRUE(template_.ok()) << template_.status();

  for (const bool raw : {false, true}) {
    auto prompt = Prompt::Parse(absl::StrCat(R"({"prompt": "hello", "raw": )",
                                             raw ? "true" : "false", "}"));
    ASSERT_TRUE(prompt.ok()) << prompt.status();
    auto outcome = prompt->Tokenize(*template_, tokenizer, std::nullopt);
    const auto* error = TokenizeError(outcome);
    ASSERT_NE(error, nullptr) << "raw=" << raw;
    EXPECT_EQ(error->kind(), PromptTokenizeErrorKind::kProcessing)
        << "raw=" << raw;
    // The message is the crate's own error text, as in the reference.
    EXPECT_EQ(error->message(),
              "WordLevel error: Missing [UNK] token from the vocabulary")
        << "raw=" << raw;
  }
}

// The context-window rejection of FR-S3: `prompt_len >= max_context_window`
// with the length carried on the error.
TEST(PromptTokenizeTest, ExceededContextWindowCarriesTheLength) {
  auto loaded = tokenizer::HfTokenizer::FromBytes(
      openinfer::testing::ByteIdentityTokenizerJson());
  ASSERT_TRUE(loaded.ok()) << loaded.status();
  const tokenizer::HfTokenizer tokenizer = std::move(loaded).value();
  auto template_ =
      ChatTemplate::Create("{{ bos_token }}", "<s>", config::ModelType::kLlama);

  auto prompt =
      Prompt::Parse(R"({"prompt":"hello","raw":true,"max_tokens":1})");
  ASSERT_TRUE(prompt.ok()) << prompt.status();
  auto exceeded = prompt->Tokenize(*template_, tokenizer, 1U);
  const auto* error = TokenizeError(exceeded);
  ASSERT_NE(error, nullptr);
  EXPECT_EQ(error->kind(), PromptTokenizeErrorKind::kExceededContextWindow);
  EXPECT_EQ(error->prompt_len(), std::size_t(5));
  EXPECT_EQ(error->ClientMessage(), std::nullopt);
  EXPECT_EQ(error->DebugString(), "ExceededContextWindow(5)");
}

// Raw empty wins over the context check; max_tokens zero wins over both
// (the order the golden fixture's semantics record).
TEST(PromptTokenizeTest, RejectionOrderFollowsTheReference) {
  const tokenizer::HfTokenizer tokenizer = WordLevelTokenizer();
  auto template_ =
      ChatTemplate::Create("{{ bos_token }}", "<s>", config::ModelType::kLlama);

  auto raw_empty = Prompt::Parse(R"({"prompt":"","raw":true,"max_tokens":0})");
  ASSERT_TRUE(raw_empty.ok()) << raw_empty.status();
  auto zero = raw_empty->Tokenize(*template_, tokenizer, std::nullopt);
  ASSERT_NE(TokenizeError(zero), nullptr);
  EXPECT_EQ(TokenizeError(zero)->kind(),
            PromptTokenizeErrorKind::kMaxTokensZero);

  auto empty_window = Prompt::Parse(R"({"prompt":"","raw":true})");
  ASSERT_TRUE(empty_window.ok()) << empty_window.status();
  auto edge = empty_window->Tokenize(*template_, tokenizer, 0U);
  ASSERT_NE(TokenizeError(edge), nullptr);
  EXPECT_EQ(TokenizeError(edge)->kind(), PromptTokenizeErrorKind::kEmptyPrompt);
}

// A body with a duplicate key is rejected, like serde.
TEST(PromptParseTest, DuplicateFieldIsRejected) {
  auto prompt = Prompt::Parse(R"({"prompt": "a", "prompt": "b"})");
  ASSERT_FALSE(prompt.ok());
  EXPECT_NE(prompt.status().message().find("duplicate"), std::string::npos);
}

// Explicit null is None for the optional fields and an error for the rest.
TEST(PromptParseTest, OptionalNullsParse) {
  auto prompt =
      Prompt::Parse(R"({"prompt":"hi","top_p":null,"top_k":null,"seed":null,)"
                    R"("repetition_penalty":null,"frequency_penalty":null,)"
                    R"("presence_penalty":null})");
  ASSERT_TRUE(prompt.ok()) << prompt.status();
  EXPECT_EQ(prompt->top_p, std::nullopt);
  EXPECT_EQ(prompt->top_k, std::nullopt);
  EXPECT_EQ(prompt->seed, std::nullopt);
  EXPECT_EQ(prompt->repetition_penalty, std::nullopt);
  EXPECT_EQ(prompt->frequency_penalty, std::nullopt);
  EXPECT_EQ(prompt->presence_penalty, std::nullopt);
}

TEST(PromptParseTest, TypeErrorsAreRejected) {
  for (const std::string_view body :
       {R"({"prompt":"hi","max_tokens":-1})",
        R"({"prompt":"hi","max_tokens":1.5})",
        R"({"prompt":"hi","max_tokens":"5"})",
        R"({"prompt":"hi","max_tokens":null})",
        R"({"prompt":"hi","temperature":"0.5"})",
        R"({"prompt":"hi","temperature":true})",
        R"({"prompt":"hi","top_k":-1})",
        R"({"prompt":"hi","top_k":4294967296})",
        R"({"prompt":"hi","stream":"yes"})",
        R"({"prompt":"hi","raw":1})",
        R"({"prompt":5})",
        R"({"prompt":null})",
        R"({"messages":"x"})",
        R"({"messages":[{"role":"developer","content":"x"}]})",
        R"({"messages":[{"role":"User","content":"x"}]})",
        R"({"messages":[{"role":"user","content":5}]})",
        R"({"messages":[{"role":"user"}]})",
        R"({"prompt":"hi","tools":"x"})",
        R"({"prompt":"hi","tools":[{"name":"f","parameters":{}}]})",
        R"({"stream":true})",
        "{}"}) {
    auto prompt = Prompt::Parse(body);
    EXPECT_FALSE(prompt.ok()) << body;
  }
}

// The type edges that must parse: integer temperatures, exponent notation
// and the full numeric ranges.
TEST(PromptParseTest, NumericEdgesParse) {
  auto prompt = Prompt::Parse(
      R"({"prompt":"hi","top_p":1e-1,"top_k":4294967295,)"
      R"("seed":18446744073709551615,"max_tokens":18446744073709551615,)"
      R"("repetition_penalty":1.1,"frequency_penalty":0.5,)"
      R"("presence_penalty":-0.25,"temperature":-0.5,"ignore_eos":true})");
  ASSERT_TRUE(prompt.ok()) << prompt.status();
  EXPECT_EQ(prompt->max_tokens, std::size_t(18446744073709551615ULL));
  EXPECT_EQ(prompt->temperature, -0.5F);
  EXPECT_EQ(prompt->ignore_eos, true);
  EXPECT_EQ(prompt->top_p, 0.1F);
  EXPECT_EQ(prompt->top_k, std::uint32_t(4294967295U));
  EXPECT_EQ(prompt->seed, std::uint64_t(18446744073709551615ULL));
  EXPECT_EQ(prompt->repetition_penalty, 1.1F);
  EXPECT_EQ(prompt->frequency_penalty, 0.5F);
  EXPECT_EQ(prompt->presence_penalty, -0.25F);
}

// A `prompt` member makes the body the text variant; `messages` is then
// ignored, exactly like serde's untagged order.
TEST(PromptParseTest, PromptVariantWinsOverMessages) {
  auto prompt = Prompt::Parse(
      R"({"prompt":"p","messages":[{"role":"user","content":"m"}]})");
  ASSERT_TRUE(prompt.ok()) << prompt.status();
  ASSERT_NE(std::get_if<TextPrompt>(&prompt->kind), nullptr);
}

// A non-string `prompt` falls through to the chat variant.
TEST(PromptParseTest, NonStringPromptFallsThroughToChat) {
  auto prompt = Prompt::Parse(
      R"({"prompt":5,"messages":[{"role":"user","content":"m"}]})");
  ASSERT_TRUE(prompt.ok()) << prompt.status();
  const auto* chat = std::get_if<ChatPrompt>(&prompt->kind);
  ASSERT_NE(chat, nullptr);
  ASSERT_EQ(chat->messages.size(), std::size_t(1));
}

// Unknown fields are ignored at every level.
TEST(PromptParseTest, UnknownFieldsAreIgnored) {
  auto prompt = Prompt::Parse(
      R"({"prompt":"hi","n":1,"stop":["\n"],"tools":[{"name":"f",)"
      R"("description":"d","parameters":{"type":"object",)"
      R"("properties":{}},"strict":true}]})");
  ASSERT_TRUE(prompt.ok()) << prompt.status();
  const auto* text = std::get_if<TextPrompt>(&prompt->kind);
  ASSERT_NE(text, nullptr);
  ASSERT_EQ(text->tools.size(), std::size_t(1));
  EXPECT_EQ(text->tools[0].name, "f");
}

TEST(PromptParseTest, QwenOptionsAreModelSpecific) {
  constexpr auto body = R"({"messages":[{"role":"user","content":"test"}],
                             "enable_thinking":false})";
  const auto infire = Prompt::Parse(body);
  ASSERT_TRUE(infire.ok());
  EXPECT_FALSE(infire->enable_thinking.has_value());
  const auto qwen = Prompt::Parse(body, config::ModelType::kQwen3);
  ASSERT_TRUE(qwen.ok());
  EXPECT_EQ(qwen->enable_thinking, false);
  EXPECT_FALSE(Prompt::Parse(R"({"prompt":"test","enable_thinking":0})",
                             config::ModelType::kQwen3)
                   .ok());
  EXPECT_FALSE(Prompt::Parse(R"({"messages":[{"role":"assistant","content":"",
                  "tool_calls":[{"function":{"name":"broken"}}]}]})",
                             config::ModelType::kQwen3)
                   .ok());
}

}  // namespace openinfer::chat
