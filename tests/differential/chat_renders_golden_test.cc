#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"
#include "openinfer/chat/chat_template.h"
#include "openinfer/chat/prompt.h"
#include "openinfer/chat/tool_calls.h"
#include "support/identity_tokenizer.h"
#include "support/tokenizer_files.h"

namespace openinfer::chat {
namespace {

using Json = nlohmann::json;
using config::ModelType;

using testing::LoadJson;

/// The message set `name` of the fixture.
std::vector<Message> MessagesOf(const Json& message_sets,
                                const std::string& name) {
  for (const Json& set : message_sets) {
    if (set.at("name") != name) {
      continue;
    }
    std::vector<Message> messages;
    for (const Json& message : set.at("messages")) {
      auto role = RoleFromName(message.at("role").get<std::string>());
      if (!role.has_value()) {
        ADD_FAILURE() << name;
        return {};
      }
      messages.push_back(
          Message{*role, message.at("content").get<std::string>()});
    }
    return messages;
  }
  ADD_FAILURE() << "message set " << name;
  return {};
}

/// The tool set `name` of the fixture.
std::vector<Tool> ToolsOf(const Json& tool_sets, const std::string& name) {
  for (const Json& set : tool_sets) {
    if (set.at("name") != name) {
      continue;
    }
    std::vector<Tool> tools;
    for (const Json& tool : set.at("tools")) {
      Tool parsed;
      parsed.name = tool.at("name");
      parsed.description = tool.at("description");
      parsed.parameters.type = tool.at("parameters").at("type");
      const Json& parameters = tool.at("parameters");
      if (parameters.contains("required") &&
          !parameters.at("required").is_null()) {
        parsed.parameters.required =
            parameters.at("required").get<std::vector<std::string>>();
      }
      parsed.parameters.properties = tool.at("parameters").at("properties");
      tools.push_back(std::move(parsed));
    }
    return tools;
  }
  ADD_FAILURE() << "tool set " << name;
  return {};
}

ModelType ModelTypeOf(const std::string& name) {
  if (name == "Llama") {
    return ModelType::kLlama;
  }
  if (name == "Llama4Text") {
    return ModelType::kLlama4Text;
  }
  if (name == "Mistral") {
    return ModelType::kMistral;
  }
  if (name == "KimiK2") {
    return ModelType::kKimiK2;
  }
  ADD_FAILURE() << "model type " << name;
  return ModelType::kLlama;
}

void CheckRender(const ChatTemplate& tmpl, const Json& fixture,
                 const Json& row) {
  auto rendered = tmpl.ApplyWithDate(
      MessagesOf(fixture.at("message_sets"), row.at("messages")),
      ToolsOf(fixture.at("tool_sets"), row.at("tools")),
      fixture.at("fixed_date").get<std::string>());
  if (!row.at("ok").get<bool>()) {
    EXPECT_FALSE(rendered.ok());
    return;
  }
  ASSERT_TRUE(rendered.ok()) << rendered.status();
  EXPECT_EQ(*rendered, row.at("render").get<std::string>());
}

TEST(ChatRendersGoldenTest, ByteIdenticalToTheReference) {
  const Json fixture =
      LoadJson(absl::StrCat(OPENINFER_GOLDEN_DIR, "/chat/renders.json"));

  // Template sources by name.
  absl::flat_hash_map<std::string, std::string> sources;
  for (const Json& source : fixture.at("template_sources")) {
    sources[source.at("name").get<std::string>()] =
        source.at("source").get<std::string>();
  }

  absl::flat_hash_map<std::pair<std::string, ModelType>, ChatTemplate>
      templates;
  std::size_t verified = 0;
  for (const Json& row : fixture.at("cases")) {
    const std::string name = row.at("template");
    SCOPED_TRACE(name);
    const std::string& source = sources.at(name);
    if (row.value("stage", "") == "ChatTemplate::new") {
      EXPECT_FALSE(ChatTemplate::Create(source, "", ModelType::kLlama).ok());
      continue;
    }
    const auto type = ModelTypeOf(row.at("model_type"));
    const auto key = std::make_pair(name, type);
    if (!templates.contains(key)) {
      templates.emplace(
          key, ChatTemplate::Create(source, row.at("bos_token"), type).value());
    }
    SCOPED_TRACE(row.at("messages").get<std::string>() + "/" +
                 row.at("tools").get<std::string>() + "/" +
                 row.at("model_type").get<std::string>());
    CheckRender(templates.at(key), fixture, row);
    verified += static_cast<std::size_t>(row.at("ok").get<bool>());
  }
  EXPECT_EQ(verified, fixture.at("verified_renders").get<std::size_t>());
}

TEST(ChatRendersGoldenTest, ExtractToolCalls) {
  const auto data =
      LoadJson(absl::StrCat(OPENINFER_GOLDEN_DIR, "/chat/tool_calls.json"));
  for (const Json& row : data.at("cases")) {
    SCOPED_TRACE(row.at("name").get<std::string>());
    for (const auto& [name, expected] :
         row.at("tool_calls_by_model_type").items()) {
      SCOPED_TRACE(name);
      std::vector<std::string> calls;
      for (const auto& call : ExtractToolCalls(
               ModelTypeOf(name), row.at("response").get<std::string>())) {
        calls.push_back(
            Json{{"name", call.name}, {"parameters", call.parameters}}.dump());
      }
      EXPECT_EQ(Json(calls), expected);
    }
  }
}

// Reconstruct the two fixture formats, including the client-visible
// response and the internal processing diagnostic.
Json ErrorFields(const PromptTokenizeError& error, bool debug_only) {
  const auto client = error.ClientMessage();
  Json fields = {
      {"ok", false},
      {"client_message", client ? Json(std::string(*client)) : Json(nullptr)}};
  const auto debug = error.DebugString();
  if (debug_only) {
    fields["error"] = debug;
    return fields;
  }
  fields["kind"] = debug.substr(0, debug.find('('));
  if (error.kind() == PromptTokenizeErrorKind::kProcessing) {
    fields["message"] = error.message();
  } else if (error.kind() == PromptTokenizeErrorKind::kExceededContextWindow) {
    fields["prompt_len"] = error.prompt_len();
  }
  return fields;
}

void CheckOutcome(const TokenizeResult& result,
                  const tokenizer::HfTokenizer& tokenizer,
                  const Json& expected) {
  if (const auto* error = std::get_if<PromptTokenizeError>(&result)) {
    EXPECT_EQ(ErrorFields(*error, expected.contains("error")), expected);
    return;
  }
  const auto& ids = std::get<std::vector<std::uint32_t>>(result);
  auto text = tokenizer.Decode(ids, false);
  ASSERT_TRUE(text.ok()) << text.status();
  const Json actual = {{"ok", true}, {"ids", ids}, {"text", *text}};
  EXPECT_EQ(actual, expected);
}

void CheckPromptCorpus(const std::string& name,
                       const tokenizer::HfTokenizer& tokenizer) {
  const auto data = LoadJson(
      absl::StrCat(OPENINFER_GOLDEN_DIR, "/schema/prompt_tokenize.json"));
  absl::flat_hash_map<std::string, ChatTemplate> templates;
  for (const auto& entry : data.at("templates")) {
    auto tmpl =
        ChatTemplate::Create(entry.at("source"), "<s>", ModelType::kLlama);
    ASSERT_TRUE(tmpl.ok()) << tmpl.status();
    templates.emplace(entry.at("name").get<std::string>(), *std::move(tmpl));
  }
  std::size_t count = 0;
  for (const auto& row : data.at("cases")) {
    if (row.at("tokenizer").get<std::string>() != name) {
      continue;
    }
    const std::string key = row.at("template");
    SCOPED_TRACE(key + "/" + row.at("name").get<std::string>());
    auto prompt = Prompt::Parse(row.at("body").get<std::string>());
    ASSERT_TRUE(prompt.ok()) << prompt.status();
    std::optional<std::size_t> window;
    if (!row.at("max_context_window").is_null()) {
      window = row.at("max_context_window").get<std::size_t>();
    }
    CheckOutcome(prompt->Tokenize(templates.at(key), tokenizer, window),
                 tokenizer, row.at("outcome"));
    ++count;
  }
  EXPECT_EQ(count, 105U);
}

void CheckChatCorpus(const std::string& name,
                     const tokenizer::HfTokenizer& tokenizer) {
  const auto data =
      LoadJson(absl::StrCat(OPENINFER_GOLDEN_DIR, "/chat/renders.json"));
  const auto& sources = data.at("template_sources");
  const auto entry = std::ranges::find_if(sources, [](const Json& source) {
    return source.at("name") == "testdata_llama3";
  });
  ASSERT_NE(entry, sources.end());
  auto tmpl = ChatTemplate::Create(entry->at("source"), "<|begin_of_text|>",
                                   ModelType::kLlama);
  ASSERT_TRUE(tmpl.ok()) << tmpl.status();
  std::size_t count = 0;
  for (const auto& row : data.at("tokenized")) {
    if (row.at("tokenizer").get<std::string>() != name) {
      continue;
    }
    SCOPED_TRACE(row.at("messages").get<std::string>() + "/" +
                 row.at("tools").get<std::string>());
    Prompt prompt;
    prompt.kind =
        ChatPrompt{MessagesOf(data.at("message_sets"), row.at("messages")),
                   ToolsOf(data.at("tool_sets"), row.at("tools"))};
    CheckOutcome(prompt.Tokenize(*tmpl, tokenizer, std::nullopt), tokenizer,
                 row.at("outcome"));
    ++count;
  }
  EXPECT_EQ(count, 48U);
}

class PromptGoldenTest : public ::testing::TestWithParam<std::string> {};

TEST_P(PromptGoldenTest, TokenizesRequests) {
  const std::string& name = GetParam();
  if (name == "byte-identity" || name == "wordlevel-default") {
    auto tok = tokenizer::HfTokenizer::FromBytes(
        name == "byte-identity" ? testing::ByteIdentityTokenizerJson()
                                : testing::WordLevelTokenizerJson());
    ASSERT_TRUE(tok.ok()) << tok.status();
    CheckPromptCorpus(name, *tok);
    return;
  }
  const auto file = testing::TokenizerFileFor(name);
  if (!file.available) {
    GTEST_SKIP() << file.unavailable_reason;
  }
  const auto tok = testing::LoadTokenizer(file.path, false);
  CheckPromptCorpus(name, tok);
  CheckChatCorpus(name, tok);
}

INSTANTIATE_TEST_SUITE_P(Reference, PromptGoldenTest,
                         ::testing::Values("byte-identity", "wordlevel-default",
                                           "llama3-mock", "llama4-mock",
                                           "llama3_1_8b", "llama4_scout",
                                           "kimi_k2"));

}  // namespace
}  // namespace openinfer::chat
