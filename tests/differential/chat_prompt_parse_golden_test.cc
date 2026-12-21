#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"
#include "openinfer/chat/prompt.h"
#include "support/tokenizer_files.h"

namespace openinfer::chat {
namespace {
using Json = nlohmann::json;

void ExpectFloat(std::optional<float> actual, const Json& expected) {
  ASSERT_EQ(actual.has_value(), !expected.is_null());
  if (actual.has_value()) {
    EXPECT_EQ(
        absl::StrCat("0x", absl::Hex(std::bit_cast<std::uint32_t>(*actual),
                                     absl::kZeroPad8)),
        expected.at("bits").get<std::string>());
  }
}

void CheckFields(const Prompt& prompt, const Json& fields) {
  EXPECT_EQ(prompt.stream, fields.at("stream"));
  EXPECT_EQ(prompt.ignore_eos, fields.at("ignore_eos"));
  EXPECT_EQ(prompt.max_tokens, fields.at("max_tokens"));
  EXPECT_EQ(prompt.top_k ? Json(*prompt.top_k) : Json(nullptr),
            fields.at("top_k"));
  EXPECT_EQ(prompt.seed ? Json(*prompt.seed) : Json(nullptr),
            fields.at("seed"));
  ExpectFloat(prompt.temperature, fields.at("temperature"));
  ExpectFloat(prompt.top_p, fields.at("top_p"));
  ExpectFloat(prompt.repetition_penalty, fields.at("repetition_penalty"));
  ExpectFloat(prompt.frequency_penalty, fields.at("frequency_penalty"));
  ExpectFloat(prompt.presence_penalty, fields.at("presence_penalty"));
}

void CheckTools(const std::vector<Tool>& tools, const Json& expected) {
  ASSERT_EQ(tools.size(), expected.size());
  for (std::size_t i = 0; i < tools.size(); ++i) {
    const auto& tool = tools[i];
    Json params = {{"type", tool.parameters.type},
                   {"properties", tool.parameters.properties}};
    if (tool.parameters.required) {
      params["required"] = *tool.parameters.required;
    }
    const Json actual = {{"name", tool.name},
                         {"description", tool.description},
                         {"parameters", params}};
    EXPECT_EQ(actual, Json::parse(expected[i].get<std::string>()));
  }
}

void CheckChat(const ChatPrompt& chat, const Json& expected) {
  ASSERT_EQ(expected.at("kind"), "chat");
  Json messages = Json::array();
  for (const auto& msg : chat.messages) {
    messages.push_back(
        {{"role", std::string(RoleName(msg.role))}, {"content", msg.content}});
  }
  EXPECT_EQ(messages, expected.at("messages"));
  CheckTools(chat.tools, expected.at("tools"));
}

void CheckKind(const PromptKind& kind, const Json& expected) {
  if (const auto* text = std::get_if<TextPrompt>(&kind)) {
    ASSERT_EQ(expected.at("kind"), "prompt");
    EXPECT_EQ(text->prompt, expected.at("prompt").get<std::string>());
    EXPECT_EQ(text->raw, expected.at("raw"));
    CheckTools(text->tools, expected.at("tools"));
    return;
  }
  CheckChat(std::get<ChatPrompt>(kind), expected);
}

TEST(PromptParseGoldenTest, MatchesRequestCorpus) {
  const auto fixture = testing::LoadJson(
      absl::StrCat(OPENINFER_GOLDEN_DIR, "/schema/prompt_parse.json"));
  for (const auto& row : fixture.at("cases")) {
    SCOPED_TRACE(row.at("name").get<std::string>());
    const auto prompt = Prompt::Parse(row.at("body").get<std::string>());
    EXPECT_EQ(prompt.ok(), row.at("ok").get<bool>()) << prompt.status();
    if (prompt.ok() && row.at("ok").get<bool>()) {
      CheckFields(*prompt, row.at("prompt").at("fields"));
      CheckKind(prompt->kind, row.at("prompt").at("prompt_kind"));
    }
  }
}
}  // namespace
}  // namespace openinfer::chat
