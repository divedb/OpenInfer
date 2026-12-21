#include "openinfer/serving/schema.h"

#include <gtest/gtest.h>

#include <string>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"

namespace openinfer::serving {
namespace {
using Json = nlohmann::json;

TEST(UsageTest, SerialisesInStructFieldOrder) {
  const Usage usage{
      .prompt_tokens = 3, .completion_tokens = 4, .total_tokens = 7};
  EXPECT_EQ(ToJson(usage).dump(),
            "{\"prompt_tokens\":3,\"completion_tokens\":4,\"total_tokens\":7}");
}

TEST(PromptResponseTest, OmitsEmptyToolCalls) {
  const PromptResponse response{
      .response = "Hello, world!\n", .usage = {12, 7, 19}, .tool_calls = {}};
  EXPECT_EQ(Serialize(response).value(),
            "{\"response\":\"Hello, world!\\n\",\"usage\":{\"prompt_tokens\":"
            "12,\"completion_tokens\":7,\"total_tokens\":19}}");
}

TEST(PromptResponseTest, SerialisesToolCallsInOrder) {
  PromptResponse response;
  response.response = "";
  response.usage = {0, 0, 0};
  response.tool_calls.push_back(
      ToolCall{.name = "get_weather", .parameters = Json{{"city", "Paris"}}});
  response.tool_calls.push_back(
      ToolCall{.name = "get_time", .parameters = Json()});

  EXPECT_EQ(Serialize(response).value(),
            "{\"response\":\"\",\"usage\":{\"prompt_tokens\":0,"
            "\"completion_tokens\":0,\"total_tokens\":0},"
            "\"tool_calls\":[{\"name\":\"get_weather\",\"parameters\":"
            "{\"city\":\"Paris\"}},{\"name\":\"get_time\",\"parameters\":"
            "null}]}");
}

TEST(PromptResponseTest, EscapesStringsLikeTheReference) {
  const PromptResponse response{.response = "café 😀 \"quoted\" \\ back\ttab",
                                .usage = {0, 0, 0},
                                .tool_calls = {}};
  EXPECT_EQ(Serialize(response).value(),
            "{\"response\":\"café 😀 \\\"quoted\\\" \\\\ back\\ttab\","
            "\"usage\":{\"prompt_tokens\":0,\"completion_tokens\":0,"
            "\"total_tokens\":0}}");
}

TEST(PromptResponseTest, InvalidUtf8IsAStatus) {
  const PromptResponse response{
      .response = "caf\xC0", .usage = {0, 0, 0}, .tool_calls = {}};
  const auto serialized = Serialize(response);
  ASSERT_FALSE(serialized.ok());
  EXPECT_EQ(serialized.status().code(), absl::StatusCode::kInternal);
  EXPECT_TRUE(absl::StrCat(serialized.status().message())
                  .find("failed to serialize output") != std::string::npos)
      << serialized.status();
}

}  // namespace
}  // namespace openinfer::serving
