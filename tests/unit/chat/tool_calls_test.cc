#include "openinfer/chat/tool_calls.h"

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace openinfer::chat {
namespace {

using config::ModelType;
using OrderedJson = nlohmann::ordered_json;

/// The serde serialisation of one call: `{"name": …, "parameters": …}` in
/// struct field order, compact.
std::vector<std::string> CallsAsJson(config::ModelType model_type,
                                     std::string_view response) {
  std::vector<std::string> out;
  for (const ToolCall& call : ExtractToolCalls(model_type, response)) {
    OrderedJson json = OrderedJson::object();
    json["name"] = call.name;
    json["parameters"] = call.parameters;
    out.push_back(json.dump());
  }
  return out;
}

}  // namespace

TEST(ExtractToolCallsTest, LlamaParsesOneCall) {
  EXPECT_EQ(CallsAsJson(
                ModelType::kLlama,
                R"({"name": "get_weather", "parameters": {"city": "Paris"}})"),
            (std::vector<std::string>{
                R"({"name":"get_weather","parameters":{"city":"Paris"}})"}));
}

TEST(ExtractToolCallsTest, LlamaIgnoresUnknownFieldsAndAcceptsNull) {
  EXPECT_EQ(
      CallsAsJson(ModelType::kLlama,
                  R"({"name": "get_weather", "parameters": null, "id": "c",)"
                  R"( "type": "function"})"),
      (std::vector<std::string>{
          R"({"name":"get_weather","parameters":null})"}));
}

TEST(ExtractToolCallsTest, LlamaRejectsArraysProseAndMissingParameters) {
  for (const std::string_view response :
       {R"([{"name": "a", "parameters": {}}])", "The weather is nice today.",
        R"(Sure! {"name": "get_weather", "parameters": {}} done)",
        R"({"name": "get_weather"})", R"({"name": 5, "parameters": {}})", "[]",
        "", "  \n ", "42"}) {
    EXPECT_TRUE(CallsAsJson(ModelType::kLlama, response).empty()) << response;
  }
}

TEST(ExtractToolCallsTest, Llama4ParsesAnArrayOfCalls) {
  EXPECT_EQ(CallsAsJson(ModelType::kLlama4Text,
                        R"([{"name": "a", "parameters": {}},)"
                        R"({"name": "b", "parameters": {"x": 1}}])"),
            (std::vector<std::string>{R"({"name":"a","parameters":{}})",
                                      R"({"name":"b","parameters":{"x":1}})"}));

  // All-or-nothing: one bad element rejects the whole array.
  EXPECT_TRUE(CallsAsJson(ModelType::kLlama4Text,
                          R"([{"name": "a", "parameters": {}},)"
                          R"({"name": "b"}])")
                  .empty());
  EXPECT_TRUE(CallsAsJson(ModelType::kLlama4Text,
                          R"([[{"name": "x", "parameters": {}}]])")
                  .empty());
}

TEST(ExtractToolCallsTest, MistralAndKimiNeverExtract) {
  for (const ModelType model_type : {ModelType::kMistral, ModelType::kKimiK2}) {
    EXPECT_TRUE(
        CallsAsJson(model_type, R"({"name": "get_weather", "parameters": {}})")
            .empty());
  }
}

}  // namespace openinfer::chat
