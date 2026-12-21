#include "openinfer/serving/schema.h"

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"

namespace openinfer::serving {

nlohmann::ordered_json ToJson(const Usage& usage) {
  return nlohmann::ordered_json{
      {"prompt_tokens", usage.prompt_tokens},
      {"completion_tokens", usage.completion_tokens},
      {"total_tokens", usage.total_tokens},
  };
}

nlohmann::ordered_json ToJson(const PromptResponse& response) {
  nlohmann::ordered_json json;
  json["response"] = response.response;
  json["usage"] = ToJson(response.usage);
  if (!response.tool_calls.empty()) {
    nlohmann::ordered_json calls = nlohmann::ordered_json::array();
    for (const ToolCall& call : response.tool_calls) {
      // `parameters` converts from the sorted-key representation the
      // parser produced, the reference's serde_json default.
      calls.push_back(nlohmann::ordered_json{
          {"name", call.name},
          {"parameters", call.parameters},
      });
    }
    json["tool_calls"] = std::move(calls);
  }
  return json;
}

absl::StatusOr<std::string> Serialize(const PromptResponse& response) {
  try {
    return ToJson(response).dump();
  } catch (const nlohmann::json::exception& error) {
    return absl::InternalError(
        absl::StrCat("failed to serialize output: ", error.what()));
  }
}

}  // namespace openinfer::serving
