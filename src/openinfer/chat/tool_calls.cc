#include "openinfer/chat/tool_calls.h"

#include <iterator>
#include <utility>

namespace openinfer::chat {
namespace {

/// Parses with serde's all-or-nothing semantics: a discarded result means
/// the text was not the value the caller wanted.
nlohmann::json ParseJson(std::string_view text) {
  return nlohmann::json::parse(text.begin(), text.end(), /*callback=*/nullptr,
                               /*allow_exceptions=*/false);
}

/// `Vec<ToolCall>`: every element must be a call, or the array is rejected.
std::vector<ToolCall> ParseToolCallArray(const nlohmann::json& value) {
  if (!value.is_array()) {
    return {};
  }
  std::vector<ToolCall> calls;
  calls.reserve(value.size());
  for (const nlohmann::json& element : value) {
    auto call = ParseToolCall(element);
    if (!call.has_value()) {
      return {};
    }
    calls.push_back(std::move(*call));
  }
  return calls;
}

}  // namespace

std::optional<ToolCall> ParseToolCall(const nlohmann::json& value) {
  if (!value.is_object()) {
    return std::nullopt;
  }
  const auto name = value.find("name");
  if (name == value.end() || !name->is_string()) {
    return std::nullopt;
  }
  const auto parameters = value.find("parameters");
  if (parameters == value.end()) {
    // `parameters` is a required field, but its value may be null.
    return std::nullopt;
  }
  return ToolCall{name->get<std::string>(), *parameters};
}

std::vector<ToolCall> ExtractToolCalls(config::ModelType model_type,
                                       std::string_view response) {
  switch (model_type) {
    case config::ModelType::kLlama: {
      // Llama3.1 doesn't do parallel tool calling: the whole response is
      // one call.
      const nlohmann::json parsed = ParseJson(response);
      auto call = ParseToolCall(parsed);
      if (call.has_value()) {
        return {std::move(*call)};
      }
      return {};
    }
    case config::ModelType::kLlama4Text:
      return ParseToolCallArray(ParseJson(response));
    case config::ModelType::kMistral:
    case config::ModelType::kKimiK2:
    case config::ModelType::kQwen3:
    case config::ModelType::kQwen3Moe:
    case config::ModelType::kQwen3_5Moe:
      // Infire only defines response extraction for the Llama formats.
      return {};
  }
  return {};
}

}  // namespace openinfer::chat
