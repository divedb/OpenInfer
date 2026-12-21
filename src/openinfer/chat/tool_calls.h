#ifndef OPENINFER_CHAT_TOOL_CALLS_H_
#define OPENINFER_CHAT_TOOL_CALLS_H_

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "nlohmann/json.hpp"
#include "openinfer/config/model_config.h"

namespace openinfer::chat {

/// \brief One extracted function call of a response.
///
/// Serialises as `{"name": …, "parameters": …}` in struct field order, the
/// reference's serde output.
struct ToolCall {
  std::string name;
  nlohmann::json parameters;
};

/// \brief Extracts the tool calls of a completed response, per model type
/// (the reference's `ChatTemplate::extract_tool_calls`).
///
/// Llama parses the whole response as one `ToolCall` — it does not do
/// parallel tool calling; Llama4Text parses it as a JSON array of calls
/// and yields nothing unless every element parses; Mistral and KimiK2
/// never extract anything. A response that does not parse yields no calls.
///
/// \param model_type The model whose response format `response` follows.
/// \param response The completed response text.
/// \return The extracted calls, possibly empty.
std::vector<ToolCall> ExtractToolCalls(config::ModelType model_type,
                                       std::string_view response);

/// \brief Parses one `{"name": string, "parameters": any}` object.
///
/// \param value The candidate JSON value.
/// \return The call, or `std::nullopt` when the object does not match
///         (missing or mistyped `name`, missing `parameters`; unknown
///         fields are ignored, `parameters` may be null).
std::optional<ToolCall> ParseToolCall(const nlohmann::json& value);

}  // namespace openinfer::chat

#endif  // OPENINFER_CHAT_TOOL_CALLS_H_
