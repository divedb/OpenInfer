#ifndef OPENINFER_SERVING_SCHEMA_H_
#define OPENINFER_SERVING_SCHEMA_H_

#include <cstddef>
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "nlohmann/json.hpp"
#include "openinfer/chat/tool_calls.h"

namespace openinfer::serving {

/// \brief Token usage of one completed request, the reference's
/// `schema.rs::Usage`.
struct Usage {
  std::size_t prompt_tokens = 0;
  std::size_t completion_tokens = 0;
  std::size_t total_tokens = 0;
};

/// \brief One extracted function call of a response.
///
/// The wire format of the reference: `{"name": …, "parameters": …}` in
/// struct order; `parameters` is the request's free-form JSON value.
using ToolCall = chat::ToolCall;

/// \brief The completed response of a non-streaming request, the
/// reference's `schema.rs::PromptResponse`.
struct PromptResponse {
  std::string response;
  Usage usage;
  /// Serialised only when non-empty, as the reference's
  /// `skip_serializing_if`.
  std::vector<ToolCall> tool_calls;
};

/// \brief Serialises a `Usage` in struct field order.
///
/// \param usage The usage value.
/// \return      `{"prompt_tokens":…,"completion_tokens":…,"total_tokens":…}`.
nlohmann::ordered_json ToJson(const Usage& usage);

/// \brief Serialises a `PromptResponse` in struct field order.
///
/// \param response The response value.
/// \return         `{"response":…,"usage":…,"tool_calls":…}`, with
///                 `tool_calls` omitted when empty.
nlohmann::ordered_json ToJson(const PromptResponse& response);

/// \brief Serialises a `PromptResponse` to the reference's wire bytes.
///
/// \param response The response value.
/// \return         The JSON text (no trailing newline — the callers add it
///                 where the reference does), or `InternalError` carrying
///                 the serialiser message for invalid UTF-8.
absl::StatusOr<std::string> Serialize(const PromptResponse& response);

}  // namespace openinfer::serving

#endif  // OPENINFER_SERVING_SCHEMA_H_
