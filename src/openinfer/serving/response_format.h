#ifndef OPENINFER_SERVING_RESPONSE_FORMAT_H_
#define OPENINFER_SERVING_RESPONSE_FORMAT_H_

#include <string_view>

namespace openinfer::serving {

/// \brief How one request's response is framed, the reference's
/// `service.rs::ResponseFormat`.
enum class ResponseFormat {
  /// Plain text, the default: non-streaming answers JSON, streaming never
  /// stays here.
  kRaw,
  /// The legacy SSE frames `{"response": …}` / `{"usage": …}`.
  kSseCloudflare,
  /// OpenAI completions chunks `{"choices": [{"text": …}]}`.
  kSseOpenAICompletions,
  /// OpenAI chat chunks `{"choices": [{"delta": {"content": …}}]}`.
  kSseOpenAIChat,
};

/// \brief The `content-type` the reference sends for a format.
///
/// \param format The response format.
/// \return "text/event-stream" for the SSE formats, "text/plain" for raw.
[[nodiscard]] std::string_view ResponseFormatContentType(
    ResponseFormat format);

/// \brief Reports whether the format is SSE.
[[nodiscard]] bool IsSse(ResponseFormat format);

/// \brief Reports whether the format is one of the two OpenAI SSE shapes.
[[nodiscard]] bool IsOpenAISse(ResponseFormat format);

/// \brief Reports whether the format is the OpenAI chat SSE shape.
[[nodiscard]] bool IsOpenAIChatSse(ResponseFormat format);

/// \brief Chooses the response format of one request, the reference's
/// `detect_response_format` (FR-S1).
///
/// The path wins over the header: a path ending in
/// `/v1/chat/completions` selects the OpenAI chat chunks, one ending in
/// `/v1/completions` the completions chunks; otherwise an `Accept`
/// header of exactly `text/event-stream` selects the legacy SSE frames;
/// anything else is raw.
///
/// \param path The request path (query stripped, as the parsed URL path).
/// \param accept The `Accept` header value, empty when absent.
/// \return The detected format.
[[nodiscard]] ResponseFormat DetectResponseFormat(std::string_view path,
                                                  std::string_view accept);

}  // namespace openinfer::serving

#endif  // OPENINFER_SERVING_RESPONSE_FORMAT_H_
