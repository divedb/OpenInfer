#include "openinfer/serving/response_format.h"

namespace openinfer::serving {

std::string_view ResponseFormatContentType(ResponseFormat format) {
  switch (format) {
    case ResponseFormat::kRaw:
      return "text/plain";
    case ResponseFormat::kSseCloudflare:
    case ResponseFormat::kSseOpenAICompletions:
    case ResponseFormat::kSseOpenAIChat:
      return "text/event-stream";
  }
  return "text/plain";
}

bool IsSse(ResponseFormat format) { return format != ResponseFormat::kRaw; }

bool IsOpenAISse(ResponseFormat format) {
  return format == ResponseFormat::kSseOpenAICompletions ||
         format == ResponseFormat::kSseOpenAIChat;
}

bool IsOpenAIChatSse(ResponseFormat format) {
  return format == ResponseFormat::kSseOpenAIChat;
}

ResponseFormat DetectResponseFormat(std::string_view path,
                                     std::string_view accept) {
  if (path.ends_with("/v1/chat/completions")) {
    return ResponseFormat::kSseOpenAIChat;
  }
  if (path.ends_with("/v1/completions")) {
    return ResponseFormat::kSseOpenAICompletions;
  }
  if (accept == "text/event-stream") {
    return ResponseFormat::kSseCloudflare;
  }
  return ResponseFormat::kRaw;
}

}  // namespace openinfer::serving
