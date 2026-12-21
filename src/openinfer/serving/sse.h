#ifndef OPENINFER_SERVING_SSE_H_
#define OPENINFER_SERVING_SSE_H_

#include <string>
#include <string_view>

#include "absl/status/statusor.h"
#include "nlohmann/json.hpp"

namespace openinfer::serving::sse {

/// \brief The alphabet the random `"p"` padding draws its prefix from.
///
/// 50 characters; a padding member is a prefix of length 0..49.
inline constexpr std::string_view kPaddingCharset =
    "abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmn";

/// \brief Formats one SSE event frame from a JSON payload.
///
/// The padding member `"p"` — a random prefix of `kPaddingCharset` — is
/// appended to a copy of `payload`, the object is serialised in member
/// order and wrapped as `data: <json>\n\n`, exactly as the reference's
/// `sse::event`.
///
/// \param payload The event's JSON object (never carries `"p"` itself).
/// \return        The frame, or `InternalError` carrying the serialiser
///                message when the payload holds invalid UTF-8.
absl::StatusOr<std::string> Event(const nlohmann::ordered_json& payload);

/// \brief Wraps an already-serialised event as `data: <event>\n\n`.
///
/// \param event The serialised event text.
/// \return      The frame.
std::string EventRaw(std::string_view event);

/// \brief The stream terminator frame.
///
/// \return `data: [DONE]\n\n`.
std::string Done();

}  // namespace openinfer::serving::sse

#endif  // OPENINFER_SERVING_SSE_H_
