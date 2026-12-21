#include "openinfer/tokenizer/stream_decoder.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/match.h"
#include "openinfer/base/status_macros.h"

namespace openinfer::tokenizer {
namespace {

// The UTF-8 encoding of U+FFFD, the replacement character: a decode that
// ends in it may be completing a multi-byte sequence later, so the crate
// withholds the text. In valid UTF-8 these three trailing bytes can only be
// the replacement character itself.
constexpr std::string_view kReplacementChar = "\xEF\xBF\xBD";

/// \brief Decodes the pending ids, mapping a backend failure to the status.
absl::StatusOr<std::string> DecodePending(const HfTokenizer& tokenizer,
                                          absl::Span<const std::uint32_t> ids,
                                          bool skip_special_tokens) {
  auto text = tokenizer.Decode(ids, skip_special_tokens);
  if (!text.ok()) {
    return absl::InternalError(std::string(text.status().message()));
  }
  return std::move(text).value();
}

}  // namespace

absl::StatusOr<std::optional<std::string>> StepDecodeStream(
    const HfTokenizer& tokenizer, std::uint32_t id, bool skip_special_tokens,
    std::vector<std::uint32_t>& ids, std::string& prefix,
    std::size_t& prefix_index) {
  if (prefix_index > ids.size()) {
    return absl::InvalidArgumentError("prefix index exceeds pending tokens");
  }
  ids.push_back(id);
  OPENINFER_ASSIGN_OR_RETURN(
      const std::string decoded,
      DecodePending(tokenizer, ids, skip_special_tokens));

  // Byte lengths, the crate's `String::len` semantics.
  if (decoded.size() <= prefix.size() ||
      absl::EndsWith(decoded, kReplacementChar)) {
    return std::optional<std::string>();
  }

  if (!absl::StartsWith(decoded, prefix)) {
    // The crate's DecodeStreamError::InvalidPrefix; the message is the
    // error's Display text.
    return absl::InternalError("Invalid prefix encountered");
  }

  std::string new_text = decoded.substr(prefix.size());
  const std::size_t new_prefix_index = ids.size() - prefix_index;
  // `ids.drain(prefix_index..)`: drop the ids the prefix already covers.
  ids.erase(ids.begin(),
            ids.begin() + static_cast<std::ptrdiff_t>(prefix_index));
  OPENINFER_ASSIGN_OR_RETURN(
      std::string new_prefix,
      DecodePending(tokenizer, ids, skip_special_tokens));
  prefix = std::move(new_prefix);
  prefix_index = new_prefix_index;
  return std::optional<std::string>(std::move(new_text));
}

absl::StatusOr<std::optional<std::string>> StreamDecoder::DecodeStep(
    const HfTokenizer& tokenizer, std::uint32_t token) {
  // service.rs::StepDecoder hardcodes skip_special_tokens=true: the
  // sampled stream never re-emits the special tokens it was decoded with.
  return StepDecodeStream(tokenizer, token, /*skip_special_tokens=*/true, ids_,
                          prefix_, prefix_index_);
}

}  // namespace openinfer::tokenizer
