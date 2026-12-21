#include "openinfer/tokenizer/hf_tokenizer.h"

#include <cstdint>
#include <string>
#include <utility>

#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "tokenizers_c.h"

namespace openinfer::tokenizer {
namespace {

// The fork's status codes (tokenizers_c.h).
constexpr int kTokenizersOk = 0;

// Rust slices require a non-null pointer even when the length is zero.
const char* Bytes(std::string_view input) {
  return input.empty() ? "" : input.data();
}

/// Reads the thread-local last-error message into a std::string before any
/// further backend call can replace it.
std::string LastErrorMessage() {
  const char* message = tokenizers_last_error_message();
  return message == nullptr ? std::string() : std::string(message);
}

}  // namespace

absl::Status HfTokenizer::LastErrorStatus(absl::StatusCode code) {
  return {code, LastErrorMessage()};
}

absl::StatusOr<HfTokenizer> HfTokenizer::FromBytes(
    std::string_view tokenizer_json) {
  TokenizerHandle handle =
      tokenizers_new_from_str(Bytes(tokenizer_json), tokenizer_json.size());
  if (handle == nullptr) {
    return LastErrorStatus(absl::StatusCode::kInvalidArgument);
  }
  return HfTokenizer(handle);
}

void HfTokenizer::Reset() {
  if (handle_ != nullptr) {
    tokenizers_free(std::exchange(handle_, nullptr));
  }
}

absl::StatusOr<std::vector<std::uint32_t>> HfTokenizer::Encode(
    std::string_view text) const {
  if (handle_ == nullptr) {
    return absl::InternalError("Encode on a moved-from HfTokenizer");
  }

  const absl::MutexLock lock(mutex_);
  TokenizerEncodeResult result = {nullptr, 0};
  // add_special_tokens=false, the reference's only encode setting: the
  // post-processor never appends a template of its own.
  const int status = tokenizers_encode(handle_, Bytes(text), text.size(),
                                       /*add_special_token=*/0, &result);
  if (status != kTokenizersOk) {
    return LastErrorStatus(absl::StatusCode::kInvalidArgument);
  }

  const absl::Cleanup release = [&result] {
    tokenizers_free_encode_results(&result, 1);
  };
  const auto raw = absl::MakeConstSpan(result.token_ids, result.len);
  return std::vector<std::uint32_t>(raw.begin(), raw.end());
}

absl::StatusOr<std::string> HfTokenizer::Decode(
    absl::Span<const std::uint32_t> ids, bool skip_special_tokens) const {
  if (handle_ == nullptr) {
    return absl::InternalError("Decode on a moved-from HfTokenizer");
  }

  // The decoded text lives in a slot inside the handle and is read back by
  // the matching getter: the (call, read) pair is serialised so a
  // concurrent pair cannot overwrite the slot in between.
  const absl::MutexLock lock(mutex_);
  constexpr std::uint32_t empty = 0;
  const int status =
      tokenizers_decode(handle_, ids.empty() ? &empty : ids.data(), ids.size(),
                        skip_special_tokens ? 1 : 0);
  if (status != kTokenizersOk) {
    return LastErrorStatus(absl::StatusCode::kInternal);
  }

  const char* data = nullptr;
  std::size_t len = 0;
  tokenizers_get_decode_str(handle_, &data, &len);
  return std::string(data, len);
}

std::optional<std::string> HfTokenizer::IdToToken(std::uint32_t id) const {
  if (handle_ == nullptr) {
    return std::nullopt;
  }

  // The token string lives in a slot inside the handle, like the decode
  // string; the (call, read) pair is serialised the same way.
  const absl::MutexLock lock(mutex_);
  const char* data = nullptr;
  std::size_t len = 0;
  tokenizers_id_to_token(handle_, id, &data, &len);
  if (len == 0) {
    return std::nullopt;
  }
  return std::string(data, len);
}

std::optional<std::uint32_t> HfTokenizer::TokenToId(
    std::string_view token) const {
  if (handle_ == nullptr) {
    return std::nullopt;
  }

  const absl::MutexLock lock(mutex_);
  std::int32_t id = -1;
  tokenizers_token_to_id(handle_, Bytes(token), token.size(), &id);
  if (id < 0) {
    return std::nullopt;
  }
  return static_cast<std::uint32_t>(id);
}

std::size_t HfTokenizer::VocabSize() const {
  if (handle_ == nullptr) {
    return 0;
  }

  const absl::MutexLock lock(mutex_);
  std::size_t size = 0;
  tokenizers_get_vocab_size(handle_, &size);
  return size;
}

absl::Status HfTokenizer::SetEncodeSpecialTokens(bool value) {
  if (handle_ == nullptr) {
    return absl::InternalError(
        "SetEncodeSpecialTokens on a moved-from HfTokenizer");
  }

  const absl::MutexLock lock(mutex_);
  const int status =
      tokenizers_set_encode_special_tokens(handle_, value ? 1 : 0);
  if (status != kTokenizersOk) {
    // Unreachable today: the setter has no failure path in the fork.
    return LastErrorStatus(absl::StatusCode::kInternal);
  }
  return absl::OkStatus();
}

}  // namespace openinfer::tokenizer
