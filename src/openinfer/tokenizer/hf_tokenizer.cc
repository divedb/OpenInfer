#include "openinfer/tokenizer/hf_tokenizer.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/tokenizer/ffi/tokenizer_ffi.h"

namespace openinfer::tokenizer {
namespace {

std::string TakeBytes(OiBytes bytes) {
  const absl::Cleanup release = [bytes] { oi_tokenizer_free_bytes(bytes); };
  return {bytes.data, bytes.len};
}

absl::Status ToStatus(OiStatus status, absl::StatusCode error_code) {
  if (status.code == OI_OK) {
    return absl::OkStatus();
  }
  const auto code =
      status.code == OI_ERROR ? error_code : absl::StatusCode::kInternal;
  return {code, TakeBytes(status.message)};
}

}  // namespace

absl::StatusOr<HfTokenizer> HfTokenizer::FromBytes(
    std::string_view tokenizer_json) {
  TokenizerHandle handle = nullptr;
  OPENINFER_RETURN_IF_ERROR(ToStatus(
      oi_tokenizer_new(tokenizer_json.data(), tokenizer_json.size(), &handle),
      absl::StatusCode::kInvalidArgument));
  return HfTokenizer(handle);
}

void HfTokenizer::Reset() {
  if (handle_ != nullptr) {
    oi_tokenizer_free(std::exchange(handle_, nullptr));
  }
}

absl::StatusOr<std::vector<std::uint32_t>> HfTokenizer::Encode(
    std::string_view text) const {
  if (handle_ == nullptr) {
    return absl::InternalError("Encode on a moved-from HfTokenizer");
  }

  OiIds result{};
  {
    const absl::MutexLock lock(mutex_);
    OPENINFER_RETURN_IF_ERROR(ToStatus(
        oi_tokenizer_encode(handle_, text.data(), text.size(), &result),
        absl::StatusCode::kInvalidArgument));
  }
  const absl::Cleanup release = [result] { oi_tokenizer_free_ids(result); };
  const auto ids = absl::MakeConstSpan(result.data, result.len);
  return std::vector<std::uint32_t>(ids.begin(), ids.end());
}

absl::StatusOr<std::string> HfTokenizer::Decode(
    absl::Span<const std::uint32_t> ids, bool skip_special_tokens) const {
  if (handle_ == nullptr) {
    return absl::InternalError("Decode on a moved-from HfTokenizer");
  }

  OiBytes result{};
  {
    const absl::MutexLock lock(mutex_);
    OPENINFER_RETURN_IF_ERROR(
        ToStatus(oi_tokenizer_decode(handle_, ids.data(), ids.size(),
                                     skip_special_tokens, &result),
                 absl::StatusCode::kInternal));
  }
  return TakeBytes(result);
}

std::optional<std::string> HfTokenizer::IdToToken(std::uint32_t id) const {
  if (handle_ == nullptr) {
    return std::nullopt;
  }

  const absl::MutexLock lock(mutex_);
  const auto token = oi_tokenizer_id_to_token(handle_, id);
  if (token.data == nullptr) {
    return std::nullopt;
  }
  return TakeBytes(token);
}

std::optional<std::uint32_t> HfTokenizer::TokenToId(
    std::string_view token) const {
  if (handle_ == nullptr) {
    return std::nullopt;
  }

  const absl::MutexLock lock(mutex_);
  const auto id = oi_tokenizer_token_to_id(handle_, token.data(), token.size());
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
  return oi_tokenizer_vocab_size(handle_);
}

absl::Status HfTokenizer::SetEncodeSpecialTokens(bool value) {
  if (handle_ == nullptr) {
    return absl::InternalError(
        "SetEncodeSpecialTokens on a moved-from HfTokenizer");
  }
  const absl::MutexLock lock(mutex_);
  return ToStatus(
      oi_tokenizer_set_encode_special_tokens(handle_, value ? 1 : 0),
      absl::StatusCode::kInternal);
}

}  // namespace openinfer::tokenizer
