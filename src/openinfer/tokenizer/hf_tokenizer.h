#ifndef OPENINFER_TOKENIZER_HF_TOKENIZER_H_
#define OPENINFER_TOKENIZER_HF_TOKENIZER_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"

namespace openinfer::tokenizer {

// Owned by HfTokenizer; the opaque handle type of tokenizers_c.h.
using TokenizerHandle = void*;

/// \brief A `tokenizer.json` loaded into the pinned HF `tokenizers` crate,
/// driven through the patched tokenizers-cpp C ABI (ADR-006).
///
/// The backend is the same crate version the reference links, so encode and
/// decode results are equal to the reference's by construction:
/// `Encode` calls `encode_fast(text, false)` — the reference's only prompt
/// encoding call — and `Decode` calls `decode(ids, skip_special_tokens)`.
/// Whether special added tokens are extracted atomically from the input is
/// a separate switch, `SetEncodeSpecialTokens`: the reference keeps one
/// tokenizer with the flag on (decode side) and one with it off (prompt
/// side).
///
/// Failure mapping: the fallible C entry points return `TOKENIZERS_ERR` and
/// `tokenizers_new_from_str` returns `NULL`; the message of the last
/// failure on the calling thread becomes the `absl::Status` message
/// (`InvalidArgumentError` for bad inputs, `InternalError` when the backend
/// rejects an otherwise well-formed call).
///
/// Move-only. Calls on a shared handle are serialized across the C ABI,
/// including the paired calls that copy strings out of shared slots. This
/// also exposes synchronization on the Rust BPE cache to ThreadSanitizer.
/// Move or destroy only when no other thread is using the handle.
class HfTokenizer {
 public:
  /// \brief Constructs an empty tokenizer; only valid as a move target.
  HfTokenizer() = default;

  /// \brief Loads a tokenizer from the bytes of a `tokenizer.json`.
  ///
  /// \param tokenizer_json The file's exact bytes.
  /// \return The loaded tokenizer, or `InvalidArgumentError` carrying the
  ///         backend's message when the JSON does not parse.
  static absl::StatusOr<HfTokenizer> FromBytes(std::string_view tokenizer_json);

  HfTokenizer(HfTokenizer&& other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)) {}

  HfTokenizer& operator=(HfTokenizer&& other) noexcept {
    if (this != &other) {
      Reset();
      handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
  }

  ~HfTokenizer() { Reset(); }

  /// \brief Encodes `text` exactly as the reference encodes prompts.
  ///
  /// The call is `encode_fast(text, /*add_special_tokens=*/false)` on the
  /// current `SetEncodeSpecialTokens` state; the post-processor never adds
  /// tokens of its own.
  ///
  /// \param text The UTF-8 input.
  /// \return The token ids, or `InvalidArgumentError` when `text` is not
  ///         valid UTF-8 or the backend rejects it.
  absl::StatusOr<std::vector<std::uint32_t>> Encode(
      std::string_view text) const;

  /// \brief Decodes `ids` back to text.
  ///
  /// \param ids The token ids.
  /// \param skip_special_tokens Whether added special tokens are dropped.
  /// \return The decoded UTF-8 text, or `InternalError` when the backend
  ///         rejects the ids.
  absl::StatusOr<std::string> Decode(absl::Span<const std::uint32_t> ids,
                                     bool skip_special_tokens) const;

  /// \brief Returns the token string of `id`, if it is in the vocabulary.
  ///
  /// \param id The token id.
  /// \return The token, or `std::nullopt` when the id is unknown.
  std::optional<std::string> IdToToken(std::uint32_t id) const;

  /// \brief Returns the id of `token`, if it is in the vocabulary.
  ///
  /// \param token The token string, exactly as stored (byte-level tokens in
  ///              their mapped alphabet, added tokens verbatim).
  /// \return The id, or `std::nullopt` when the token is unknown.
  std::optional<std::uint32_t> TokenToId(std::string_view token) const;

  /// \brief Returns the vocabulary size including added tokens.
  ///
  /// \return The size the reference's `get_vocab_size(true)` reports.
  std::size_t VocabSize() const;

  /// \brief Sets whether special added tokens are extracted atomically from
  /// the encode input.
  ///
  /// Off (the crate default) is what prompt encoding needs; the reference's
  /// decode-side tokenizer keeps it on.
  ///
  /// \param value The new flag state.
  /// \return `OkStatus`; the backend call cannot fail.
  absl::Status SetEncodeSpecialTokens(bool value);

 private:
  explicit HfTokenizer(TokenizerHandle handle) noexcept : handle_(handle) {}

  /// \brief Maps the last backend error on this thread to a status.
  ///
  /// \param code The status code for this failure class.
  /// \return A status carrying `tokenizers_last_error_message`.
  static absl::Status LastErrorStatus(absl::StatusCode code);

  void Reset();

  TokenizerHandle handle_ = nullptr;
  mutable absl::Mutex mutex_;
};

}  // namespace openinfer::tokenizer

#endif  // OPENINFER_TOKENIZER_HF_TOKENIZER_H_
