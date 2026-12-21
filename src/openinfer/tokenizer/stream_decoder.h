#ifndef OPENINFER_TOKENIZER_STREAM_DECODER_H_
#define OPENINFER_TOKENIZER_STREAM_DECODER_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "openinfer/tokenizer/hf_tokenizer.h"

namespace openinfer::tokenizer {

/// \brief One streaming decode step over caller-owned state, the C++ port of
/// the crate's `step_decode_stream`.
///
/// The state is exactly the crate function's parameters: `ids` accumulates
/// the tokens since the last emitted chunk, `prefix` is the decode of
/// `ids` (byte lengths, not character counts), and `prefix_index` tracks how
/// many ids are already reflected in the prefix. A step appends `id`,
/// decodes the whole pending sequence, and emits the newly completed text
/// only when the decode validly extends the prefix: text that ends in a
/// partial UTF-8 sequence is withheld until a later token completes it, and
/// a decode that does not start with the prefix is an error.
///
/// \param tokenizer The tokenizer to decode with.
/// \param id The newly sampled token.
/// \param skip_special_tokens Whether added special tokens are dropped.
/// \param ids The pending token ids; updated in place.
/// \param prefix The decoded prefix; updated in place.
/// \param prefix_index The prefix bookkeeping; updated in place.
/// \return The text newly completed by this step, `std::nullopt` when the
///         step completed nothing, `InvalidArgumentError` if the prefix
///         index exceeds the pending ids, or `InternalError` carrying the
///         backend message when the decode fails or the stream does not extend
///         the prefix validly (the crate's `DecodeStreamError::InvalidPrefix`).
absl::StatusOr<std::optional<std::string>> StepDecodeStream(
    const HfTokenizer& tokenizer, std::uint32_t id, bool skip_special_tokens,
    std::vector<std::uint32_t>& ids, std::string& prefix,
    std::size_t& prefix_index);

/// \brief Streaming decode state for one generation, the port of
/// `service.rs::StepDecoder`.
///
/// Fresh state decodes one request; `DecodeStep` feeds it one sampled token
/// at a time and returns the text that became stable. The tokenizer is the
/// decode-side one (special tokens skipped), matching the reference.
///
/// Not thread-safe by design: one generation owns one decoder.
class StreamDecoder {
 public:
  StreamDecoder() = default;

  StreamDecoder(const StreamDecoder&) = delete;
  StreamDecoder& operator=(const StreamDecoder&) = delete;

  /// \brief Feeds one sampled token and returns the text it completes.
  ///
  /// \param tokenizer The decode-side tokenizer.
  /// \param token The sampled token id.
  /// \return The completed text, `std::nullopt` when the token completed
  ///         nothing yet, or the `StepDecodeStream` error.
  absl::StatusOr<std::optional<std::string>> DecodeStep(
      const HfTokenizer& tokenizer, std::uint32_t token);

 private:
  std::vector<std::uint32_t> ids_;
  std::string prefix_;
  std::size_t prefix_index_ = 0;
};

}  // namespace openinfer::tokenizer

#endif  // OPENINFER_TOKENIZER_STREAM_DECODER_H_
