#ifndef OPENINFER_ENGINE_BATCH_INSTRUCTION_H_
#define OPENINFER_ENGINE_BATCH_INSTRUCTION_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

namespace openinfer::engine {

/// \brief One submitted token: a prefill chunk row or a fresh decode token.
struct TokenRow {
  std::uint32_t token = 0;
  std::uint32_t position = 0;
  /// True while the row belongs to a prompt chunk; sampling is skipped.
  bool prefill = false;
  float temperature = 0;
  std::uint32_t top_k = 0;
  float top_p = 0;
  float rand = 0;
  std::uint16_t cache_slot = 0;
  std::optional<std::size_t> cache_page;
  std::optional<float> presence_penalty;
  std::optional<float> repetition_penalty;
  std::optional<float> frequency_penalty;
  std::optional<std::vector<std::uint32_t>> penalty_tokens;
};

/// \brief One decode continuation for a slot the executor already owns.
struct ContinueRow {
  /// Row that produced the previous sample. Batch compaction can change
  /// this index on every call while the task keeps its cache slot.
  std::uint32_t slot = 0;
  /// Current sequence position, used only by host-side batch scheduling.
  std::uint32_t position = 0;
  float rand = 0;
  std::optional<std::size_t> cache_page;
  std::optional<std::vector<std::uint32_t>> penalty_tokens;
};

/// \brief One row of a submission: a token, or a continuation.
using BatchInstruction = std::variant<TokenRow, ContinueRow>;

/// \brief Complete host-owned lineage for one `ContinueRow` of a submission.
///
/// An additive submission side channel rather than part of
/// `BatchInstruction`, keeping instruction construction source-compatible.
/// Executors that advertise support use `submitted_batch_row` to associate
/// this record with exactly one row of the next public submission. All
/// values describe the state that row must process now: `position` is exact
/// (not a predecessor position) and `latest_token` is the latest sampled
/// token owned by that task.
struct ContinuationState {
  std::size_t submitted_batch_row = 0;
  std::uint32_t latest_token = 0;
  std::uint32_t position = 0;
  std::uint16_t cache_slot = 0;
  float temperature = 0;
  std::uint32_t top_k = 0;
  float top_p = 0;
  float presence_penalty = 0;
  float repetition_penalty = 0;
  float frequency_penalty = 0;
  bool use_penalties = false;

  bool operator==(const ContinuationState&) const = default;
};

}  // namespace openinfer::engine

#endif  // OPENINFER_ENGINE_BATCH_INSTRUCTION_H_
