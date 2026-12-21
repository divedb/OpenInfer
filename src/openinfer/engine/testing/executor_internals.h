#ifndef OPENINFER_ENGINE_TESTING_EXECUTOR_INTERNALS_H_
#define OPENINFER_ENGINE_TESTING_EXECUTOR_INTERNALS_H_

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "absl/status/status.h"
#include "openinfer/engine/batch_instruction.h"

namespace openinfer::engine::testing::internal {

/// \brief One delayed submission result of a test executor's FIFO.
struct DelayedResult {
  /// Sampled token per row; a disengaged row was not sampled. Ends at the
  /// last sampled row, so the length is the exclusive extent.
  std::vector<std::optional<std::uint32_t>> outputs;

  /// \brief Copies the sampled tokens and returns the extent.
  ///
  /// \param dst Destination of at least `outputs.size()` elements.
  /// \return    The exclusive sampled-slot extent.
  std::size_t CopyInto(std::span<std::uint32_t> dst) &&;
};

/// Submit and retire once, respecting PP1 pre-retirement.
std::size_t Submit(std::deque<DelayedResult>& pending, bool& pre_retired,
                   DelayedResult result, std::span<std::uint32_t> dst);

/// \brief Fails closed on misaligned continuation side-channel state.
///
/// Checks the contract of `ModelExecutor::SetContinuationState`: every
/// state names a unique in-range `ContinueRow` with a matching position,
/// and the state count equals the submission's `ContinueRow` count.
///
/// \param states       The submitted side channel.
/// \param batch        The next public submission.
/// \param error_prefix Prepended to every error message.
/// \return             OK, or `InvalidArgument` naming the violation.
absl::Status ValidateContinuationStates(
    std::span<const ContinuationState> states,
    std::span<const BatchInstruction> batch, std::string_view error_prefix);

}  // namespace openinfer::engine::testing::internal

#endif  // OPENINFER_ENGINE_TESTING_EXECUTOR_INTERNALS_H_
