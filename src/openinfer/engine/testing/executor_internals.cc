#include "openinfer/engine/testing/executor_internals.h"

#include <algorithm>
#include <string>
#include <utility>

#include "absl/log/check.h"
#include "absl/strings/str_cat.h"

namespace openinfer::engine::testing::internal {

std::size_t DelayedResult::CopyInto(std::span<std::uint32_t> dst) && {
  const std::size_t sampled = outputs.size();
  CHECK_LE(sampled, dst.size());
  for (std::size_t slot = 0; slot < outputs.size(); ++slot) {
    if (const auto& output = outputs[slot]) {
      dst[slot] = *output;
    }
  }
  return sampled;
}

std::size_t Submit(std::deque<DelayedResult>& pending, bool& pre_retired,
                   DelayedResult result, std::span<std::uint32_t> dst) {
  pending.push_back(std::move(result));
  if (std::exchange(pre_retired, false)) {
    CHECK_EQ(pending.size(), 1U);
    return 0;
  }
  CHECK_GT(pending.size(), 1U);
  auto retiring = std::move(pending.front());
  pending.pop_front();
  return std::move(retiring).CopyInto(dst);
}

absl::Status ValidateContinuationStates(
    std::span<const ContinuationState> states,
    std::span<const BatchInstruction> batch, std::string_view error_prefix) {
  const auto continue_count = static_cast<std::size_t>(
      std::ranges::count_if(batch, [](const BatchInstruction& row) {
        return std::holds_alternative<ContinueRow>(row);
      }));
  if (states.size() != continue_count) {
    return absl::InvalidArgumentError(
        absl::StrCat(error_prefix, "continuation state count mismatch"));
  }
  for (std::size_t state_index = 0; state_index < states.size();
       ++state_index) {
    const ContinuationState& state = states[state_index];
    const bool duplicate_row = std::any_of(
        states.begin(),
        states.begin() + static_cast<std::ptrdiff_t>(state_index),
        [&state](const ContinuationState& previous) {
          return previous.submitted_batch_row == state.submitted_batch_row;
        });
    if (state.submitted_batch_row >= batch.size() || duplicate_row) {
      return absl::InvalidArgumentError(
          absl::StrCat(error_prefix, "invalid continuation state row"));
    }
    const auto* row =
        std::get_if<ContinueRow>(&batch[state.submitted_batch_row]);
    if (row == nullptr || row->position != state.position) {
      return absl::InvalidArgumentError(
          absl::StrCat(error_prefix, "misaligned continuation state"));
    }
  }
  return absl::OkStatus();
}

}  // namespace openinfer::engine::testing::internal
