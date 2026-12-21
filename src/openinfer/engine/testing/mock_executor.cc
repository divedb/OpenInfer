#include "openinfer/engine/testing/mock_executor.h"

#include <algorithm>
#include <utility>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/engine/testing/executor_internals.h"

namespace openinfer::engine::testing {

std::pair<std::unique_ptr<MockExecutor>, MockTrace> MockExecutor::Create(
    std::size_t pipeline_depth,
    std::optional<std::uint32_t> fixed_sample_token) {
  return CreateWithPreRetirement(pipeline_depth, fixed_sample_token,
                                 pipeline_depth == 1);
}

std::pair<std::unique_ptr<MockExecutor>, MockTrace>
MockExecutor::CreateWithPreRetirement(
    std::size_t pipeline_depth, std::optional<std::uint32_t> fixed_sample_token,
    bool pre_retirement_supported) {
  CHECK_GT(pipeline_depth, 0U);
  CHECK(!pre_retirement_supported || pipeline_depth == 1);
  MockTrace trace;
  // Direct new: the constructor stays private, and a member function may
  // still call it.
  std::unique_ptr<MockExecutor> executor(new MockExecutor(
      trace, pipeline_depth, pre_retirement_supported, fixed_sample_token));
  return {std::move(executor), std::move(trace)};
}

MockExecutor::MockExecutor(MockTrace trace, std::size_t pipeline_depth,
                           bool pre_retirement_supported,
                           std::optional<std::uint32_t> fixed_sample_token)
    : trace_(std::move(trace)),
      pipeline_depth_(pipeline_depth),
      pre_retirement_supported_(pre_retirement_supported),
      fixed_sample_token_(fixed_sample_token),
      supports_explicit_continuation_state_(pipeline_depth > 1) {
  pending_results_.assign(pipeline_depth, internal::DelayedResult{});
}

absl::Status MockExecutor::SetContinuationState(
    std::span<const ContinuationState> states) {
  if (pending_continuation_states_.has_value()) {
    return absl::InvalidArgumentError("stale mock continuation state");
  }
  pending_continuation_states_ =
      std::vector<ContinuationState>(states.begin(), states.end());
  return absl::OkStatus();
}

absl::StatusOr<std::optional<std::size_t>> MockExecutor::RetirePendingResult(
    std::span<std::uint32_t> dst) {
  ++*trace_.retirement_hook_calls;
  if (!pre_retirement_supported_) {
    return std::optional<std::size_t>(std::nullopt);
  }
  CHECK_EQ(pipeline_depth_, 1U);
  CHECK(!pp1_pre_retired_);
  CHECK_EQ(pending_results_.size(), 1U);

  internal::DelayedResult retiring = std::move(pending_results_.front());
  pending_results_.pop_front();
  const std::size_t sampled = std::move(retiring).CopyInto(dst);
  pp1_pre_retired_ = true;
  ++*trace_.direct_retirements;
  return std::optional<std::size_t>(sampled);
}

absl::StatusOr<std::size_t> MockExecutor::Forward(
    std::span<const BatchInstruction> new_batch,
    std::span<std::uint32_t> prev_result) {
  const auto continuation_states =
      std::exchange(pending_continuation_states_, std::nullopt);
  if (supports_explicit_continuation_state_) {
    if (!continuation_states) {
      return absl::InvalidArgumentError(
          "mock missing continuation side channel");
    }
    OPENINFER_RETURN_IF_ERROR(internal::ValidateContinuationStates(
        *continuation_states, new_batch, "mock "));
  }
  trace_.continuation_states->push_back(
      continuation_states.value_or(std::vector<ContinuationState>{}));
  {
    std::vector<
        std::tuple<std::size_t, std::uint32_t, std::optional<std::size_t>>>
        rows;
    for (std::size_t row_index = 0; row_index < new_batch.size(); ++row_index) {
      if (const auto* row = std::get_if<ContinueRow>(&new_batch[row_index])) {
        rows.emplace_back(row_index, row->position, row->cache_page);
      }
    }
    trace_.continuation_rows->push_back(std::move(rows));
  }

  trace_.submission_sizes->push_back(new_batch.size());
  {
    std::vector<std::uint16_t> slots;
    for (const BatchInstruction& row : new_batch) {
      if (const auto* token = std::get_if<TokenRow>(&row)) {
        slots.push_back(token->cache_slot);
      }
    }
    trace_.batches->push_back(std::move(slots));
  }

  internal::DelayedResult result;
  std::vector<std::pair<std::size_t, std::uint32_t>> submitted_samples;
  for (std::size_t index = 0; index < new_batch.size(); ++index) {
    const BatchInstruction& row = new_batch[index];
    const auto* token_row = std::get_if<TokenRow>(&row);
    const bool sampled = token_row == nullptr || !token_row->prefill;
    if (sampled) {
      result.outputs.resize(index + 1);
      const std::uint32_t token =
          fixed_sample_token_.value_or(GeneratedToken(generation_, index));
      result.outputs[index] = token;
      submitted_samples.emplace_back(index, token);
    }
  }
  trace_.submitted_samples->push_back(std::move(submitted_samples));
  ++generation_;
  return internal::Submit(pending_results_, pp1_pre_retired_, std::move(result),
                          prev_result);
}

bool MockExecutor::IsEos(std::uint32_t token) const {
  return fixed_sample_token_ == token;
}

absl::Status MockExecutor::SynchronizeCacheWrites() const {
  ++*trace_.cache_fences;
  if (*trace_.fail_cache_fence) {
    return absl::InvalidArgumentError("mock producer fence failed");
  }
  return absl::OkStatus();
}

}  // namespace openinfer::engine::testing
