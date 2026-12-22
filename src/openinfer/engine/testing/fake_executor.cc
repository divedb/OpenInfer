#include "openinfer/engine/testing/fake_executor.h"

#include <algorithm>
#include <utility>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "openinfer/base/status_macros.h"

namespace openinfer::engine::testing {

namespace {
using SlotMap = std::vector<std::optional<std::uint16_t>>;

absl::StatusOr<SlotMap> ResolveSlots(
    std::span<const BatchInstruction> batch, const SlotMap& previous,
    std::span<const ContinuationState> states) {
  SlotMap slots(batch.size());
  for (const auto& state : states) {
    slots[state.submitted_batch_row] = state.cache_slot;
  }
  for (std::size_t row = 0; row < batch.size(); ++row) {
    if (const auto* token = std::get_if<TokenRow>(&batch[row])) {
      if (!token->prefill) {
        slots[row] = token->cache_slot;
      }
    } else if (!slots[row]) {
      const auto prior = std::get<ContinueRow>(batch[row]).slot;
      if (prior >= previous.size() || !previous[prior]) {
        return absl::InvalidArgumentError(
            "fake continuation has no prior sample");
      }
      slots[row] = previous[prior];
    }
  }
  return slots;
}
}  // namespace

FakeExecutor::FakeExecutor(FakeExecutorOptions options)
    : options_(options),
      pages_(options.max_slots, options.page_cnt),
      supports_explicit_continuation_state_(options.pipeline_depth > 1) {
  CHECK_GT(options.pipeline_depth, 0U);
  pending_results_.assign(options.pipeline_depth, internal::DelayedResult{});
}

absl::Status FakeExecutor::SetContinuationState(
    std::span<const ContinuationState> states) {
  if (pending_continuation_states_.has_value()) {
    return absl::InvalidArgumentError("stale fake continuation state");
  }
  pending_continuation_states_ =
      std::vector<ContinuationState>(states.begin(), states.end());
  return absl::OkStatus();
}

absl::StatusOr<std::optional<std::size_t>> FakeExecutor::RetirePendingResult(
    std::span<std::uint32_t> dst) {
  if (options_.pipeline_depth != 1) {
    return std::optional<std::size_t>(std::nullopt);
  }
  CHECK(!pp1_pre_retired_);
  CHECK_EQ(pending_results_.size(), 1U);

  internal::DelayedResult retiring = std::move(pending_results_.front());
  pending_results_.pop_front();
  const std::size_t sampled = std::move(retiring).CopyInto(dst);
  pp1_pre_retired_ = true;
  return std::optional<std::size_t>(sampled);
}

std::uint32_t FakeExecutor::SampleToken(std::uint16_t cache_slot) {
  if (samples_per_slot_.size() <= cache_slot) {
    samples_per_slot_.resize(cache_slot + 1, 0);
  }
  const std::size_t drawn = samples_per_slot_[cache_slot]++;
  if (options_.tokens_per_slot != 0 && drawn + 1 >= options_.tokens_per_slot) {
    return options_.eos_token;
  }
  return options_.first_token + static_cast<std::uint32_t>(drawn);
}

absl::StatusOr<std::size_t> FakeExecutor::Forward(
    std::span<const BatchInstruction> new_batch,
    std::span<std::uint32_t> prev_result) {
  const auto continuation_states =
      std::exchange(pending_continuation_states_, std::nullopt);
  std::span<const ContinuationState> states;
  if (supports_explicit_continuation_state_) {
    if (!continuation_states) {
      return absl::InvalidArgumentError(
          "fake missing continuation side channel");
    }
    states = *continuation_states;
    OPENINFER_RETURN_IF_ERROR(internal::ValidateContinuationStates(
        *continuation_states, new_batch, "fake "));
  }

  OPENINFER_ASSIGN_OR_RETURN(auto slots,
                             ResolveSlots(new_batch, previous_slots_, states));
  internal::DelayedResult result;
  for (std::size_t row = 0; row < slots.size(); ++row) {
    const auto& slot = slots[row];
    if (slot) {
      result.outputs.resize(row + 1);
      result.outputs[row] = SampleToken(*slot);
    }
  }
  previous_slots_ = std::move(slots);
  return internal::Submit(pending_results_, pp1_pre_retired_, std::move(result),
                          prev_result);
}

absl::StatusOr<std::vector<KvCacheArena>> FakeExecutor::CacheArenas() const {
  if (!options_.cache) {
    return ModelExecutor::CacheArenas();
  }
  return options_.cache->arenas;
}

absl::Status FakeExecutor::SynchronizeCacheWrites() const {
  if (!options_.cache) {
    return ModelExecutor::SynchronizeCacheWrites();
  }
  // A fake prefill always samples exactly once before export.
  std::ranges::fill(options_.cache->bytes, 1);
  return absl::OkStatus();
}

absl::Status FakeExecutor::ValidateCacheImportVisibility() const {
  if (!options_.cache) {
    return ModelExecutor::ValidateCacheImportVisibility();
  }
  return absl::OkStatus();
}

absl::Status FakeExecutor::InstallCacheState(std::uint16_t slot,
                                             std::span<const std::size_t> pages,
                                             bool state) {
  if (!options_.cache || slot >= options_.cache->slots || pages.empty()) {
    return absl::InvalidArgumentError("missing fake reservation");
  }
  for (const auto& rank : options_.cache->arenas) {
    if (rank.page_bytes) {
      for (auto page : pages) {
        auto address = rank.PageAddress(page);
        if (!address || options_.cache->bytes[*address] != 1) {
          return absl::DataLossError("missing fake KV page");
        }
      }
    }
    if (state && rank.state_length) {
      const auto stride = rank.state_length / options_.cache->slots;
      auto address = rank.StateAddress(slot, stride);
      if (!address || options_.cache->bytes[*address] != 1 ||
          options_.cache->bytes[*address + stride - 1] != 1) {
        return absl::DataLossError("missing fake hybrid state");
      }
    }
  }
  if (samples_per_slot_.size() <= slot) {
    samples_per_slot_.resize(slot + 1);
  }
  samples_per_slot_[slot] = 1;
  return absl::OkStatus();
}

}  // namespace openinfer::engine::testing
