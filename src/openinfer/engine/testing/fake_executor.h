#ifndef OPENINFER_ENGINE_TESTING_FAKE_EXECUTOR_H_
#define OPENINFER_ENGINE_TESTING_FAKE_EXECUTOR_H_

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "absl/status/statusor.h"
#include "openinfer/engine/batch_instruction.h"
#include "openinfer/engine/kv_page_manager.h"
#include "openinfer/engine/model_executor.h"
#include "openinfer/engine/testing/executor_internals.h"
#include "openinfer/engine/testing/fake_cache.h"
#include "openinfer/engine/tokens_per_page.h"

namespace openinfer::engine::testing {

/// \brief Configuration of a `FakeExecutor`.
struct FakeExecutorOptions {
  /// Delayed-retirement depth of the fake pipeline.
  std::size_t pipeline_depth = 1;
  /// Cache slots and pages of the fake page manager.
  std::size_t max_slots = 16;
  std::size_t page_cnt = 1024;
  /// First token id the fake samples; a slot's n-th sample is
  /// `first_token + n`.
  std::uint32_t first_token = 100;
  /// The single token `IsEos` accepts.
  std::uint32_t eos_token = 2;
  /// Samples per slot before the fake emits `eos_token`; zero never ends.
  std::size_t tokens_per_slot = 16;
  std::size_t max_batch_tokens = kTokensPerPage;
  std::size_t max_task_tokens = 1024 * kTokensPerPage;
  std::shared_ptr<FakeCache> cache = nullptr;
};

/// \brief A deterministic executor for HTTP and integration tests.
///
/// Implements the full `ModelExecutor` contract: a depth-sized
/// delayed-result FIFO, PP1 pre-retirement and fail-closed continuation
/// side-channel validation. Sampled tokens are a function of the slot and
/// its sample count only — the n-th sample of a slot is
/// `options.first_token + n`, replaced by `options.eos_token` once
/// `options.tokens_per_slot` samples were drawn (zero disables the limit)
/// — so identical submissions produce identical streams. Not thread-safe.
class FakeExecutor final : public ModelExecutor {
 public:
  /// \brief Creates a fake with the default configuration.
  ///
  /// \param options The configuration.
  explicit FakeExecutor(FakeExecutorOptions options = {});

  bool SupportsExplicitContinuationState() const override {
    return supports_explicit_continuation_state_;
  }

  absl::Status SetContinuationState(
      std::span<const ContinuationState> states) override;

  absl::StatusOr<std::optional<std::size_t>> RetirePendingResult(
      std::span<std::uint32_t> dst) override;

  absl::StatusOr<std::size_t> Forward(
      std::span<const BatchInstruction> new_batch,
      std::span<std::uint32_t> prev_result) override;

  bool IsEos(std::uint32_t token) const override {
    return token == options_.eos_token;
  }

  std::size_t MaxTaskPages() const override {
    return (MaxTaskTokens() - 1) / kTokensPerPage + 1;
  }
  std::size_t MaxTaskTokens() const override {
    return options_.max_task_tokens;
  }
  std::size_t MaxBatchSize() const override {
    return options_.max_batch_tokens;
  }
  std::size_t PipelineDepth() const override { return options_.pipeline_depth; }

  std::optional<KvCacheSlot> ReserveSlot() override {
    auto slot = pages_.ReserveSlot();
    if (slot && slot->slot() < samples_per_slot_.size()) {
      samples_per_slot_[slot->slot()] = 0;
    }
    return slot;
  }

  std::optional<KvCachePage> ReservePage(std::size_t /*position*/) override {
    return pages_.ReservePageWithAlignment(1);
  }

  std::size_t PagesRequired(std::size_t /*position*/,
                            std::size_t remaining_prompt_len) const override {
    return (remaining_prompt_len + kTokensPerPage - 1) / kTokensPerPage;
  }

  std::size_t AvailablePages() const override {
    return pages_.PagesAvailable();
  }
  std::size_t TotalPages() const override { return pages_.TotalPages(); }

  absl::StatusOr<std::vector<KvCacheArena>> CacheArenas() const override;
  absl::Status SynchronizeCacheWrites() const override;
  absl::Status ValidateCacheImportVisibility() const override;
  absl::Status InstallCacheState(std::uint16_t slot,
                                 std::span<const std::size_t> pages,
                                 bool state) override;
  const FakeExecutorOptions& options() const { return options_; }

 private:
  // The n-th sample of a cache slot, honouring the per-slot limit.
  std::uint32_t SampleToken(std::uint16_t cache_slot);

  FakeExecutorOptions options_;
  KvPageManager pages_;
  std::deque<internal::DelayedResult> pending_results_;
  std::vector<std::size_t> samples_per_slot_;
  // PP1 continuations refer to the preceding submission's sampled rows.
  std::vector<std::optional<std::uint16_t>> previous_slots_;
  bool supports_explicit_continuation_state_;
  bool pp1_pre_retired_ = false;
  std::optional<std::vector<ContinuationState>> pending_continuation_states_;
};

}  // namespace openinfer::engine::testing

#endif  // OPENINFER_ENGINE_TESTING_FAKE_EXECUTOR_H_
