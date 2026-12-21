#ifndef OPENINFER_ENGINE_TESTING_MOCK_EXECUTOR_H_
#define OPENINFER_ENGINE_TESTING_MOCK_EXECUTOR_H_

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "openinfer/engine/batch_instruction.h"
#include "openinfer/engine/kv_page_manager.h"
#include "openinfer/engine/model_executor.h"
#include "openinfer/engine/testing/executor_internals.h"
#include "openinfer/engine/tokens_per_page.h"

namespace openinfer::engine::testing {

/// \brief Recorded observations of one `MockExecutor`.
///
/// Copyable; every copy shares the recording of the executor it was
/// created with. Not thread-safe.
struct MockTrace {
  /// Cache slot of every `TokenRow`, one entry per submission.
  std::shared_ptr<std::vector<std::vector<std::uint16_t>>> batches =
      std::make_shared<std::vector<std::vector<std::uint16_t>>>();
  /// Row count of every submission, empty ones included.
  std::shared_ptr<std::vector<std::size_t>> submission_sizes =
      std::make_shared<std::vector<std::size_t>>();
  /// The continuation side channel of every submission.
  std::shared_ptr<std::vector<std::vector<ContinuationState>>>
      continuation_states =
          std::make_shared<std::vector<std::vector<ContinuationState>>>();
  /// `(row, position, cache_page)` of every `ContinueRow`, per submission.
  std::shared_ptr<std::vector<std::vector<
      std::tuple<std::size_t, std::uint32_t, std::optional<std::size_t>>>>>
      continuation_rows = std::make_shared<std::vector<std::vector<std::tuple<
          std::size_t, std::uint32_t, std::optional<std::size_t>>>>>();
  /// `(row, token)` of every row sampled by a submission.
  std::shared_ptr<
      std::vector<std::vector<std::pair<std::size_t, std::uint32_t>>>>
      submitted_samples = std::make_shared<
          std::vector<std::vector<std::pair<std::size_t, std::uint32_t>>>>();
  /// Calls of `RetirePendingResult`, opt-outs included.
  std::shared_ptr<std::size_t> retirement_hook_calls =
      std::make_shared<std::size_t>(0);
  /// Retirements served by `RetirePendingResult`.
  std::shared_ptr<std::size_t> direct_retirements =
      std::make_shared<std::size_t>(0);
  /// Calls of `SynchronizeCacheWrites`.
  std::shared_ptr<std::size_t> cache_fences = std::make_shared<std::size_t>(0);
  /// Makes `SynchronizeCacheWrites` fail when set.
  std::shared_ptr<bool> fail_cache_fence = std::make_shared<bool>(false);
};

/// \brief A contract-accurate executor double.
///
/// Every public submission enters a depth-sized FIFO and `Forward` returns
/// only the result retiring from the FIFO's front. Generated tokens encode
/// both submission generation and sampled row, making request and
/// generation leakage directly observable. Not thread-safe.
class MockExecutor final : public ModelExecutor {
 public:
  /// \brief Creates a mock with pre-retirement support for depth one.
  ///
  /// \param pipeline_depth   The delayed-retirement depth; must not be zero.
  /// \param fixed_sample_token When set, every sampled row returns it and
  ///                        it alone counts as EOS.
  /// \return The mock and its trace.
  static std::pair<std::unique_ptr<MockExecutor>, MockTrace> Create(
      std::size_t pipeline_depth,
      std::optional<std::uint32_t> fixed_sample_token = std::nullopt);

  /// \brief Creates a mock with explicit pre-retirement support.
  ///
  /// \param pipeline_depth         The delayed-retirement depth; must not
  ///                               be zero.
  /// \param fixed_sample_token     As for `Create`.
  /// \param pre_retirement_supported Must be false unless the depth is one.
  /// \return The mock and its trace.
  static std::pair<std::unique_ptr<MockExecutor>, MockTrace>
  CreateWithPreRetirement(std::size_t pipeline_depth,
                          std::optional<std::uint32_t> fixed_sample_token,
                          bool pre_retirement_supported);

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

  bool IsEos(std::uint32_t token) const override;

  std::size_t MaxTaskPages() const override { return 1024; }
  std::size_t MaxTaskTokens() const override { return 1024 * kTokensPerPage; }
  std::size_t MaxBatchSize() const override { return max_batch_size_; }
  std::size_t PipelineDepth() const override { return pipeline_depth_; }

  std::optional<KvCacheSlot> ReserveSlot() override {
    return pages_.ReserveSlot();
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

  absl::Status SynchronizeCacheWrites() const override;

  /// \brief Replaces the page manager.
  ///
  /// Test hook: the batcher tests shrink the pool to force page
  /// pressure while keeping the executor's other settings.
  ///
  /// \param pages The replacement manager.
  void SetPages(engine::KvPageManager pages) { pages_ = std::move(pages); }

  /// Sets the row budget before constructing the batcher.
  void SetMaxBatchSize(std::size_t rows) { max_batch_size_ = rows; }

  /// \brief Overrides explicit continuation-state support.
  ///
  /// Test hook: the batcher tests enable the side channel on PP1.
  ///
  /// \param supported The new setting.
  void SetSupportsExplicitContinuationState(bool supported) {
    supports_explicit_continuation_state_ = supported;
  }

  /// Enable host transfer tests with synthetic rank-local addresses.
  void SetCacheArenas(std::vector<KvCacheArena> arenas) {
    arenas_ = std::move(arenas);
  }
  absl::StatusOr<std::vector<KvCacheArena>> CacheArenas() const override {
    if (arenas_.empty()) {
      return ModelExecutor::CacheArenas();
    }
    return arenas_;
  }
  absl::Status ValidateCacheImportVisibility() const override {
    if (arenas_.empty()) {
      return ModelExecutor::ValidateCacheImportVisibility();
    }
    return SynchronizeCacheWrites();
  }
  absl::Status InstallCacheState(std::uint16_t slot,
                                 std::span<const std::size_t> pages,
                                 bool has_sequence_state) override {
    if (arenas_.empty()) {
      return absl::FailedPreconditionError("missing arenas");
    }
    installed_slot_ = slot;
    imported_sequence_state_ = has_sequence_state;
    return InstallCachePages(slot, pages);
  }
  [[nodiscard]] std::optional<std::uint16_t> InstalledSlot() const {
    return installed_slot_;
  }
  [[nodiscard]] bool ImportedSequenceState() const {
    return imported_sequence_state_;
  }

  absl::Status InstallCachePages(
      std::uint16_t /*slot*/, std::span<const std::size_t> /*pages*/) override {
    return absl::OkStatus();
  }

 private:
  MockExecutor(MockTrace trace, std::size_t pipeline_depth,
               bool pre_retirement_supported,
               std::optional<std::uint32_t> fixed_sample_token);

  MockTrace trace_;
  std::vector<KvCacheArena> arenas_;
  std::optional<std::uint16_t> installed_slot_;
  bool imported_sequence_state_ = false;
  KvPageManager pages_{16, 1024};
  std::size_t max_batch_size_ = kTokensPerPage;
  std::deque<internal::DelayedResult> pending_results_;
  std::uint32_t generation_ = 0;
  std::size_t pipeline_depth_;
  bool pre_retirement_supported_;
  bool pp1_pre_retired_ = false;
  std::optional<std::uint32_t> fixed_sample_token_;
  bool supports_explicit_continuation_state_;
  std::optional<std::vector<ContinuationState>> pending_continuation_states_;
};

/// \brief The deterministic token of a generation and row.
///
/// \param generation The submission counter.
/// \param slot       The sampled row index.
/// \return           A token encoding both.
[[nodiscard]] constexpr std::uint32_t GeneratedToken(std::uint32_t generation,
                                                     std::size_t slot) {
  return 1'000'000 + generation * 10'000 + static_cast<std::uint32_t>(slot);
}

}  // namespace openinfer::engine::testing

#endif  // OPENINFER_ENGINE_TESTING_MOCK_EXECUTOR_H_
