#ifndef OPENINFER_ENGINE_MODEL_EXECUTOR_H_
#define OPENINFER_ENGINE_MODEL_EXECUTOR_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/engine/batch_instruction.h"
#include "openinfer/engine/kv_cache_arena.h"
#include "openinfer/engine/kv_page_manager.h"

namespace openinfer::engine {

/// \brief The contract between the scheduler and one model backend.
///
/// The engine boundary: everything the batcher may call, with the
/// reference's semantics and corrected names. `Forward` drives the
/// pipeline, submits a batch and returns the sampled extent of the
/// submission retiring now. Slot and page reservations are RAII handles
/// of the executor's own page manager.
///
/// The disaggregated-transfer hooks (`CacheArenas`,
/// `SynchronizeCacheWrites`, `ValidateCacheImportVisibility`,
/// `InstallCachePages`) are always compiled in; an executor that does not
/// support the protocol returns their default errors.
///
/// Implementations are thread-compatible and owned by the model thread:
/// all calls arrive from one thread, concurrent `const` calls are safe.
class ModelExecutor {
 public:
  virtual ~ModelExecutor() = default;

  ModelExecutor(const ModelExecutor&) = delete;
  ModelExecutor& operator=(const ModelExecutor&) = delete;
  ModelExecutor(ModelExecutor&&) = delete;
  ModelExecutor& operator=(ModelExecutor&&) = delete;

  /// \brief Reports whether the executor requires complete host-owned
  /// state for every `ContinueRow` of its submissions.
  ///
  /// The default is false for source and behavior compatibility with
  /// third-party executors. A capable direct caller must call
  /// `SetContinuationState` immediately before each public `Forward`
  /// submission, including with an empty span for empty or token-only
  /// submissions.
  [[nodiscard]] virtual bool SupportsExplicitContinuationState() const {
    return false;
  }

  /// \brief Copies complete host-owned continuation state for the next
  /// public `Forward` call.
  ///
  /// Implementations that do not advertise support may ignore it.
  /// Supporting implementations must consume it exactly once and fail
  /// closed on stale, missing, duplicate or misaligned state instead of
  /// reconstructing a continuation row from unrelated device state.
  ///
  /// \param states One record per `ContinueRow` of the next submission.
  /// \return       OK, or `InvalidArgument` naming the violation.
  virtual absl::Status SetContinuationState(
      std::span<const ContinuationState> /*states*/) {
    return absl::OkStatus();
  }

  /// \brief Retires the oldest pending public submission before the
  /// caller constructs its next batch, without submitting a replacement.
  ///
  /// Defined only for `PipelineDepth() == 1`, where that result is the
  /// executor's sole pending slot; callers must not invoke it at larger
  /// depths and implementations return `std::nullopt` there. The default
  /// is the backward-compatible opt-out; supporting implementations use
  /// it as direct retirement of their sole pending slot.
  ///
  /// A returned extent means exactly one caller-visible retirement was
  /// synchronized and copied into `dst` and removed from the executor's
  /// public result FIFO; the extent has the same exclusive sampled-slot
  /// semantics as `Forward`. The next `Forward` must not return that
  /// retirement again; when this hook consumed the only delayed slot,
  /// that call submits normally and returns zero for the now-absent prior
  /// output. The hook must not consume submission-scoped hints such as a
  /// pending MoE profile. `std::nullopt` means the implementation does
  /// not support direct retirement in its current configuration; it must
  /// leave executor state and `dst` unchanged so the caller retains the
  /// normal `Forward` delayed-retirement cadence. Implementations that
  /// support the hook but hold no pending retirement return an error.
  ///
  /// \param dst Destination for the retiring sampled tokens.
  /// \return    The exclusive sampled extent, `std::nullopt` for the
  ///             opt-out, or `FailedPrecondition` without a pending
  ///             retirement.
  virtual absl::StatusOr<std::optional<std::size_t>> RetirePendingResult(
      std::span<std::uint32_t> /*dst*/) {
    return std::optional<std::size_t>(std::nullopt);
  }

  /// \brief Forwards the inference pipe, submits a new batch and reads
  /// the results of the retiring previous submission.
  ///
  /// \param new_batch    The submission; may be empty.
  /// \param prev_result  Destination for the retiring submission's sampled
  ///                     tokens, overwritten below the returned extent.
  /// \return             The exclusive output-slot extent populated by the
  ///                     retiring submission (zero when it sampled no
  ///                     rows); sampled rows may be sparse below that
  ///                     extent. The result is delayed by
  ///                     `PipelineDepth()` public submissions, including
  ///                     initial and empty ones: callers associate output
  ///                     slots with the retiring submission, not the newly
  ///                     submitted work.
  virtual absl::StatusOr<std::size_t> Forward(
      std::span<const BatchInstruction> new_batch,
      std::span<std::uint32_t> prev_result) = 0;

  /// \brief Tells whether a token ends generation.
  ///
  /// \param token A sampled token id.
  /// \return      True when generation must stop.
  [[nodiscard]] virtual bool IsEos(std::uint32_t token) const = 0;

  /// \brief Returns the page budget of one task.
  [[nodiscard]] virtual std::size_t MaxTaskPages() const = 0;

  /// \brief Returns the token budget of one task.
  [[nodiscard]] virtual std::size_t MaxTaskTokens() const = 0;

  /// \brief Returns the largest accepted submission.
  [[nodiscard]] virtual std::size_t MaxBatchSize() const = 0;

  /// \brief Returns the submission delay of results, at least one.
  [[nodiscard]] virtual std::size_t PipelineDepth() const = 0;

  /// \brief Reserves a KV cache slot.
  ///
  /// \return The RAII slot handle, or nullopt when the executor is full.
  virtual std::optional<KvCacheSlot> ReserveSlot() = 0;

  /// \brief Reserves a KV cache page for a sequence position.
  ///
  /// \param position The sequence position the page will hold.
  /// \return         The RAII page handle, or nullopt when no page fits.
  virtual std::optional<KvCachePage> ReservePage(std::size_t position) = 0;

  /// \brief Returns the pages a prompt tail needs.
  ///
  /// \param position            The position the tail starts at.
  /// \param remaining_prompt_len The number of tokens still to submit.
  /// \return                    The page count to reserve.
  [[nodiscard]] virtual std::size_t PagesRequired(
      std::size_t position, std::size_t remaining_prompt_len) const = 0;

  /// \brief Returns the number of unreserved pages.
  [[nodiscard]] virtual std::size_t AvailablePages() const = 0;

  /// \brief Returns the executor's total page count.
  [[nodiscard]] virtual std::size_t TotalPages() const = 0;

  /// \brief Exposes GPU KV cache arenas for direct transfer.
  ///
  /// \return The arenas ordered by rank, or `InvalidArgument` when the
  ///         executor does not expose disaggregated KV cache arenas.
  [[nodiscard]] virtual absl::StatusOr<std::vector<KvCacheArena>> CacheArenas()
      const {
    return absl::InvalidArgumentError(
        "executor does not expose disaggregated KV cache arenas");
  }

  /// \brief Completes cache writes before exported pages are read.
  ///
  /// \return OK, or `InvalidArgument` when the executor does not support
  ///         disaggregated KV cache export.
  virtual absl::Status SynchronizeCacheWrites() const {
    return absl::InvalidArgumentError(
        "executor does not support disaggregated KV cache export");
  }

  /// \brief Requires native owner-context ordering for imported writes.
  ///
  /// \return OK, or `InvalidArgument` when the executor does not support
  ///         imported GPUDirect cache visibility.
  [[nodiscard]] virtual absl::Status ValidateCacheImportVisibility() const {
    return absl::InvalidArgumentError(
        "executor does not support imported GPUDirect cache visibility");
  }

  /// Publishes a slot and its complete state atomically after the import
  /// fence. A backend with only page support must reject state imports.
  virtual absl::Status InstallCacheState(std::uint16_t slot,
                                         std::span<const std::size_t> pages,
                                         bool has_sequence_state) {
    if (has_sequence_state) {
      return absl::FailedPreconditionError("sequence state import unsupported");
    }
    return InstallCachePages(slot, pages);
  }

  /// \brief Installs imported physical cache pages for a decode slot.
  ///
  /// \param slot  The destination cache slot.
  /// \param pages The physical pages in logical order.
  /// \return      OK, or `InvalidArgument` when the executor does not
  ///              support imported KV cache pages.
  virtual absl::Status InstallCachePages(
      std::uint16_t /*slot*/, std::span<const std::size_t> /*pages*/) {
    return absl::InvalidArgumentError(
        "executor does not support imported KV cache pages");
  }

 protected:
  ModelExecutor() = default;
};

}  // namespace openinfer::engine

#endif  // OPENINFER_ENGINE_MODEL_EXECUTOR_H_
