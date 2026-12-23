#ifndef OPENINFER_SCHEDULER_BATCHER_H_
#define OPENINFER_SCHEDULER_BATCHER_H_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/base/chacha_rng.h"
#include "openinfer/base/rust_rand.h"
#include "openinfer/base/token_stream.h"
#include "openinfer/disagg/kv_transfer.h"
#include "openinfer/disagg/layout.h"
#include "openinfer/disagg/protocol.h"
#include "openinfer/engine/batch_instruction.h"
#include "openinfer/engine/kv_cache_arena.h"
#include "openinfer/engine/kv_page_manager.h"
#include "openinfer/engine/model_executor.h"
#include "openinfer/engine/tokens_per_page.h"
#include "openinfer/scheduler/command_queue.h"
#include "openinfer/scheduler/diagnostics.h"
#include "openinfer/scheduler/page_budget.h"
#include "openinfer/scheduler/task.h"
#include "openinfer/scheduler/transfer_manager.h"

namespace openinfer::scheduler {

namespace testing {
struct BatcherAccess;
}

/// \brief The batcher's injected configuration.
///
/// Everything the reference reads from the environment at construction
/// arrives here instead, parsed once by the caller.
struct BatcherOptions {
  /// Keep standalone prefill jobs on separate pipeline microbatches.
  bool separate_prefill_jobs = false;
  /// Enable the KV admission budget.
  bool kv_admission = false;
  /// Enable the periodic `infire_batcher_stats` report.
  bool diagnostics = false;
  /// How long an idle PD destination or export may wait before it
  /// expires. The reference hard-codes 300 seconds.
  std::chrono::milliseconds idle_transfer_timeout{300'000};
};

/// \brief The disaggregated-transfer setup of one batcher.
///
/// Constructing with this enables the PD command surface: prefill
/// admission, decode preparation, destination attachment and transfer
/// completion. The protocol values come from the disagg module; the
/// transport is injected so host tests run a fake and the server runs
/// the transfer engine.
struct DisaggConfig {
  /// The local cache layout used to validate peer destinations.
  disagg::CacheLayout cache_layout;
  /// Rank-local KV allocations shared with the transport.
  std::vector<engine::KvCacheArena> kv_cache_arenas;
  /// The transport planned transfers are submitted to.
  std::unique_ptr<TransferManager> transfer_manager;
  /// Keep completed short FP8 prompts on single-slot direct-attention
  /// batches; the reference derives this from the prefill mode and the
  /// FP8 FA3 env override.
  bool prefer_short_direct = false;
};

namespace internal {

/// The reference's `FP8_FA3_MIN_CONTEXT`: prompts shorter than this stay
/// on single-slot direct-attention prefill batches.
inline constexpr std::size_t kFp8Fa3MinContext = 7'936;

struct PrefillTask;

/// \brief Everything one admitted request carries through the batcher.
///
/// Move-only: the response sender, the KV slot handle and the admission
/// lease each belong to exactly one task. Model-thread only.

struct TaskParams {
  base::TokenStream::Sender response;
  base::ChaCha20Rng rng;
  float temperature = 0.0f;

  std::optional<float> presence_penalty;
  std::optional<float> repetition_penalty;
  std::optional<float> frequency_penalty;

  std::uint32_t top_k = 0;
  float top_p = 1.0f;
  /// Tokens still owed to the client (the last sampled output needs no
  /// continuation).
  std::size_t tokens_left = 0;
  bool ignore_eos = false;

  /// The next sequence position to submit.
  std::uint32_t pos = 0;
  /// The task's cache slot; its capacity reservation is the PD decode
  /// budget.
  engine::KvCacheSlot cache_slot;
  /// Physical pages in logical order; released on drop.
  std::vector<engine::KvCachePage> page_map;
  /// The admission lease; released before the physical pages.
  std::optional<PageReservation> page_reservation;

  /// Every token this task has fed through attention, prompt and
  /// sampled; the penalty history and the replay prompt.
  std::vector<std::uint32_t> processed_tokens;
  /// Remaining rows of a recompute replay, counted down while prefilling
  /// again.
  std::size_t replay_tokens_left = 0;

  /// \brief Reports whether any penalty applies to this task.
  [[nodiscard]] bool UsePenalties() const {
    return presence_penalty.has_value() || repetition_penalty.has_value() ||
           frequency_penalty.has_value();
  }

  /// \brief Builds the executor's continuation side-channel record.
  ///
  /// \param submitted_batch_row The row of the next submission that will
  ///                            carry this task's `ContinueRow`.
  /// \return                    The complete host-owned lineage.
  [[nodiscard]] engine::ContinuationState ContinuationState(
      std::size_t submitted_batch_row) const;

  /// \brief Converts a decode task back into a replay prefill.
  ///
  /// \return The replay task at position zero with an empty page map.
  [[nodiscard]] PrefillTask IntoReplayPrefill() &&;
};

/// \brief A disaggregated prefill tracked until its first sample.
struct PendingKvExport {
  std::string request_id;
  /// Delivers the terminal transfer result.
  ReplySender<disagg::TransferReceipt> completion;
  /// The first sampled token, once its generation retires.
  std::optional<std::uint32_t> first_token;
};

/// \brief A prompt-feeding task.
struct PrefillTask {
  /// Own the admitted vector across chunks. Moving a task between queues
  /// only transfers its buffer. PD may start at a nonzero cache position.
  std::vector<std::uint32_t> prompt;
  std::size_t consumed = 0;
  TaskParams params;
  /// Set for disaggregated prefills awaiting their export.
  std::optional<PendingKvExport> pending_kv_export;

  /// \brief The prompt suffix still to be submitted.
  [[nodiscard]] std::span<const std::uint32_t> RemainingPrompt() const {
    return std::span(prompt).subspan(consumed);
  }

  /// \brief Resets a partially prefilled task for recompute replay.
  void ResetForReplay();

  /// \brief Reports the short-prompt FP8 direct-attention case.
  ///
  /// \return True when this export prefers a single-slot batch below the
  ///         FP8 FA3 minimum context.
  [[nodiscard]] bool ShortDirectExport() const {
    return pending_kv_export.has_value() &&
           static_cast<std::size_t>(params.pos) + RemainingPrompt().size() <
               kFp8Fa3MinContext;
  }
};

/// \brief A decode row's pending sample, tying it to one submission.
struct PendingSample {
  /// The submission generation that owes the token.
  std::uint64_t generation = 0;
  /// The row of that submission's output extent.
  std::uint32_t slot = 0;
};

/// \brief A decoding task.
struct DecodeTask {
  bool eos_reached = false;
  std::optional<PendingSample> pending_sample;
  /// The row the executor associates with this task's continuation.
  std::uint32_t slot = 0;
  TaskParams params;
  std::optional<PendingKvExport> pending_kv_export;
};

/// \brief One pipeline stage's running decode tasks.
struct Pipe {
  std::vector<DecodeTask> decode_tasks;
};

/// \brief One executor submission awaiting retirement.
///
/// `InitialEmpty` records the pipeline slots that exist before the
/// batcher's first submission; `Real` records an actual outer-iteration
/// submission, which may own pending task samples.
struct SubmissionRecord {
  bool real = false;
  std::uint64_t id = 0;
  /// The exclusive sampled extent the submission reported.
  std::size_t sampled = 0;

  /// \brief Returns the recorded sampled extent.
  [[nodiscard]] std::size_t Sampled() const { return sampled; }
};

/// \brief A sampled prefill kept alive through its transfer.
struct ExportedPrefill {
  TaskParams params;
  ReplySender<disagg::TransferReceipt> completion;
  std::uint32_t first_token = 0;
  /// The prefill finished generating with its first token.
  bool finished = false;
  /// A transfer was submitted; the source pages stay pinned until its
  /// terminal result.
  bool transfer_started = false;
  std::chrono::steady_clock::time_point expires_at{};
};

/// \brief An early destination held until its prefill exports.
struct PendingDestination {
  disagg::AttachDestinationRequest destination;
  ReplySender<disagg::TransferReceipt> reply;
  std::chrono::steady_clock::time_point expires_at{};
};

/// \brief Transfer resources and handoff state of a PD batcher.
///
/// The scheduler channels stay on the batcher; this holds only what the
/// transfer protocol needs. Model-thread only.
struct DisaggState {
  /// The transport registering and transferring local KV arenas.
  std::unique_ptr<TransferManager> transfer_manager;
  /// Rank-local KV allocations shared with the transport.
  std::vector<engine::KvCacheArena> kv_cache_arenas;
  /// The local KV format used to validate peer destinations.
  disagg::CacheLayout cache_layout;
  /// Keep completed short FP8 prompts on direct-attention batches.
  bool prefer_short_direct = false;
  /// Completed prefills retaining source pages until transfer settles.
  std::unordered_map<std::string, ExportedPrefill> exported_prefills;
  /// Destinations waiting for their prefill export to finish.
  std::unordered_map<std::string, PendingDestination> pending_destinations;
  /// Decodes retaining reserved pages until the transfer receipt
  /// arrives.
  std::unordered_map<std::string, TaskParams> decode_sessions;
};

/// \brief Prefill transfers its sampled token, not RNG state; decode
/// resumes at the word position after the prompt's draws.
///
/// \param seed         The request's seed.
/// \param prompt_tokens The prompt length that consumed one draw each.
/// \return              The generator positioned past those draws.
[[nodiscard]] inline base::ChaCha20Rng RngAfterPrefill(
    std::uint64_t seed, std::size_t prompt_tokens) {
  base::ChaCha20Rng rng = base::ChaCha20Rng::SeedFromU64(seed);
  rng.SetWordPos(prompt_tokens);
  return rng;
}

}  // namespace internal

/// \brief The continuous-batching scheduler.
///
/// Ports the reference's `Batcher` with identical batch construction:
/// decode-first scheduling, whole-page prefill chunks with headroom,
/// recompute eviction, delayed retirement with PP1 pre-retirement, the
/// explicit continuation side channel, the optional KV admission
/// budget, and the disaggregated prefill/decode handoff state machine.
///
/// Standalone and PD behaviour compile unconditionally; the difference
/// is configuration: a `DisaggConfig` enables the PD command surface
/// and a control channel enables idle control handling.
///
/// Ownership: the batcher owns the executor. The executor is declared
/// before every task store so the destructor releases tasks — and their
/// KV page and slot handles, PD exports and admission leases — before
/// the executor itself, preserving the reference's drop order.
///
/// Thread safety: model thread only; the admission and control queues
/// are the only cross-thread surface.
class Batcher {
 public:
  /// \brief Creates a standalone batcher.
  ///
  /// \param executor The model backend; must report a positive pipeline
  ///                 depth.
  /// \param options  The injected configuration.
  Batcher(std::unique_ptr<engine::ModelExecutor> executor,
          BatcherOptions options);

  /// \brief Creates a PD batcher.
  ///
  /// \param executor The model backend.
  /// \param options  The injected configuration.
  /// \param disagg   The transfer setup; enables the PD command surface.
  Batcher(std::unique_ptr<engine::ModelExecutor> executor,
          BatcherOptions options, std::optional<DisaggConfig> disagg);

  Batcher(const Batcher&) = delete;
  Batcher& operator=(const Batcher&) = delete;
  Batcher(Batcher&&) = delete;
  Batcher& operator=(Batcher&&) = delete;
  ~Batcher() = default;

  /// \brief Attaches the PD control channel.
  ///
  /// The admission queue of every `Forward` call must share its
  /// wake-up event with this queue; `Forward` checks.
  ///
  /// \param control The queue controls arrive on.
  /// \return        This batcher.
  Batcher& WithControlChannel(CommandQueue& control) & {
    control_ = &control;
    return *this;
  }

  /// \brief Runs one scheduling step.
  ///
  /// Retires one delayed submission, drains controls, builds the next
  /// batch (decode rows first, then whole-page prefill chunks under the
  /// headroom rule), submits it and retires the delayed result.
  ///
  /// \param admission The admission queue.
  /// \return          OK, or the retirement/executor failure. A closed
  ///                  and drained admission queue fails with
  ///                  `FailedPrecondition`.
  absl::Status Forward(CommandQueue& admission);

 private:
  friend struct testing::BatcherAccess;

  // One waiting admission or control observed while idle.
  struct IdleWakeup {
    enum class Kind {
      kControl,
      kAdmission,
      kCleanupTick,
    };
    Kind kind = Kind::kCleanupTick;
    std::optional<BatcherCommand> command;
  };

  // Blocks for a control, an admission or the one-second cleanup tick.
  // Control wins when both are ready: the reference's select is random
  // among ready branches, and the deterministic order satisfies the
  // same tests. Closed queues surface as status errors.
  absl::StatusOr<IdleWakeup> WaitForIdleWakeup(CommandQueue& admission,
                                               bool backlog_full);

  // Reports whether any PD surface is configured; the reference gates
  // admission deferral on the disagg-pd feature, whose runtime
  // equivalents are a transfer setup or a control channel.
  [[nodiscard]] bool PdEnabled() const {
    return disagg_.has_value() || control_ != nullptr;
  }

  [[nodiscard]] bool IsEmpty() const;

  // Accepts one task from the admission queue (and, while idle, the
  // control channel), validating it and reserving its admission lease.
  absl::StatusOr<std::optional<internal::PrefillTask>> AcceptTask(
      CommandQueue& admission);

  // Evicts by recompute: resets the newest started prefill, or the
  // newest decode task without a pending sample, to a replay prefill.
  void SwapOneTask();

  // Appends up to `max_tokens` prompt rows in whole-page chunks; the
  // final prompt token samples and moves the task to decode.
  absl::StatusOr<std::optional<internal::PrefillTask>> AppendPrefillTokens(
      internal::PrefillTask task, std::size_t current_batch,
      std::size_t max_tokens, std::uint64_t generation);

  // The exclusive extent of the last sampled row of a batch.
  [[nodiscard]] static std::size_t SampledOutputLen(
      std::span<const engine::BatchInstruction> batch);

  absl::StatusOr<std::uint64_t> NextGenerationId();
  internal::SubmissionRecord PopRetiringSubmission();
  absl::Status ValidateRetiringExtent(std::size_t expected,
                                      std::size_t sampled);
  absl::Status RetireSubmission(internal::SubmissionRecord retiring,
                                std::size_t sampled);

  void HandleControl(BatcherCommand command);
  void DrainControl();

  // --- Disaggregated handoff, ported from the reference's kv_transfer
  // module. Error messages match the reference exactly. ---

  absl::StatusOr<std::optional<internal::PrefillTask>> AdmitPrefill(
      const std::string& request_id, InferenceTask task,
      ReplySender<disagg::TransferReceipt> reply,
      engine::KvCacheSlot cache_slot, std::size_t max_ctx_size);

  [[nodiscard]] bool ContainsPrefillRequest(
      const std::string& request_id) const;

  absl::StatusOr<disagg::Destination> PrepareDecode(
      const std::string& request_id, InferenceTask task,
      engine::KvCacheSlot cache_slot);

  void AttachPrefillDestination(const std::string& request_id,
                                disagg::AttachDestinationRequest destination,
                                ReplySender<disagg::TransferReceipt> reply);

  void FinishKvTransfer(const std::string& request_id,
                        absl::StatusOr<disagg::TransferReceipt> result);

  void CollectAbandonedPrefills();

  void StartAttachedTransfer(
      const std::string& request_id,
      const disagg::AttachDestinationRequest& destination,
      ReplySender<disagg::TransferReceipt> reply);

  absl::Status StartKvTransfer(
      const std::string& request_id,
      const disagg::AttachDestinationRequest& destination,
      ReplySender<disagg::TransferReceipt> reply);

  absl::Status StartDecode(const std::string& request_id,
                           const disagg::TransferReceipt& receipt);

  absl::Status InstallDecodeCache(const internal::TaskParams& params);

  void CommitFirstToken(internal::TaskParams params, std::uint32_t first_token,
                        bool prefill_finished);

  void CollectExportedPrefills();

  void ReportDiagnostics(bool force);

  // The executor precedes every task store: destroyed last, after the
  // tasks below released their KV handles, leases and reply channels.
  std::unique_ptr<engine::ModelExecutor> executor_;

  std::size_t total_ = 0;
  std::optional<BatcherDiagnostics> diagnostics_;
  std::optional<InferenceTask> deferred_task_;
  std::optional<PageBudget> page_budget_;
  bool separate_prefill_jobs_ = false;
  std::size_t forward_iter_ = 0;
  std::uint64_t next_generation_ = 0;
  std::deque<internal::SubmissionRecord> generation_queue_;
  std::vector<std::uint32_t> out_toks_;
  bool supports_explicit_continuation_state_ = false;
  std::vector<engine::ContinuationState> continuation_states_;
  std::vector<engine::BatchInstruction> batch_;
  CommandQueue* control_ = nullptr;
  // Retained admissions that cannot claim a cache slot yet; at most one
  // channel capacity, so senders keep their backpressure.
  std::deque<BatcherCommand> deferred_admissions_;
  std::deque<internal::PrefillTask> prefill_tasks_;
  std::vector<internal::Pipe> pipe_;
  // Declared last: destroyed first, releasing transfer state (and its
  // task parameters) before the task stores above and the executor.
  std::optional<internal::DisaggState> disagg_;
  std::chrono::milliseconds idle_transfer_timeout_{300'000};
};

}  // namespace openinfer::scheduler

#endif  // OPENINFER_SCHEDULER_BATCHER_H_
