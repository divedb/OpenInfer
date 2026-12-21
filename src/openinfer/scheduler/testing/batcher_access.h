#ifndef OPENINFER_SCHEDULER_TESTING_BATCHER_ACCESS_H_
#define OPENINFER_SCHEDULER_TESTING_BATCHER_ACCESS_H_

// Test-only access to the batcher's internals, mirroring how the
// reference's in-module tests reach private fields. Never include from
// production code.

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/disagg/kv_transfer.h"
#include "openinfer/disagg/protocol.h"
#include "openinfer/scheduler/batcher.h"
#include "openinfer/scheduler/command_queue.h"
#include "openinfer/scheduler/page_budget.h"
#include "openinfer/scheduler/task.h"

namespace openinfer::scheduler::testing {

struct BatcherAccess {
  // --- Private methods the ported tests drive directly. ---

  static absl::StatusOr<std::optional<internal::PrefillTask>> AcceptTask(
      Batcher& batcher, CommandQueue& admission) {
    return batcher.AcceptTask(admission);
  }

  static absl::Status Forward(Batcher& batcher, CommandQueue& admission) {
    return batcher.Forward(admission);
  }

  static absl::StatusOr<std::optional<internal::PrefillTask>>
  AppendPrefillTokens(Batcher& batcher, internal::PrefillTask task,
                      std::size_t current_batch, std::size_t max_tokens,
                      std::uint64_t generation) {
    return batcher.AppendPrefillTokens(std::move(task), current_batch,
                                       max_tokens, generation);
  }

  static void SwapOneTask(Batcher& batcher) { batcher.SwapOneTask(); }

  static void CollectAbandonedPrefills(Batcher& batcher) {
    batcher.CollectAbandonedPrefills();
  }

  static void CollectExportedPrefills(Batcher& batcher) {
    batcher.CollectExportedPrefills();
  }

  static absl::StatusOr<std::optional<internal::PrefillTask>> AdmitPrefill(
      Batcher& batcher, const std::string& request_id, InferenceTask task,
      ReplySender<disagg::TransferReceipt> reply,
      engine::KvCacheSlot cache_slot, std::size_t max_ctx_size) {
    return batcher.AdmitPrefill(request_id, std::move(task), std::move(reply),
                                std::move(cache_slot), max_ctx_size);
  }

  static absl::StatusOr<disagg::Destination> PrepareDecode(
      Batcher& batcher, const std::string& request_id, InferenceTask task,
      engine::KvCacheSlot cache_slot) {
    return batcher.PrepareDecode(request_id, std::move(task),
                                 std::move(cache_slot));
  }

  static absl::Status StartDecode(Batcher& batcher,
                                  const std::string& request_id,
                                  disagg::TransferReceipt receipt) {
    return batcher.StartDecode(request_id, std::move(receipt));
  }

  static void AttachPrefillDestination(
      Batcher& batcher, const std::string& request_id,
      disagg::AttachDestinationRequest destination,
      ReplySender<disagg::TransferReceipt> reply) {
    batcher.AttachPrefillDestination(request_id, std::move(destination),
                                     std::move(reply));
  }

  static void FinishKvTransfer(Batcher& batcher, const std::string& request_id,
                               absl::StatusOr<disagg::TransferReceipt> result) {
    batcher.FinishKvTransfer(request_id, std::move(result));
  }

  static void DrainControl(Batcher& batcher) { batcher.DrainControl(); }

  static absl::Status RetireSubmission(Batcher& batcher,
                                       internal::SubmissionRecord retiring,
                                       std::size_t sampled) {
    return batcher.RetireSubmission(retiring, sampled);
  }

  // --- Private state the ported assertions inspect. ---

  static std::vector<internal::Pipe>& Pipe(Batcher& batcher) {
    return batcher.pipe_;
  }

  static std::deque<internal::PrefillTask>& PrefillTasks(Batcher& batcher) {
    return batcher.prefill_tasks_;
  }

  static std::vector<engine::BatchInstruction>& Batch(Batcher& batcher) {
    return batcher.batch_;
  }

  static std::vector<engine::ContinuationState>& ContinuationStates(
      Batcher& batcher) {
    return batcher.continuation_states_;
  }

  static std::deque<BatcherCommand>& DeferredAdmissions(Batcher& batcher) {
    return batcher.deferred_admissions_;
  }

  static std::optional<InferenceTask>& DeferredTask(Batcher& batcher) {
    return batcher.deferred_task_;
  }

  static std::optional<PageBudget>& PageBudgetOf(Batcher& batcher) {
    return batcher.page_budget_;
  }

  static std::optional<BatcherDiagnostics>& Diagnostics(Batcher& batcher) {
    return batcher.diagnostics_;
  }

  static std::optional<internal::DisaggState>& Disagg(Batcher& batcher) {
    return batcher.disagg_;
  }

  static std::size_t& Total(Batcher& batcher) { return batcher.total_; }

  static internal::SubmissionRecord InitialEmpty() {
    return internal::SubmissionRecord{};
  }

  static internal::SubmissionRecord Real(std::uint64_t id,
                                         std::size_t sampled) {
    internal::SubmissionRecord record;
    record.real = true;
    record.id = id;
    record.sampled = sampled;
    return record;
  }
};

}  // namespace openinfer::scheduler::testing

#endif  // OPENINFER_SCHEDULER_TESTING_BATCHER_ACCESS_H_
