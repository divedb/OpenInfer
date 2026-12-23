#include "openinfer/scheduler/batcher.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <utility>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "openinfer/base/rust_rand.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/base/token_stream.h"
#include "openinfer/disagg/kv_transfer.h"
#include "openinfer/disagg/protocol.h"
#include "openinfer/engine/batch_instruction.h"

namespace openinfer::scheduler {
namespace {

// usize addition with overflow, as the reference's checked_add.
std::optional<std::size_t> CheckedAdd(std::size_t a, std::size_t b) {
  if (a > std::numeric_limits<std::size_t>::max() - b) {
    return std::nullopt;
  }
  return a + b;
}

// Resolves a request's seed once, as accept_task does: the request's
// seed, or OS entropy (the reference panics when entropy fails; a CHECK
// keeps that fail-fast behaviour).
base::ChaCha20Rng RequestRng(const std::optional<std::uint64_t>& seed) {
  if (seed.has_value()) {
    return base::ChaCha20Rng::SeedFromU64(*seed);
  }
  absl::StatusOr<base::ChaCha20Rng> seeded = base::ChaCha20Rng::FromOsRng();
  CHECK(seeded.ok()) << seeded.status().ToString();
  return *seeded;
}

}  // namespace

namespace internal {

engine::ContinuationState TaskParams::ContinuationState(
    std::size_t submitted_batch_row) const {
  CHECK(!processed_tokens.empty())
      << "a Continue task must own its latest sampled token";
  engine::ContinuationState state;
  state.submitted_batch_row = submitted_batch_row;
  state.latest_token = processed_tokens.back();
  state.position = pos;
  state.cache_slot = cache_slot.slot();
  state.temperature = temperature;
  state.top_k = top_k;
  state.top_p = top_p;
  state.presence_penalty = presence_penalty.value_or(0.0F);
  state.repetition_penalty = repetition_penalty.value_or(1.0F);
  state.frequency_penalty = frequency_penalty.value_or(0.0F);
  state.use_penalties = UsePenalties();
  return state;
}

PrefillTask TaskParams::IntoReplayPrefill() && {
  std::vector<std::uint32_t> processed = std::move(processed_tokens);
  PrefillTask task{
      .prompt = std::deque<std::uint32_t>(processed.begin(), processed.end()),
      .params = std::move(*this),
      .pending_kv_export = std::nullopt,
  };
  task.params.replay_tokens_left = processed.size();
  task.params.pos = 0;
  // Rebuilding the full history consumes one draw per input row. Rewind
  // the same request stream so recomputation cannot advance future draws.
  task.params.rng.SetWordPos(0);
  task.params.page_map.clear();
  task.params.processed_tokens = {};
  task.params.processed_tokens.reserve(processed.size());
  return task;
}

void PrefillTask::ResetForReplay() {
  params.replay_tokens_left += params.processed_tokens.size();
  params.pos = 0;
  params.rng.SetWordPos(0);
  // The replay prompt is the already-processed history followed by the
  // unprocessed tail.
  std::deque<std::uint32_t> replayed(params.processed_tokens.begin(),
                                     params.processed_tokens.end());
  replayed.insert(replayed.end(), prompt.begin(), prompt.end());
  prompt = std::move(replayed);
  params.processed_tokens.clear();
  params.page_map.clear();
}

}  // namespace internal

Batcher::Batcher(std::unique_ptr<engine::ModelExecutor> executor,
                 BatcherOptions options)
    : Batcher(std::move(executor), options, std::nullopt) {}
Batcher::Batcher(std::unique_ptr<engine::ModelExecutor> executor,
                 BatcherOptions options, std::optional<DisaggConfig> disagg)
    : executor_(std::move(executor)),
      diagnostics_(options.diagnostics
                       ? std::make_optional<BatcherDiagnostics>()
                       : std::nullopt),
      page_budget_(options.kv_admission
                       ? std::make_optional<PageBudget>(executor_->TotalPages())
                       : std::nullopt),
      separate_prefill_jobs_(options.separate_prefill_jobs),
      out_toks_(executor_->MaxBatchSize(), 0),
      supports_explicit_continuation_state_(
          executor_->SupportsExplicitContinuationState()),
      idle_transfer_timeout_(options.idle_transfer_timeout) {
  // Batcher::new_with_admission (batcher.rs).
  CHECK_GT(executor_->PipelineDepth(), std::size_t{0})
      << "executor pipeline depth must be positive";

  const std::size_t batch_sz = executor_->MaxBatchSize();
  pipe_.resize(executor_->PipelineDepth());
  for (internal::Pipe& stage : pipe_) {
    stage.decode_tasks.reserve(16);
  }
  batch_.reserve(batch_sz);
  if (supports_explicit_continuation_state_) {
    continuation_states_.reserve(batch_sz);
  }
  generation_queue_.resize(executor_->PipelineDepth());
  for (internal::SubmissionRecord& record : generation_queue_) {
    record = internal::SubmissionRecord{};
  }

  if (disagg.has_value()) {
    internal::DisaggState state;
    state.transfer_manager = std::move(disagg->transfer_manager);
    state.kv_cache_arenas = std::move(disagg->kv_cache_arenas);
    state.cache_layout = std::move(disagg->cache_layout);
    state.prefer_short_direct = disagg->prefer_short_direct;
    disagg_ = std::move(state);
  }
}

bool Batcher::IsEmpty() const {
  return prefill_tasks_.empty() &&
         std::ranges::all_of(pipe_, [](const auto& stage) {
           return stage.decode_tasks.empty();
         });
}

void Batcher::ReportDiagnostics(bool force) {
  if (!diagnostics_.has_value()) {
    return;
  }
  const std::size_t decode_tasks =
      std::accumulate(pipe_.begin(), pipe_.end(), std::size_t{0},
                      [](std::size_t sum, const internal::Pipe& stage) {
                        return sum + stage.decode_tasks.size();
                      });
  diagnostics_->MaybeReport(
      force, total_, executor_->TotalPages() - executor_->AvailablePages(),
      page_budget_.has_value() ? page_budget_->reserved() : 0, decode_tasks,
      prefill_tasks_.size());
}

absl::StatusOr<Batcher::IdleWakeup> Batcher::WaitForIdleWakeup(
    CommandQueue& admission, bool backlog_full) {
  // Batcher::accept_task's tokio::select (batcher.rs): an idle PD
  // batcher waits on the control queue, the admission queue unless the
  // deferred backlog is full, and the one-second cleanup tick while
  // destinations or exports are pending.
  Wakeup& wakeup = *control_->wakeup();
  for (;;) {
    // Snapshot before checking either queue. A send or close during the
    // checks must also make the subsequent wait return immediately.
    const auto seen = wakeup.Count();
    if (std::optional<BatcherCommand> command = control_->TryRecv()) {
      return IdleWakeup{IdleWakeup::Kind::kControl, std::move(command)};
    }
    if (!backlog_full) {
      if (std::optional<BatcherCommand> command = admission.TryRecv()) {
        return IdleWakeup{IdleWakeup::Kind::kAdmission, std::move(command)};
      }
    }
    if (control_->IsClosed() && control_->Len() == 0) {
      return absl::FailedPreconditionError("Control sender disconnected");
    }
    if (!backlog_full && admission.IsClosed() && admission.Len() == 0) {
      return absl::FailedPreconditionError("Sender disconnected");
    }

    const bool expiry_pending =
        disagg_.has_value() && (!disagg_->pending_destinations.empty() ||
                                !disagg_->exported_prefills.empty());
    const bool changed = wakeup.WaitForChange(
        seen, expiry_pending ? std::chrono::nanoseconds(std::chrono::seconds(1))
                             : std::optional<std::chrono::nanoseconds>());
    if (!changed) {
      return IdleWakeup{IdleWakeup::Kind::kCleanupTick, std::nullopt};
    }
  }
}

absl::StatusOr<std::optional<internal::PrefillTask>> Batcher::AcceptTask(
    CommandQueue& admission) {
  // Batcher::accept_task (batcher.rs).
  if (IsEmpty()) {
    // Flush the last completed cohort before waiting for another
    // request.
    ReportDiagnostics(true);
  }

  bool budget_blocked = false;
  for (;;) {
    const bool blocking = IsEmpty();
    std::optional<engine::KvCacheSlot> cache_slot = executor_->ReserveSlot();
    if (!cache_slot.has_value() && !PdEnabled()) {
      // Without a PD surface there is nowhere to defer to: leave the
      // command in the channel, as the reference's standalone build
      // does before it ever receives.
      return std::optional<internal::PrefillTask>(std::nullopt);
    }

    std::optional<BatcherCommand> deferred_command;
    if (cache_slot.has_value() && !budget_blocked) {
      if (deferred_task_.has_value()) {
        deferred_command = GenerateCommand{std::move(*deferred_task_)};
        deferred_task_.reset();
      } else if (!deferred_admissions_.empty()) {
        deferred_command = std::move(deferred_admissions_.front());
        deferred_admissions_.pop_front();
      }
    }

    std::optional<BatcherCommand> command;
    if (deferred_command.has_value()) {
      command = std::move(deferred_command);
    } else {
      const bool backlog_full =
          deferred_admissions_.size() >= admission.Capacity();
      if (blocking) {
        if (control_ != nullptr) {
          // The queues must wake the idle select together.
          CHECK_EQ(admission.wakeup().get(), control_->wakeup().get())
              << "admission and control queues must share one wakeup";
          absl::StatusOr<IdleWakeup> wakeup =
              WaitForIdleWakeup(admission, backlog_full);
          if (!wakeup.ok()) {
            return wakeup.status();
          }
          switch (wakeup->kind) {
            case IdleWakeup::Kind::kControl:
              HandleControl(std::move(*wakeup->command));
              budget_blocked = false;
              continue;
            case IdleWakeup::Kind::kAdmission:
              command = std::move(wakeup->command);
              break;
            case IdleWakeup::Kind::kCleanupTick:
              return std::optional<internal::PrefillTask>(std::nullopt);
          }
        } else if (backlog_full) {
          return std::optional<internal::PrefillTask>(std::nullopt);
        } else {
          std::optional<BatcherCommand> received = admission.Recv();
          if (!received.has_value()) {
            return absl::FailedPreconditionError("Sender disconnected");
          }
          command = std::move(received);
        }
      } else if (backlog_full) {
        return std::optional<internal::PrefillTask>(std::nullopt);
      } else {
        std::optional<BatcherCommand> received = admission.TryRecv();
        if (!received.has_value()) {
          if (admission.IsClosed()) {
            return absl::FailedPreconditionError("Sender disconnected");
          }
          // TryRecvError::Empty.
          return std::optional<internal::PrefillTask>(std::nullopt);
        }
        command = std::move(received);
      }
    }

    const std::size_t max_ctx_size = executor_->MaxTaskTokens();

    std::optional<InferenceTask> task;
    if (auto* generate = std::get_if<GenerateCommand>(&*command)) {
      task = std::move(generate->task);
    } else if (auto* admit = std::get_if<AdmitPrefillCommand>(&*command)) {
      // BatcherCommand::AdmitPrefill (batcher.rs).
      if (admit->reply.IsClosed()) {
        continue;
      }
      if (!cache_slot.has_value()) {
        deferred_admissions_.push_back(std::move(*command));
        continue;
      }
      const std::size_t prompt_len = admit->task.prompt.size();
      const std::optional<std::size_t> total_tokens =
          CheckedAdd(prompt_len, admit->task.max_tokens);
      if (total_tokens.has_value() && prompt_len != 0 &&
          admit->task.max_tokens > 0 && *total_tokens <= max_ctx_size) {
        // Only prompt KV is exported; prefill samples one token. Keep
        // 16 spare pages for the cold prefill scheduler.
        const std::size_t pages = (*total_tokens - admit->task.max_tokens + 1 +
                                   engine::kTokensPerPage - 1) /
                                      engine::kTokensPerPage +
                                  PageBudget::kPrefillPageHeadroom;
        if (pages > executor_->TotalPages()) {
          admit->reply.Send(absl::StatusOr<disagg::TransferReceipt>(
              absl::ResourceExhaustedError(
                  "prefill request exceeds KV page capacity")));
          return std::optional<internal::PrefillTask>(std::nullopt);
        }
        if (!cache_slot->ReserveCapacity(pages)) {
          deferred_admissions_.push_front(std::move(*command));
          budget_blocked = true;
          continue;
        }
      }
      absl::StatusOr<std::optional<internal::PrefillTask>> admitted =
          AdmitPrefill(admit->request_id, std::move(admit->task),
                       std::move(admit->reply), std::move(*cache_slot),
                       max_ctx_size);
      if (!admitted.ok()) {
        return admitted.status();
      }
      if (admitted->has_value()) {
        return *std::move(admitted);
      }
      continue;
    } else if (auto* prepare = std::get_if<PrepareDecodeCommand>(&*command)) {
      // BatcherCommand::PrepareDecode (batcher.rs).
      if (prepare->reply.IsClosed()) {
        continue;
      }
      if (!cache_slot.has_value()) {
        deferred_admissions_.push_back(std::move(*command));
        continue;
      }
      const std::size_t prompt_len = prepare->task.prompt.size();
      const std::optional<std::size_t> total_tokens =
          CheckedAdd(prompt_len, prepare->task.max_tokens);
      if (total_tokens.has_value() && prompt_len != 0 &&
          prepare->task.max_tokens > 0 && *total_tokens <= max_ctx_size) {
        // Reserve for the full request before importing prompt KV.
        const std::size_t pages = (*total_tokens + engine::kTokensPerPage - 1) /
                                  engine::kTokensPerPage;
        if (pages > executor_->TotalPages()) {
          prepare->reply.Send(
              absl::StatusOr<disagg::Destination>(absl::ResourceExhaustedError(
                  "decode request exceeds KV page capacity")));
          return std::optional<internal::PrefillTask>(std::nullopt);
        }
        if (!cache_slot->ReserveCapacity(pages)) {
          deferred_admissions_.push_front(std::move(*command));
          budget_blocked = true;
          continue;
        }
      }
      absl::StatusOr<disagg::Destination> result =
          PrepareDecode(prepare->request_id, std::move(prepare->task),
                        std::move(*cache_slot));
      const bool reserved = result.ok();
      if (!prepare->reply.Send(std::move(result)) && reserved) {
        HandleControl(CancelDecodeCommand{prepare->request_id});
      }
      return std::optional<internal::PrefillTask>(std::nullopt);
    } else {
      // Control commands were handled before admission.
      LOG(FATAL) << "control command on the admission queue";
    }

    if (!cache_slot.has_value()) {
      if (PdEnabled()) {
        deferred_admissions_.emplace_back(std::in_place_type<GenerateCommand>,
                                          std::move(*task));
        continue;
      }
      return std::optional<internal::PrefillTask>(std::nullopt);
    }

    if (task->prompt.empty() || task->max_tokens == 0 ||
        task->prompt.size() >= max_ctx_size || task->response.IsClosed()) {
      // API validation rejects these requests. Keep this guard at the
      // scheduling boundary too: an empty PrefillTask has no final
      // token to transition into decode and must never be requeued.
      task.reset();
      continue;
    }

    // The number of tokens a prompt can process is the smaller between
    // what the model supports and the user-provided max_tokens.
    const std::size_t tokens_left =
        std::min(max_ctx_size - task->prompt.size(), task->max_tokens);
    std::optional<PageReservation> page_reservation;
    if (page_budget_.has_value()) {
      // The final sampled output is returned without being fed back
      // through attention, so it needs no additional KV position.
      const std::size_t cached_tokens = task->prompt.size() + tokens_left - 1;
      const std::size_t pages = executor_->PagesRequired(0, cached_tokens);
      page_reservation = page_budget_->Reserve(pages);
      if (!page_reservation.has_value()) {
        deferred_task_ = std::move(task);
        if (diagnostics_.has_value()) {
          ++diagnostics_->counters().admission_deferrals;
        }
        if (control_ != nullptr) {
          budget_blocked = true;
          continue;
        }
        return std::optional<internal::PrefillTask>(std::nullopt);
      }
    }
    if (diagnostics_.has_value()) {
      ++diagnostics_->counters().admitted;
    }

    internal::TaskParams params{
        .response = std::move(task->response),
        .rng = RequestRng(task->seed),
        .temperature = task->temperature,
        .presence_penalty = task->presence_penalty,
        .repetition_penalty = task->repetition_penalty,
        .frequency_penalty = task->frequency_penalty,
        .top_k = task->top_k,
        .top_p = task->top_p,
        .tokens_left = tokens_left,
        .ignore_eos = task->ignore_eos,
        .pos = 0,
        .cache_slot = std::move(*cache_slot),
        .page_map = {},
        .page_reservation = std::move(page_reservation),
        .processed_tokens = std::vector<std::uint32_t>{},
        .replay_tokens_left = 0,
    };
    params.processed_tokens.reserve(task->prompt.size() * 2);
    internal::PrefillTask prefill{
        .prompt =
            std::deque<std::uint32_t>(task->prompt.begin(), task->prompt.end()),
        .params = std::move(params),
        .pending_kv_export = std::nullopt,
    };
    return prefill;
  }
}

void Batcher::SwapOneTask() {
  // Batcher::swap_one_task (batcher.rs).
  if (diagnostics_.has_value()) {
    ++diagnostics_->counters().evictions;
  }
  for (auto& task : prefill_tasks_ | std::views::reverse) {
    if (task.params.pos > 0) {
      task.ResetForReplay();
      return;
    }
  }

  std::vector<internal::DecodeTask>& decode_tasks =
      pipe_[forward_iter_].decode_tasks;
  const auto it = std::find_if(decode_tasks.rbegin(), decode_tasks.rend(),
                               [](const internal::DecodeTask& task) {
                                 return !task.pending_sample.has_value();
                               });
  CHECK(it != decode_tasks.rend()) << "some non-pending decode task to swap";
  const std::size_t index =
      static_cast<std::size_t>(it.base() - decode_tasks.begin()) - 1;
  internal::DecodeTask task = std::move(decode_tasks[index]);
  decode_tasks.erase(decode_tasks.begin() + static_cast<std::ptrdiff_t>(index));
  prefill_tasks_.push_back(std::move(task.params).IntoReplayPrefill());
}

absl::StatusOr<std::optional<internal::PrefillTask>>
Batcher::AppendPrefillTokens(internal::PrefillTask task,
                             std::size_t current_batch, std::size_t max_tokens,
                             std::uint64_t generation) {
  // Batcher::append_prefill_tokens (batcher.rs).
  if (task.prompt.empty()) {
    // Defensive backstop for internal and test callers that bypass
    // AcceptTask: dropping the invalid task instead of placing it back
    // on the prefill queue forever.
    return std::optional<internal::PrefillTask>(std::nullopt);
  }

  std::size_t available = max_tokens;
  std::vector<engine::TokenRow> prefill_batch;
  prefill_batch.reserve(std::min(available, task.prompt.size()));

  while (available > 0) {
    const std::uint32_t position = task.params.pos;
    const bool is_last = task.prompt.size() == 1;

    std::optional<std::size_t> new_page;

    if (position % engine::kTokensPerPage == 0 &&
        task.params.page_map.size() <=
            static_cast<std::size_t>(position) / engine::kTokensPerPage) {
      if (available < engine::kTokensPerPage &&
          available < task.prompt.size()) {
        // The prefiller can only deal with whole pages, so unless there
        // is room for an entire page, do not bother at all.
        break;
      }
      std::optional<engine::KvCachePage> page =
          executor_->ReservePage(static_cast<std::size_t>(position));
      if (!page.has_value()) {
        // Could not reserve a page despite the earlier check (can
        // happen when no aligned run fits).
        break;
      }
      new_page = page->page();
      task.params.page_map.push_back(std::move(*page));
    }

    --available;

    const std::uint32_t token = task.prompt.front();
    task.prompt.pop_front();
    task.params.pos += 1;

    task.params.processed_tokens.push_back(token);
    const bool replay = task.params.replay_tokens_left > 0;
    task.params.replay_tokens_left = task.params.replay_tokens_left > 0
                                         ? task.params.replay_tokens_left - 1
                                         : 0;
    if (diagnostics_.has_value()) {
      ++diagnostics_->counters().prefill_tokens;
      diagnostics_->counters().replay_tokens += replay ? 1 : 0;
    }

    engine::TokenRow row;
    row.token = token;
    row.position = position;
    row.prefill = !is_last;
    row.temperature = task.params.temperature;
    row.top_k = task.params.top_k;
    row.top_p = task.params.top_p;
    row.rand = base::RandomRangeInclusiveF32(task.params.rng, 0.0F, 1.0F);
    row.cache_slot = task.params.cache_slot.slot();
    row.cache_page = new_page;
    row.presence_penalty = task.params.presence_penalty;
    row.repetition_penalty = task.params.repetition_penalty;
    row.frequency_penalty = task.params.frequency_penalty;
    if (is_last && task.params.UsePenalties()) {
      row.penalty_tokens = task.params.processed_tokens;
    }
    prefill_batch.push_back(std::move(row));

    if (is_last) {
      // Move the task to the decode queue; tasks are ordered by
      // decreasing position, which helps even out the tail on the
      // attention pass.
      std::vector<internal::DecodeTask>& decode_tasks =
          pipe_[current_batch].decode_tasks;
      const std::int64_t key = -static_cast<std::int64_t>(position);
      const auto insert = std::lower_bound(
          decode_tasks.begin(), decode_tasks.end(), key,
          [](const internal::DecodeTask& decode, std::int64_t row_key) {
            return -static_cast<std::int64_t>(decode.params.pos) < row_key;
          });

      task.params.tokens_left =
          task.params.tokens_left > 0 ? task.params.tokens_left - 1 : 0;
      const auto sample_slot = static_cast<std::uint32_t>(batch_.size());
      internal::DecodeTask decode{
          .eos_reached = false,
          .pending_sample = internal::PendingSample{generation, sample_slot},
          .slot = sample_slot,
          .params = std::move(task.params),
          .pending_kv_export = std::move(task.pending_kv_export),
      };
      decode_tasks.insert(insert, std::move(decode));

      for (auto& prefill_row : prefill_batch | std::views::reverse) {
        batch_.emplace_back(std::move(prefill_row));
      }
      return std::optional<internal::PrefillTask>(std::nullopt);
    }
  }

  for (auto& prefill_row : prefill_batch | std::views::reverse) {
    batch_.emplace_back(std::move(prefill_row));
  }
  return task;
}

std::size_t Batcher::SampledOutputLen(
    std::span<const engine::BatchInstruction> batch) {
  // Batcher::sampled_output_len (batcher.rs).
  for (std::size_t index = batch.size(); index-- > 0;) {
    if (const auto* token = std::get_if<engine::TokenRow>(&batch[index])) {
      if (!token->prefill) {
        return index + 1;
      }
      continue;
    }
    return index + 1;
  }
  return 0;
}

absl::StatusOr<std::uint64_t> Batcher::NextGenerationId() {
  if (next_generation_ == std::numeric_limits<std::uint64_t>::max()) {
    return absl::InternalError("batch generation counter exhausted");
  }
  return next_generation_++;
}

internal::SubmissionRecord Batcher::PopRetiringSubmission() {
  CHECK(!generation_queue_.empty())
      << "one retirement entry per pipeline stage";
  const auto record = generation_queue_.front();
  generation_queue_.pop_front();
  return record;
}

absl::Status Batcher::ValidateRetiringExtent(std::size_t expected,
                                             std::size_t sampled) {
  if (sampled != expected) {
    return absl::InternalError(absl::StrCat(
        "executor sample-generation mismatch: expected output extent ",
        expected, ", got ", sampled));
  }
  if (sampled > out_toks_.size()) {
    return absl::InternalError(
        absl::StrCat("executor returned output extent ", sampled,
                     " larger than output buffer ", out_toks_.size()));
  }
  return absl::OkStatus();
}

absl::Status Batcher::RetireSubmission(internal::SubmissionRecord retiring,
                                       std::size_t sampled) {
  // Batcher::retire_submission (batcher.rs).
  OPENINFER_RETURN_IF_ERROR(
      ValidateRetiringExtent(retiring.Sampled(), sampled));

  if (!retiring.real) {
    return absl::OkStatus();
  }

  // Validate the complete retiring generation before mutating any task.
  // This makes a bad executor extent fail closed instead of partially
  // consuming fresh and stale entries from out_toks.
  for (const internal::Pipe& stage : pipe_) {
    for (const internal::DecodeTask& task : stage.decode_tasks) {
      if (!task.pending_sample.has_value() ||
          task.pending_sample->generation != retiring.id) {
        continue;
      }
      if (static_cast<std::size_t>(task.pending_sample->slot) >= sampled) {
        return absl::InternalError(
            absl::StrCat("executor sample-generation mismatch: generation ",
                         retiring.id, " task slot ", task.pending_sample->slot,
                         " is outside returned output extent ", sampled));
      }
    }
  }

  for (internal::Pipe& stage : pipe_) {
    for (internal::DecodeTask& task : stage.decode_tasks) {
      if (!task.pending_sample.has_value() ||
          task.pending_sample->generation != retiring.id) {
        continue;
      }
      const std::uint32_t sample_slot = task.pending_sample->slot;
      task.pending_sample.reset();

      const std::uint32_t token = out_toks_[sample_slot];
      if (task.pending_kv_export.has_value()) {
        task.pending_kv_export->first_token = token;
        continue;
      }
      const bool eos = !task.params.ignore_eos && executor_->IsEos(token);

      if (eos) {
        task.eos_reached = true;
        continue;
      }

      task.params.processed_tokens.push_back(token);
      // A closed response channel is harmless: this task is removed on
      // its next scheduling visit after the retiring sample is
      // accounted.
      (void)task.params.response.Push(token);
    }
  }

  return absl::OkStatus();
}

void Batcher::HandleControl(BatcherCommand command) {
  // Batcher::handle_control (batcher.rs).
  if (auto* cancel = std::get_if<CancelDecodeCommand>(&command)) {
    if (disagg_.has_value()) {
      disagg_->transfer_manager->Cancel(cancel->request_id);
      disagg_->decode_sessions.erase(cancel->request_id);
    }
    const std::string& request_id = cancel->request_id;
    std::erase_if(
        deferred_admissions_, [&request_id](const BatcherCommand& deferred) {
          const auto* prepare = std::get_if<PrepareDecodeCommand>(&deferred);
          return prepare != nullptr && prepare->request_id == request_id;
        });
  } else if (auto* start = std::get_if<StartDecodeCommand>(&command)) {
    const absl::Status result = StartDecode(start->request_id, start->receipt);
    if (result.ok()) {
      start->reply.Send(absl::StatusOr<UnitReply>(UnitReply{}));
    } else {
      start->reply.Send(absl::StatusOr<UnitReply>(result));
    }
  } else if (auto* attach =
                 std::get_if<AttachPrefillDestinationCommand>(&command)) {
    AttachPrefillDestination(attach->request_id, std::move(attach->destination),
                             std::move(attach->reply));
  } else if (auto* finished =
                 std::get_if<KvTransferFinishedCommand>(&command)) {
    FinishKvTransfer(finished->request_id, std::move(finished->result));
  } else {
    LOG(FATAL) << "admissions belong on the admission channel";
  }
}

void Batcher::DrainControl() {
  // Batcher::drain_control (batcher.rs): snapshot depth so sustained
  // control traffic cannot starve GPU work.
  if (control_ == nullptr) {
    return;
  }
  const std::size_t queued = control_->Len();
  for (std::size_t index = 0; index < queued; ++index) {
    std::optional<BatcherCommand> command = control_->TryRecv();
    if (!command.has_value()) {
      break;
    }
    HandleControl(std::move(*command));
  }
}

absl::Status Batcher::Forward(CommandQueue& admission) {
  // Batcher::forward (batcher.rs).
  batch_.clear();
  continuation_states_.clear();

  const std::size_t pipeline_depth = executor_->PipelineDepth();
  std::optional<internal::SubmissionRecord> retiring_submission;
  if (pipeline_depth == 1) {
    OPENINFER_ASSIGN_OR_RETURN(const auto retired,
                               executor_->RetirePendingResult(out_toks_));
    if (retired) {
      // Direct retirement happens before scheduling so tasks unblocked
      // by the prior generation can join the newly built real batch.
      // Pop only after the executor confirms that it consumed one
      // pending result; nullopt leaves the normal delayed FIFO intact.
      const auto retiring = PopRetiringSubmission();
      OPENINFER_RETURN_IF_ERROR(RetireSubmission(retiring, *retired));
      retiring_submission = std::nullopt;
    } else {
      retiring_submission = PopRetiringSubmission();
    }
  } else {
    // The retirement hook is a sole-slot PP1 capability. PP>1 always
    // keeps the normal delayed submission/retirement cadence.
    retiring_submission = PopRetiringSubmission();
  }
  DrainControl();

  if (separate_prefill_jobs_) {
    CollectAbandonedPrefills();
  }
  CollectExportedPrefills();
  OPENINFER_ASSIGN_OR_RETURN(const std::uint64_t submission_generation,
                             NextGenerationId());
  std::size_t t = 0;
  const std::size_t current_batch = forward_iter_;

  // Only reclaim tasks when we reach their position in the scheduling
  // order. Releasing a later task early could change page allocation or
  // eviction for an earlier live task. Retire adjacent runs in one erase
  // so a large cohort of one-token requests moves the suffix only once.
  auto& tasks = pipe_[current_batch].decode_tasks;
  const auto finished = [](const internal::DecodeTask& task) {
    return task.eos_reached ||
           (task.params.tokens_left == 0 && !task.pending_sample) ||
           (!task.pending_kv_export && task.params.response.IsClosed());
  };
  while (t < tasks.size()) {
    internal::DecodeTask& task = tasks[t];
    if (finished(task)) {
      const auto first = tasks.begin() + static_cast<std::ptrdiff_t>(t);
      const auto last = std::find_if_not(first + 1, tasks.end(), finished);
      total_ += static_cast<std::size_t>(last - first);
      tasks.erase(first, last);
      continue;
    }

    if (task.pending_sample.has_value()) {
      ++t;
      continue;
    }

    const std::size_t new_slot = batch_.size();
    if (new_slot > std::numeric_limits<std::uint32_t>::max()) {
      return absl::InternalError(
          absl::StrCat("batch row ", new_slot, " exceeds u32 slot range"));
    }
    const auto sample_slot = static_cast<std::uint32_t>(new_slot);
    std::optional<std::size_t> new_page;

    if (task.params.pos % engine::kTokensPerPage == 0 &&
        task.params.page_map.size() <=
            static_cast<std::size_t>(task.params.pos) /
                engine::kTokensPerPage) {
      std::optional<engine::KvCachePage> page =
          executor_->ReservePage(static_cast<std::size_t>(task.params.pos));
      if (!page.has_value()) {
        // Not enough pages to keep this task going, so swap something
        // else.
        SwapOneTask();
        continue;
      }
      new_page = page->page();
      task.params.page_map.push_back(std::move(*page));
    }

    // The last owed token still needs a real Continue submission.
    --task.params.tokens_left;
    if (supports_explicit_continuation_state_) {
      continuation_states_.push_back(task.params.ContinuationState(new_slot));
    }
    engine::ContinueRow row;
    row.slot = task.slot;
    row.position = task.params.pos;
    row.rand = base::RandomRangeInclusiveF32(task.params.rng, 0.0F, 1.0F);
    row.cache_page = new_page;
    if (task.params.UsePenalties()) {
      row.penalty_tokens = task.params.processed_tokens;
    }
    batch_.emplace_back(std::move(row));
    task.params.pos += 1;

    task.pending_sample =
        internal::PendingSample{submission_generation, sample_slot};
    task.slot = sample_slot;

    ++t;
  }

  // Keep standalone prefill jobs on separate PP microbatches so stages
  // can overlap requests. Disaggregated prefills may share a microbatch
  // and its producer fence within the existing token budget.
  const bool separate_prefill_jobs = separate_prefill_jobs_ && batch_.empty();
  if (separate_prefill_jobs) {
    while (prefill_tasks_.size() < pipeline_depth) {
      OPENINFER_ASSIGN_OR_RETURN(auto accepted, AcceptTask(admission));
      if (!accepted) {
        break;
      }
      prefill_tasks_.push_back(std::move(*accepted));
    }
  }

  // Fill the rest of the batch with prefill tasks.
  for (;;) {
    const std::size_t available = batch_.capacity() - batch_.size();
    if (available == 0) {
      // Batch is already full.
      break;
    }

    while (prefill_tasks_.empty()) {
      OPENINFER_ASSIGN_OR_RETURN(auto accepted, AcceptTask(admission));
      if (!accepted) {
        break;
      }
      prefill_tasks_.push_back(std::move(*accepted));
    }

    if (prefill_tasks_.empty()) {
      // No tasks for prefill.
      break;
    }
    internal::PrefillTask task = std::move(prefill_tasks_.front());
    prefill_tasks_.pop_front();
    const bool export_pending = task.pending_kv_export.has_value();
    if (!export_pending && task.params.response.IsClosed()) {
      continue;
    }

    std::size_t min_pages_required = 0;
    if (task.prompt.size() == 1 &&
        task.params.page_map.size() >
            static_cast<std::size_t>(task.params.pos) /
                engine::kTokensPerPage) {
      min_pages_required = 0;
    } else {
      min_pages_required = executor_->PagesRequired(
          static_cast<std::size_t>(task.params.pos), task.prompt.size());
    }
    if (executor_->TotalPages() < min_pages_required) {
      // Not enough pages exist to run this task, drop it.
      LOG(INFO) << "Decoding requires more pages than exist";
      continue;
    }

    std::size_t spare_pages = 0;
    if (task.params.pos != 0 && task.params.cache_slot.HasReservedCapacity()) {
      spare_pages = 0;
    } else {
      spare_pages = PageBudget::kPrefillPageHeadroom;
    }
    const std::size_t pages_with_headroom =
        std::min(min_pages_required + spare_pages, executor_->TotalPages());
    if (executor_->AvailablePages() < pages_with_headroom) {
      // Standalone retains decode headroom; PD continuations can use
      // the KV capacity already reserved for their imported pages.
      prefill_tasks_.push_front(std::move(task));
      break;
    }

    const bool prefer_short_direct =
        disagg_.has_value() && disagg_->prefer_short_direct;
    const bool short_direct_export =
        prefer_short_direct && task.ShortDirectExport();
    {
      OPENINFER_ASSIGN_OR_RETURN(
          auto appended, AppendPrefillTokens(std::move(task), current_batch,
                                             available, submission_generation));
      if (appended) {
        // Interleave unfinished prefill jobs across pipeline stages.
        if (separate_prefill_jobs && !prefill_tasks_.empty()) {
          prefill_tasks_.push_back(std::move(*appended));
        } else {
          prefill_tasks_.push_front(std::move(*appended));
        }
        break;
      }
    }

    if (separate_prefill_jobs_) {
      const internal::PrefillTask* next =
          prefill_tasks_.empty() ? nullptr : &prefill_tasks_.front();
      const bool next_ready =
          next != nullptr && next->pending_kv_export.has_value() &&
          (!prefer_short_direct || !next->ShortDirectExport());
      if (export_pending && !short_direct_export && next_ready) {
        continue;
      }
      break;
    }
  }

  if (diagnostics_.has_value()) {
    std::size_t decode_rows = 0;
    for (const engine::BatchInstruction& row : batch_) {
      if (std::holds_alternative<engine::ContinueRow>(row)) {
        ++decode_rows;
      }
    }
    BatcherCounters& counters = diagnostics_->counters();
    counters.decode_rows += decode_rows;
    if (batch_.empty()) {
      ++counters.empty_batches;
    } else if (decode_rows == 0) {
      ++counters.prefill_batches;
    } else if (decode_rows == batch_.size()) {
      ++counters.pure_decode_batches;
    } else {
      ++counters.mixed_batches;
    }
    counters.peak_used_pages =
        std::max(counters.peak_used_pages,
                 executor_->TotalPages() - executor_->AvailablePages());
  }

  internal::SubmissionRecord submitted;
  submitted.real = true;
  submitted.id = submission_generation;
  submitted.sampled = SampledOutputLen(batch_);
  if (supports_explicit_continuation_state_) {
    // Submission-scoped lineage must stay adjacent to the real public
    // call. Empty spans are intentional and preserve side-channel
    // alignment through empty submissions and executor-internal drains.
    absl::Status status = executor_->SetContinuationState(continuation_states_);
    if (!status.ok()) {
      return status;
    }
  }
  {
    absl::StatusOr<std::size_t> sampled = executor_->Forward(batch_, out_toks_);
    if (!sampled.ok()) {
      return sampled.status();
    }
    generation_queue_.push_back(submitted);
    if (retiring_submission.has_value()) {
      OPENINFER_RETURN_IF_ERROR(
          RetireSubmission(*retiring_submission, *sampled));
    } else {
      // A successful direct retirement consumed the only result that
      // this submission could return; exposing anything here would be
      // stale.
      OPENINFER_RETURN_IF_ERROR(ValidateRetiringExtent(0, *sampled));
    }
  }
  CollectExportedPrefills();

  forward_iter_ = (forward_iter_ + 1) % pipeline_depth;
  ReportDiagnostics(false);

  return absl::OkStatus();
}

absl::StatusOr<std::optional<internal::PrefillTask>> Batcher::AdmitPrefill(
    const std::string& request_id, InferenceTask task,
    ReplySender<disagg::TransferReceipt> reply, engine::KvCacheSlot cache_slot,
    std::size_t max_ctx_size) {
  // Batcher::admit_prefill (disaggregated/kv_transfer.rs).
  if (!disagg_.has_value()) {
    reply.Send(
        absl::StatusOr<disagg::TransferReceipt>(absl::FailedPreconditionError(
            "Mooncake transfer manager is not configured")));
    return std::optional<internal::PrefillTask>(std::nullopt);
  }
  const std::optional<std::size_t> total_tokens =
      CheckedAdd(task.prompt.size(), task.max_tokens);
  const std::uint64_t seed = task.seed.value_or(0);
  const bool seed_ok = task.seed.has_value() && !task.prompt.empty() &&
                       task.max_tokens != 0 && total_tokens.has_value() &&
                       *total_tokens <= max_ctx_size &&
                       !task.presence_penalty.has_value() &&
                       !task.repetition_penalty.has_value() &&
                       !task.frequency_penalty.has_value();
  if (!seed_ok) {
    reply.Send(
        absl::StatusOr<disagg::TransferReceipt>(absl::FailedPreconditionError(
            "disaggregated prefill requires a seed, no penalties, and "
            "must fit the model context")));
    return std::optional<internal::PrefillTask>(std::nullopt);
  }
  if (ContainsPrefillRequest(request_id)) {
    reply.Send(absl::StatusOr<disagg::TransferReceipt>(
        absl::FailedPreconditionError("duplicate prefill request_id")));
    return std::optional<internal::PrefillTask>(std::nullopt);
  }

  internal::TaskParams params{
      .response = std::move(task.response),
      .rng = base::ChaCha20Rng::SeedFromU64(seed),
      .temperature = task.temperature,
      .presence_penalty = std::nullopt,
      .repetition_penalty = std::nullopt,
      .frequency_penalty = std::nullopt,
      .top_k = task.top_k,
      .top_p = task.top_p,
      .tokens_left = task.max_tokens,
      .ignore_eos = task.ignore_eos,
      .pos = 0,
      .cache_slot = std::move(cache_slot),
      .page_map = {},
      .page_reservation = std::nullopt,
      .processed_tokens = std::vector<std::uint32_t>{},
      .replay_tokens_left = 0,
  };
  params.processed_tokens.reserve(task.prompt.size());
  internal::PrefillTask prefill{
      .prompt =
          std::deque<std::uint32_t>(task.prompt.begin(), task.prompt.end()),
      .params = std::move(params),
      .pending_kv_export =
          internal::PendingKvExport{request_id, std::move(reply), std::nullopt},
  };
  return prefill;
}

bool Batcher::ContainsPrefillRequest(const std::string& request_id) const {
  // Batcher::contains_prefill_request (disaggregated/kv_transfer.rs).
  if (disagg_.has_value() && disagg_->exported_prefills.contains(request_id)) {
    return true;
  }
  const auto matches =
      [&request_id](
          const std::optional<internal::PendingKvExport>& export_state) {
        return export_state.has_value() &&
               export_state->request_id == request_id;
      };
  for (const internal::PrefillTask& task : prefill_tasks_) {
    if (matches(task.pending_kv_export)) {
      return true;
    }
  }
  for (const internal::Pipe& stage : pipe_) {
    for (const internal::DecodeTask& task : stage.decode_tasks) {
      if (matches(task.pending_kv_export)) {
        return true;
      }
    }
  }
  return false;
}

absl::StatusOr<disagg::Destination> Batcher::PrepareDecode(
    const std::string& request_id, InferenceTask task,
    engine::KvCacheSlot cache_slot) {
  // Batcher::prepare_decode (disaggregated/kv_transfer.rs).
  if (!disagg_.has_value()) {
    return absl::FailedPreconditionError(
        "Kimi FP8 cache layout is not configured");
  }
  if (disagg_->decode_sessions.contains(request_id)) {
    return absl::FailedPreconditionError("duplicate decode request_id");
  }
  if (task.presence_penalty.has_value() ||
      task.repetition_penalty.has_value() ||
      task.frequency_penalty.has_value()) {
    return absl::FailedPreconditionError(
        "penalties are not supported for disaggregated decode");
  }
  const std::optional<std::size_t> total_tokens =
      CheckedAdd(task.prompt.size(), task.max_tokens);
  if (!total_tokens.has_value()) {
    return absl::FailedPreconditionError(
        "disaggregated decode token count overflows");
  }
  const std::uint64_t seed = task.seed.value_or(0);
  const bool seed_ok = task.seed.has_value() && !task.prompt.empty() &&
                       task.max_tokens != 0 &&
                       *total_tokens <= executor_->MaxTaskTokens();
  if (!seed_ok) {
    return absl::FailedPreconditionError(
        "disaggregated decode requires a seed and must fit the model "
        "context");
  }
  const disagg::CacheLayout& layout = disagg_->cache_layout;
  const std::string& endpoint = disagg_->transfer_manager->Endpoint();

  const std::size_t prefill_tokens = task.prompt.size();
  const std::size_t page_count =
      (prefill_tokens + engine::kTokensPerPage - 1) / engine::kTokensPerPage;
  std::vector<engine::KvCachePage> pages;
  pages.reserve(page_count);
  for (std::size_t logical_page = 0; logical_page < page_count;
       ++logical_page) {
    std::optional<engine::KvCachePage> page =
        executor_->ReservePage(logical_page * engine::kTokensPerPage);
    if (!page.has_value()) {
      return absl::FailedPreconditionError(
          "not enough KV cache pages for decode request");
    }
    pages.push_back(std::move(*page));
  }

  disagg::Destination destination;
  if (layout.qwen) {
    disagg::KvImport reservation{std::move(cache_slot), std::move(pages)};
    OPENINFER_ASSIGN_OR_RETURN(
        auto prepared,
        disagg::PrepareDestination(*executor_, reservation, layout, task.prompt,
                                   endpoint));
    destination = std::move(prepared.destination);
    cache_slot = std::move(reservation.slot);
    pages = std::move(reservation.pages);
    std::vector<std::size_t> physical;
    for (const auto& page : pages) {
      physical.push_back(page.page());
    }
    OPENINFER_RETURN_IF_ERROR(disagg_->transfer_manager->Reserve(
        request_id, destination, cache_slot.slot(), physical));
  } else {
    // build_decode_destination (disaggregated/kv_transfer.rs).

    destination.prompt_token_count = prefill_tokens;
    destination.prefill_token_count = prefill_tokens;
    destination.prompt_token_digest = disagg::PromptTokenDigest(task.prompt);
    destination.layout = layout;
    destination.mooncake.endpoint = endpoint;
    destination.mooncake.ranks.reserve(disagg_->kv_cache_arenas.size());
    for (const engine::KvCacheArena& arena : disagg_->kv_cache_arenas) {
      disagg::DestinationRank rank;
      rank.rank = static_cast<std::uint32_t>(arena.rank);
      rank.pages.reserve(pages.size());
      for (std::size_t logical_page = 0; logical_page < pages.size();
           ++logical_page) {
        const std::optional<std::uint64_t> address =
            arena.PageAddress(pages[logical_page].page());
        if (!address.has_value()) {
          return absl::FailedPreconditionError(
              "decode cache page address is invalid");
        }
        if (pages[logical_page].page() >
            std::numeric_limits<std::uint32_t>::max()) {
          return absl::FailedPreconditionError(
              "physical page does not fit u32");
        }
        disagg::DestinationPage page;
        page.logical_page = static_cast<std::uint32_t>(logical_page);
        page.physical_page =
            static_cast<std::uint32_t>(pages[logical_page].page());
        page.address = absl::StrCat("0x", absl::Hex(*address));
        page.valid_tokens = static_cast<std::uint32_t>(
            std::min(prefill_tokens - logical_page * engine::kTokensPerPage,
                     engine::kTokensPerPage));
        rank.pages.push_back(std::move(page));
      }
      destination.mooncake.ranks.push_back(std::move(rank));
    }
  }

  internal::TaskParams params{
      .response = std::move(task.response),
      .rng = internal::RngAfterPrefill(seed, prefill_tokens),
      .temperature = task.temperature,
      .presence_penalty = std::nullopt,
      .repetition_penalty = std::nullopt,
      .frequency_penalty = std::nullopt,
      .top_k = task.top_k,
      .top_p = task.top_p,
      .tokens_left = task.max_tokens,
      .ignore_eos = task.ignore_eos,
      .pos = static_cast<std::uint32_t>(prefill_tokens),
      .cache_slot = std::move(cache_slot),
      .page_map = std::move(pages),
      .page_reservation = std::nullopt,
      .processed_tokens = std::move(task.prompt),
      .replay_tokens_left = 0,
  };
  disagg_->decode_sessions.emplace(request_id, std::move(params));
  return destination;
}

void Batcher::AttachPrefillDestination(
    const std::string& request_id, disagg::AttachDestinationRequest destination,
    ReplySender<disagg::TransferReceipt> reply) {
  // Batcher::attach_prefill_destination
  // (disaggregated/kv_transfer.rs).
  if (!disagg_.has_value()) {
    reply.Send(
        absl::StatusOr<disagg::TransferReceipt>(absl::FailedPreconditionError(
            "Mooncake transfer manager is not configured")));
    return;
  }
  const auto now = std::chrono::steady_clock::now();
  const auto exported = disagg_->exported_prefills.find(request_id);
  if (exported != disagg_->exported_prefills.end()) {
    if (exported->second.transfer_started) {
      reply.Send(absl::StatusOr<disagg::TransferReceipt>(
          absl::FailedPreconditionError("duplicate prefill destination")));
      return;
    }
    if (now >= exported->second.expires_at) {
      reply.Send(absl::StatusOr<disagg::TransferReceipt>(
          absl::FailedPreconditionError("prefill export expired")));
      return;
    }
  } else {
    if (disagg_->pending_destinations.contains(request_id)) {
      reply.Send(absl::StatusOr<disagg::TransferReceipt>(
          absl::FailedPreconditionError("duplicate prefill destination")));
      return;
    }
    internal::PendingDestination pending;
    pending.destination = std::move(destination);
    pending.reply = std::move(reply);
    pending.expires_at = now + idle_transfer_timeout_;
    disagg_->pending_destinations.emplace(request_id, std::move(pending));
    return;
  }
  StartAttachedTransfer(request_id, destination, std::move(reply));
}

void Batcher::FinishKvTransfer(const std::string& request_id,
                               absl::StatusOr<disagg::TransferReceipt> result) {
  // Batcher::finish_kv_transfer (disaggregated/kv_transfer.rs).
  if (disagg_.has_value()) {
    const auto exported = disagg_->exported_prefills.find(request_id);
    if (exported != disagg_->exported_prefills.end()) {
      internal::ExportedPrefill entry = std::move(exported->second);
      disagg_->exported_prefills.erase(exported);
      (void)entry.completion.Send(std::move(result));
    }
  }
}

void Batcher::CollectAbandonedPrefills() {
  // Batcher::collect_abandoned_prefills (disaggregated/kv_transfer.rs).
  if (!disagg_.has_value()) {
    return;
  }
  const auto now = std::chrono::steady_clock::now();
  std::vector<std::string> expired;
  for (const auto& [request_id, pending] : disagg_->pending_destinations) {
    if (pending.reply.IsClosed() || now >= pending.expires_at) {
      expired.push_back(request_id);
    }
  }
  for (const std::string& request_id : expired) {
    const auto pending = disagg_->pending_destinations.find(request_id);
    internal::PendingDestination entry = std::move(pending->second);
    disagg_->pending_destinations.erase(pending);
    (void)entry.reply.Send(absl::StatusOr<disagg::TransferReceipt>(
        absl::FailedPreconditionError("prefill destination expired")));
  }
  expired.clear();
  for (const auto& [request_id, exported] : disagg_->exported_prefills) {
    if (!exported.transfer_started &&
        (exported.completion.IsClosed() || now >= exported.expires_at)) {
      expired.push_back(request_id);
    }
  }
  for (const std::string& request_id : expired) {
    const auto exported = disagg_->exported_prefills.find(request_id);
    internal::ExportedPrefill entry = std::move(exported->second);
    disagg_->exported_prefills.erase(exported);
    (void)entry.completion.Send(absl::StatusOr<disagg::TransferReceipt>(
        absl::FailedPreconditionError("prefill export expired")));
  }

  const auto export_live =
      [](const std::optional<internal::PendingKvExport>& export_state) {
        return !export_state.has_value() ||
               !export_state->completion.IsClosed();
      };
  std::erase_if(prefill_tasks_,
                [&export_live](const internal::PrefillTask& task) {
                  return !export_live(task.pending_kv_export);
                });
  for (internal::Pipe& stage : pipe_) {
    std::erase_if(stage.decode_tasks, [](const internal::DecodeTask& task) {
      if (!task.pending_kv_export.has_value()) {
        return false;
      }
      return task.pending_kv_export->completion.IsClosed() &&
             !task.pending_sample.has_value();
    });
  }
}

void Batcher::StartAttachedTransfer(
    const std::string& request_id,
    const disagg::AttachDestinationRequest& destination,
    ReplySender<disagg::TransferReceipt> reply) {
  // Batcher::start_attached_transfer (disaggregated/kv_transfer.rs).
  absl::Status error =
      StartKvTransfer(request_id, destination, std::move(reply));
  if (!error.ok()) {
    FinishKvTransfer(request_id,
                     absl::StatusOr<disagg::TransferReceipt>(std::move(error)));
  }
}

absl::Status Batcher::StartKvTransfer(
    const std::string& request_id,
    const disagg::AttachDestinationRequest& destination,
    ReplySender<disagg::TransferReceipt> reply) {
  // Batcher::start_kv_transfer (disaggregated/kv_transfer.rs).
  if (!disagg_.has_value()) {
    absl::Status error = absl::FailedPreconditionError(
        "Mooncake transfer manager is not configured");
    (void)reply.Send(absl::StatusOr<disagg::TransferReceipt>(error));
    return error;
  }
  const auto exported = disagg_->exported_prefills.find(request_id);
  if (exported == disagg_->exported_prefills.end()) {
    absl::Status error =
        absl::FailedPreconditionError("prefill request is not ready");
    (void)reply.Send(absl::StatusOr<disagg::TransferReceipt>(error));
    return error;
  }
  absl::Status error = absl::OkStatus();
  std::vector<disagg::TransferPage> pages;
  std::uint64_t transferred_bytes = 0;
  disagg::TransferReceipt receipt;
  {
    const absl::Status status = disagg::ValidateAttachDestination(
        destination, exported->second.params.processed_tokens,
        disagg_->cache_layout);
    if (!status.ok()) {
      error = status;
    } else {
      std::vector<std::size_t> source_pages;
      source_pages.reserve(exported->second.params.page_map.size());
      for (const engine::KvCachePage& page : exported->second.params.page_map) {
        source_pages.push_back(page.page());
      }
      absl::StatusOr<std::vector<disagg::TransferPage>> planned =
          disagg::PlanTransfers(disagg_->kv_cache_arenas, source_pages,
                                destination, disagg_->cache_layout,
                                exported->second.params.cache_slot.slot());
      if (!planned.ok()) {
        error = planned.status();
      } else {
        pages = std::move(*planned);
        for (const disagg::TransferPage& page : pages) {
          if (transferred_bytes >
              std::numeric_limits<std::uint64_t>::max() - page.length) {
            error =
                absl::FailedPreconditionError("transfer byte count overflows");
            break;
          }
          transferred_bytes += page.length;
        }
      }
    }
    if (error.ok()) {
      receipt.version = 1;
      receipt.request_id = request_id;
      receipt.status = "completed";
      receipt.transferred_tokens = destination.destination.prefill_token_count;
      receipt.transferred_bytes = transferred_bytes;
      receipt.first_token = exported->second.first_token;
      receipt.finished = exported->second.finished;
    }
  }
  if (!error.ok()) {
    (void)reply.Send(absl::StatusOr<disagg::TransferReceipt>(error));
    return error;
  }

  TransferWork work;
  work.request_id = request_id;
  work.endpoint = destination.destination.mooncake.endpoint;
  work.pages = std::move(pages);
  work.receipt = std::move(receipt);
  work.reply = std::move(reply);
  absl::Status submitted = disagg_->transfer_manager->Submit(work);
  if (!submitted.ok()) {
    (void)work.reply.Send(absl::StatusOr<disagg::TransferReceipt>(submitted));
    return submitted;
  }
  exported->second.transfer_started = true;
  return absl::OkStatus();
}

absl::Status Batcher::StartDecode(const std::string& request_id,
                                  const disagg::TransferReceipt& receipt) {
  // Batcher::start_decode (disaggregated/kv_transfer.rs).
  if (receipt.version != 1 || receipt.request_id != request_id ||
      receipt.status != "completed") {
    return absl::FailedPreconditionError(
        "prefill returned an invalid transfer receipt");
  }
  if (!disagg_.has_value()) {
    return absl::FailedPreconditionError("decode request is not prepared");
  }
  const auto session = disagg_->decode_sessions.find(request_id);
  if (session == disagg_->decode_sessions.end()) {
    return absl::FailedPreconditionError("decode request is not prepared");
  }
  if (receipt.transferred_tokens !=
      static_cast<std::size_t>(session->second.pos)) {
    return absl::FailedPreconditionError(
        "KV transfer receipt has the wrong token count");
  }
  // install_decode_cache, then commit_first_token. The session node is
  // extracted so a failed install leaves no half-installed decode.
  auto node = disagg_->decode_sessions.extract(request_id);
  if (disagg_->cache_layout.qwen) {
    OPENINFER_RETURN_IF_ERROR(disagg_->transfer_manager->Publish(receipt));
    OPENINFER_RETURN_IF_ERROR(executor_->ValidateCacheImportVisibility());
  }
  absl::Status installed = InstallDecodeCache(node.mapped());
  if (!installed.ok()) {
    return installed;
  }
  CommitFirstToken(std::move(node.mapped()), receipt.first_token,
                   receipt.finished);
  return absl::OkStatus();
}

absl::Status Batcher::InstallDecodeCache(const internal::TaskParams& params) {
  std::vector<std::size_t> pages;
  pages.reserve(params.page_map.size());
  for (const engine::KvCachePage& page : params.page_map) {
    pages.push_back(page.page());
  }
  if (disagg_.has_value() && disagg_->cache_layout.qwen) {
    return executor_->InstallCacheState(
        params.cache_slot.slot(), pages,
        disagg_->cache_layout.state.has_value());
  }
  return executor_->InstallCachePages(params.cache_slot.slot(), pages);
}

void Batcher::CommitFirstToken(internal::TaskParams params,
                               std::uint32_t first_token,
                               bool prefill_finished) {
  // Batcher::commit_first_token (disaggregated/kv_transfer.rs).
  params.tokens_left = params.tokens_left > 0 ? params.tokens_left - 1 : 0;
  (void)params.response.Push(first_token);
  if (prefill_finished ||
      (!params.ignore_eos && executor_->IsEos(first_token)) ||
      params.tokens_left == 0) {
    return;
  }

  internal::PrefillTask prefill{
      .prompt = std::deque<std::uint32_t>{first_token},
      .params = std::move(params),
      .pending_kv_export = std::nullopt,
  };
  prefill_tasks_.push_back(std::move(prefill));
}

void Batcher::CollectExportedPrefills() {
  // Batcher::collect_exported_prefills (disaggregated/kv_transfer.rs).
  if (!disagg_.has_value()) {
    return;
  }
  struct Completed {
    internal::TaskParams params;
    internal::PendingKvExport export_state;
    std::uint32_t first_token;
  };
  std::vector<Completed> completed;
  for (internal::Pipe& stage : pipe_) {
    std::size_t index = 0;
    while (index < stage.decode_tasks.size()) {
      internal::DecodeTask& task = stage.decode_tasks[index];
      auto& pending = task.pending_kv_export;
      if (!pending || !pending->first_token || task.pending_sample) {
        ++index;
        continue;
      }
      const auto token = *pending->first_token;
      if (!pending->completion.IsClosed()) {
        completed.emplace_back(std::move(task.params), std::move(*pending),
                               token);
      }
      stage.decode_tasks.erase(stage.decode_tasks.begin() +
                               static_cast<std::ptrdiff_t>(index));
    }
  }

  if (completed.empty()) {
    return;
  }
  // Every ready export has retired its sampled result. Fence all
  // producer streams once before publishing any pages to the transport
  // worker. This also covers destinations that attach after this
  // collection.
  const absl::Status fence = executor_->SynchronizeCacheWrites();
  if (!fence.ok()) {
    const std::string error = std::string(fence.message());
    for (auto& item : completed) {
      auto& export_state = item.export_state;
      const auto pending =
          disagg_->pending_destinations.find(export_state.request_id);
      if (pending != disagg_->pending_destinations.end()) {
        internal::PendingDestination entry = std::move(pending->second);
        disagg_->pending_destinations.erase(pending);
        (void)entry.reply.Send(absl::StatusOr<disagg::TransferReceipt>(
            absl::FailedPreconditionError(error)));
      }
      (void)export_state.completion.Send(
          absl::StatusOr<disagg::TransferReceipt>(
              absl::FailedPreconditionError(error)));
    }
    return;
  }

  const auto now = std::chrono::steady_clock::now();
  for (auto& [params, export_state, first_token] : completed) {
    const bool finished = params.tokens_left == 0 ||
                          (!params.ignore_eos && executor_->IsEos(first_token));
    const std::string request_id = export_state.request_id;
    internal::ExportedPrefill exported{
        .params = std::move(params),
        .completion = std::move(export_state.completion),
        .first_token = first_token,
        .finished = finished,
        .transfer_started = false,
        .expires_at = now + idle_transfer_timeout_,
    };
    disagg_->exported_prefills.insert_or_assign(request_id,
                                                std::move(exported));
    const auto pending = disagg_->pending_destinations.find(request_id);
    if (pending != disagg_->pending_destinations.end()) {
      internal::PendingDestination entry = std::move(pending->second);
      disagg_->pending_destinations.erase(pending);
      StartAttachedTransfer(request_id, entry.destination,
                            std::move(entry.reply));
    }
  }
}

}  // namespace openinfer::scheduler
