// Replays the reference's batcher scheduling traces: 41 scenarios from
// tests/golden/batch_traces, each driving one Batcher with a scripted,
// recording executor whose contract mirrors the reference MockExecutor.
// Every executor call, every submitted batch row (including the per-row
// sampling draws), the delivered tokens and the page usage must match
// the recorded reference behaviour exactly.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "nlohmann/json.hpp"
#include "openinfer/base/status_macros.h"
#include "openinfer/base/token_stream.h"
#include "openinfer/disagg/protocol.h"
#include "openinfer/engine/batch_instruction.h"
#include "openinfer/engine/kv_page_manager.h"
#include "openinfer/engine/model_executor.h"
#include "openinfer/engine/testing/executor_internals.h"
#include "openinfer/engine/tokens_per_page.h"
#include "openinfer/scheduler/batcher.h"
#include "openinfer/scheduler/command_queue.h"
#include "openinfer/scheduler/testing/batcher_access.h"

#ifndef OPENINFER_GOLDEN_DIR
#define OPENINFER_GOLDEN_DIR "tests/golden"
#endif

namespace openinfer::scheduler {
namespace {

using BatcherAccess = testing::BatcherAccess;
using json = nlohmann::json;

constexpr std::uint32_t kEosToken = 42;
constexpr std::uint32_t kRowTaskHistory = 64;
constexpr int kDrainLimit = 1000;

float DecodeFloat(const json& value) {
  return absl::bit_cast<float>(static_cast<std::uint32_t>(
      std::stoul(value.at("bits").get<std::string>(), nullptr, 16)));
}

json EncodeFloat(float value) {
  return json{{"bits", absl::StrCat(
                           "0x", absl::Hex(absl::bit_cast<std::uint32_t>(value),
                                           absl::kZeroPad8))},
              {"value", static_cast<double>(value)}};
}

json EncodeState(const engine::ContinuationState& state) {
  return json{{"submitted_batch_row", state.submitted_batch_row},
              {"latest_token", state.latest_token},
              {"position", state.position},
              {"cache_slot", state.cache_slot},
              {"temperature", EncodeFloat(state.temperature)},
              {"top_k", state.top_k},
              {"top_p", EncodeFloat(state.top_p)},
              {"presence_penalty", EncodeFloat(state.presence_penalty)},
              {"repetition_penalty", EncodeFloat(state.repetition_penalty)},
              {"frequency_penalty", EncodeFloat(state.frequency_penalty)},
              {"use_penalties", state.use_penalties}};
}

json EncodeRow(const engine::BatchInstruction& row) {
  if (const auto* token = std::get_if<engine::TokenRow>(&row)) {
    return json{
        {"kind", "token"},
        {"token", token->token},
        {"position", token->position},
        {"prefill", token->prefill},
        {"temperature", EncodeFloat(token->temperature)},
        {"top_k", token->top_k},
        {"top_p", EncodeFloat(token->top_p)},
        {"rand", EncodeFloat(token->rand)},
        {"cache_slot", token->cache_slot},
        {"cache_page", token->cache_page.has_value() ? json(*token->cache_page)
                                                     : json(nullptr)},
        {"presence_penalty", token->presence_penalty.has_value()
                                 ? EncodeFloat(*token->presence_penalty)
                                 : json(nullptr)},
        {"repetition_penalty", token->repetition_penalty.has_value()
                                   ? EncodeFloat(*token->repetition_penalty)
                                   : json(nullptr)},
        {"frequency_penalty", token->frequency_penalty.has_value()
                                  ? EncodeFloat(*token->frequency_penalty)
                                  : json(nullptr)},
        {"penalty_tokens", token->penalty_tokens.has_value()
                               ? json(*token->penalty_tokens)
                               : json(nullptr)}};
  }
  const auto& cont = std::get<engine::ContinueRow>(row);
  return json{
      {"kind", "continue"},
      {"slot", cont.slot},
      {"position", cont.position},
      {"rand", EncodeFloat(cont.rand)},
      {"cache_page",
       cont.cache_page.has_value() ? json(*cont.cache_page) : json(nullptr)},
      {"penalty_tokens", cont.penalty_tokens.has_value()
                             ? json(*cont.penalty_tokens)
                             : json(nullptr)}};
}

// One delayed submission result of the scripted executor's FIFO.
struct ScriptedResult {
  std::vector<std::optional<std::uint32_t>> outputs;

  [[nodiscard]] std::size_t sampled() const { return outputs.size(); }

  [[nodiscard]] json OutputsJson() const {
    json tokens = json::array();
    for (const auto& output : outputs) {
      tokens.push_back(output.has_value() ? json(*output) : json(nullptr));
    }
    return tokens;
  }

  std::size_t CopyInto(std::span<std::uint32_t> dst) && {
    const std::size_t extent = outputs.size();
    CHECK_LE(extent, dst.size());
    for (std::size_t slot = 0; slot < outputs.size(); ++slot) {
      if (const auto& token = outputs[slot]) {
        dst[slot] = *token;
      }
    }
    return extent;
  }
};

// The scripted executor of the reference harness: same delayed
// retirement contract as MockExecutor, with every call recorded in the
// fixture's format.
class ScriptedTraceExecutor final : public engine::ModelExecutor {
 public:
  struct Config {
    std::size_t pipeline_depth = 1;
    bool pre_retirement_supported = true;
    bool explicit_continuation_state = false;
    std::size_t max_slots = 16;
    std::size_t page_cnt = 1024;
    std::size_t page_alignment = 1;
    std::size_t max_batch_sz = engine::kTokensPerPage;
    std::size_t max_task_tokens = 1024 * engine::kTokensPerPage;
    std::size_t max_task_pages = 1024;
    std::optional<std::uint32_t> fixed_sample_token;
    std::vector<std::pair<std::uint16_t, std::uint32_t>> eos_rules;
  };

  explicit ScriptedTraceExecutor(Config config)
      : config_(std::move(config)),
        pages_(config_.max_slots, config_.page_cnt) {
    CHECK_GT(config_.pipeline_depth, std::size_t{0});
    CHECK(!config_.pre_retirement_supported || config_.pipeline_depth == 1);
    pending_results_.assign(config_.pipeline_depth, ScriptedResult{});
    pages_available_ = pages_.PagesAvailable();
    min_pages_available_ = pages_available_;
  }

  // Step-scoped trace control.
  void BeginStep() {
    calls_.clear();
    min_pages_available_ = std::numeric_limits<std::size_t>::max();
  }
  [[nodiscard]] const std::vector<json>& calls() const { return calls_; }
  [[nodiscard]] std::size_t pages_available() const { return pages_available_; }
  [[nodiscard]] std::size_t min_pages_available() const {
    return min_pages_available_ == std::numeric_limits<std::size_t>::max()
               ? pages_available_
               : min_pages_available_;
  }

  bool SupportsExplicitContinuationState() const override {
    const bool supported = config_.explicit_continuation_state;
    Log(json::array({"supports_explicit_continuation_state", supported}));
    return supported;
  }

  absl::Status SetContinuationState(
      std::span<const engine::ContinuationState> states) override {
    json call = json::array({"set_continuation_state"});
    for (const engine::ContinuationState& state : states) {
      call.push_back(EncodeState(state));
    }
    Log(std::move(call));
    if (pending_continuation_states_.has_value()) {
      return InvalidExecutionConfig("stale scripted continuation state");
    }
    pending_continuation_states_.emplace(states.begin(), states.end());
    return absl::OkStatus();
  }

  absl::StatusOr<std::optional<std::size_t>> RetirePendingResult(
      std::span<std::uint32_t> dst) override {
    if (!config_.pre_retirement_supported) {
      Log(json::array({"retire_pending_result", nullptr}));
      return std::optional<std::size_t>(std::nullopt);
    }
    CHECK_EQ(config_.pipeline_depth, 1);
    if (pp1_pre_retired_) {
      // The previous forward pre-retired and then failed before
      // submitting; the reference CUDA executor rejects the hook in this
      // state.
      Log(json::array({"retire_pending_result", "error"}));
      return InvalidExecutionConfig(
          "retire_pending_result requires one pending PP1 submission");
    }
    CHECK_EQ(pending_results_.size(), 1);
    ScriptedResult retiring = std::move(pending_results_.front());
    pending_results_.pop_front();
    const json outputs = retiring.OutputsJson();
    const std::size_t extent = std::move(retiring).CopyInto(dst);
    pp1_pre_retired_ = true;
    Log(json::array({"retire_pending_result", extent, outputs}));
    return std::optional<std::size_t>(extent);
  }

  absl::StatusOr<std::size_t> Forward(
      std::span<const engine::BatchInstruction> new_batch,
      std::span<std::uint32_t> prev_result) override {
    std::optional<std::vector<engine::ContinuationState>> continuation_states =
        std::exchange(pending_continuation_states_, std::nullopt);
    if (config_.explicit_continuation_state) {
      std::span<const engine::ContinuationState> states;
      if (continuation_states) {
        states = *continuation_states;
      }
      OPENINFER_RETURN_IF_ERROR(
          engine::testing::internal::ValidateContinuationStates(
              states, new_batch, "scripted executor "));
    }

    std::vector<std::optional<std::uint32_t>> outputs;
    json sampled = json::array();
    std::vector<std::optional<std::uint16_t>> row_tasks(new_batch.size());
    for (std::size_t row = 0; row < new_batch.size(); ++row) {
      const auto* token_row = std::get_if<engine::TokenRow>(&new_batch[row]);
      const bool sampled_row = token_row == nullptr || !token_row->prefill;
      if (!sampled_row) {
        continue;
      }
      outputs.resize(row + 1);
      const auto [token, task] = TokenFor(generation_, row, new_batch);
      outputs[row] = token;
      row_tasks[row] = task;
      sampled.push_back(json::array(
          {row, token, task.has_value() ? json(*task) : json(nullptr)}));
    }
    const std::uint32_t submitted = generation_;
    for (auto it = row_tasks_.begin(); it != row_tasks_.end();) {
      if (it->first + kRowTaskHistory <= submitted) {
        it = row_tasks_.erase(it);
      } else {
        ++it;
      }
    }
    row_tasks_.emplace(submitted, std::move(row_tasks));
    pending_results_.push_back(ScriptedResult{std::move(outputs)});
    ++generation_;

    json retiring = nullptr;
    std::size_t extent = 0;
    if (pp1_pre_retired_) {
      // The pre-retirement hook already consumed the only result.
      CHECK_EQ(config_.pipeline_depth, 1);
      CHECK_EQ(pending_results_.size(), 1);
      pp1_pre_retired_ = false;
    } else {
      ScriptedResult result = std::move(pending_results_.front());
      pending_results_.pop_front();
      retiring = json{{"sampled", result.sampled()},
                      {"outputs", result.OutputsJson()}};
      extent = std::move(result).CopyInto(prev_result);
    }

    json batch = json::array();
    for (const engine::BatchInstruction& row : new_batch) {
      batch.push_back(EncodeRow(row));
    }
    json states_json = nullptr;
    if (continuation_states.has_value()) {
      states_json = json::array();
      for (const engine::ContinuationState& state : *continuation_states) {
        states_json.push_back(EncodeState(state));
      }
    }
    Log(json{{"call", "do_forward"},
             {"submission", submitted},
             {"continuation_states", std::move(states_json)},
             {"batch", std::move(batch)},
             {"sampled_rows", std::move(sampled)},
             {"retiring", std::move(retiring)},
             {"returned", extent}});
    return extent;
  }

  bool IsEos(std::uint32_t token) const override {
    const bool eos = token == kEosToken;
    Log(json::array({"is_eos", token, eos}));
    return eos;
  }

  std::size_t MaxTaskPages() const override {
    Log(json::array({"max_task_pages", config_.max_task_pages}));
    return config_.max_task_pages;
  }

  std::size_t MaxTaskTokens() const override {
    Log(json::array({"max_task_tokens", config_.max_task_tokens}));
    return config_.max_task_tokens;
  }

  std::size_t MaxBatchSize() const override {
    Log(json::array({"max_batch_sz", config_.max_batch_sz}));
    return config_.max_batch_sz;
  }

  std::size_t PipelineDepth() const override {
    Log(json::array({"pipeline_depth", config_.pipeline_depth}));
    return config_.pipeline_depth;
  }

  std::optional<engine::KvCacheSlot> ReserveSlot() override {
    std::optional<engine::KvCacheSlot> slot = pages_.ReserveSlot();
    Log(json::array({"reserve_slot",
                     slot.has_value() ? json(slot->slot()) : json(nullptr)}));
    return slot;
  }

  std::optional<engine::KvCachePage> ReservePage(
      std::size_t position) override {
    std::optional<engine::KvCachePage> page =
        pages_.ReservePageWithAlignment(config_.page_alignment);
    Log(json::array({"reserve_page", position,
                     page.has_value() ? json(page->page()) : json(nullptr)}));
    return page;
  }

  std::size_t PagesRequired(std::size_t position,
                            std::size_t remaining_prompt_len) const override {
    const std::size_t pages =
        (remaining_prompt_len + engine::kTokensPerPage - 1) /
        engine::kTokensPerPage;
    Log(json::array({"pages_required", position, remaining_prompt_len, pages}));
    return pages;
  }

  std::size_t AvailablePages() const override {
    const std::size_t available = pages_.PagesAvailable();
    Log(json::array({"availabe_pages", available}));
    return available;
  }

  std::size_t TotalPages() const override {
    const std::size_t total = pages_.TotalPages();
    Log(json::array({"total_pages", total}));
    return total;
  }

 private:
  static absl::Status InvalidExecutionConfig(const std::string& message) {
    return absl::FailedPreconditionError(
        absl::StrCat("Invalid execution configuration: ", message));
  }

  void Log(json call) const {
    calls_.push_back(std::move(call));
    pages_available_ = pages_.PagesAvailable();
    min_pages_available_ = std::min(min_pages_available_, pages_available_);
  }

  // The token sampled for one row, and the cache slot of its task. A
  // Continue row names the row its task had in its pipe's previous
  // batch; a pipe is scheduled every `pipeline_depth` submissions and
  // skips a visit while its sample is pending, so walk back through
  // that pipe's submissions.
  [[nodiscard]] std::pair<std::uint32_t, std::optional<std::uint16_t>> TokenFor(
      std::uint32_t submission, std::size_t row,
      std::span<const engine::BatchInstruction> batch) const {
    std::optional<std::uint16_t> task;
    std::uint32_t position = 0;
    if (const auto* token = std::get_if<engine::TokenRow>(&batch[row])) {
      task = token->cache_slot;
      position = token->position;
    } else {
      const auto& cont = std::get<engine::ContinueRow>(batch[row]);
      position = cont.position;
      const auto depth = static_cast<std::uint32_t>(config_.pipeline_depth);
      for (std::uint32_t back = 1; submission / depth >= back; ++back) {
        const auto it = row_tasks_.find(submission - back * depth);
        if (it == row_tasks_.end()) {
          continue;
        }
        const std::vector<std::optional<std::uint16_t>>& rows = it->second;
        if (cont.slot < rows.size() && rows[cont.slot].has_value()) {
          task = rows[cont.slot];
          break;
        }
      }
    }
    bool rule_hits = false;
    if (task.has_value()) {
      for (const auto& [slot, rule_position] : config_.eos_rules) {
        if (slot == *task && rule_position == position) {
          rule_hits = true;
          break;
        }
      }
    }
    const auto sampled = rule_hits ? kEosToken
                                   : 1'000'000 + generation_ * 10'000 +
                                         static_cast<std::uint32_t>(row);
    const auto token = config_.fixed_sample_token.value_or(sampled);
    return {token, task};
  }

  Config config_;
  engine::KvPageManager pages_;
  std::deque<ScriptedResult> pending_results_;
  std::uint32_t generation_ = 0;
  bool pp1_pre_retired_ = false;
  std::optional<std::vector<engine::ContinuationState>>
      pending_continuation_states_;
  std::map<std::uint32_t, std::vector<std::optional<std::uint16_t>>> row_tasks_;
  mutable std::vector<json> calls_;
  mutable std::size_t min_pages_available_ = 0;
  mutable std::size_t pages_available_ = 0;
};

// One admitted request the runner keeps alive.
struct LiveTask {
  std::string name;
  base::TokenStream::Receiver receiver;
  std::vector<std::uint32_t> tokens;
  bool closed = false;
};

// Drives one scenario on this thread, mirroring the reference harness's
// controller: it owns the admission queue and every response receiver.
class ScenarioRunner {
 public:
  explicit ScenarioRunner(const json& scenario)
      : scenario_(scenario),
        admission_(scenario.at("batcher").at("channel_capacity")) {
    const json& executor = scenario.at("executor");
    ScriptedTraceExecutor::Config config;
    config.pipeline_depth = executor.at("pipeline_depth");
    config.pre_retirement_supported = executor.at("pre_retirement_supported");
    config.explicit_continuation_state =
        executor.at("explicit_continuation_state");
    config.max_slots = executor.at("max_slots");
    config.page_cnt = executor.at("page_cnt");
    config.page_alignment = executor.at("page_alignment");
    config.max_batch_sz = executor.at("max_batch_sz");
    config.max_task_tokens = executor.at("max_task_tokens");
    config.max_task_pages = executor.at("max_task_pages");
    for (const json& rule : executor.at("eos_rules")) {
      config.eos_rules.emplace_back(rule.at(0), rule.at(1));
    }
    if (!executor.at("fixed_sample_token").is_null()) {
      config.fixed_sample_token =
          executor.at("fixed_sample_token").get<std::uint32_t>();
    }
    auto executor_ptr =
        std::make_unique<ScriptedTraceExecutor>(std::move(config));
    executor_ = executor_ptr.get();

    executor_->BeginStep();
    const json& batcher = scenario.at("batcher");
    BatcherOptions options;
    options.separate_prefill_jobs = batcher.at("separate_prefill_jobs");
    options.kv_admission = batcher.at("kv_admission");
    batcher_ = std::make_unique<Batcher>(
        std::unique_ptr<engine::ModelExecutor>(executor_ptr.release()),
        options);
    // The construction calls are the first recorded step.
    steps_.push_back(json{
        {"step", 0}, {"action", "construct"}, {"calls", executor_->calls()}});
  }

  void Run() {
    for (const json& step : scenario_.at("steps")) {
      const std::string& action = step.at("action");
      if (action == "construct") {
        // The runner records construction itself before replaying.
        continue;
      }
      if (action == "send") {
        DoSend(step.at("task"));
      } else if (action == "forward") {
        DoForward();
      } else if (action == "disconnect") {
        DoDisconnect(step.at("task"));
      } else if (action == "close_admission") {
        DoCloseAdmission();
      } else if (action == "drain") {
        DoDrain();
      } else {
        ADD_FAILURE() << "unknown action " << action;
      }
    }
  }

  [[nodiscard]] const std::vector<json>& steps() const { return steps_; }

 private:
  [[nodiscard]] const json& FindTask(const std::string& name) const {
    for (const json& task : scenario_.at("tasks")) {
      if (task.at("name") == name) {
        return task;
      }
    }
    ADD_FAILURE() << "unknown task " << name;
    return scenario_.at("tasks").at(0);
  }

  void DoSend(const std::string& name) {
    const json& spec = FindTask(name);
    const std::size_t prompt_len = spec.at("prompt_len");
    const auto prompt_first =
        prompt_len == 0 ? 0U : spec.at("prompt_first").get<std::uint32_t>();
    std::vector<std::uint32_t> prompt(prompt_len);
    for (std::size_t index = 0; index < prompt_len; ++index) {
      prompt[index] = prompt_first + static_cast<std::uint32_t>(index);
    }
    std::optional<float> presence_penalty;
    if (!spec.at("presence_penalty").is_null()) {
      presence_penalty = DecodeFloat(spec.at("presence_penalty"));
    }
    std::optional<float> repetition_penalty;
    if (!spec.at("repetition_penalty").is_null()) {
      repetition_penalty = DecodeFloat(spec.at("repetition_penalty"));
    }
    std::optional<float> frequency_penalty;
    if (!spec.at("frequency_penalty").is_null()) {
      frequency_penalty = DecodeFloat(spec.at("frequency_penalty"));
    }
    auto stream = base::TokenStream::Create();
    InferenceTask task{
        .prompt = std::move(prompt),
        .temperature = DecodeFloat(spec.at("temperature")),
        .top_k = spec.at("top_k"),
        .top_p = DecodeFloat(spec.at("top_p")),
        .presence_penalty = presence_penalty,
        .repetition_penalty = repetition_penalty,
        .frequency_penalty = frequency_penalty,
        .seed = spec.at("seed"),
        .response = std::move(stream.first),
        .max_tokens = spec.at("max_tokens"),
        .ignore_eos = spec.at("ignore_eos"),
    };

    std::string outcome = "closed";
    if (!admission_.IsClosed()) {
      const absl::Status sent =
          admission_.TrySend(GenerateCommand{std::move(task)});
      if (sent.ok()) {
        outcome = "queued";
      } else if (sent.code() == absl::StatusCode::kResourceExhausted) {
        outcome = "full";
      }
    }
    if (outcome == "queued") {
      live_.push_back(LiveTask{name, std::move(stream.second), {}, false});
    }
    // A refused task's receiver drops with its channel here.
    steps_.push_back(json{{"step", step_index_},
                          {"action", "send"},
                          {"task", name},
                          {"outcome", outcome}});
    ++step_index_;
  }

  void DoForward() {
    const std::size_t queued = admission_.Len();
    executor_->BeginStep();
    // The recorded steps already expand Drain into individual forwards.
    // Race each forward report against closure of all response senders.
    // The last token may still be queued while the idle batcher waits in
    // Recv(). Only collect tokens once the forward has returned.
    absl::Notification done;
    bool released = false;
    std::jthread observer([this, &done, &released] {
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(2);
      while (!admission_.IsClosed() &&
             !done.WaitForNotificationWithTimeout(absl::Milliseconds(1))) {
        if (std::ranges::all_of(live_, [](const LiveTask& task) {
              return task.closed || task.receiver.IsClosed();
            })) {
          admission_.Close();
          released = true;
          return;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
          admission_.Close();
          ADD_FAILURE() << "forward blocked with live senders at step "
                        << step_index_;
          return;
        }
      }
    });
    const absl::Status outcome = BatcherAccess::Forward(*batcher_, admission_);
    done.Notify();
    observer.join();
    if (outcome.ok()) {
      last_forward_error_.reset();
    } else {
      last_forward_error_ = std::string(outcome.message());
    }
    const std::vector<json>& calls = executor_->calls();
    const std::size_t pages_low = executor_->min_pages_available();

    std::size_t rows = 0;
    json all_continue = nullptr;
    for (const json& call : calls) {
      if (call.is_array() && !call.empty() && call.at(0) == "reserve_slot") {
        // Slot reservation bookkeeping only feeds the stats.
        continue;
      }
      if (call.is_object() && call.at("call") == "do_forward") {
        const json& batch = call.at("batch");
        rows = batch.size();
        all_continue =
            !batch.empty() &&
            std::all_of(batch.begin(), batch.end(), [](const json& row) {
              return row.at("kind") == "continue";
            });
      }
    }

    json record{{"step", step_index_},
                {"action", "forward"},
                {"queued_before", queued},
                {"calls", calls},
                {"batch_rows", rows},
                {"all_continue", all_continue},
                {"pages_available_low", pages_low},
                {"pages_available_after", executor_->pages_available()}};
    if (last_forward_error_.has_value()) {
      record["error"] = *last_forward_error_;
    }
    if (released) {
      record["admission_released"] = true;
    }
    CollectTokens(record);
    steps_.push_back(std::move(record));
    ++step_index_;
  }

  void DoDisconnect(const std::string& name) {
    for (LiveTask& task : live_) {
      if (task.name == name) {
        task.receiver.Close();
        task.closed = true;
        break;
      }
    }
    steps_.push_back(
        json{{"step", step_index_}, {"action", "disconnect"}, {"task", name}});
    ++step_index_;
  }

  void DoCloseAdmission() {
    admission_.Close();
    steps_.push_back(
        json{{"step", step_index_}, {"action", "close_admission"}});
    ++step_index_;
  }

  void DoDrain() {
    for (int bound = 0; !last_forward_error_.has_value() ||
                        *last_forward_error_ != "Sender disconnected";
         ++bound) {
      ASSERT_LT(bound, kDrainLimit) << "drain did not empty the batcher";
      DoForward();
    }
  }

  void CollectTokens(json& record) {
    json tokens = json::object();
    json released = json::array();
    for (LiveTask& task : live_) {
      if (task.closed) {
        continue;
      }
      std::vector<std::uint32_t> got;
      while (std::optional<std::uint32_t> token = task.receiver.TryNext()) {
        got.push_back(*token);
      }
      if (task.receiver.IsFinished()) {
        task.closed = true;
      }
      task.tokens.insert(task.tokens.end(), got.begin(), got.end());
      if (!got.empty()) {
        tokens[task.name] = got;
      }
      if (task.closed) {
        released.push_back(task.name);
      }
    }
    record["tokens"] = std::move(tokens);
    record["released"] = std::move(released);
  }

  const json& scenario_;
  CommandQueue admission_;
  ScriptedTraceExecutor* executor_ = nullptr;
  std::unique_ptr<Batcher> batcher_;
  std::vector<LiveTask> live_;
  std::vector<json> steps_;
  std::size_t step_index_ = 1;
  std::optional<std::string> last_forward_error_;
};

std::vector<std::string> ScenarioFiles() {
  std::ifstream index_file(std::string(OPENINFER_GOLDEN_DIR) +
                           "/batch_traces/index.json");
  json index;
  index_file >> index;
  std::vector<std::string> files;
  for (const json& scenario : index.at("scenarios")) {
    files.push_back(scenario.at("file"));
  }
  CHECK(!files.empty());
  return files;
}

// The frozen scheduler consumes fresh random words on recomputation.
// FR-B3 requires replaying the original draws. In this fixture both tasks
// have seed zero and the uninterrupted task covers every replayed position.
// Use its exact f32 bits as the independent oracle, leaving every other
// field (including call order, page ownership and tokens) unchanged.
void UseUninterruptedDraws(const json& scenario, std::vector<json>& steps) {
  ASSERT_EQ(scenario.at("tasks").size(), 2U);
  for (const auto& task : scenario.at("tasks")) {
    ASSERT_EQ(task.at("seed"), 0);
  }
  std::map<std::size_t, json> draws;
  std::size_t changed = 0;
  const auto compare_batch = [&](json& batch) {
    for (auto& row : batch) {
      auto& draw = row.at("rand");
      const auto position = row.at("position").get<std::size_t>();
      const auto [it, inserted] = draws.emplace(position, draw);
      if (!inserted && draw != it->second) {
        draw = it->second;
        ++changed;
      }
    }
  };
  for (auto& step : steps) {
    if (step.at("action") != "forward") {
      continue;
    }
    for (auto& call : step.at("calls")) {
      if (call.contains("batch")) {
        compare_batch(call.at("batch"));
      }
    }
  }
  ASSERT_EQ(draws.size(), 529U);
  ASSERT_EQ(changed, 529U);
}

class BatchTraceTest : public ::testing::TestWithParam<std::string> {};

TEST_P(BatchTraceTest, ReplaysReferenceTrace) {
  std::ifstream file(std::string(OPENINFER_GOLDEN_DIR) + "/" + GetParam());
  ASSERT_TRUE(file.good());
  // Rust writes the shortest decimal for each f32. Parse these fields
  // at their declared precision before comparing both the value and the
  // exact bit pattern. JSON otherwise widens the decimal directly to f64.
  const auto scenario =
      json::parse(file, [](int, json::parse_event_t event, json& node) {
        if (event == json::parse_event_t::object_end && node.contains("bits")) {
          node.at("value") = node.at("value").get<float>();
        }
        return true;
      });

  ScenarioRunner runner(scenario);
  runner.Run();

  std::vector<json> expected = scenario.at("steps");
  if (scenario.at("name") == "eviction_recomputes_evicted_task") {
    ASSERT_NO_FATAL_FAILURE(UseUninterruptedDraws(scenario, expected));
  }
  const std::vector<json>& actual = runner.steps();
  ASSERT_EQ(actual.size(), expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    const json& want = expected[index];
    const json& got = actual[index];
    EXPECT_EQ(got.at("step"), want.at("step")) << "step " << index;
    ASSERT_EQ(got.at("action"), want.at("action")) << "step " << index;
    const std::string& action = want.at("action");
    if (action == "send") {
      EXPECT_EQ(got.at("task"), want.at("task")) << "step " << index;
      EXPECT_EQ(got.at("outcome"), want.at("outcome")) << "step " << index;
    } else if (action == "disconnect") {
      EXPECT_EQ(got.at("task"), want.at("task")) << "step " << index;
    } else if (action == "forward") {
      EXPECT_EQ(got.at("queued_before"), want.at("queued_before"))
          << "step " << index;
      EXPECT_EQ(got.at("calls"), want.at("calls"))
          << "step " << index << " executor call trace differs";
      EXPECT_EQ(got.at("batch_rows"), want.at("batch_rows"))
          << "step " << index;
      EXPECT_EQ(got.at("all_continue"), want.at("all_continue"))
          << "step " << index;
      EXPECT_EQ(got.at("pages_available_low"), want.at("pages_available_low"))
          << "step " << index;
      EXPECT_EQ(got.at("pages_available_after"),
                want.at("pages_available_after"))
          << "step " << index;
      EXPECT_EQ(got.at("tokens"), want.at("tokens")) << "step " << index;
      EXPECT_EQ(got.at("released"), want.at("released")) << "step " << index;
      if (want.contains("error")) {
        ASSERT_TRUE(got.contains("error")) << "step " << index;
        EXPECT_EQ(got.at("error"), want.at("error")) << "step " << index;
      } else {
        EXPECT_FALSE(got.contains("error")) << "step " << index;
      }
      EXPECT_EQ(got.value("admission_released", false),
                want.value("admission_released", false))
          << "step " << index;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    ReferenceTraces, BatchTraceTest, ::testing::ValuesIn(ScenarioFiles()),
    [](const ::testing::TestParamInfo<std::string>& param) {
      std::string name = param.param;
      name = name.substr(name.find_last_of('/') + 1);
      name = name.substr(0, name.find_last_of('.'));
      return name;
    });

}  // namespace
}  // namespace openinfer::scheduler
