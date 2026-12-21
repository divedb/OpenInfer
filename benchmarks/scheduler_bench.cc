// Host scheduling overhead per `Batcher::Forward`, measured against a
// contract-accurate zero-latency mock executor: decode-heavy and
// prefill-heavy mixes at several active-task counts, with and without
// penalties.

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "openinfer/base/token_stream.h"
#include "openinfer/engine/kv_page_manager.h"
#include "openinfer/engine/model_executor.h"
#include "openinfer/engine/testing/mock_executor.h"
#include "openinfer/engine/tokens_per_page.h"
#include "openinfer/scheduler/batcher.h"
#include "openinfer/scheduler/command_queue.h"
#include "openinfer/scheduler/testing/batcher_access.h"

namespace openinfer::scheduler {
namespace {

using testing::BatcherAccess;

// The batcher, its admission queue and every response receiver: keeping
// the receivers open keeps the tasks alive. The queue lives behind a
// unique_ptr because it is neither copyable nor movable.
struct Workload {
  std::unique_ptr<Batcher> batcher;
  std::unique_ptr<CommandQueue> queue;
  std::vector<base::TokenStream::Receiver> receivers;
};

// The mock's default pool is 16 slots; the larger workloads need room.
engine::KvPageManager LargePool() {
  return engine::KvPageManager(1100, 20 * 1024);
}

// One never-stopping task over the given response stream.
InferenceTask Task(base::TokenStream::Sender response, std::uint32_t token,
                   std::size_t prompt_len, std::size_t max_tokens,
                   std::optional<std::pair<float, float>> penalties) {
  InferenceTask task{
      .prompt = std::vector<std::uint32_t>(prompt_len, token),
      .temperature = 0.7F,
      .top_k = std::numeric_limits<std::uint32_t>::max(),
      .top_p = 0.9F,
      .presence_penalty =
          penalties ? std::optional<float>(penalties->first) : std::nullopt,
      .repetition_penalty =
          penalties ? std::optional<float>(penalties->second) : std::nullopt,
      .frequency_penalty = std::nullopt,
      .seed = 0,
      .response = std::move(response),
      .max_tokens = max_tokens,
      .ignore_eos = true,
  };
  return task;
}

// `active_tasks` one-token prompts that never stop generating: after the
// two priming forwards every measured forward is pure decode scheduling.
Workload MakeDecodeHeavy(std::size_t active_tasks,
                         std::optional<std::pair<float, float>> penalties) {
  auto mock = engine::testing::MockExecutor::Create(2, std::nullopt);
  mock.first->SetPages(LargePool());
  Workload workload;
  workload.queue = std::make_unique<CommandQueue>(active_tasks);
  workload.batcher = std::make_unique<Batcher>(
      std::unique_ptr<engine::ModelExecutor>(std::move(mock.first)),
      BatcherOptions{});
  for (std::size_t index = 0; index < active_tasks; ++index) {
    auto stream = base::TokenStream::Create();
    InferenceTask task =
        Task(std::move(stream.first), static_cast<std::uint32_t>(index), 1,
             std::numeric_limits<std::size_t>::max(), penalties);
    CHECK(workload.queue->TrySend(GenerateCommand{std::move(task)}).ok());
    workload.receivers.push_back(std::move(stream.second));
  }
  CHECK(BatcherAccess::Forward(*workload.batcher, *workload.queue).ok());
  CHECK(BatcherAccess::Forward(*workload.batcher, *workload.queue).ok());
  return workload;
}

void BenchDecodeForward(benchmark::State& state, std::size_t active_tasks,
                        bool with_penalties) {
  Workload workload = MakeDecodeHeavy(
      active_tasks, with_penalties
                        ? std::make_optional(std::make_pair(0.4F, 1.2F))
                        : std::nullopt);
  for (auto _ : state) {
    absl::Status status =
        BatcherAccess::Forward(*workload.batcher, *workload.queue);
    if (!status.ok()) {
      state.SkipWithError("forward failed");
      break;
    }
  }
  state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                          static_cast<std::int64_t>(active_tasks));
  state.SetLabel(std::to_string(active_tasks) + " active tasks" +
                 (with_penalties ? ", penalties" : ""));
}

// A prefill-heavy mix: short prompts keep arriving while an anchored
// decode tail runs, so every forward admits and chunks prefill work.
void BenchPrefillForward(benchmark::State& state, std::size_t batch) {
  auto mock = engine::testing::MockExecutor::Create(2, std::nullopt);
  mock.first->SetPages(LargePool());
  Workload workload;
  workload.queue = std::make_unique<CommandQueue>(batch * 16);
  workload.batcher = std::make_unique<Batcher>(
      std::unique_ptr<engine::ModelExecutor>(std::move(mock.first)),
      BatcherOptions{});
  {
    // The anchor never finishes, so the batcher never goes idle.
    auto stream = base::TokenStream::Create();
    InferenceTask anchor =
        Task(std::move(stream.first), 999, 1,
             std::numeric_limits<std::size_t>::max(), std::nullopt);
    CHECK(workload.queue->TrySend(GenerateCommand{std::move(anchor)}).ok());
    workload.receivers.push_back(std::move(stream.second));
    CHECK(BatcherAccess::Forward(*workload.batcher, *workload.queue).ok());
    CHECK(BatcherAccess::Forward(*workload.batcher, *workload.queue).ok());
  }
  for (auto _ : state) {
    for (std::size_t index = 0; index < batch; ++index) {
      auto stream = base::TokenStream::Create();
      InferenceTask task =
          Task(std::move(stream.first), static_cast<std::uint32_t>(index), 8, 1,
               std::nullopt);
      CHECK(workload.queue->TrySend(GenerateCommand{std::move(task)}).ok());
      workload.receivers.push_back(std::move(stream.second));
    }
    // Each round of short prompts needs a few forwards to retire.
    for (int step = 0; step < 8; ++step) {
      absl::Status status =
          BatcherAccess::Forward(*workload.batcher, *workload.queue);
      if (!status.ok()) {
        state.SkipWithError("forward failed");
        break;
      }
    }
  }
  state.SetItemsProcessed(static_cast<std::int64_t>(state.iterations()) *
                          static_cast<std::int64_t>(batch));
  state.SetLabel("prefill-heavy, " + std::to_string(batch) +
                 " new prompts per iteration");
}

BENCHMARK_CAPTURE(BenchDecodeForward, 1_task, 1, false);
BENCHMARK_CAPTURE(BenchDecodeForward, 64_tasks, 64, false);
BENCHMARK_CAPTURE(BenchDecodeForward, 512_tasks, 512, false);
BENCHMARK_CAPTURE(BenchDecodeForward, 1024_tasks, 1024, false);
BENCHMARK_CAPTURE(BenchDecodeForward, 1024_tasks_penalties, 1024, true);
BENCHMARK_CAPTURE(BenchPrefillForward, 64_new, 64);
BENCHMARK_CAPTURE(BenchPrefillForward, 512_new, 512);

}  // namespace
}  // namespace openinfer::scheduler

BENCHMARK_MAIN();
