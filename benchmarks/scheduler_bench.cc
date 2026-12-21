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

#include "absl/log/check.h"
#include "openinfer/base/token_stream.h"
#include "openinfer/engine/kv_page_manager.h"
#include "openinfer/engine/testing/mock_executor.h"
#include "openinfer/scheduler/batcher.h"
#include "openinfer/scheduler/command_queue.h"

namespace openinfer::scheduler {
namespace {

constexpr std::size_t kPromptLength = 8;
constexpr std::size_t kWindow = 128;

// The batcher, its admission queue and every response receiver: keeping
// the receivers open keeps the tasks alive. The queue lives behind a
// unique_ptr because it is neither copyable nor movable.
struct Workload {
  std::unique_ptr<Batcher> batcher;
  std::unique_ptr<CommandQueue> queue;
  std::vector<base::TokenStream::Receiver> receivers;
};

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

void Enqueue(Workload& work, std::size_t count, std::size_t prompt_len,
             std::size_t max_tokens, bool penalties) {
  for (std::size_t index = 0; index < count; ++index) {
    auto [sender, receiver] = base::TokenStream::Create();
    auto task = Task(std::move(sender), static_cast<std::uint32_t>(index),
                     prompt_len, max_tokens,
                     penalties ? std::make_optional(std::make_pair(0.4F, 1.2F))
                               : std::nullopt);
    CHECK(work.queue->TrySend(GenerateCommand{std::move(task)}).ok());
    work.receivers.push_back(std::move(receiver));
  }
}

// PP1 retires the previous batch before filling the next one. Prime the
// decode requests and size the mock for every row in the measured step.
void Prime(Workload& work, std::size_t active, std::size_t incoming,
           bool penalties) {
  auto [mock, trace] = engine::testing::MockExecutor::Create(1);
  const auto slots = active + incoming;
  mock->SetPages(engine::KvPageManager(slots, slots * 4));
  mock->SetMaxBatchSize(active + incoming * kPromptLength);
  work.batcher = std::make_unique<Batcher>(std::move(mock), BatcherOptions{});
  work.queue = std::make_unique<CommandQueue>(slots);
  work.receivers.clear();
  Enqueue(work, active, 1, kWindow + 2, penalties);
  CHECK(work.batcher->Forward(*work.queue).ok());
  CHECK_EQ(work.queue->Len(), 0U);
}

void BenchDecodeForward(benchmark::State& state, std::size_t active_tasks,
                        bool with_penalties) {
  Workload work;
  Prime(work, active_tasks, 0, with_penalties);
  // Periodically reset the mock's trace and token history outside the
  // measured interval. Every timed call submits the same number of rows.
  std::size_t steps = 0;
  for ([[maybe_unused]] auto _ : state) {
    if (steps == kWindow) {
      state.PauseTiming();
      Prime(work, active_tasks, 0, with_penalties);
      steps = 0;
      state.ResumeTiming();
    }
    CHECK(work.batcher->Forward(*work.queue).ok());
    ++steps;
  }
  state.SetItemsProcessed(state.iterations() *
                          static_cast<std::int64_t>(active_tasks));
}

void BenchPrefillForward(benchmark::State& state, std::size_t batch) {
  // One continuing request plus a fresh cohort of short prompts. Prepare
  // work outside the timer and verify each forward consumes the cohort.
  Workload work;
  Prime(work, 1, batch, false);
  std::size_t steps = 0;
  for ([[maybe_unused]] auto _ : state) {
    state.PauseTiming();
    if (steps == kWindow) {
      Prime(work, 1, batch, false);
      steps = 0;
    }
    Enqueue(work, batch, kPromptLength, 1, false);
    state.ResumeTiming();
    CHECK(work.batcher->Forward(*work.queue).ok());
    CHECK_EQ(work.queue->Len(), 0U);
    ++steps;
  }
  state.SetItemsProcessed(state.iterations() *
                          static_cast<std::int64_t>(batch));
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
