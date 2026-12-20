#include <benchmark/benchmark.h>

#include <cstdint>
#include <thread>

#include "openinfer/base/bounded_queue.h"
#include "openinfer/base/token_stream.h"

namespace openinfer::base {
namespace {

void BM_BoundedQueueTrySendTryRecv(benchmark::State& state) {
  BoundedQueue<std::uint64_t> queue(256);
  std::uint64_t value = 0;

  for ([[maybe_unused]] auto _ : state) {
    benchmark::DoNotOptimize(queue.TrySend(value++));
    benchmark::DoNotOptimize(queue.TryRecv());
  }
}
BENCHMARK(BM_BoundedQueueTrySendTryRecv);

// One iteration: main sends a value, the echo thread receives it and sends
// it back on a second queue.
void BM_BoundedQueueRoundTripBetweenThreads(benchmark::State& state) {
  BoundedQueue<std::uint64_t> to_echo(256);
  BoundedQueue<std::uint64_t> from_echo(256);
  std::thread echo([&] {
    while (auto value = to_echo.Recv()) {
      if (!from_echo.TrySend(*value).ok()) {
        break;
      }
    }
    from_echo.Close();
  });
  std::uint64_t value = 0;

  for ([[maybe_unused]] auto _ : state) {
    // Only one round trip is in flight, so both sends have space.
    if (!to_echo.TrySend(value).ok() || from_echo.Recv() != value) {
      state.SkipWithError("echo round trip failed");
      break;
    }
    ++value;
  }
  to_echo.Close();
  echo.join();
}
BENCHMARK(BM_BoundedQueueRoundTripBetweenThreads)->UseRealTime();

void BM_TokenStreamPushTryNext(benchmark::State& state) {
  auto [sender, receiver] = TokenStream::Create();
  std::uint32_t token = 0;

  for ([[maybe_unused]] auto _ : state) {
    benchmark::DoNotOptimize(sender.Push(token++));
    benchmark::DoNotOptimize(receiver.TryNext());
  }
}
BENCHMARK(BM_TokenStreamPushTryNext);

}  // namespace
}  // namespace openinfer::base

BENCHMARK_MAIN();
