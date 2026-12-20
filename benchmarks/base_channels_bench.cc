// Channel latency: an uncontended send/receive pair on one thread, and a
// round trip between two threads through blocking sends and receives (the
// admission path), plus TokenStream push/take.

#include <benchmark/benchmark.h>

#include <cstdint>
#include <thread>

#include "openinfer/base/bounded_queue.h"
#include "openinfer/base/token_stream.h"

namespace openinfer::base {
namespace {

void BM_BoundedQueueTrySendTryRecv(benchmark::State& state) {
  auto [sender, receiver] = BoundedQueue<std::uint64_t>::Create(256);
  std::uint64_t value = 0;

  for ([[maybe_unused]] auto _ : state) {
    benchmark::DoNotOptimize(sender.TrySend(value++));
    benchmark::DoNotOptimize(receiver.TryRecv());
  }
}
BENCHMARK(BM_BoundedQueueTrySendTryRecv);

// One iteration: main sends a value, the echo thread receives it and sends
// it back on a second queue.
void BM_BoundedQueueRoundTripBetweenThreads(benchmark::State& state) {
  auto [to_echo, echo_in] = BoundedQueue<std::uint64_t>::Create(256);
  auto [echo_out, from_echo] = BoundedQueue<std::uint64_t>::Create(256);
  std::thread echo(
      [in = std::move(echo_in), out = std::move(echo_out)]() mutable {
        while (auto value = in.Recv()) {
          if (!out.BlockingSend(*value).ok()) {
            return;
          }
        }
      });
  std::uint64_t value = 0;

  for ([[maybe_unused]] auto _ : state) {
    if (!to_echo.BlockingSend(value++).ok()) {
      state.SkipWithError("echo queue closed");
      break;
    }
    benchmark::DoNotOptimize(from_echo.Recv());
  }
  { [[maybe_unused]] const auto gone = std::move(to_echo); }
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
