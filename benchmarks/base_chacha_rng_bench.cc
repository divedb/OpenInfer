#include <benchmark/benchmark.h>

#include <cstdint>

#include "openinfer/base/chacha_rng.h"
#include "openinfer/base/rust_rand.h"

namespace openinfer::base {
namespace {

void BM_NextU32(benchmark::State& state) {
  auto rng = ChaCha20Rng::SeedFromU64(100);

  for ([[maybe_unused]] auto _ : state) {
    benchmark::DoNotOptimize(rng.NextU32());
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_NextU32);

void BM_RandomRangeInclusiveF32(benchmark::State& state) {
  auto rng = ChaCha20Rng::SeedFromU64(100);

  for ([[maybe_unused]] auto _ : state) {
    benchmark::DoNotOptimize(RandomRangeInclusiveF32(rng, 0.0F, 1.0F));
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_RandomRangeInclusiveF32);

// Compare sequential sampling with seeking to every token independently.
void BM_SeekAndDraw(benchmark::State& state) {
  auto rng = ChaCha20Rng::SeedFromU64(100);
  std::uint64_t pos = 0;
  for ([[maybe_unused]] auto _ : state) {
    rng.SetWordPos(pos++);
    benchmark::DoNotOptimize(RandomRangeInclusiveF32(rng, 0.0F, 1.0F));
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SeekAndDraw);

void BM_SeedFromU64(benchmark::State& state) {
  std::uint64_t seed = 0;

  for ([[maybe_unused]] auto _ : state) {
    benchmark::DoNotOptimize(ChaCha20Rng::SeedFromU64(seed++));
  }
}
BENCHMARK(BM_SeedFromU64);

void BM_SetWordPos(benchmark::State& state) {
  auto rng = ChaCha20Rng::SeedFromU64(100);
  std::uint64_t pos = 0;

  for ([[maybe_unused]] auto _ : state) {
    rng.SetWordPos(pos);
    pos += 1000;
    benchmark::DoNotOptimize(rng);
  }
}
BENCHMARK(BM_SetWordPos);

}  // namespace
}  // namespace openinfer::base

BENCHMARK_MAIN();
