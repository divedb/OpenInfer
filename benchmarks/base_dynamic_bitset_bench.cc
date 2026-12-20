// DynamicBitset hot paths: the first-free search and the aligned range
// probe the KV page manager runs on every reservation.

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <optional>

#include "openinfer/base/dynamic_bitset.h"

namespace openinfer::base {
namespace {

// The first zero sits at the very end, so the search scans every word.
void BM_FindFirstZeroWorstCase(benchmark::State& state) {
  const auto size = static_cast<std::size_t>(state.range(0));
  DynamicBitset bits(size);
  bits.SetRange(0, size - 1, true);

  for ([[maybe_unused]] auto _ : state) {
    benchmark::DoNotOptimize(bits.FindFirstZero());
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size));
}
BENCHMARK(BM_FindFirstZeroWorstCase)->Arg(64)->Arg(4096)->Arg(65536);

void BM_AnyInRangeAligned(benchmark::State& state) {
  constexpr std::size_t kSize = 65536;
  const auto alignment = static_cast<std::size_t>(state.range(0));
  const DynamicBitset bits(kSize);
  std::size_t position = 0;

  for ([[maybe_unused]] auto _ : state) {
    benchmark::DoNotOptimize(bits.AnyInRange(position, position + alignment));
    position = (position + alignment) % kSize;
  }
}
BENCHMARK(BM_AnyInRangeAligned)->Arg(1)->Arg(16)->Arg(128);

void BM_ReserveAndRelease(benchmark::State& state) {
  constexpr std::size_t kSize = 65536;
  constexpr std::size_t kAlignment = 16;
  DynamicBitset bits(kSize);
  bits.SetRange(0, kSize / 2, true);

  for ([[maybe_unused]] auto _ : state) {
    const std::optional<std::size_t> first = bits.FindFirstZero();
    if (!first.has_value()) {
      state.SkipWithError("no free bit");
      break;
    }
    bits.SetRange(*first, *first + kAlignment, true);
    bits.SetRange(*first, *first + kAlignment, false);
  }
}
BENCHMARK(BM_ReserveAndRelease);

void BM_CountZeroes(benchmark::State& state) {
  const auto size = static_cast<std::size_t>(state.range(0));
  const DynamicBitset bits(size);

  for ([[maybe_unused]] auto _ : state) {
    benchmark::DoNotOptimize(bits.CountZeroes());
  }
}
BENCHMARK(BM_CountZeroes)->Arg(4096)->Arg(65536);

}  // namespace
}  // namespace openinfer::base

BENCHMARK_MAIN();
