#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <string>

#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "openinfer/model/safetensors.h"

namespace {

// A file of `count` one-element BF16 tensors named like per-expert MoE
// weights, the shape of the largest real headers (Qwen3-235B has 37k
// tensors per checkpoint, about 300 per shard; Kimi K2 on the order of 10^5).
std::string SyntheticFile(std::size_t count) {
  std::string header = R"({"__metadata__":{"format":"pt"})";
  for (std::size_t i = 0; i < count; ++i) {
    absl::StrAppend(&header, ",\"model.layers.", i / 384, ".mlp.experts.",
                    i % 384,
                    ".gate_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[1],"
                    "\"data_offsets\":[",
                    2 * i, ",", 2 * i + 2, "]}");
  }
  header += "}";
  while (header.size() % 8 != 0) {
    header += ' ';
  }
  std::string file(8, '\0');
  for (std::size_t i = 0; i < 8; ++i) {
    file[i] = static_cast<char>((header.size() >> (8 * i)) & 0xFF);
  }
  return file + header + std::string(2 * count, '\0');
}

void BM_ParseSafetensorsHeader(benchmark::State& state) {
  const std::string file =
      SyntheticFile(static_cast<std::size_t>(state.range(0)));
  const auto bytes = absl::MakeConstSpan(
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
      reinterpret_cast<const std::byte*>(file.data()), file.size());
  for ([[maybe_unused]] auto _ : state) {
    auto header = openinfer::model::ParseSafetensorsHeader(bytes);
    benchmark::DoNotOptimize(header);
  }
  state.SetItemsProcessed(state.iterations() * state.range(0));
  state.SetBytesProcessed(state.iterations() *
                          static_cast<std::int64_t>(file.size()));
}
BENCHMARK(BM_ParseSafetensorsHeader)
    ->Arg(300)
    ->Arg(10'000)
    ->Arg(200'000)
    ->Unit(benchmark::kMillisecond);

}  // namespace

BENCHMARK_MAIN();
