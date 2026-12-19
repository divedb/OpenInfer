#include <benchmark/benchmark.h>

#include <string>

#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"

// M01-T03 benchmark skeleton: proves Google Benchmark links and runs with the
// other approved libraries. Real suites arrive with their modules (§9).

namespace {

void StatusOrLoop(benchmark::State& state) {
  for ([[maybe_unused]] auto _ : state) {
    // Non-const: the const-ref DoNotOptimize overload is deprecated.
    absl::StatusOr<std::string> value = absl::StrCat("n=", state.iterations());
    benchmark::DoNotOptimize(value);
  }
}
BENCHMARK(StatusOrLoop);

void JsonParse(benchmark::State& state) {
  const std::string text = R"({"messages":[{"role":"user"}],"n":4})";
  for ([[maybe_unused]] auto _ : state) {
    nlohmann::json parsed = nlohmann::json::parse(text);
    benchmark::DoNotOptimize(parsed);
  }
}
BENCHMARK(JsonParse);

}  // namespace

BENCHMARK_MAIN();
