#include <benchmark/benchmark.h>

#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>

#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"
#include "openinfer/base/env.h"
#include "openinfer/tokenizer/hf_tokenizer.h"

namespace {
using Json = nlohmann::json;

// Use the original haystack and the three needle placements from the
// reference HTTP requests. Only encode is timed, excluding setup and I/O.
std::string Haystack(std::int64_t line) {
  const std::string root = OPENINFER_GOLDEN_DIR;
  if (line < 0) {
    std::ifstream input(root + "/tokenizer/corpus.json");
    const auto corpus = Json::parse(input);
    for (const auto& row : corpus.at("texts")) {
      if (row.at("id") == "haystack_full") {
        return row.at("text").get<std::string>();
      }
    }
  } else {
    std::ifstream input(root + "/schema/e2e_llama3_requests.json");
    const auto requests = Json::parse(input);
    const auto name = absl::StrCat("needle_in_haystack_line_", line);
    for (const auto& row : requests.at("cases")) {
      if (row.at("name").get<std::string>() == name) {
        return Json::parse(row.at("body").get<std::string>())
            .at("messages")
            .back()
            .at("content")
            .get<std::string>();
      }
    }
  }
  return {};
}

void BM_HaystackEncode(benchmark::State& state) {
  const auto env = openinfer::base::Env::FromProcess();
  const auto root =
      env.Get("OPENINFER_MODELS_DIR")
          .value()
          .value_or(absl::StrCat(env.Get("HOME").value().value_or(""),
                                 "/.cache/openinfer/models"));
  const std::ifstream file(root + "/llama3_1_8b/tokenizer.json",
                           std::ios::binary);
  if (!file) {
    state.SkipWithError(
        "Missing llama3_1_8b/tokenizer.json under OPENINFER_MODELS_DIR");
    return;
  }
  std::ostringstream bytes;
  bytes << file.rdbuf();
  const auto tokenizer =
      openinfer::tokenizer::HfTokenizer::FromBytes(bytes.view());
  const auto text = Haystack(state.range(0));
  if (!tokenizer.ok() || text.empty()) {
    state.SkipWithError("Cannot load the tokenizer or haystack fixture");
    return;
  }
  auto warmup = tokenizer->Encode(text);
  if (!warmup.ok()) {
    state.SkipWithError("Haystack encoding failed");
    return;
  }
  for ([[maybe_unused]] auto _ : state) {
    auto ids = tokenizer->Encode(text);
    if (!ids.ok()) {
      state.SkipWithError("Haystack encoding failed");
      break;
    }
    benchmark::DoNotOptimize(ids);
  }
  state.SetItemsProcessed(state.iterations() *
                          static_cast<std::int64_t>(warmup->size()));
  state.SetBytesProcessed(state.iterations() *
                          static_cast<std::int64_t>(text.size()));
}
BENCHMARK(BM_HaystackEncode)
    ->Arg(-1)
    ->Arg(0)
    ->Arg(2000)
    ->Arg(4000)
    ->UseRealTime()
    ->Unit(benchmark::kMillisecond);
}  // namespace

BENCHMARK_MAIN();
