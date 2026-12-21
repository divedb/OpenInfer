#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <string>
#include <vector>

#include "absl/log/check.h"
#include "nlohmann/json.hpp"
#include "openinfer/config/model_config.h"
#include "openinfer/engine/kv_geometry.h"
#include "openinfer/engine/tokens_per_page.h"

namespace openinfer::engine {
namespace {

using Json = nlohmann::json;
using config::ModelConfig;

Json LoadJson(const std::string& path) {
  std::ifstream in(path);
  EXPECT_TRUE(in.good()) << path;
  return Json::parse(in);
}

// The geometry fixture tabulates the three reference architectures for
// every config case; a column reads "panics: <reason>" when the config
// lacks what that implementation unwraps.
struct GeometryCase {
  std::string name;
  ModelConfig config;
  Json geometry;
};

// The port rejects a kimi_k2 config without its Kimi fields instead of
// panicking later; the reference tabulates it as panicking.
constexpr std::string_view kIntentionalDifference = "kimi_without_kimi_fields";

std::vector<GeometryCase> LoadCases() {
  const Json config_cases =
      LoadJson(std::string(OPENINFER_GOLDEN_DIR) + "/config/model_config.json")
          .at("cases");
  const Json geometry = LoadJson(std::string(OPENINFER_GOLDEN_DIR) +
                                 "/kv_pages/kv_geometry.json");

  std::vector<GeometryCase> cases;
  for (const Json& entry : geometry.at("configs")) {
    const std::string name = entry.at("config");
    if (name == kIntentionalDifference) {
      continue;
    }
    const auto input = std::ranges::find_if(
        config_cases, [&](const Json& c) { return c.at("name") == name; });
    CHECK(input != config_cases.end()) << "config case missing for " << name;
    CHECK(input->at("ok").get<bool>()) << name;
    auto parsed =
        ModelConfig::Parse(input->at("input_json").get<std::string>());
    CHECK(parsed.ok()) << parsed.status();
    cases.push_back(GeometryCase{name, *parsed, entry});
  }
  return cases;
}

template <class Arch>
void ExpectPageMath(const ModelConfig& cfg, const Json& column,
                    const Json& probes, const Json& grid,
                    const Json& tp_sizes) {
  using G = KvCacheConfig<Arch>;
  const auto& alignments = column.at("cache_page_alignment");
  for (std::size_t i = 0; i < probes.size(); ++i) {
    const auto position = probes[i].get<std::size_t>();
    const auto& expected =
        alignments.is_array() ? alignments.at(i) : alignments;
    EXPECT_EQ(expected, G::CachePageAlignment(cfg, position)) << position;
  }
  std::vector<std::size_t> pages;
  for (const auto& probe : grid) {
    pages.push_back(G::CachePagesRequired(cfg, probe.at(0).get<std::size_t>(),
                                          probe.at(1).get<std::size_t>()));
  }
  EXPECT_EQ(column.at("cache_pages_required"), Json(pages));
  std::vector<std::size_t> scratch;
  for (const auto& tp : tp_sizes) {
    scratch.push_back(G::CacheScratchWidthPerToken(cfg, tp.get<std::size_t>()));
  }
  EXPECT_EQ(column.at("cache_scratch_width_per_token"), Json(scratch));
}

template <class Arch>
void ExpectWidths(const ModelConfig& cfg, const Json& column) {
  using G = KvCacheConfig<Arch>;
  EXPECT_EQ(column.at("cache_page_layers"), G::CachePageLayers(cfg));
  EXPECT_EQ(column.at("cache_key_width"), G::CacheKeyWidth(cfg));
  EXPECT_EQ(column.at("cache_value_width"), G::CacheValueWidth(cfg));
  EXPECT_EQ(column.at("kv_cache_replicated"), G::KvCacheReplicated());
}

template <class Arch>
void ExpectFormat(const ModelConfig& cfg, const Json& column) {
  using G = KvCacheConfig<Arch>;

  EXPECT_EQ(column.at("cache_key_bytes_per_token"),
            G::CacheKeyBytesPerToken(cfg));
  EXPECT_EQ(column.at("cache_key_is_raw"), G::CacheKeyIsRaw(cfg));
}
template <>
void ExpectFormat<KimiK2Arch>(const ModelConfig& cfg, const Json& column) {
  using G = KvCacheConfig<KimiK2Arch>;
  const auto& bytes = column.at("cache_key_bytes_per_token");
  const auto& raw = column.at("cache_key_is_raw");
  EXPECT_EQ(bytes.at("fp8_enabled"), G::CacheKeyBytesPerToken(cfg, true));
  EXPECT_EQ(bytes.at("fp8_disabled"), G::CacheKeyBytesPerToken(cfg, false));
  EXPECT_EQ(raw.at("fp8_enabled"), G::CacheKeyIsRaw(true));
  EXPECT_EQ(raw.at("fp8_disabled"), G::CacheKeyIsRaw(false));
}

template <class Arch>
void ExpectColumn(const GeometryCase& test, const Json& geometry,
                  const char* name, bool supported) {
  SCOPED_TRACE(name);
  const auto& column = test.geometry.at(name);
  ASSERT_EQ(!column.is_string(), supported);
  if (!supported) {
    return;
  }
  ExpectWidths<Arch>(test.config, column);
  ExpectFormat<Arch>(test.config, column);
  ExpectPageMath<Arch>(
      test.config, column, geometry.at("alignment_probe_positions"),
      geometry.at("pages_required_grid"), geometry.at("tp_probe_sizes"));
}

TEST(KvGeometryGoldenTest, MatchesReferenceColumns) {
  const Json geometry = LoadJson(std::string(OPENINFER_GOLDEN_DIR) +
                                 "/kv_pages/kv_geometry.json");
  const std::vector<GeometryCase> cases = LoadCases();
  ASSERT_EQ(cases.size(), 23U);
  for (const GeometryCase& test : cases) {
    SCOPED_TRACE(test.name);
    ExpectColumn<Llama3Arch>(test, geometry, "llama3", true);
    ExpectColumn<Llama4Arch>(test, geometry, "llama4",
                             test.config.NopeLayerInterval().has_value() &&
                                 test.config.llama4_specific.has_value());
    ExpectColumn<KimiK2Arch>(test, geometry, "kimi_k2",
                             test.config.kimik2_specific.has_value());
  }
}

}  // namespace
}  // namespace openinfer::engine
