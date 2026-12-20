#include <gtest/gtest.h>

#include <fstream>
#include <optional>
#include <string>
#include <string_view>

#include "absl/status/status.h"
#include "nlohmann/json.hpp"
#include "openinfer/base/env.h"

namespace openinfer::base {
namespace {

TEST(EnvGoldenTest, BooleanGrammarOnInfireInputs) {
  std::ifstream in(std::string(OPENINFER_GOLDEN_DIR) +
                   "/kv_pages/kimi_fp8_cache_env.json");
  ASSERT_TRUE(in.good());
  const auto fixture = nlohmann::json::parse(in);
  const auto& cases = fixture.at("cases");
  ASSERT_EQ(cases.size(), 8U);

  for (const auto& entry : cases) {
    SCOPED_TRACE(entry.dump());
    const auto& raw = entry.at("value");
    const Env env =
        Env::FromLookup([&raw](std::string_view) -> std::optional<std::string> {
          if (raw.is_null()) {
            return std::nullopt;
          }
          return raw.get<std::string>();
        });
    const auto parsed = env.GetBoolOr("OPENINFER_TEST_FLAG", false);
    if (raw == "true") {
      EXPECT_TRUE(entry.at("panics").get<bool>());
      ASSERT_TRUE(parsed.ok()) << parsed.status();
      EXPECT_TRUE(*parsed);
    } else if (entry.at("panics").get<bool>()) {
      EXPECT_EQ(parsed.status().code(), absl::StatusCode::kInvalidArgument);
    } else {
      ASSERT_TRUE(parsed.ok()) << parsed.status();
      EXPECT_EQ(*parsed, entry.at("enabled").get<bool>());
    }
  }
}

TEST(EnvGoldenTest, UnsetPrefillOverrideDoesNotRejectDisaggregation) {
  const Env unset =
      Env::FromLookup([](std::string_view) { return std::nullopt; });
  const auto override_flag =
      unset.GetBoolOr("OPENINFER_MLA_PREFILL_BF16_FA3", false);
  ASSERT_TRUE(override_flag.ok()) << override_flag.status();
  EXPECT_FALSE(*override_flag);
}

}  // namespace
}  // namespace openinfer::base
