#include <gtest/gtest.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include "absl/log/check.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"
#include "openinfer/config/model_config.h"
#include "openinfer/engine/rope.h"
#include "support/qwen_checkpoints.h"

namespace openinfer::engine {
namespace {

using Json = nlohmann::json;

Json LoadJson(const std::string& path) {
  std::ifstream in(path);
  EXPECT_TRUE(in.good()) << path;
  return Json::parse(in);
}

std::string BitsHex(float value) {
  return absl::StrCat(
      "0x", absl::Hex(std::bit_cast<std::uint32_t>(value), absl::kZeroPad8));
}

// The port rejects a kimi_k2 config without its Kimi fields instead of
// panicking in rotary_dim; the reference tabulates it as a value.
constexpr std::string_view kIntentionalDifference = "kimi_without_kimi_fields";

void CheckQwenFactors(std::string_view checkpoint, const Json& fixture) {
  const std::string dir =
      std::string(OPENINFER_QWEN_DIR) + "/" + std::string(checkpoint);
  const auto cfg = config::ModelConfig::ParseFile(dir + "/config.json");
  ASSERT_TRUE(cfg.ok()) << cfg.status();
  const auto dim =
      checkpoint.starts_with("qwen3_5_") || checkpoint.starts_with("qwen3_6_")
          ? 64U
          : 128U;
  EXPECT_EQ(cfg->RotaryDim(), dim);
  const auto& row = fixture.at(std::to_string(dim));
  EXPECT_EQ(cfg->rope_theta, row.at("theta").get<float>());
  const auto factors = ComputeRopeFactors(*cfg);
  ASSERT_EQ(factors.size(), row.at("bits_hex").size());
  for (std::size_t i = 0; i < factors.size(); ++i) {
    EXPECT_EQ(BitsHex(factors[i]),
              "0x" + row.at("bits_hex").at(i).get<std::string>())
        << checkpoint << " index " << i;
  }
}

// Independent fixture generated from the pinned head dimensions and
// rotary fractions with glibc powf(theta, 2*i/dim), then f32 reciprocals.
TEST(RopeGoldenTest, QwenPartialAndFullRotation) {
  const auto fixture =
      LoadJson(std::string(OPENINFER_TEST_DATA_DIR) + "/qwen_rope.json");
  for (const auto checkpoint : ::openinfer::testing::kQwenCheckpoints) {
    CheckQwenFactors(checkpoint, fixture);
  }
}

config::ModelConfig ParseReferenceConfig(const Json& config_cases,
                                         const std::string& name) {
  const Json* input = nullptr;
  for (const Json& config_case : config_cases) {
    if (config_case.at("name") == name) {
      input = &config_case;
      break;
    }
  }
  CHECK(input != nullptr) << "config case missing for " << name;
  CHECK(input->at("ok").get<bool>()) << name;
  auto parsed =
      config::ModelConfig::Parse(input->at("input_json").get<std::string>());
  CHECK(parsed.ok()) << parsed.status();

  return *parsed;
}

void CheckPackedBits(const std::vector<float>& factors, const Json& expected) {
  // bits_hex packs the values in rows of sixteen 8-digit words.
  std::vector<std::string> packed;
  for (const Json& row : expected.at("bits_hex")) {
    const std::string hex = row.get<std::string>();
    ASSERT_EQ(hex.size() % 8, 0U);
    for (std::size_t offset = 0; offset < hex.size(); offset += 8) {
      packed.push_back("0x" + hex.substr(offset, 8));
    }
  }
  ASSERT_EQ(packed.size(), factors.size());
  for (std::size_t i = 0; i < factors.size(); ++i) {
    EXPECT_EQ(BitsHex(factors[i]), packed[i]) << i;
  }
}

void CheckFactors(const config::ModelConfig& cfg, const Json& expected) {
  const std::vector<float> factors = ComputeRopeFactors(cfg);

  ASSERT_EQ(factors.size(), expected.at("count").get<std::size_t>());
  ASSERT_EQ(factors.size(), expected.at("rotary_dim").get<std::size_t>() / 2);

  CheckPackedBits(factors, expected);
  // The first values double as a decimal smoke check.
  for (std::size_t i = 0;
       i < expected.at("first_values").size() && i < factors.size(); ++i) {
    EXPECT_EQ(BitsHex(factors[i]),
              expected.at("first_values")[i].at("bits").get<std::string>())
        << " first value " << i;
  }
}

void CheckScaling(const config::ModelConfig& cfg, const Json& entry) {
  // Scaling activation and the concentration factor.
  const auto& scaling_config = cfg.rope_scaling;
  const bool active = scaling_config.has_value() &&
                      std::visit(
                          [](const auto& scaling) {
                            return scaling.original_max_position_embeddings;
                          },
                          *scaling_config) < cfg.max_position_embeddings;
  EXPECT_EQ(active, entry.at("rope_scaling_active").get<bool>());
  EXPECT_EQ(BitsHex(RopeConcentrationFactor(cfg)),
            entry.at("concentration_factor").at("bits").get<std::string>());
}

TEST(RopeGoldenTest, FactorsMatchReferenceBits) {
  const Json config_cases =
      LoadJson(std::string(OPENINFER_GOLDEN_DIR) + "/config/model_config.json")
          .at("cases");
  const Json fixture =
      LoadJson(std::string(OPENINFER_GOLDEN_DIR) + "/rope/rope_factors.json");

  std::size_t compared = 0;
  for (const Json& entry : fixture.at("configs")) {
    const std::string name = entry.at("config");
    if (name == kIntentionalDifference) {
      continue;
    }
    SCOPED_TRACE(name);
    const auto cfg = ParseReferenceConfig(config_cases, name);
    CheckFactors(cfg, entry.at("factors"));
    CheckScaling(cfg, entry);
    ++compared;
  }
  EXPECT_EQ(compared, fixture.at("configs").size() - 1);
}

}  // namespace
}  // namespace openinfer::engine
