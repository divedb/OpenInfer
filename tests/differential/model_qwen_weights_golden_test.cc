#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"
#include "openinfer/config/model_config.h"
#include "openinfer/model/dtype.h"
#include "openinfer/model/qwen_weights.h"
#include "support/qwen_checkpoints.h"

namespace openinfer::model {
namespace {

using Json = nlohmann::json;

class QwenWeightsGoldenTest
    : public ::testing::TestWithParam<std::string_view> {};

// The manifest derived from config.json must equal the checkpoint's text
// tensors exactly: same names, shapes and accepted dtypes; the vision tower
// and multi-token-prediction head are the only other tensors.
TEST_P(QwenWeightsGoldenTest, ManifestEqualsPinnedInventory) {
  const std::string dir = absl::StrCat(OPENINFER_QWEN_DIR, "/", GetParam());
  std::ifstream in(dir + "/inventory.json");
  ASSERT_TRUE(in.good());
  const Json inventory = Json::parse(in);
  std::map<std::string, std::pair<std::string, std::vector<std::size_t>>> text;
  std::size_t other = 0;
  for (const Json& row : inventory.at("tensors")) {
    const std::string name = row[0];
    if (name.starts_with("model.visual.") || name.starts_with("mtp.")) {
      ++other;
      continue;
    }
    text[name] = {row[1].get<std::string>(),
                  row[2].get<std::vector<std::size_t>>()};
  }
  const auto config = config::ModelConfig::ParseFile(dir + "/config.json");
  ASSERT_TRUE(config.ok()) << config.status();

  const auto manifest = QwenTextWeights(*config);

  ASSERT_TRUE(manifest.ok()) << manifest.status();
  EXPECT_EQ(manifest->size(), text.size()) << other << " non-text tensors";
  for (const ExpectedTensor& want : *manifest) {
    const auto it = text.find(want.name);
    ASSERT_NE(it, text.end()) << "missing " << want.name;
    EXPECT_EQ(it->second.second, want.shape) << want.name;
    const auto dtype = ParseSafetensorsDtype(it->second.first);
    ASSERT_TRUE(dtype.has_value());
    EXPECT_NE(std::ranges::find(want.dtypes, *dtype), want.dtypes.end())
        << want.name;
  }
}

INSTANTIATE_TEST_SUITE_P(
    PinnedCheckpoints, QwenWeightsGoldenTest,
    ::testing::ValuesIn(openinfer::testing::kQwenCheckpoints));

}  // namespace
}  // namespace openinfer::model
