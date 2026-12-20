#include <gtest/gtest.h>

#include <cstddef>
#include <fstream>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"
#include "openinfer/config/model_config.h"
#include "openinfer/config/topology.h"
#include "support/qwen_checkpoints.h"

namespace openinfer::config {
namespace {

using Json = nlohmann::json;

class TopologyGoldenTest : public ::testing::TestWithParam<std::string_view> {};

// The pinned admissible pairs come from the divisibility rules in
// tools/diff_engines/fixtures.py over TP {1,2,4,8} x PP {1,2,4}.
TEST_P(TopologyGoldenTest, AdmissiblePairsMatchPinnedMetadata) {
  const std::string dir = absl::StrCat(OPENINFER_QWEN_DIR, "/", GetParam());
  std::ifstream in(dir + "/meta.json");
  ASSERT_TRUE(in.good());
  const Json meta = Json::parse(in);
  std::set<std::pair<std::size_t, std::size_t>> expected;
  for (const Json& pair : meta.at("topologies")) {
    expected.emplace(pair.at("tp"), pair.at("pp"));
  }
  const auto config = ModelConfig::ParseFile(dir + "/config.json");
  ASSERT_TRUE(config.ok()) << config.status();

  std::set<std::pair<std::size_t, std::size_t>> admitted;
  for (const std::size_t tp : {1UZ, 2UZ, 4UZ, 8UZ}) {
    for (const std::size_t pp : {1UZ, 2UZ, 4UZ}) {
      if (CheckTopology(*config, tp, pp).ok()) {
        admitted.emplace(tp, pp);
        const auto layout = DescribeStateLayout(*config, tp, pp);
        ASSERT_TRUE(layout.ok()) << layout.status();
        EXPECT_EQ(layout->size(), pp);
        for (const Json& pair : meta.at("topologies")) {
          if (pair.at("tp") == tp && pair.at("pp") == pp) {
            EXPECT_EQ(pair.at("kv_heads_per_rank"),
                      layout->back().regions.front().shape[1]);
          }
        }
      }
    }
  }

  EXPECT_EQ(admitted, expected);
}

INSTANTIATE_TEST_SUITE_P(
    PinnedCheckpoints, TopologyGoldenTest,
    ::testing::ValuesIn(openinfer::testing::kQwenCheckpoints));

}  // namespace
}  // namespace openinfer::config
