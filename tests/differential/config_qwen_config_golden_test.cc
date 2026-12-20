#include <gtest/gtest.h>

#include <cstddef>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"
#include "openinfer/config/dtype.h"
#include "openinfer/config/model_config.h"
#include "support/qwen_checkpoints.h"

namespace openinfer::config {
namespace {

using Json = nlohmann::json;

Json LoadJson(const std::string& path) {
  std::ifstream in(path);
  EXPECT_TRUE(in.good()) << path;
  return Json::parse(in);
}

class QwenConfigGoldenTest : public ::testing::TestWithParam<std::string_view> {
};

// The pinned metadata was derived from the same config.json by independent
// rules (tools/diff_engines/fixtures.py); both must agree.
TEST_P(QwenConfigGoldenTest, MatchesPinnedMetadata) {
  const std::string dir = absl::StrCat(OPENINFER_QWEN_DIR, "/", GetParam());
  const Json meta = LoadJson(dir + "/meta.json");

  const auto config = ModelConfig::ParseFile(dir + "/config.json");

  ASSERT_TRUE(config.ok()) << config.status();
  const auto& specific = config->qwen_specific;
  if (!specific) {
    FAIL() << "Expected Qwen configuration";
  }
  const QwenSpecificConfig& qwen = *specific;
  EXPECT_EQ(meta.at("model").at("dtype"),
            std::string(DTypeConfigName(config->torch_dtype)));
  EXPECT_EQ(config->TieWordEmbeddings(),
            meta.at("model").at("tie_word_embeddings"));

  const Json& mixers = meta.at("layers").at("mixers");
  const Json& ffns = meta.at("layers").at("ffns");
  ASSERT_EQ(qwen.layer_types.size(), mixers.size());
  ASSERT_EQ(qwen.ffn_kinds.size(), ffns.size());
  for (std::size_t i = 0; i < mixers.size(); ++i) {
    EXPECT_EQ(mixers[i] == "linear_attention",
              qwen.layer_types[i] == LayerMixer::kLinearAttention)
        << "layer " << i;
    EXPECT_EQ(ffns[i] == "moe", qwen.ffn_kinds[i] == FfnKind::kMoe)
        << "layer " << i;
  }

  const Json& state = meta.at("state");
  EXPECT_EQ(state.at("kv_cache").at("kv_heads"), config->num_key_value_heads);
  EXPECT_EQ(state.at("kv_cache").at("head_dim"), config->HeadDim());
  ASSERT_EQ(state.contains("conv_state"), qwen.linear_attention.has_value());
  if (qwen.linear_attention.has_value()) {
    const LinearAttentionConfig& linear = *qwen.linear_attention;
    EXPECT_EQ(state.at("conv_state").at("channels"), linear.ConvChannels());
    EXPECT_EQ(state.at("conv_state").at("history"), linear.conv_kernel_dim - 1);
    EXPECT_EQ(state.at("recurrent_state").at("dtype"),
              std::string(DTypeConfigName(linear.recurrent_state_dtype)));
    EXPECT_EQ(state.at("recurrent_state").at("heads"), linear.num_value_heads);
    EXPECT_EQ(state.at("recurrent_state").at("key_head_dim"),
              linear.key_head_dim);
    EXPECT_EQ(state.at("recurrent_state").at("value_head_dim"),
              linear.value_head_dim);
  }
}

INSTANTIATE_TEST_SUITE_P(
    PinnedCheckpoints, QwenConfigGoldenTest,
    ::testing::ValuesIn(openinfer::testing::kQwenCheckpoints));

}  // namespace
}  // namespace openinfer::config
