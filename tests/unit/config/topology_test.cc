#include "openinfer/config/topology.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "openinfer/config/model_config.h"

namespace openinfer::config {
namespace {

ModelConfig Hybrid() {
  auto config = ModelConfig::Parse(R"({
    "model_type": "qwen3_5_moe",
    "text_config": {
      "attention_dropout": 0.0, "dtype": "bfloat16", "eos_token_id": 2,
      "full_attention_interval": 4, "head_dim": 256, "hidden_act": "silu",
      "hidden_size": 2048, "initializer_range": 0.02, "linear_conv_kernel_dim": 4,
      "linear_key_head_dim": 128, "linear_num_key_heads": 16,
      "linear_num_value_heads": 32, "linear_value_head_dim": 128,
      "max_position_embeddings": 262144, "model_type": "qwen3_5_moe_text",
      "moe_intermediate_size": 512, "num_attention_heads": 16, "num_experts": 256,
      "num_experts_per_tok": 8, "num_hidden_layers": 8, "num_key_value_heads": 2,
      "rms_norm_eps": 1e-06, "shared_expert_intermediate_size": 512,
      "use_cache": true, "vocab_size": 248320, "mamba_ssm_dtype": "float32",
      "rope_parameters": {"rope_type": "default", "rope_theta": 10000000,
                          "partial_rotary_factor": 0.25}
    }
  })");
  EXPECT_TRUE(config.ok()) << config.status();
  return *config;
}

TEST(TopologyTest, StageLayerCountsFollowReverseChunks) {
  EXPECT_EQ(StageLayerCounts(40, 1), (std::vector<std::size_t>{40}));
  EXPECT_EQ(StageLayerCounts(40, 3), (std::vector<std::size_t>{12, 14, 14}));
  EXPECT_EQ(StageLayerCounts(61, 2), (std::vector<std::size_t>{30, 31}));
  EXPECT_EQ(StageLayerCounts(94, 4),
            (std::vector<std::size_t>{22, 24, 24, 24}));
  // ceil(10 / 6) = 2 gives five chunks: six stages cannot be filled.
  EXPECT_EQ(StageLayerCounts(10, 6).size(), 5U);
  EXPECT_TRUE(StageLayerCounts(0, 2).empty());
}

TEST(TopologyTest, CheckTopologyNamesTheDimension) {
  const ModelConfig config = Hybrid();

  EXPECT_TRUE(CheckTopology(config, 8, 4).ok());
  // KV heads replicate past two ranks; 32 linear value heads still split.
  EXPECT_TRUE(CheckTopology(config, 4, 1).ok());
  const absl::Status tp32 = CheckTopology(config, 32, 1);
  const absl::Status pp6 = CheckTopology(config, 1, 6);

  EXPECT_EQ(tp32.code(), absl::StatusCode::kFailedPrecondition);
  EXPECT_NE(tp32.message().find("num_attention_heads 16"), std::string::npos)
      << tp32;
  EXPECT_EQ(pp6.code(), absl::StatusCode::kFailedPrecondition);
  EXPECT_EQ(CheckTopology(config, 0, 1).code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(TopologyTest, DescribesHybridStateLayout) {
  const auto layout = DescribeStateLayout(Hybrid(), 4, 2);

  ASSERT_TRUE(layout.ok()) << layout.status();
  ASSERT_EQ(layout->size(), 2U);
  const StageStateLayout& first = (*layout)[0];
  EXPECT_EQ(first.layers, (std::vector<std::size_t>{0, 1, 2, 3}));
  ASSERT_EQ(first.regions.size(), 3U);
  const StateRegion& kv = first.regions[0];
  EXPECT_EQ(kv.kind, StateRegionKind::kKvCache);
  EXPECT_EQ(kv.layers, (std::vector<std::size_t>{3}));
  EXPECT_EQ(kv.shape,
            (std::vector<std::size_t>{2, 1, 256}));  // replicated head
  EXPECT_EQ(kv.bytes_per_layer, 2U * 1 * 256 * 2);
  const StateRegion& conv = first.regions[1];
  EXPECT_EQ(conv.kind, StateRegionKind::kConvState);
  EXPECT_EQ(conv.layers, (std::vector<std::size_t>{0, 1, 2}));
  EXPECT_EQ(conv.shape, (std::vector<std::size_t>{2048, 3}));
  EXPECT_EQ(conv.bytes_per_layer, 2048U * 3 * 2);
  const StateRegion& recurrent = first.regions[2];
  EXPECT_EQ(recurrent.kind, StateRegionKind::kRecurrentState);
  EXPECT_EQ(recurrent.dtype, DType::kFloat32);
  EXPECT_EQ(recurrent.shape, (std::vector<std::size_t>{8, 128, 128}));
  EXPECT_EQ(recurrent.bytes_per_layer, 8U * 128 * 128 * 4);
  EXPECT_EQ((*layout)[1].layers, (std::vector<std::size_t>{4, 5, 6, 7}));
}

TEST(TopologyTest, StateLayoutNeedsQwenAndValidTopology) {
  ModelConfig llama = Hybrid();
  llama.qwen_specific.reset();
  llama.model_type = ModelType::kLlama;

  EXPECT_EQ(DescribeStateLayout(llama, 1, 1).status().code(),
            absl::StatusCode::kFailedPrecondition);
  EXPECT_EQ(DescribeStateLayout(Hybrid(), 3, 1).status().code(),
            absl::StatusCode::kFailedPrecondition);
}

}  // namespace
}  // namespace openinfer::config
