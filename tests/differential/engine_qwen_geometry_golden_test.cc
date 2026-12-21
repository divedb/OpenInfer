#include <gtest/gtest.h>

#include <cstddef>
#include <fstream>
#include <string>

#include "nlohmann/json.hpp"
#include "openinfer/config/model_config.h"
#include "openinfer/engine/kv_geometry.h"
#include "support/qwen_checkpoints.h"

namespace openinfer::engine {
namespace {

using Json = nlohmann::json;

void CheckStateTotals(const Json& state, std::size_t tp, std::size_t conv,
                      std::size_t recurrent) {
  if (state.contains("recurrent_state")) {
    const auto& r = state.at("recurrent_state");
    const auto& c = state.at("conv_state");
    EXPECT_EQ(recurrent, r.at("layers").get<std::size_t>() *
                             r.at("heads").get<std::size_t>() / tp *
                             r.at("key_head_dim").get<std::size_t>() *
                             r.at("value_head_dim").get<std::size_t>() *
                             (r.at("dtype") == "float32" ? 4U : 2U));
    EXPECT_EQ(conv, c.at("layers").get<std::size_t>() *
                        c.at("channels").get<std::size_t>() / tp *
                        c.at("history").get<std::size_t>() * 2);
  } else {
    EXPECT_EQ(conv + recurrent, 0U);
  }
}

void CheckTopology(const config::ModelConfig& cfg, const Json& topology,
                   const Json& state) {
  const auto& kv = state.at("kv_cache");
  const auto tp = topology.at("tp").get<std::size_t>();
  const auto pp = topology.at("pp").get<std::size_t>();
  auto stages = QwenStages(cfg, tp, pp);
  ASSERT_TRUE(stages.ok()) << stages.status();
  std::size_t pages = 0;
  std::size_t conv = 0;
  std::size_t recurrent = 0;
  for (const auto& stage : *stages) {
    EXPECT_EQ(stage.row_bytes,
              4 * topology.at("kv_heads_per_rank").get<std::size_t>() *
                  kv.at("head_dim").get<std::size_t>());
    pages += stage.kv_layers;
    conv += stage.conv_bytes;
    recurrent += stage.recurrent_bytes;
  }
  EXPECT_EQ(pages, kv.at("layers"));
  CheckStateTotals(state, tp, conv, recurrent);
}

TEST(QwenGeometryGoldenTest, EveryPinnedTopologyMatchesStateMetadata) {
  for (const auto checkpoint : ::openinfer::testing::kQwenCheckpoints) {
    SCOPED_TRACE(std::string(checkpoint));
    const std::string dir =
        std::string(OPENINFER_QWEN_DIR) + "/" + std::string(checkpoint);
    auto cfg = config::ModelConfig::ParseFile(dir + "/config.json");
    ASSERT_TRUE(cfg.ok()) << cfg.status();
    std::ifstream in(dir + "/meta.json");
    const auto meta = Json::parse(in);
    const auto& state = meta.at("state");

    for (const auto& topology : meta.at("topologies")) {
      CheckTopology(*cfg, topology, state);
    }
  }
}

// The hybrid checkpoint pinned for the engine: 48 layers, every 4th full
// attention, gated DeltaNet in between. The conv channels equal the
// checkpoint's conv1d width (12288) and the state sizes follow from the
// pinned linear-attention dimensions.
TEST(QwenGeometryGoldenTest, PinnedHybridCheckpoint) {
  const auto parsed = config::ModelConfig::ParseFile(
      std::string(OPENINFER_QWEN_DIR) + "/qwen3_5_122b_a10b/config.json");
  ASSERT_TRUE(parsed.ok()) << parsed.status();
  const config::ModelConfig& cfg = *parsed;

  EXPECT_EQ(KvCacheConfig<QwenArch>::CachePageLayers(cfg), 12U);
  EXPECT_EQ(KvCacheConfig<QwenArch>::StateLayers(cfg), 36U);
  EXPECT_EQ(KvCacheConfig<QwenArch>::CacheKeyWidth(cfg), 512U);
  EXPECT_EQ(KvCacheConfig<QwenArch>::CacheKeyBytesPerToken(cfg), 1024U);
  EXPECT_EQ(KvCacheConfig<QwenArch>::ConvStateBytesPerSlot(cfg, 1), 73728U);
  EXPECT_EQ(KvCacheConfig<QwenArch>::RecurrentStateBytesPerSlot(cfg, 1),
            4'194'304U);
  EXPECT_EQ(KvCacheConfig<QwenArch>::HybridStateBytesPerSlot(cfg, 1),
            36U * (73728U + 4'194'304U));

  // Cross-check the conv width against the checkpoint's recorded tensor
  // inventory: conv1d.weight is [channels, 1, kernel].
  {
    std::ifstream in(std::string(OPENINFER_QWEN_DIR) +
                     "/qwen3_5_122b_a10b/inventory.json");
    ASSERT_TRUE(in.good());
    const Json tensors = Json::parse(in).at("tensors");
    const Json* conv = nullptr;
    for (const Json& tensor : tensors) {
      if (tensor.at(0) ==
          "model.language_model.layers.0.linear_attn.conv1d.weight") {
        conv = &tensor;
        break;
      }
    }
    ASSERT_TRUE(conv != nullptr);
    const std::size_t channels = conv->at(2)[0].get<std::size_t>();
    const std::size_t kernel = conv->at(2)[2].get<std::size_t>();
    if (!cfg.qwen_specific || !cfg.qwen_specific->linear_attention) {
      FAIL();
    }
    ASSERT_EQ(cfg.qwen_specific->linear_attention->ConvChannels(), channels);
    ASSERT_EQ(cfg.qwen_specific->linear_attention->conv_kernel_dim, kernel);
    EXPECT_EQ(KvCacheConfig<QwenArch>::ConvStateBytesPerSlot(cfg, 1),
              channels * (kernel - 1) * 2U);
  }
}

// A dense Qwen model has no per-slot state budget at all.
TEST(QwenGeometryGoldenTest, PinnedDenseCheckpointHasNoState) {
  const auto parsed = config::ModelConfig::ParseFile(
      std::string(OPENINFER_QWEN_DIR) + "/qwen3_14b/config.json");
  ASSERT_TRUE(parsed.ok()) << parsed.status();
  const config::ModelConfig& cfg = *parsed;

  EXPECT_EQ(KvCacheConfig<QwenArch>::CachePageLayers(cfg),
            cfg.num_hidden_layers);
  EXPECT_EQ(KvCacheConfig<QwenArch>::StateLayers(cfg), 0U);
  EXPECT_EQ(KvCacheConfig<QwenArch>::HybridStateBytesPerSlot(cfg, 8), 0U);
  if (!cfg.qwen_specific) {
    FAIL();
  }
  EXPECT_FALSE(cfg.qwen_specific->linear_attention.has_value());
}

}  // namespace
}  // namespace openinfer::engine
