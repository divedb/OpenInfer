#include "openinfer/engine/kv_geometry.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "openinfer/base/env.h"
#include "openinfer/config/model_config.h"
#include "openinfer/engine/tokens_per_page.h"

namespace openinfer::engine {
namespace {

using config::ModelConfig;

// The reference unit-test configs: a Llama 3.1 8B shape with its Llama 3
// scaling group, and the Kimi K2 dimensions.
ModelConfig Llama3MockConfig() {
  const std::string json = R"json({
    "model_type": "llama", "attention_dropout": 0.0,
    "bos_token_id": 128000, "eos_token_id": [128001, 128008, 128009],
    "hidden_act": "silu", "hidden_size": 4096,
    "initializer_range": 0.02, "intermediate_size": 14336,
    "max_position_embeddings": 131072, "mlp_bias": false,
    "num_attention_heads": 32, "num_hidden_layers": 32,
    "num_key_value_heads": 8, "rms_norm_eps": 1e-05,
    "rope_scaling": {"factor": 8.0, "low_freq_factor": 1.0,
                     "high_freq_factor": 4.0,
                     "original_max_position_embeddings": 8192},
    "rope_theta": 500000.0, "torch_dtype": "bfloat16", "use_cache": true,
    "vocab_size": 128256
  })json";
  auto config = ModelConfig::Parse(json);
  return *config;
}

ModelConfig KimiConfig() {
  const std::string json = R"json({
    "model_type": "kimi_k2", "attention_dropout": 0.0,
    "bos_token_id": 1, "eos_token_id": 2,
    "hidden_act": "silu", "hidden_size": 7168,
    "initializer_range": 0.02, "intermediate_size": 14336,
    "max_position_embeddings": 131072,
    "num_attention_heads": 64, "num_hidden_layers": 61,
    "num_key_value_heads": 1, "rms_norm_eps": 1e-05,
    "rope_theta": 50000.0, "torch_dtype": "bfloat16", "use_cache": true,
    "vocab_size": 152064,
    "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_rope_head_dim": 64,
    "qk_nope_head_dim": 128, "v_head_dim": 128,
    "n_routed_experts": 384, "n_shared_experts": 1,
    "moe_intermediate_size": 2048, "num_experts_per_tok": 8,
    "first_k_dense_replace": 1, "scoring_func": "sigmoid",
    "routed_scaling_factor": 2.5, "norm_topk_prob": true
  })json";
  return *ModelConfig::Parse(json);
}

ModelConfig HybridQwenConfig() {
  const std::string json = R"json({
    "model_type": "qwen3_5_moe", "attention_dropout": 0.0,
    "attn_output_gate": true, "eos_token_id": 248044,
    "full_attention_interval": 4, "head_dim": 256, "hidden_act": "silu",
    "hidden_size": 3072, "initializer_range": 0.02,
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
    "linear_num_key_heads": 16, "linear_num_value_heads": 64,
    "linear_value_head_dim": 128, "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 262144,
    "moe_intermediate_size": 1024, "num_attention_heads": 32,
    "num_experts": 256, "num_experts_per_tok": 8,
    "num_hidden_layers": 48, "num_key_value_heads": 2,
    "partial_rotary_factor": 0.5,
    "rms_norm_eps": 1e-06, "rope_theta": 5000000.0,
    "shared_expert_intermediate_size": 1024,
    "torch_dtype": "bfloat16", "use_cache": true, "vocab_size": 248320
  })json";
  return *ModelConfig::Parse(json);
}

TEST(KimiGeometryTest, Fp8CacheQuantizesFullLatent) {
  const ModelConfig cfg = KimiConfig();
  EXPECT_EQ(KvCacheConfig<KimiK2Arch>::CacheKeyWidth(cfg), 576U);
  EXPECT_EQ(KvCacheConfig<KimiK2Arch>::CacheKeyBytesPerToken(cfg, false),
            576U * 2);
  EXPECT_EQ(KvCacheConfig<KimiK2Arch>::CacheKeyBytesPerToken(cfg, true), 576U);
  EXPECT_EQ(KvCacheConfig<KimiK2Arch>::CacheKeyBytesPerToken(cfg, true) *
                kTokensPerPage * 61,
            2'248'704U);
  EXPECT_EQ(KvCacheConfig<KimiK2Arch>::CacheValueWidth(cfg), 0U);
  EXPECT_TRUE(KvCacheConfig<KimiK2Arch>::KvCacheReplicated());
}

TEST(KimiGeometryTest, ScratchScalesWithHeadsPerRank) {
  const ModelConfig cfg = KimiConfig();
  // kv_lora 512 + qk_rope 64 + heads/rank * (qk_nope 128 + v_head 128).
  EXPECT_EQ(KvCacheConfig<KimiK2Arch>::CacheScratchWidthPerToken(cfg, 1),
            512U + 64U + 64U * (128U + 128U));
  EXPECT_EQ(KvCacheConfig<KimiK2Arch>::CacheScratchWidthPerToken(cfg, 8),
            512U + 64U + 8U * (128U + 128U));
  // tp 0 behaves as 1.
  EXPECT_EQ(KvCacheConfig<KimiK2Arch>::CacheScratchWidthPerToken(cfg, 0),
            KvCacheConfig<KimiK2Arch>::CacheScratchWidthPerToken(cfg, 1));
}

TEST(LlamaGeometryTest, CacheAccountingStaysBf16) {
  const ModelConfig cfg = Llama3MockConfig();
  EXPECT_EQ(KvCacheConfig<Llama3Arch>::CacheKeyWidth(cfg), 1024U);
  EXPECT_EQ(KvCacheConfig<Llama3Arch>::CacheKeyBytesPerToken(cfg), 2048U);
  EXPECT_EQ(KvCacheConfig<Llama3Arch>::CacheValueWidth(cfg), 1024U);
  EXPECT_FALSE(KvCacheConfig<Llama3Arch>::CacheKeyIsRaw(cfg));
  EXPECT_EQ(KvCacheConfig<Llama3Arch>::CacheScratchWidthPerToken(cfg, 8), 0U);
}

TEST(Llama4GeometryTest, ChunkedAlignmentAndPages) {
  const std::string json = R"json({
    "model_type": "llama4_text", "attention_dropout": 0.0,
    "bos_token_id": 1, "eos_token_id": 2,
    "hidden_act": "silu", "hidden_size": 5120,
    "initializer_range": 0.02, "intermediate_size": 8192,
    "max_position_embeddings": 1048576,
    "num_attention_heads": 40, "num_hidden_layers": 48,
    "num_key_value_heads": 8, "rms_norm_eps": 1e-05,
    "rope_theta": 500000.0, "torch_dtype": "bfloat16", "use_cache": true,
    "vocab_size": 128256,
    "attention_chunk_size": 8192, "interleave_moe_layer_step": 1,
    "intermediate_size_mlp": 8192, "num_experts_per_tok": 1,
    "num_local_experts": 16, "output_router_logits": false,
    "router_aux_loss_coef": 0.001, "router_jitter_noise": 0.0,
    "use_qk_norm": true
  })json";
  const ModelConfig cfg = *ModelConfig::Parse(json);

  // 48 layers, every 4th cached: 12 cache layers.
  EXPECT_EQ(KvCacheConfig<Llama4Arch>::CachePageLayers(cfg), 12U);
  // Below the chunk boundary pages align to 4; from there on, to 1.
  EXPECT_EQ(KvCacheConfig<Llama4Arch>::CachePageAlignment(cfg, 0), 4U);
  EXPECT_EQ(KvCacheConfig<Llama4Arch>::CachePageAlignment(cfg, 8191), 4U);
  EXPECT_EQ(KvCacheConfig<Llama4Arch>::CachePageAlignment(cfg, 8192), 1U);
  EXPECT_EQ(KvCacheConfig<Llama4Arch>::CachePageAlignment(cfg, 16384), 1U);

  // Tokens below the chunk boundary are counted on every cache layer.
  EXPECT_EQ(KvCacheConfig<Llama4Arch>::CachePagesRequired(cfg, 0, 64), 4U);
  EXPECT_EQ(KvCacheConfig<Llama4Arch>::CachePagesRequired(cfg, 0, 128), 8U);
  // All 129 tokens fall below the boundary: 3 pages on every cache layer.
  EXPECT_EQ(KvCacheConfig<Llama4Arch>::CachePagesRequired(cfg, 0, 129), 12U);
  EXPECT_EQ(KvCacheConfig<Llama4Arch>::CachePagesRequired(cfg, 8192, 64), 1U);
  EXPECT_EQ(KvCacheConfig<Llama4Arch>::CachePagesRequired(cfg, 0, 8192),
            8192U / 64U * 4U);
  // A tail straddling the boundary: 32 tokens below it cost one aligned
  // page on every cache layer, the 96 above cost two plain pages.
  EXPECT_EQ(KvCacheConfig<Llama4Arch>::CachePagesRequired(cfg, 8160, 128),
            1U * 4U + 2U);
  EXPECT_FALSE(KvCacheConfig<Llama4Arch>::KvCacheReplicated());
}

TEST(QwenGeometryTest, HybridStateIsBudgetedSeparatelyFromPages) {
  const ModelConfig cfg = HybridQwenConfig();
  if (!cfg.qwen_specific) {
    FAIL();
  }
  const auto& qwen = *cfg.qwen_specific;

  // 48 layers, every 4th full attention: 12 page layers, 36 state layers.
  EXPECT_EQ(qwen.layer_types.size(), 48U);
  EXPECT_EQ(KvCacheConfig<QwenArch>::CachePageLayers(cfg), 12U);
  EXPECT_EQ(KvCacheConfig<QwenArch>::StateLayers(cfg), 36U);
}

TEST(QwenGeometryTest, FullAttentionRows) {
  const auto cfg = HybridQwenConfig();
  // GQA full-attention rows, bf16, head-sharded.
  EXPECT_EQ(KvCacheConfig<QwenArch>::CacheKeyWidth(cfg), 2U * 256U);
  EXPECT_EQ(KvCacheConfig<QwenArch>::CacheKeyBytesPerToken(cfg),
            2U * 256U * 2U);
  EXPECT_EQ(KvCacheConfig<QwenArch>::CacheValueWidth(cfg), 2U * 256U);
  EXPECT_FALSE(KvCacheConfig<QwenArch>::KvCacheReplicated());
  EXPECT_EQ(KvCacheConfig<QwenArch>::CachePageAlignment(cfg, 0), 1U);
  EXPECT_EQ(KvCacheConfig<QwenArch>::CachePagesRequired(cfg, 0, 65), 2U);
}

TEST(QwenGeometryTest, LinearLayersUseOneMatrixPerValueHead) {
  const auto cfg = HybridQwenConfig();
  if (!cfg.qwen_specific || !cfg.qwen_specific->linear_attention) {
    FAIL();
  }
  const auto& qwen = *cfg.qwen_specific;
  // Conv channels 2*16*128 + 64*128 = 12288 (the checkpoint's conv1d
  // width), kernel 4 -> 3 stored steps, bf16.
  EXPECT_EQ(qwen.linear_attention->ConvChannels(), 12288U);
  EXPECT_EQ(KvCacheConfig<QwenArch>::ConvStateBytesPerSlot(cfg, 1),
            12288U * 3U * 2U);
  // Recurrent state [64, 128, 128] in float32.
  EXPECT_EQ(KvCacheConfig<QwenArch>::RecurrentStateBytesPerSlot(cfg, 1),
            64U * 128U * 128U * 4U);
  EXPECT_EQ(KvCacheConfig<QwenArch>::HybridStateBytesPerSlot(cfg, 1),
            36U * (12288U * 3U * 2U + 64U * 128U * 128U * 4U));
}

TEST(QwenGeometryTest, TensorParallelState) {
  const auto cfg = HybridQwenConfig();
  // Rank sharding splits both head counts: conv channels quarter, as does the
  // recurrent state (one matrix per value head).
  EXPECT_EQ(KvCacheConfig<QwenArch>::ConvStateBytesPerSlot(cfg, 4),
            (2U * 4U * 128U + 16U * 128U) * 3U * 2U);
  EXPECT_EQ(KvCacheConfig<QwenArch>::RecurrentStateBytesPerSlot(cfg, 4),
            16U * 128U * 128U * 4U);
  // tp 0 behaves as 1.
  EXPECT_EQ(KvCacheConfig<QwenArch>::HybridStateBytesPerSlot(cfg, 0),
            KvCacheConfig<QwenArch>::HybridStateBytesPerSlot(cfg, 1));
}

ModelConfig UnevenQwenConfig() {
  auto cfg = HybridQwenConfig();
  if (!cfg.qwen_specific) {
    LOG(FATAL) << "missing Qwen config";
  }
  cfg.num_hidden_layers = 11;
  cfg.qwen_specific->layer_types.resize(11);
  return cfg;
}

TEST(QwenGeometryTest, ShortFirstStageAndReplicatedKvHeads) {
  const auto cfg = UnevenQwenConfig();
  auto stages = QwenStages(cfg, 8, 3);
  ASSERT_TRUE(stages.ok()) << stages.status();
  ASSERT_EQ(stages->size(), 3U);
  std::vector<std::size_t> starts;
  std::vector<std::size_t> attention;
  for (const auto& stage : *stages) {
    starts.push_back(stage.first_layer);
    attention.push_back(stage.kv_layers);
  }
  EXPECT_EQ(starts, (std::vector<std::size_t>{0, 3, 7}));
  EXPECT_EQ(attention, (std::vector<std::size_t>{0, 1, 1}));
  EXPECT_EQ(stages->front().state_layers, 3U);
}

TEST(QwenGeometryTest, ReplicatedRankBytes) {
  const auto stages = QwenStages(UnevenQwenConfig(), 8, 3);
  ASSERT_TRUE(stages.ok());
  EXPECT_EQ(stages->back().page_bytes, 64U * 1024U);
  EXPECT_EQ(stages->back().recurrent_bytes, 3U * 8 * 128 * 128 * 4);
}

TEST(QwenGeometryTest, RejectsIncompletePartitions) {
  const auto cfg = UnevenQwenConfig();
  EXPECT_FALSE(QwenStages(cfg, 3, 1).ok());
  EXPECT_FALSE(QwenStages(cfg, 8, 0).ok());
  EXPECT_FALSE(QwenStages(cfg, 8, 5).ok());
}

TEST(KimiFp8CacheEnvTest, ParsesStrictly) {
  ASSERT_EQ(ParseKimiFp8Cache(std::nullopt).status().code(),
            absl::StatusCode::kOk);
  EXPECT_EQ(*ParseKimiFp8Cache(std::nullopt), false);
  EXPECT_EQ(*ParseKimiFp8Cache(std::optional<std::string_view>("0")), false);
  EXPECT_EQ(*ParseKimiFp8Cache(std::optional<std::string_view>("1")), true);
}

TEST(KimiFp8CacheEnvTest, RejectsNonBinaryValues) {
  for (const std::string_view bad : {"", "true", "2", "01", " 1"}) {
    const auto parsed = ParseKimiFp8Cache(bad);
    ASSERT_FALSE(parsed.ok());
    EXPECT_EQ(parsed.status().code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(
        parsed.status().message(),
        absl::StrCat(kKimiFp8CacheEnv, " must be 0 or 1, got \"", bad, "\""));
  }
}

TEST(KimiFp8CacheEnvTest, ReadsThroughEnv) {
  std::string value = "1";
  const auto env = base::Env::FromLookup(
      [&value](
          std::string_view name) -> absl::StatusOr<std::optional<std::string>> {
        if (name == kKimiFp8CacheEnv) {
          return std::optional<std::string>(value);
        }
        return std::optional<std::string>();
      });
  ASSERT_TRUE(KimiFp8CacheEnabled(env).ok());
  EXPECT_EQ(*KimiFp8CacheEnabled(env), true);
  value = "bogus";
  EXPECT_EQ(KimiFp8CacheEnabled(env).status().code(),
            absl::StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace openinfer::engine
