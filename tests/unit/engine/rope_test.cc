#include "openinfer/engine/rope.h"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <string>
#include <vector>

#include "absl/log/check.h"
#include "openinfer/config/model_config.h"

namespace openinfer::engine {
namespace {

using config::ModelConfig;

ModelConfig Parse(const std::string& json) {
  auto parsed = ModelConfig::Parse(json);
  CHECK(parsed.ok()) << parsed.status();
  return *parsed;
}

ModelConfig BaseConfig() {
  return Parse(R"json({
    "model_type": "llama", "attention_dropout": 0.0,
    "bos_token_id": 1, "eos_token_id": 2,
    "hidden_act": "silu", "hidden_size": 128,
    "initializer_range": 0.02, "intermediate_size": 256,
    "max_position_embeddings": 4096, "num_attention_heads": 4,
    "num_hidden_layers": 2, "num_key_value_heads": 4,
    "rms_norm_eps": 1e-05, "rope_theta": 10000.0,
    "torch_dtype": "bfloat16", "use_cache": true, "vocab_size": 128
  })json");
}

std::uint32_t Bits(float value) { return std::bit_cast<std::uint32_t>(value); }

void CheckFrequency(std::size_t i, float current, float previous) {
  // Strictly decreasing and in (0, 1].
  EXPECT_LT(current, previous);
  EXPECT_GT(current, 0.0F);
  EXPECT_LE(current, 1.0F);
  // The identity: 1 / theta^(2i / rotary_dim).
  const float expected =
      1.0F / std::pow(10000.0F, static_cast<float>(2 * i) / 32.0F);
  EXPECT_EQ(Bits(current), Bits(expected));
}

TEST(RopeTest, BaseFrequenciesFollowTheta) {
  const ModelConfig cfg = BaseConfig();
  const std::vector<float> factors = ComputeRopeFactors(cfg);

  // head_dim = 32, so 16 pairs.
  ASSERT_EQ(factors.size(), 16U);
  EXPECT_EQ(Bits(factors[0]), Bits(1.0F));
  for (std::size_t i = 1; i < factors.size(); ++i) {
    CheckFrequency(i, factors[i], factors[i - 1]);
  }
  EXPECT_EQ(RopeConcentrationFactor(cfg), 1.0F);
}

TEST(RopeTest, ScalingInactiveWhenOriginalExceedsMax) {
  ModelConfig cfg = BaseConfig();
  cfg.rope_scaling =
      config::RopeScalingLlama3{.factor = 8.0F,
                                .low_freq_factor = 1.0F,
                                .high_freq_factor = 4.0F,
                                .original_max_position_embeddings = 8192};

  // original (8192) >= max (4096): the base factors are kept.
  EXPECT_EQ(ComputeRopeFactors(cfg), ComputeRopeFactors(BaseConfig()));
  EXPECT_EQ(RopeConcentrationFactor(cfg), 1.0F);
}

TEST(RopeTest, Llama3ScalingDividesLowFrequenciesOnly) {
  ModelConfig cfg = BaseConfig();
  cfg.max_position_embeddings = 131072;
  cfg.rope_scaling =
      config::RopeScalingLlama3{.factor = 8.0F,
                                .low_freq_factor = 1.0F,
                                .high_freq_factor = 4.0F,
                                .original_max_position_embeddings = 8192};

  const std::vector<float> base = ComputeRopeFactors(BaseConfig());
  const std::vector<float> scaled = ComputeRopeFactors(cfg);
  ASSERT_EQ(scaled.size(), base.size());

  std::vector<float> expected = scaled;
  std::size_t divided = 0;
  std::size_t kept = 0;
  for (std::size_t i = 0; i < base.size(); ++i) {
    const float wave_len = 2.0F * std::numbers::pi_v<float> / base[i];
    if (wave_len > 8192.0F / 1.0F) {
      // Long waves are the low frequencies: divided by the factor.
      expected[i] = base[i] / 8.0F;
      ++divided;
    } else if (wave_len < 8192.0F / 4.0F) {
      // Short waves keep their frequency.
      expected[i] = base[i];
      ++kept;
    }
  }
  EXPECT_EQ(scaled, expected);
  EXPECT_GT(divided, 0U);
  EXPECT_GT(kept, 0U);
  EXPECT_EQ(RopeConcentrationFactor(cfg), 1.0F);
}

TEST(RopeTest, YarnConcentrationSquaresMscale) {
  ModelConfig cfg = BaseConfig();
  cfg.max_position_embeddings = 131072;
  cfg.rope_scaling =
      config::RopeScalingYarn{.beta_fast = 32.0F,
                              .beta_slow = 1.0F,
                              .factor = 16.0F,
                              .mscale = 1.0F,
                              .mscale_all_dim = 1.0F,
                              .original_max_position_embeddings = 8192};

  const float factor = RopeConcentrationFactor(cfg);
  const float mscale = 0.1F * 1.0F * std::log(16.0F) + 1.0F;
  EXPECT_EQ(Bits(factor), Bits(mscale * mscale));

  const std::vector<float> scaled = ComputeRopeFactors(cfg);
  ASSERT_EQ(scaled.size(), 16U);
  // Interpolation pulls every frequency down by at most the factor.
  const std::vector<float> base = ComputeRopeFactors(BaseConfig());
  for (std::size_t i = 0; i < base.size(); ++i) {
    EXPECT_GE(scaled[i], base[i] / 16.0F);
    EXPECT_LE(scaled[i], base[i]);
  }
}

TEST(RopeTest, KimiRotaryDimIsTheRopeHeadDim) {
  const ModelConfig cfg = Parse(R"json({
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
  })json");

  // rotary_dim = qk_rope_head_dim = 64, so 32 pairs.
  EXPECT_EQ(ComputeRopeFactors(cfg).size(), 32U);
  EXPECT_EQ(RopeConcentrationFactor(cfg), 1.0F);
}

}  // namespace
}  // namespace openinfer::engine
