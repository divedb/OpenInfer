#include "openinfer/config/model_config.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <string_view>

#include "absl/status/status.h"
#include "nlohmann/json.hpp"
#include "openinfer/config/dtype.h"

namespace openinfer::config {
namespace {

using Json = nlohmann::ordered_json;

// A trimmed Qwen 3.5 MoE config: four layers, the last one full attention.
Json Qwen35() {
  return Json::parse(R"({
    "architectures": ["Qwen3_5MoeForConditionalGeneration"],
    "model_type": "qwen3_5_moe",
    "tie_word_embeddings": true,
    "text_config": {
      "attention_dropout": 0.0,
      "attn_output_gate": true,
      "dtype": "bfloat16",
      "eos_token_id": 248044,
      "full_attention_interval": 4,
      "head_dim": 256,
      "hidden_act": "silu",
      "hidden_size": 2048,
      "initializer_range": 0.02,
      "layer_types": ["linear_attention", "linear_attention",
                      "linear_attention", "full_attention"],
      "linear_conv_kernel_dim": 4,
      "linear_key_head_dim": 128,
      "linear_num_key_heads": 16,
      "linear_num_value_heads": 32,
      "linear_value_head_dim": 128,
      "max_position_embeddings": 262144,
      "mlp_only_layers": [],
      "model_type": "qwen3_5_moe_text",
      "moe_intermediate_size": 512,
      "mtp_num_hidden_layers": 1,
      "num_attention_heads": 16,
      "num_experts": 256,
      "num_experts_per_tok": 8,
      "num_hidden_layers": 4,
      "num_key_value_heads": 2,
      "rms_norm_eps": 1e-06,
      "shared_expert_intermediate_size": 512,
      "use_cache": true,
      "vocab_size": 248320,
      "mamba_ssm_dtype": "float32",
      "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10],
                          "rope_type": "default", "rope_theta": 10000000,
                          "partial_rotary_factor": 0.25}
    }
  })");
}

// A trimmed Qwen3 MoE config.
Json Qwen3Moe() {
  return Json::parse(R"({
    "attention_dropout": 0.0, "bos_token_id": 151643, "decoder_sparse_step": 1,
    "eos_token_id": 151645, "head_dim": 128, "hidden_act": "silu",
    "hidden_size": 2048, "initializer_range": 0.02, "intermediate_size": 6144,
    "max_position_embeddings": 40960, "mlp_only_layers": [],
    "model_type": "qwen3_moe", "moe_intermediate_size": 768,
    "num_attention_heads": 32, "num_experts": 128, "num_experts_per_tok": 8,
    "num_hidden_layers": 4, "num_key_value_heads": 4, "rms_norm_eps": 1e-06,
    "rope_scaling": null, "rope_theta": 1000000.0, "tie_word_embeddings": false,
    "torch_dtype": "bfloat16", "use_cache": true, "vocab_size": 151936
  })");
}

absl::StatusOr<ModelConfig> Parse(const Json& json) {
  return ModelConfig::Parse(json.dump());
}

void ExpectRejected(const Json& json, std::string_view fragment) {
  const auto parsed = Parse(json);
  ASSERT_FALSE(parsed.ok()) << json.dump();
  EXPECT_EQ(parsed.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_NE(parsed.status().message().find(fragment), std::string_view::npos)
      << parsed.status().message();
}

TEST(ModelConfigTest, ParsesHybridQwen35) {
  const auto config = Parse(Qwen35());

  ASSERT_TRUE(config.ok()) << config.status();
  EXPECT_EQ(config->model_type, ModelType::kQwen3_5Moe);
  EXPECT_FALSE(config->bos_token_id.has_value());
  EXPECT_FALSE(config->intermediate_size.has_value());
  EXPECT_EQ(config->rope_theta, 1.0e7F);
  EXPECT_EQ(config->torch_dtype, DType::kBfloat16);
  EXPECT_EQ(config->RotaryDim(), 64U);
  EXPECT_TRUE(config->UseQkNorm());
  EXPECT_EQ(config->NumLocalExperts(), 256U);
  EXPECT_EQ(config->NumExpertsPerTok(), 8U);
  EXPECT_EQ(config->IntermediateSizeMlp(), 512U);
  const auto& specific = config->qwen_specific;
  if (!specific) {
    FAIL() << "Expected Qwen configuration";
  }
  const QwenSpecificConfig& qwen = *specific;
  EXPECT_TRUE(qwen.attn_output_gate);
  EXPECT_TRUE(qwen.norm_topk_prob);
  EXPECT_TRUE(qwen.mrope_interleaved);
  EXPECT_EQ(qwen.mrope_section, (std::vector<std::size_t>{11, 11, 10}));
  EXPECT_EQ(qwen.shared_expert_intermediate_size, 512U);
  EXPECT_EQ(qwen.mtp_num_hidden_layers, 1U);
  EXPECT_EQ(qwen.layer_types,
            (std::vector<LayerMixer>{
                LayerMixer::kLinearAttention, LayerMixer::kLinearAttention,
                LayerMixer::kLinearAttention, LayerMixer::kFullAttention}));
  EXPECT_EQ(qwen.ffn_kinds, std::vector<FfnKind>(4, FfnKind::kMoe));
  if (!qwen.linear_attention) {
    FAIL() << "Expected linear attention configuration";
  }
  EXPECT_EQ(qwen.linear_attention->ConvChannels(), 8192U);
  EXPECT_EQ(qwen.linear_attention->recurrent_state_dtype, DType::kFloat32);
}

TEST(ModelConfigTest, QwenTieWordEmbeddingsFallsBackToOuterObject) {
  Json json = Qwen35();

  const auto outer = Parse(json);
  json["text_config"]["tie_word_embeddings"] = false;
  const auto inner = Parse(json);

  ASSERT_TRUE(outer.ok()) << outer.status();
  ASSERT_TRUE(inner.ok()) << inner.status();
  EXPECT_TRUE(outer->TieWordEmbeddings());
  EXPECT_FALSE(inner->TieWordEmbeddings());
}

TEST(ModelConfigTest, DerivesLayerTypesFromInterval) {
  Json json = Qwen35();
  json["text_config"].erase("layer_types");

  const auto config = Parse(json);

  ASSERT_TRUE(config.ok()) << config.status();
  const auto& qwen = config->qwen_specific;
  if (!qwen) {
    FAIL() << "Expected Qwen configuration";
  }
  ASSERT_FALSE(qwen->layer_types.empty());
  EXPECT_EQ(qwen->layer_types.back(), LayerMixer::kFullAttention);
  EXPECT_EQ(qwen->layer_types.front(), LayerMixer::kLinearAttention);
}

TEST(ModelConfigTest, Qwen3MoeDefaultsAndSparseStep) {
  Json json = Qwen3Moe();

  const auto every_layer = Parse(json);
  json["decoder_sparse_step"] = 2;
  json["mlp_only_layers"] = Json::array({3});
  const auto sparse = Parse(json);

  ASSERT_TRUE(every_layer.ok()) << every_layer.status();
  const auto& defaults = every_layer->qwen_specific;
  if (!defaults) {
    FAIL() << "Expected Qwen configuration";
  }
  EXPECT_FALSE(defaults->norm_topk_prob);
  EXPECT_FALSE(defaults->attn_output_gate);
  EXPECT_EQ(every_layer->RotaryDim(), 128U);
  ASSERT_TRUE(sparse.ok()) << sparse.status();
  const auto& sparse_qwen = sparse->qwen_specific;
  if (!sparse_qwen) {
    FAIL() << "Expected Qwen configuration";
  }
  EXPECT_EQ(sparse_qwen->ffn_kinds,
            (std::vector<FfnKind>{FfnKind::kDense, FfnKind::kMoe,
                                  FfnKind::kDense, FfnKind::kDense}));
}

TEST(ModelConfigTest, DenseQwen3HasNoExperts) {
  Json json = Qwen3Moe();
  json["model_type"] = "qwen3";

  const auto config = Parse(json);

  ASSERT_TRUE(config.ok()) << config.status();
  EXPECT_FALSE(config->NumLocalExperts().has_value());
  const auto& qwen = config->qwen_specific;
  if (!qwen) {
    FAIL() << "Expected Qwen configuration";
  }
  EXPECT_EQ(qwen->ffn_kinds, std::vector<FfnKind>(4, FfnKind::kDense));
}

TEST(ModelConfigTest, RejectsInconsistentQwenConfigs) {
  struct Case {
    const char* name;
    Json json;
    std::string_view fragment;
  };
  std::vector<Case> cases;
  const auto qwen35 = [&](const char* name, auto edit,
                          std::string_view fragment) {
    Json json = Qwen35();
    edit(json["text_config"]);
    cases.push_back({name, json, fragment});
  };
  const auto qwen3 = [&](const char* name, auto edit,
                         std::string_view fragment) {
    Json json = Qwen3Moe();
    edit(json);
    cases.push_back({name, json, fragment});
  };
  qwen35(
      "layer count", [](Json& t) { t["num_hidden_layers"] = 8; },
      "layer_types has 4 entries");
  qwen35(
      "interval mismatch", [](Json& t) { t["full_attention_interval"] = 2; },
      "disagrees with full_attention_interval");
  qwen35(
      "top-k above experts", [](Json& t) { t["num_experts_per_tok"] = 300; },
      "num_experts_per_tok 300");
  qwen35(
      "kv heads", [](Json& t) { t["num_key_value_heads"] = 3; },
      "not a multiple of num_key_value_heads");
  qwen35(
      "odd rotary",
      [](Json& t) {
        t["rope_parameters"]["partial_rotary_factor"] = 0.3;
        t["rope_parameters"].erase("mrope_section");
      },
      "positive even integer");
  qwen35(
      "mrope sections",
      [](Json& t) {
        t["rope_parameters"]["mrope_section"] = Json::array({8, 8, 8});
      },
      "mrope_section covers 48");
  qwen35(
      "linear heads", [](Json& t) { t["linear_num_value_heads"] = 24; },
      "linear_num_value_heads is not a multiple");
  qwen35(
      "missing linear dims", [](Json& t) { t.erase("linear_key_head_dim"); },
      "linear_attention layers need");
  qwen35(
      "mlp-only out of range", [](Json& t) { t["mlp_only_layers"] = {9}; },
      "mlp_only_layers names layer 9");
  qwen35(
      "dense layer without width", [](Json& t) { t["mlp_only_layers"] = {0}; },
      "positive intermediate_size");
  qwen35(
      "unsupported rope type",
      [](Json& t) { t["rope_parameters"]["rope_type"] = "yarn"; },
      "unknown variant `yarn`");
  qwen35(
      "no rope theta",
      [](Json& t) { t["rope_parameters"].erase("rope_theta"); },
      "missing field `rope_theta`");
  qwen35(
      "missing experts", [](Json& t) { t.erase("num_experts"); },
      "MoE models need");
  qwen3(
      "linear layers in qwen3",
      [](Json& t) {
        t["layer_types"] = {"linear_attention", "full_attention",
                            "full_attention", "full_attention"};
      },
      "need model_type qwen3_5_moe");
  qwen3(
      "zero sparse step", [](Json& t) { t["decoder_sparse_step"] = 0; },
      "decoder_sparse_step must be positive");

  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    ExpectRejected(c.json, c.fragment);
  }
}

TEST(ModelConfigTest, NestedQwenErrorIsNotHiddenByFlatRetry) {
  Json json = Qwen35();
  json["text_config"]["num_experts_per_tok"] = 0;

  ExpectRejected(json, "num_experts_per_tok 0");
}

TEST(ModelConfigTest, RejectsTorchDtypeAndAliasTogether) {
  Json json = Qwen3Moe();
  json["dtype"] = "bfloat16";

  ExpectRejected(json, "duplicate field `torch_dtype`");
}

TEST(ModelConfigTest, ReferenceTypesStillRequireBosAndIntermediateSize) {
  Json json = Qwen3Moe();
  json["model_type"] = "llama";
  json.erase("bos_token_id");

  ExpectRejected(json, "missing field `bos_token_id`");
}

TEST(ModelConfigTest, InvalidJsonIsInvalidArgument) {
  const auto parsed = ModelConfig::Parse("{\"model_type\": ");

  EXPECT_EQ(parsed.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_NE(parsed.status().message().find("invalid JSON"),
            std::string_view::npos);
}

TEST(ModelConfigTest, ParseFileReportsMissingFile) {
  const auto parsed = ModelConfig::ParseFile("/nonexistent/config.json");

  EXPECT_EQ(parsed.status().code(), absl::StatusCode::kNotFound);
  EXPECT_NE(parsed.status().message().find("/nonexistent/config.json"),
            std::string_view::npos);
}

TEST(DTypeTest, NamesRoundTrip) {
  for (const DType dtype : {DType::kBfloat16, DType::kFloat16, DType::kFloat32,
                            DType::kFloat8E4M3, DType::kInt32, DType::kUint8,
                            DType::kUint32, DType::kUint64, DType::kCustom}) {
    EXPECT_EQ(ParseDTypeConfigName(DTypeConfigName(dtype)), dtype);
  }
  EXPECT_EQ(ByteSize(DType::kBfloat16), 2U);
  EXPECT_EQ(ByteSize(DType::kUint64), 8U);
  EXPECT_FALSE(ByteSize(DType::kCustom).has_value());
  EXPECT_EQ(DTypeDebugName(DType::kFloat8E4M3), "Float8E4M3");
  EXPECT_FALSE(ParseDTypeConfigName("u8").has_value());
}

}  // namespace
}  // namespace openinfer::config
