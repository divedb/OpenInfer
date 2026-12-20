#include "openinfer/model/model_bundle.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "absl/base/log_severity.h"
#include "absl/log/log_sink.h"
#include "absl/log/log_sink_registry.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "nlohmann/json.hpp"
#include "openinfer/base/bfloat16.h"
#include "openinfer/config/model_config.h"
#include "openinfer/model/dtype.h"
#include "openinfer/model/weight_manifest.h"
#include "support/model_test_files.h"

namespace openinfer::model {
namespace {

using testing::ReadTestFile;
using testing::SafetensorsBytes;
using testing::TempDir;
using testing::TestTensor;
using testing::Zeros;

std::string MockBundle(std::string_view name) {
  return absl::StrCat(OPENINFER_TEST_DATA_DIR, "/", name);
}

// The tensor data of the mock bundles, as the reference test asserts it.
void ExpectMockTensors(const ModelBundle& bundle) {
  struct Expected {
    const char* name;
    std::vector<std::size_t> shape;
    std::vector<float> values;
  };
  for (const Expected& e :
       std::vector<Expected>{{"tensor1", {2, 2}, {1, 2, 3, 4}},
                             {"tensor2", {2, 3}, {5, 6, 7, 8, 9, 10}},
                             {"tensor3", {1, 2}, {1, 2}}}) {
    SCOPED_TRACE(e.name);
    const auto tensor = bundle.GetCheckedTensor(e.name, e.shape);
    ASSERT_TRUE(tensor.ok()) << tensor.status();
    const auto data = tensor->Data<base::BFloat16>();
    ASSERT_TRUE(data.ok()) << data.status();
    ASSERT_EQ(data->size(), e.values.size());
    for (std::size_t i = 0; i < e.values.size(); ++i) {
      EXPECT_EQ((*data)[i].ToFloat(), e.values[i]);
    }
  }
  EXPECT_EQ(bundle.size(), 24U);
}

TEST(ModelBundleTest, OpensLlama3MockBundle) {
  const auto bundle = ModelBundle::Open(MockBundle("llama3-mock-bundle"));

  ASSERT_TRUE(bundle.ok()) << bundle.status();
  ExpectMockTensors(*bundle);
  config::ModelConfig expected;
  expected.model_type = config::ModelType::kLlama;
  expected.attention_dropout = 0.0F;
  expected.bos_token_id = 128000;
  expected.eos_token_id = {128001, 128008, 128009};
  expected.hidden_size = 4096;
  expected.initializer_range = 0.02F;
  expected.intermediate_size = 14336;
  expected.max_position_embeddings = 131072;
  expected.mlp_bias = false;
  expected.num_attention_heads = 32;
  expected.num_hidden_layers = 32;
  expected.num_key_value_heads = 8;
  expected.rms_norm_eps = 1e-05F;
  expected.rope_scaling =
      config::RopeScalingLlama3{.factor = 8.0F,
                                .low_freq_factor = 1.0F,
                                .high_freq_factor = 4.0F,
                                .original_max_position_embeddings = 8192};
  expected.rope_theta = 500000.0F;
  expected.torch_dtype = config::DType::kBfloat16;
  expected.use_cache = true;
  expected.vocab_size = 128256;
  expected.llama3_specific =
      config::Llama3SpecificConfig{.tie_word_embeddings = false};
  EXPECT_EQ(bundle->config(), expected);
  EXPECT_EQ(bundle->tokenizer_path(),
            MockBundle("llama3-mock-bundle") + "/tokenizer.json");
  EXPECT_FALSE(bundle->chat_template().has_value());
}

TEST(ModelBundleTest, OpensLlama4MockBundle) {
  const auto bundle = ModelBundle::Open(MockBundle("llama4-mock-bundle"));

  ASSERT_TRUE(bundle.ok()) << bundle.status();
  ExpectMockTensors(*bundle);
  const config::ModelConfig& c = bundle->config();
  EXPECT_EQ(c.model_type, config::ModelType::kLlama4Text);
  EXPECT_EQ(c.head_dim, 128U);
  EXPECT_FALSE(c.mlp_bias.has_value());
  EXPECT_FALSE(c.llama3_specific.has_value());
  EXPECT_EQ(c.llama4_specific,
            (config::Llama4SpecificConfig{.attention_chunk_size = 8192,
                                          .interleave_moe_layer_step = 1,
                                          .intermediate_size_mlp = 16384,
                                          .num_experts_per_tok = 1,
                                          .num_local_experts = 16,
                                          .output_router_logits = false,
                                          .router_aux_loss_coef = 0.001F,
                                          .router_jitter_noise = 0.0F,
                                          .use_qk_norm = true}));
}

TEST(ModelBundleTest, SortedTensorNamesAndConfigOverride) {
  auto bundle = ModelBundle::Open(MockBundle("llama3-mock-bundle"));
  ASSERT_TRUE(bundle.ok()) << bundle.status();

  bundle->config_mut().max_position_embeddings = 4096;

  EXPECT_EQ(bundle->SortedTensorNames(),
            (std::vector<std::string>{"tensor1", "tensor2", "tensor3"}));
  EXPECT_EQ(bundle->config().max_position_embeddings, 4096U);
}

TEST(ModelBundleTest, GetCheckedTensorErrors) {
  const auto bundle = ModelBundle::Open(MockBundle("llama3-mock-bundle"));
  ASSERT_TRUE(bundle.ok()) << bundle.status();

  const std::vector<std::size_t> wrong = {2, 3};
  const auto shape = bundle->GetCheckedTensor("tensor1", wrong);
  const auto missing = bundle->GetCheckedTensor("missing", wrong);

  EXPECT_EQ(shape.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(
      shape.status().message(),
      "expecting tensor of shape [2, 2] but found tensor of shape [2, 3]");
  EXPECT_EQ(missing.status().code(), absl::StatusCode::kNotFound);
  EXPECT_EQ(missing.status().message(),
            "tensor missing not found in directory");
}

class BundleDirTest : public ::testing::Test {
 protected:
  void WriteLlama3(bool config = true, bool tokenizer = true,
                   bool shard = true) {
    const std::string base = MockBundle("llama3-mock-bundle");
    if (config) dir_.Write("config.json", ReadTestFile(base + "/config.json"));
    if (tokenizer)
      dir_.Write("tokenizer.json", ReadTestFile(base + "/tokenizer.json"));
    if (shard) {
      dir_.Write("model.safetensors",
                 ReadTestFile(base + "/model0001.safetensors"));
    }
  }

  absl::StatusOr<ModelBundle> Open() const {
    return ModelBundle::Open(dir_.path().string());
  }

  TempDir dir_;
};

TEST_F(BundleDirTest, MissingFilesAreReportedInReferenceOrder) {
  EXPECT_EQ(Open().status().message(),
            "missing configuration file config.json");
  WriteLlama3(/*config=*/false);
  EXPECT_EQ(Open().status().message(),
            "missing configuration file config.json");
  WriteLlama3(/*config=*/true, /*tokenizer=*/false);
  std::filesystem::remove(dir_.path() / "tokenizer.json");
  EXPECT_EQ(Open().status().message(),
            "missing configuration file tokenizer.json");
  WriteLlama3(true, true, false);
  std::filesystem::remove(dir_.path() / "model.safetensors");
  EXPECT_EQ(Open().status().code(), absl::StatusCode::kNotFound);
  EXPECT_EQ(Open().status().message(),
            "missing configuration file *.safetensors");
}

TEST_F(BundleDirTest, ShardWithoutTensorsCountsAsMissing) {
  WriteLlama3(true, true, false);
  dir_.Write("empty.safetensors", SafetensorsBytes({}));

  EXPECT_EQ(Open().status().message(),
            "missing configuration file *.safetensors");
}

TEST_F(BundleDirTest, MissingDirectoryIsNotFound) {
  const auto bundle = ModelBundle::Open((dir_.path() / "nope").string());

  EXPECT_EQ(bundle.status().code(), absl::StatusCode::kNotFound);
}

TEST_F(BundleDirTest, ConfigErrorNamesFile) {
  WriteLlama3();
  dir_.Write("config.json", "[1, 2]");

  const auto bundle = Open();

  EXPECT_EQ(bundle.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_NE(
      bundle.status().message().find("config.json: invalid type: sequence, "
                                     "expected struct ModelConfig"),
      std::string_view::npos)
      << bundle.status().message();
}

TEST_F(BundleDirTest, ShardErrorPropagates) {
  WriteLlama3();
  dir_.Write("broken.safetensors", "nope");

  const auto bundle = Open();

  EXPECT_EQ(bundle.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_NE(bundle.status().message().find("broken.safetensors"),
            std::string_view::npos);
}

TEST_F(BundleDirTest, DuplicateTensorAcrossShardsIsRejected) {
  WriteLlama3();
  dir_.Write("again.safetensors",
             ReadTestFile(MockBundle("llama3-mock-bundle") +
                          "/model0001.safetensors"));

  const auto bundle = Open();

  EXPECT_EQ(bundle.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_NE(bundle.status().message().find("appears in both"),
            std::string_view::npos);
}

TEST_F(BundleDirTest, ChatTemplateSources) {
  WriteLlama3();
  struct Case {
    const char* contents;
    std::optional<std::string> expected;
  };
  for (const Case& c : std::vector<Case>{
           {R"({"chat_template": "{{ bos_token }}"})", "{{ bos_token }}"},
           {R"({"model_max_length": 4096})", std::nullopt},
           {R"({"chat_template": 5})", std::nullopt},
           {"{ not json", std::nullopt}}) {
    SCOPED_TRACE(c.contents);
    dir_.Write("tokenizer_config.json", c.contents);

    const auto bundle = Open();

    ASSERT_TRUE(bundle.ok()) << bundle.status();
    EXPECT_EQ(bundle->chat_template(), c.expected);
  }
}

class WarningSink : public absl::LogSink {
 public:
  void Send(const absl::LogEntry& entry) override {
    const absl::MutexLock lock(mu_);
    if (entry.log_severity() == absl::LogSeverity::kWarning) {
      warnings_.emplace_back(entry.text_message());
    }
  }
  std::vector<std::string> warnings() {
    const absl::MutexLock lock(mu_);
    return warnings_;
  }

 private:
  absl::Mutex mu_;
  std::vector<std::string> warnings_;
};

TEST_F(BundleDirTest, JinjaTemplateWinsAndBothSourcesWarn) {
  WriteLlama3();
  dir_.Write("tokenizer_config.json", R"({"chat_template": "from config"})");
  dir_.Write("chat_template.jinja", "from jinja");
  WarningSink sink;
  absl::AddLogSink(&sink);

  const auto bundle = Open();

  absl::RemoveLogSink(&sink);
  ASSERT_TRUE(bundle.ok()) << bundle.status();
  EXPECT_EQ(bundle->chat_template(), "from jinja");
  EXPECT_EQ(sink.warnings(),
            std::vector<std::string>{"Warning: multiple chat templates found"});
}

TEST(WeightManifestTest, ValidatesOnlyListedWeights) {
  const auto bundle = ModelBundle::Open(MockBundle("llama3-mock-bundle"));
  ASSERT_TRUE(bundle.ok()) << bundle.status();
  WeightManifest manifest;
  manifest.required.push_back(
      {"tensor1", {2, 2}, {SafetensorsDtype::kF32, SafetensorsDtype::kBF16}});
  manifest.forbidden.emplace_back("absent");
  EXPECT_TRUE(manifest.Validate(*bundle).ok());

  manifest.forbidden.emplace_back("tensor2");
  const auto status = manifest.Validate(*bundle);
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_NE(status.message().find("tensor2"), std::string_view::npos);
}

TEST(WeightManifestTest, RejectsUnsupportedModelType) {
  const auto config = config::ModelConfig::ParseFile(
      MockBundle("llama3-mock-bundle") + "/config.json");
  ASSERT_TRUE(config.ok()) << config.status();
  EXPECT_EQ(BuildWeightManifest(*config).status().code(),
            absl::StatusCode::kFailedPrecondition);
}

// --- Synthetic Qwen bundles -------------------------------------------------

nlohmann::json TinyQwen3Moe() {
  return nlohmann::json::parse(R"({
    "attention_dropout": 0.0, "bos_token_id": 1, "eos_token_id": 2,
    "head_dim": 4, "hidden_act": "silu", "hidden_size": 8,
    "initializer_range": 0.02, "intermediate_size": 16,
    "max_position_embeddings": 64, "model_type": "qwen3_moe",
    "moe_intermediate_size": 4, "num_attention_heads": 2, "num_experts": 2,
    "num_experts_per_tok": 1, "num_hidden_layers": 2, "num_key_value_heads": 1,
    "rms_norm_eps": 1e-06, "rope_theta": 1000000.0, "tie_word_embeddings": false,
    "torch_dtype": "bfloat16", "use_cache": true, "vocab_size": 16
  })");
}

nlohmann::json TinyQwen35() {
  return nlohmann::json::parse(R"({
    "model_type": "qwen3_5_moe", "tie_word_embeddings": false,
    "text_config": {
      "attention_dropout": 0.0, "dtype": "bfloat16", "eos_token_id": 2,
      "full_attention_interval": 2, "head_dim": 4, "hidden_act": "silu",
      "hidden_size": 8, "initializer_range": 0.02, "linear_conv_kernel_dim": 4,
      "linear_key_head_dim": 2, "linear_num_key_heads": 1,
      "linear_num_value_heads": 2, "linear_value_head_dim": 2,
      "max_position_embeddings": 64, "model_type": "qwen3_5_moe_text",
      "moe_intermediate_size": 4, "num_attention_heads": 2, "num_experts": 2,
      "num_experts_per_tok": 1, "num_hidden_layers": 2, "num_key_value_heads": 1,
      "rms_norm_eps": 1e-06, "shared_expert_intermediate_size": 4,
      "use_cache": true, "vocab_size": 16,
      "rope_parameters": {"rope_type": "default", "rope_theta": 10000000,
                          "partial_rotary_factor": 0.5}
    }
  })");
}

// Writes a bundle holding exactly the manifest of `config_json`, edited by
// `edit` (which may drop, reshape or retype entries), split over two shards.
template <typename Edit>
void WriteQwenBundle(const TempDir& dir, const nlohmann::json& config_json,
                     Edit edit) {
  dir.Write("config.json", config_json.dump());
  dir.Write("tokenizer.json", "{}");
  const auto config = config::ModelConfig::Parse(config_json.dump());
  ASSERT_TRUE(config.ok()) << config.status();
  const auto manifest = BuildWeightManifest(*config);
  ASSERT_TRUE(manifest.ok()) << manifest.status();
  std::vector<TestTensor> tensors;
  for (const WeightSpec& spec : manifest->required) {
    tensors.push_back({spec.name, "BF16", spec.shape, ""});
  }
  edit(tensors);
  for (TestTensor& t : tensors) {
    std::size_t elements = 1;
    for (const std::size_t d : t.shape) {
      elements *= d;
    }
    t.bytes = Zeros((t.dtype == "F32" ? 4 : 2) * elements);
  }
  const auto half = static_cast<std::ptrdiff_t>(tensors.size() / 2);
  dir.Write("model-00001-of-00002.safetensors",
            SafetensorsBytes({tensors.begin(), tensors.begin() + half}));
  dir.Write("model-00002-of-00002.safetensors",
            SafetensorsBytes({tensors.begin() + half, tensors.end()}));
}

absl::Status CheckDir(const TempDir& dir) {
  auto bundle = ModelBundle::Open(dir.path().string());
  if (!bundle.ok()) {
    return bundle.status();
  }
  const auto manifest = BuildWeightManifest(bundle->config());
  if (!manifest.ok()) {
    return manifest.status();
  }
  return manifest->Validate(*bundle);
}

TEST(WeightManifestTest, RejectsIncompleteQwenLayerSchedule) {
  auto config = config::ModelConfig::Parse(TinyQwen3Moe().dump());
  ASSERT_TRUE(config.ok()) << config.status();
  ++config->num_hidden_layers;
  EXPECT_EQ(BuildWeightManifest(*config).status().code(),
            absl::StatusCode::kFailedPrecondition);
}

TEST(QwenBundleTest, CompleteBundlesPass) {
  const TempDir moe;
  const TempDir hybrid;
  WriteQwenBundle(moe, TinyQwen3Moe(), [](auto&) {});
  WriteQwenBundle(hybrid, TinyQwen35(), [](auto& tensors) {
    // Some checkpoints keep the DeltaNet decay and norm in float32.
    for (TestTensor& t : tensors) {
      if (t.name.ends_with("A_log") ||
          t.name.ends_with("linear_attn.norm.weight")) {
        t.dtype = "F32";
      }
    }
  });

  EXPECT_TRUE(CheckDir(moe).ok()) << CheckDir(moe);
  EXPECT_TRUE(CheckDir(hybrid).ok()) << CheckDir(hybrid);
}

TEST(QwenBundleTest, MissingExpertIsNotFound) {
  const TempDir dir;
  WriteQwenBundle(dir, TinyQwen3Moe(), [](auto& tensors) {
    std::erase_if(tensors, [](const TestTensor& t) {
      return t.name == "model.layers.1.mlp.experts.1.up_proj.weight";
    });
  });

  const absl::Status status = CheckDir(dir);

  EXPECT_EQ(status.code(), absl::StatusCode::kNotFound);
  EXPECT_NE(
      status.message().find("model.layers.1.mlp.experts.1.up_proj.weight"),
      std::string_view::npos);
}

TEST(QwenBundleTest, WrongShapeAndDtypeAreRejected) {
  const TempDir shape;
  const TempDir dtype;
  WriteQwenBundle(shape, TinyQwen35(), [](auto& tensors) {
    for (TestTensor& t : tensors) {
      if (t.name == "model.language_model.layers.1.self_attn.q_proj.weight") {
        t.shape = {8, 8};  // missing the output-gate half
      }
    }
  });
  WriteQwenBundle(dtype, TinyQwen35(), [](auto& tensors) {
    for (TestTensor& t : tensors) {
      if (t.name == "model.language_model.norm.weight") t.dtype = "F32";
    }
  });

  const absl::Status shape_status = CheckDir(shape);
  const absl::Status dtype_status = CheckDir(dtype);

  EXPECT_EQ(shape_status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_NE(
      shape_status.message().find("[8, 8] but found tensor of shape [16, 8]"),
      std::string_view::npos)
      << shape_status;
  EXPECT_EQ(dtype_status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_NE(dtype_status.message().find("has dtype F32, expected BF16"),
            std::string_view::npos)
      << dtype_status;
}

TEST(QwenBundleTest, TiedEmbeddings) {
  nlohmann::json tied = TinyQwen3Moe();
  tied["tie_word_embeddings"] = true;
  const TempDir ok;
  const TempDir extra_head;
  const TempDir untied_without_head;
  WriteQwenBundle(ok, tied, [](auto&) {});
  WriteQwenBundle(extra_head, tied, [](auto& tensors) {
    tensors.push_back({"lm_head.weight", "BF16", {16, 8}, ""});
  });
  WriteQwenBundle(untied_without_head, TinyQwen3Moe(), [](auto& tensors) {
    std::erase_if(tensors, [](const TestTensor& t) {
      return t.name == "lm_head.weight";
    });
  });

  EXPECT_TRUE(CheckDir(ok).ok()) << CheckDir(ok);
  const absl::Status status = CheckDir(extra_head);
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_NE(status.message().find("lm_head.weight"), std::string_view::npos);
  EXPECT_EQ(CheckDir(untied_without_head).code(), absl::StatusCode::kNotFound);
}

TEST(QwenBundleTest, GenerationConfigEosIsMergedForQwenOnly) {
  const TempDir qwen;
  WriteQwenBundle(qwen, TinyQwen35(), [](auto&) {});
  qwen.Write("generation_config.json", R"({"eos_token_id": [3, 2]})");
  const TempDir llama;
  const std::string base = MockBundle("llama3-mock-bundle");
  llama.Write("config.json", ReadTestFile(base + "/config.json"));
  llama.Write("tokenizer.json", "{}");
  llama.Write("model.safetensors",
              ReadTestFile(base + "/model0001.safetensors"));
  llama.Write("generation_config.json", R"({"eos_token_id": 7})");

  const auto qwen_bundle = ModelBundle::Open(qwen.path().string());
  const auto llama_bundle = ModelBundle::Open(llama.path().string());

  ASSERT_TRUE(qwen_bundle.ok()) << qwen_bundle.status();
  EXPECT_EQ(qwen_bundle->config().eos_token_id,
            (std::vector<std::uint32_t>{2, 3}));
  ASSERT_TRUE(llama_bundle.ok()) << llama_bundle.status();
  EXPECT_FALSE(llama_bundle->config().IsEos(7));
}

}  // namespace
}  // namespace openinfer::model
