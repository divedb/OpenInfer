#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <variant>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"
#include "openinfer/config/dtype.h"
#include "openinfer/config/model_config.h"

namespace openinfer::config {
namespace {

using Json = nlohmann::json;

Json LoadCases() {
  std::ifstream in(std::string(OPENINFER_GOLDEN_DIR) +
                   "/config/model_config.json");
  EXPECT_TRUE(in.good());
  return Json::parse(in).at("cases");
}

// f32 values compare by bit pattern; the fixture's `value` is Rust's
// display text and not part of the contract.
Json Bits(float value) {
  return absl::StrCat(
      "0x", absl::Hex(std::bit_cast<std::uint32_t>(value), absl::kZeroPad8));
}

// Replaces every {"bits", "value"} object of a fixture by its bits.
Json BitsOnly(const Json& value) {
  if (value.is_object() && value.contains("bits") && value.size() == 2) {
    return value.at("bits");
  }
  Json out = value;
  if (value.is_object() || value.is_array()) {
    for (auto& item : out) {
      item = BitsOnly(item);
    }
  }
  return out;
}

template <typename T>
Json Optional(const std::optional<T>& value) {
  return value.has_value() ? Json(*value) : Json(nullptr);
}

Json RopeJson(const std::optional<RopeScalingConfig>& rope) {
  if (!rope.has_value()) {
    return nullptr;
  }
  if (const auto* l3 = std::get_if<RopeScalingLlama3>(&*rope)) {
    return {{"variant", "Llama3"},
            {"factor", Bits(l3->factor)},
            {"low_freq_factor", Bits(l3->low_freq_factor)},
            {"high_freq_factor", Bits(l3->high_freq_factor)},
            {"original_max_position_embeddings",
             l3->original_max_position_embeddings}};
  }
  const auto& yarn = std::get<RopeScalingYarn>(*rope);
  return {{"variant", "Yarn"},
          {"beta_fast", Bits(yarn.beta_fast)},
          {"beta_slow", Bits(yarn.beta_slow)},
          {"factor", Bits(yarn.factor)},
          {"mscale", Bits(yarn.mscale)},
          {"mscale_all_dim", Bits(yarn.mscale_all_dim)},
          {"original_max_position_embeddings",
           yarn.original_max_position_embeddings}};
}

Json Llama4Json(const std::optional<Llama4SpecificConfig>& l4) {
  if (!l4.has_value()) {
    return nullptr;
  }
  return {{"attention_chunk_size", l4->attention_chunk_size},
          {"interleave_moe_layer_step", l4->interleave_moe_layer_step},
          {"intermediate_size_mlp", l4->intermediate_size_mlp},
          {"num_experts_per_tok", l4->num_experts_per_tok},
          {"num_local_experts", l4->num_local_experts},
          {"output_router_logits", l4->output_router_logits},
          {"router_aux_loss_coef", Bits(l4->router_aux_loss_coef)},
          {"router_jitter_noise", Bits(l4->router_jitter_noise)},
          {"use_qk_norm", l4->use_qk_norm}};
}

Json KimiJson(const std::optional<Kimi2SpecificConfig>& k) {
  if (!k.has_value()) {
    return nullptr;
  }
  return {
      {"q_lora_rank", k->q_lora_rank},
      {"kv_lora_rank", k->kv_lora_rank},
      {"qk_rope_head_dim", k->qk_rope_head_dim},
      {"qk_nope_head_dim", k->qk_nope_head_dim},
      {"v_head_dim", k->v_head_dim},
      {"n_routed_experts", k->n_routed_experts},
      {"n_shared_experts", k->n_shared_experts},
      {"moe_intermediate_size", k->moe_intermediate_size},
      {"num_experts_per_tok", k->num_experts_per_tok},
      {"first_k_dense_replace", k->first_k_dense_replace},
      {"scoring_func",
       k->scoring_func == MoeScoringFunction::kSigmoid ? "Sigmoid" : "Softmax"},
      {"routed_scaling_factor", Bits(k->routed_scaling_factor)},
      {"norm_topk_prob", k->norm_topk_prob}};
}

// The fixture's `fields` object, rebuilt from the C++ config.
Json FieldsJson(const ModelConfig& c) {
  return {
      {"model_type", ModelTypeDebugName(c.model_type)},
      {"attention_dropout", Bits(c.attention_dropout)},
      {"bos_token_id", Optional(c.bos_token_id)},
      {"eos_token_id", c.eos_token_id},
      {"head_dim", Optional(c.head_dim)},
      {"hidden_act", "Silu"},
      {"hidden_size", c.hidden_size},
      {"initializer_range", Bits(c.initializer_range)},
      {"intermediate_size", Optional(c.intermediate_size)},
      {"max_position_embeddings", c.max_position_embeddings},
      {"mlp_bias", Optional(c.mlp_bias)},
      {"num_attention_heads", c.num_attention_heads},
      {"num_hidden_layers", c.num_hidden_layers},
      {"num_key_value_heads", c.num_key_value_heads},
      {"rms_norm_eps", Bits(c.rms_norm_eps)},
      {"rope_scaling", RopeJson(c.rope_scaling)},
      {"rope_theta", Bits(c.rope_theta)},
      {"torch_dtype", DTypeDebugName(c.torch_dtype)},
      {"torch_dtype_byte_size", Optional(ByteSize(c.torch_dtype))},
      {"use_cache", c.use_cache},
      {"vocab_size", c.vocab_size},
      {"llama3_specific", c.llama3_specific.has_value()
                              ? Json{{"tie_word_embeddings",
                                      c.llama3_specific->tie_word_embeddings}}
                              : Json(nullptr)},
      {"llama4_specific", Llama4Json(c.llama4_specific)},
      {"kimik2_specific", KimiJson(c.kimik2_specific)},
  };
}

// The fixture's `derived` object, with is_eos probed at `probes`.
Json DerivedJson(const ModelConfig& c, const Json& probes) {
  Json eos = Json::array();
  for (const Json& probe : probes) {
    const auto token = probe.at("token").get<std::uint32_t>();
    eos.push_back({{"token", token}, {"is_eos", c.IsEos(token)}});
  }
  return {{"is_llama3", c.IsLlama3()},
          {"is_llama4", c.IsLlama4()},
          {"is_kimi_k2", c.IsKimiK2()},
          {"head_dim", c.HeadDim()},
          {"rotary_dim", c.RotaryDim()},
          {"nope_layer_interval", Optional(c.NopeLayerInterval())},
          {"use_qk_norm", c.UseQkNorm()},
          {"num_local_experts", Optional(c.NumLocalExperts())},
          {"num_experts_per_tok", Optional(c.NumExpertsPerTok())},
          {"intermediate_size_mlp", Optional(c.IntermediateSizeMlp())},
          {"tie_word_embeddings", c.TieWordEmbeddings()},
          {"is_eos_probes", eos}};
}

// Cases where the port deliberately differs from the reference: `qwen3` is
// a supported model type here, and a kimi_k2 config without its Kimi fields
// is rejected at parse time instead of panicking in rotary_dim.
constexpr std::array<std::string_view, 2> kIntentionalDifferences = {
    "unknown_model_type", "kimi_without_kimi_fields"};

bool IsIntentionalDifference(const std::string& name) {
  return std::ranges::find(kIntentionalDifferences, name) !=
         kIntentionalDifferences.end();
}

// serde's message without the position suffix must occur in the fixture's
// text. The unknown-model-type message also lists the Qwen spellings.
void ExpectSameRejection(const Json& entry,
                         const absl::StatusOr<ModelConfig>& parsed) {
  ASSERT_FALSE(parsed.ok());
  EXPECT_EQ(parsed.status().code(), absl::StatusCode::kInvalidArgument);
  const std::string message = entry.at("error").at("message");
  std::string core(parsed.status().message());
  core = core.substr(0, core.find(" or a Qwen type"));
  EXPECT_NE(message.find(core), std::string::npos)
      << parsed.status().message() << " vs " << message;
}

TEST(ModelConfigGoldenTest, MatchesReferenceParses) {
  const Json cases = LoadCases();
  ASSERT_EQ(cases.size(), 39U);

  std::size_t compared = 0;
  for (const Json& entry : cases) {
    const std::string name = entry.at("name");
    if (IsIntentionalDifference(name)) {
      continue;
    }
    SCOPED_TRACE(name);
    ++compared;

    const auto parsed =
        ModelConfig::Parse(entry.at("input_json").get<std::string>());

    if (!entry.at("ok").get<bool>()) {
      ExpectSameRejection(entry, parsed);
      continue;
    }
    ASSERT_TRUE(parsed.ok()) << parsed.status();
    const Json& expected = entry.at("config");
    EXPECT_EQ(BitsOnly(expected.at("fields")), FieldsJson(*parsed));
    EXPECT_EQ(expected.at("derived"),
              DerivedJson(*parsed, expected.at("derived").at("is_eos_probes")));
    EXPECT_FALSE(parsed->qwen_specific.has_value());
  }
  EXPECT_EQ(compared, 37U);
}

TEST(ModelConfigGoldenTest, QwenSpellingParsesAsQwen3) {
  for (const Json& entry : LoadCases()) {
    if (entry.at("name") != "unknown_model_type") {
      continue;
    }
    EXPECT_FALSE(entry.at("ok").get<bool>());

    const auto parsed =
        ModelConfig::Parse(entry.at("input_json").get<std::string>());

    // A Llama-shaped body named qwen3 parses as a dense Qwen3 model.
    ASSERT_TRUE(parsed.ok()) << parsed.status();
    EXPECT_EQ(parsed->model_type, ModelType::kQwen3);
  }
}

TEST(ModelConfigGoldenTest, KimiWithoutKimiFieldsIsRejected) {
  for (const Json& entry : LoadCases()) {
    if (entry.at("name") != "kimi_without_kimi_fields") {
      continue;
    }
    EXPECT_EQ(entry.at("config").at("derived").at("rotary_dim"), "panics");

    const auto parsed =
        ModelConfig::Parse(entry.at("input_json").get<std::string>());

    EXPECT_EQ(parsed.status().code(), absl::StatusCode::kInvalidArgument);
  }
}

}  // namespace
}  // namespace openinfer::config
