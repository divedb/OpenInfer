#include "openinfer/model/weight_manifest.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/model/model_bundle.h"

namespace openinfer::model {
namespace {

using config::FfnKind;
using config::LayerMixer;
using config::ModelType;

absl::StatusOr<SafetensorsDtype> FileDtype(config::DType dtype) {
  switch (dtype) {
    case config::DType::kBfloat16:
      return SafetensorsDtype::kBF16;
    case config::DType::kFloat16:
      return SafetensorsDtype::kF16;
    case config::DType::kFloat32:
      return SafetensorsDtype::kF32;
    default:
      return absl::FailedPreconditionError(absl::StrCat(
          "no weight dtype for model dtype ", config::DTypeConfigName(dtype)));
  }
}

void AddQwenFfnWeights(const config::ModelConfig& config,
                       const config::QwenSpecificConfig& qwen,
                       std::size_t layer, const std::string& prefix,
                       SafetensorsDtype dtype, WeightManifest& manifest) {
  const std::size_t hidden = config.hidden_size;
  auto& weights = manifest.required;
  const auto add_projections = [&](const std::string& path, std::size_t width) {
    weights.push_back({path + "gate_proj.weight", {width, hidden}, {dtype}});
    weights.push_back({path + "up_proj.weight", {width, hidden}, {dtype}});
    weights.push_back({path + "down_proj.weight", {hidden, width}, {dtype}});
  };
  if (qwen.ffn_kinds[layer] == FfnKind::kDense) {
    add_projections(prefix, config.intermediate_size.value_or(0));
    return;
  }

  const std::size_t experts = qwen.num_experts;
  const std::size_t width = qwen.moe_intermediate_size;
  weights.push_back({prefix + "gate.weight", {experts, hidden}, {dtype}});
  if (config.model_type == ModelType::kQwen3_5Moe) {
    weights.push_back({prefix + "experts.gate_up_proj",
                       {experts, 2 * width, hidden},
                       {dtype}});
    weights.push_back(
        {prefix + "experts.down_proj", {experts, hidden, width}, {dtype}});
  } else {
    for (std::size_t e = 0; e < experts; ++e) {
      add_projections(absl::StrCat(prefix, "experts.", e, "."), width);
    }
  }
  if (qwen.shared_expert_intermediate_size > 0) {
    add_projections(prefix + "shared_expert.",
                    qwen.shared_expert_intermediate_size);
    weights.push_back(
        {prefix + "shared_expert_gate.weight", {1, hidden}, {dtype}});
  }
}

absl::StatusOr<WeightManifest> BuildQwenWeightManifest(
    const config::ModelConfig& config) {
  if (!config.qwen_specific.has_value()) {
    return absl::FailedPreconditionError("missing Qwen configuration");
  }
  const config::QwenSpecificConfig& qwen = *config.qwen_specific;
  if (qwen.layer_types.size() != config.num_hidden_layers ||
      qwen.ffn_kinds.size() != config.num_hidden_layers) {
    return absl::FailedPreconditionError(
        "Qwen layer schedule does not match num_hidden_layers");
  }
  OPENINFER_ASSIGN_OR_RETURN(const SafetensorsDtype dtype,
                             FileDtype(config.torch_dtype));
  const std::vector<SafetensorsDtype> model_only = {dtype};
  // Some checkpoints keep the DeltaNet decay and gate norm in float32.
  auto model_or_f32 = model_only;
  if (dtype != SafetensorsDtype::kF32) {
    model_or_f32.push_back(SafetensorsDtype::kF32);
  }

  const std::size_t hidden = config.hidden_size;
  const std::size_t head_dim = config.HeadDim();
  const std::size_t q_width = config.num_attention_heads * head_dim;
  const std::size_t kv_width = config.num_key_value_heads * head_dim;
  const std::string prefix = config.model_type == ModelType::kQwen3_5Moe
                                 ? "model.language_model."
                                 : "model.";

  WeightManifest manifest;
  const auto add = [&manifest](std::string name, std::vector<std::size_t> shape,
                               const std::vector<SafetensorsDtype>& dtypes) {
    manifest.required.push_back({std::move(name), std::move(shape), dtypes});
  };
  add(prefix + "embed_tokens.weight", {config.vocab_size, hidden}, model_only);
  add(prefix + "norm.weight", {hidden}, model_only);
  if (qwen.tie_word_embeddings) {
    manifest.forbidden.emplace_back("lm_head.weight");
  } else {
    add("lm_head.weight", {config.vocab_size, hidden}, model_only);
  }

  for (std::size_t layer = 0; layer < config.num_hidden_layers; ++layer) {
    const std::string p = absl::StrCat(prefix, "layers.", layer, ".");
    add(p + "input_layernorm.weight", {hidden}, model_only);
    add(p + "post_attention_layernorm.weight", {hidden}, model_only);

    if (qwen.layer_types[layer] == LayerMixer::kFullAttention) {
      const std::size_t q_rows = qwen.attn_output_gate ? 2 * q_width : q_width;
      add(p + "self_attn.q_proj.weight", {q_rows, hidden}, model_only);
      add(p + "self_attn.k_proj.weight", {kv_width, hidden}, model_only);
      add(p + "self_attn.v_proj.weight", {kv_width, hidden}, model_only);
      add(p + "self_attn.o_proj.weight", {hidden, q_width}, model_only);
      add(p + "self_attn.q_norm.weight", {head_dim}, model_only);
      add(p + "self_attn.k_norm.weight", {head_dim}, model_only);
    } else {
      if (!qwen.linear_attention.has_value()) {
        return absl::FailedPreconditionError(absl::StrCat(
            "layer ", layer, " is linear attention without its dimensions"));
      }
      const config::LinearAttentionConfig& linear = *qwen.linear_attention;
      const std::size_t value_width =
          linear.num_value_heads * linear.value_head_dim;
      const std::size_t channels = linear.ConvChannels();
      add(p + "linear_attn.in_proj_qkv.weight", {channels, hidden}, model_only);
      add(p + "linear_attn.in_proj_z.weight", {value_width, hidden},
          model_only);
      add(p + "linear_attn.in_proj_b.weight", {linear.num_value_heads, hidden},
          model_only);
      add(p + "linear_attn.in_proj_a.weight", {linear.num_value_heads, hidden},
          model_only);
      add(p + "linear_attn.conv1d.weight",
          {channels, 1, linear.conv_kernel_dim}, model_only);
      add(p + "linear_attn.dt_bias", {linear.num_value_heads}, model_only);
      add(p + "linear_attn.A_log", {linear.num_value_heads}, model_or_f32);
      add(p + "linear_attn.norm.weight", {linear.value_head_dim}, model_or_f32);
      add(p + "linear_attn.out_proj.weight", {hidden, value_width}, model_only);
    }

    AddQwenFfnWeights(config, qwen, layer, p + "mlp.", dtype, manifest);
  }
  return manifest;
}

}  // namespace

bool WeightSpec::Accepts(SafetensorsDtype dtype) const {
  return std::ranges::find(allowed_dtypes, dtype) != allowed_dtypes.end();
}

absl::Status WeightManifest::Validate(const ModelBundle& bundle) const {
  for (const std::string& name : forbidden) {
    if (bundle.tensors().contains(name)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "tensor ", name, " is forbidden by the weight manifest"));
    }
  }
  for (const WeightSpec& spec : required) {
    OPENINFER_ASSIGN_OR_RETURN(const Tensor tensor,
                               bundle.GetCheckedTensor(spec.name, spec.shape));
    if (!spec.Accepts(tensor.dtype())) {
      std::vector<std::string_view> names;
      names.reserve(spec.allowed_dtypes.size());
      for (const SafetensorsDtype d : spec.allowed_dtypes) {
        names.push_back(SafetensorsDtypeName(d));
      }
      return absl::InvalidArgumentError(
          absl::StrCat("tensor ", spec.name, " has dtype ",
                       SafetensorsDtypeName(tensor.dtype()), ", expected ",
                       absl::StrJoin(names, " or ")));
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<WeightManifest> BuildWeightManifest(
    const config::ModelConfig& config) {
  if (config.IsQwen()) {
    return BuildQwenWeightManifest(config);
  }
  return absl::FailedPreconditionError(
      absl::StrCat("no weight manifest for model type ",
                   config::ModelTypeDebugName(config.model_type)));
}

}  // namespace openinfer::model
