#include "openinfer/model/qwen_weights.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "openinfer/base/status_macros.h"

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

}  // namespace

absl::StatusOr<std::vector<ExpectedTensor>> QwenTextWeights(
    const config::ModelConfig& config) {
  if (!config.qwen_specific.has_value()) {
    return absl::FailedPreconditionError(absl::StrCat(
        "not a Qwen config: ", config::ModelTypeDebugName(config.model_type)));
  }
  const config::QwenSpecificConfig& qwen = *config.qwen_specific;
  OPENINFER_ASSIGN_OR_RETURN(const SafetensorsDtype dtype,
                             FileDtype(config.torch_dtype));
  const std::vector<SafetensorsDtype> model_only = {dtype};
  const std::vector<SafetensorsDtype> model_or_f32 = {dtype,
                                                      SafetensorsDtype::kF32};

  const std::size_t hidden = config.hidden_size;
  const std::size_t head_dim = config.HeadDim();
  const std::size_t q_width = config.num_attention_heads * head_dim;
  const std::size_t kv_width = config.num_key_value_heads * head_dim;
  const std::string prefix = config.model_type == ModelType::kQwen3_5Moe
                                 ? "model.language_model."
                                 : "model.";

  std::vector<ExpectedTensor> out;
  const auto add = [&out](std::string name, std::vector<std::size_t> shape,
                          const std::vector<SafetensorsDtype>& dtypes) {
    out.push_back({std::move(name), std::move(shape), dtypes});
  };
  add(prefix + "embed_tokens.weight", {config.vocab_size, hidden}, model_only);
  add(prefix + "norm.weight", {hidden}, model_only);
  if (!qwen.tie_word_embeddings) {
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

    if (qwen.ffn_kinds[layer] == FfnKind::kDense) {
      const std::size_t width = config.intermediate_size.value_or(0);
      add(p + "mlp.gate_proj.weight", {width, hidden}, model_only);
      add(p + "mlp.up_proj.weight", {width, hidden}, model_only);
      add(p + "mlp.down_proj.weight", {hidden, width}, model_only);
      continue;
    }
    const std::size_t experts = qwen.num_experts;
    const std::size_t width = qwen.moe_intermediate_size;
    add(p + "mlp.gate.weight", {experts, hidden}, model_only);
    if (config.model_type == ModelType::kQwen3_5Moe) {
      add(p + "mlp.experts.gate_up_proj", {experts, 2 * width, hidden},
          model_only);
      add(p + "mlp.experts.down_proj", {experts, hidden, width}, model_only);
    } else {
      for (std::size_t e = 0; e < experts; ++e) {
        const std::string ep = absl::StrCat(p, "mlp.experts.", e, ".");
        add(ep + "gate_proj.weight", {width, hidden}, model_only);
        add(ep + "up_proj.weight", {width, hidden}, model_only);
        add(ep + "down_proj.weight", {hidden, width}, model_only);
      }
    }
    if (qwen.shared_expert_intermediate_size > 0) {
      const std::size_t shared = qwen.shared_expert_intermediate_size;
      add(p + "mlp.shared_expert.gate_proj.weight", {shared, hidden},
          model_only);
      add(p + "mlp.shared_expert.up_proj.weight", {shared, hidden}, model_only);
      add(p + "mlp.shared_expert.down_proj.weight", {hidden, shared},
          model_only);
      add(p + "mlp.shared_expert_gate.weight", {1, hidden}, model_only);
    }
  }
  return out;
}

absl::Status CheckQwenWeights(const ModelBundle& bundle) {
  OPENINFER_ASSIGN_OR_RETURN(const std::vector<ExpectedTensor> expected,
                             QwenTextWeights(bundle.config()));
  if (bundle.config().TieWordEmbeddings() &&
      bundle.tensors().contains("lm_head.weight")) {
    return absl::InvalidArgumentError(
        "lm_head.weight is present but the config ties word embeddings");
  }
  for (const ExpectedTensor& want : expected) {
    OPENINFER_ASSIGN_OR_RETURN(const Tensor tensor,
                               bundle.GetCheckedTensor(want.name, want.shape));
    if (std::ranges::find(want.dtypes, tensor.dtype()) == want.dtypes.end()) {
      std::vector<std::string_view> names;
      names.reserve(want.dtypes.size());
      for (const SafetensorsDtype d : want.dtypes) {
        names.push_back(SafetensorsDtypeName(d));
      }
      return absl::InvalidArgumentError(
          absl::StrCat("tensor ", want.name, " has dtype ",
                       SafetensorsDtypeName(tensor.dtype()), ", expected ",
                       absl::StrJoin(names, " or ")));
    }
  }
  return absl::OkStatus();
}

}  // namespace openinfer::model
