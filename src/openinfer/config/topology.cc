#include "openinfer/config/topology.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "openinfer/base/status_macros.h"

namespace openinfer::config {
namespace {

absl::Status NotDivisible(std::string_view what, std::size_t value,
                          std::size_t tp) {
  return absl::FailedPreconditionError(absl::StrCat(
      what, " ", value, " is not divisible by tensor-parallel size ", tp));
}

}  // namespace

std::vector<std::size_t> StageLayerCounts(std::size_t layers,
                                          std::size_t stages) {
  std::vector<std::size_t> counts;
  if (layers == 0 || stages == 0) {
    return counts;
  }
  const std::size_t chunk = (layers + stages - 1) / stages;
  // rchunks(chunk).rev(): full chunks from the end, the remainder first.
  if (const std::size_t first = layers % chunk; first != 0) {
    counts.push_back(first);
  }
  for (std::size_t i = 0; i < layers / chunk; ++i) {
    counts.push_back(chunk);
  }
  return counts;
}

absl::Status CheckTopology(const ModelConfig& config, std::size_t tp,
                           std::size_t pp) {
  if (tp == 0 || pp == 0) {
    return absl::InvalidArgumentError("parallel sizes must be positive");
  }
  if (config.num_attention_heads % tp != 0) {
    return NotDivisible("num_attention_heads", config.num_attention_heads, tp);
  }
  const std::size_t kv = config.num_key_value_heads;
  if (kv == 0 || (kv % tp != 0 && tp % kv != 0)) {
    return absl::FailedPreconditionError(
        absl::StrCat("num_key_value_heads ", kv,
                     " neither divides nor is divisible by "
                     "tensor-parallel size ",
                     tp));
  }
  std::vector<std::pair<std::string_view, std::size_t>> widths;
  if (config.intermediate_size.has_value()) {
    widths.emplace_back("intermediate_size", *config.intermediate_size);
  }
  if (config.qwen_specific.has_value()) {
    const QwenSpecificConfig& qwen = *config.qwen_specific;
    if (qwen.num_experts > 0) {
      widths.emplace_back("moe_intermediate_size", qwen.moe_intermediate_size);
    }
    if (qwen.shared_expert_intermediate_size > 0) {
      widths.emplace_back("shared_expert_intermediate_size",
                          qwen.shared_expert_intermediate_size);
    }
    if (qwen.linear_attention.has_value()) {
      widths.emplace_back("linear_num_key_heads",
                          qwen.linear_attention->num_key_heads);
      widths.emplace_back("linear_num_value_heads",
                          qwen.linear_attention->num_value_heads);
    }
  }
  for (const auto& [name, value] : widths) {
    if (value % tp != 0) {
      return NotDivisible(name, value, tp);
    }
  }
  if (StageLayerCounts(config.num_hidden_layers, pp).size() != pp) {
    return absl::FailedPreconditionError(absl::StrCat(
        "pipeline-parallel size ", pp, " cannot give each of ",
        config.num_hidden_layers, " layers' stages at least one layer"));
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<StageStateLayout>> DescribeStateLayout(
    const ModelConfig& config, std::size_t tp, std::size_t pp) {
  if (!config.qwen_specific.has_value()) {
    return absl::FailedPreconditionError(
        absl::StrCat("no state layout for model type ",
                     ModelTypeDebugName(config.model_type)));
  }
  OPENINFER_RETURN_IF_ERROR(CheckTopology(config, tp, pp));
  const QwenSpecificConfig& qwen = *config.qwen_specific;
  const std::size_t dtype_bytes = ByteSize(config.torch_dtype).value_or(0);
  if (dtype_bytes == 0) {
    return absl::FailedPreconditionError("model dtype has no element size");
  }

  std::vector<StageStateLayout> stages;
  std::size_t next_layer = 0;
  const std::vector<std::size_t> counts =
      StageLayerCounts(config.num_hidden_layers, pp);
  for (std::size_t s = 0; s < counts.size(); ++s) {
    StageStateLayout stage{.stage = s, .layers = {}, .regions = {}};
    StateRegion kv{.kind = StateRegionKind::kKvCache,
                   .dtype = config.torch_dtype,
                   .layers = {},
                   .shape = {},
                   .bytes_per_layer = 0};
    StateRegion conv = kv;
    conv.kind = StateRegionKind::kConvState;
    StateRegion recurrent = kv;
    recurrent.kind = StateRegionKind::kRecurrentState;
    for (std::size_t i = 0; i < counts[s]; ++i, ++next_layer) {
      stage.layers.push_back(next_layer);
      (qwen.layer_types[next_layer] == LayerMixer::kFullAttention ? kv : conv)
          .layers.push_back(next_layer);
    }
    const std::size_t kv_heads =
        std::max<std::size_t>(1, config.num_key_value_heads / tp);
    kv.shape = {2, kv_heads, config.HeadDim()};
    kv.bytes_per_layer = 2 * kv_heads * config.HeadDim() * dtype_bytes;
    if (!kv.layers.empty()) {
      stage.regions.push_back(kv);
    }
    if (!conv.layers.empty() && qwen.linear_attention.has_value()) {
      const LinearAttentionConfig& linear = *qwen.linear_attention;
      recurrent.layers = conv.layers;
      conv.shape = {linear.ConvChannels() / tp, linear.conv_kernel_dim - 1};
      conv.bytes_per_layer = conv.shape[0] * conv.shape[1] * dtype_bytes;
      recurrent.dtype = linear.recurrent_state_dtype;
      recurrent.shape = {linear.num_value_heads / tp, linear.key_head_dim,
                         linear.value_head_dim};
      recurrent.bytes_per_layer = recurrent.shape[0] * recurrent.shape[1] *
                                  recurrent.shape[2] *
                                  ByteSize(recurrent.dtype).value_or(0);
      stage.regions.push_back(conv);
      stage.regions.push_back(recurrent);
    }
    stages.push_back(std::move(stage));
  }
  return stages;
}

}  // namespace openinfer::config
