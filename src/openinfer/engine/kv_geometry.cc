#include "openinfer/engine/kv_geometry.h"

#include <algorithm>
#include <string>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/config/dtype.h"
#include "openinfer/config/topology.h"
#include "openinfer/engine/kv_cache_arena.h"

namespace openinfer::engine {

namespace {
// Architecture-specific accessors require the corresponding parsed config.
template <typename T>
const T& Specific(const std::optional<T>& field) {
  if (!field) {
    LOG(FATAL) << "missing architecture configuration";
  }
  return *field;
}
}  // namespace

namespace kv_geometry_internal {

std::size_t DefaultCacheKeyWidth(const config::ModelConfig& cfg) {
  return cfg.num_key_value_heads * cfg.HeadDim();
}

std::size_t DefaultCachePagesRequired(std::size_t prompt_len) {
  return (prompt_len + kTokensPerPage - 1) / kTokensPerPage;
}

}  // namespace kv_geometry_internal

std::size_t KvCacheConfig<Llama3Arch>::CacheKeyBytesPerToken(
    const config::ModelConfig& cfg) {
  return CacheKeyWidth(cfg) * config::ByteSize(cfg.torch_dtype).value_or(0);
}

std::size_t KvCacheConfig<Llama3Arch>::CachePageAlignment(
    const config::ModelConfig& /*cfg*/, std::size_t /*position*/) {
  return 1;
}

std::size_t KvCacheConfig<Llama3Arch>::CacheScratchWidthPerToken(
    const config::ModelConfig& /*cfg*/, std::size_t /*tp*/) {
  return 0;
}

std::size_t KvCacheConfig<Llama3Arch>::CachePagesRequired(
    const config::ModelConfig& /*cfg*/, std::size_t /*position*/,
    std::size_t prompt_len) {
  return kv_geometry_internal::DefaultCachePagesRequired(prompt_len);
}

std::size_t KvCacheConfig<Llama4Arch>::CachePageLayers(
    const config::ModelConfig& cfg) {
  const std::size_t interval = cfg.NopeLayerInterval().value_or(1);
  return (cfg.num_hidden_layers + interval - 1) / interval;
}

std::size_t KvCacheConfig<Llama4Arch>::CacheKeyBytesPerToken(
    const config::ModelConfig& cfg) {
  return CacheKeyWidth(cfg) * config::ByteSize(cfg.torch_dtype).value_or(0);
}

std::size_t KvCacheConfig<Llama4Arch>::CachePageAlignment(
    const config::ModelConfig& cfg, std::size_t position) {
  const auto& llama4 = Specific(cfg.llama4_specific);
  if (position >= llama4.attention_chunk_size) {
    return 1;
  }
  return cfg.NopeLayerInterval().value_or(1);
}

std::size_t KvCacheConfig<Llama4Arch>::CacheScratchWidthPerToken(
    const config::ModelConfig& /*cfg*/, std::size_t /*tp*/) {
  return 0;
}

std::size_t KvCacheConfig<Llama4Arch>::CachePagesRequired(
    const config::ModelConfig& cfg, std::size_t position,
    std::size_t prompt_len) {
  const auto& llama4 = Specific(cfg.llama4_specific);
  const std::size_t interval = cfg.NopeLayerInterval().value_or(1);
  const std::size_t chunk_end =
      std::min(llama4.attention_chunk_size, position + prompt_len);
  const std::size_t big_tokens =
      chunk_end > position ? chunk_end - position : 0;
  const std::size_t small_tokens =
      prompt_len > big_tokens ? prompt_len - big_tokens : 0;

  return kv_geometry_internal::DefaultCachePagesRequired(small_tokens) +
         kv_geometry_internal::DefaultCachePagesRequired(big_tokens) * interval;
}

std::size_t KvCacheConfig<KimiK2Arch>::CacheKeyWidth(
    const config::ModelConfig& cfg) {
  const auto& kimi = Specific(cfg.kimik2_specific);
  return kimi.kv_lora_rank + kimi.qk_rope_head_dim;
}

std::size_t KvCacheConfig<KimiK2Arch>::CacheKeyBytesPerToken(
    const config::ModelConfig& cfg, bool fp8) {
  if (fp8) {
    return CacheKeyWidth(cfg);
  }
  return CacheKeyWidth(cfg) * config::ByteSize(cfg.torch_dtype).value_or(0);
}

std::size_t KvCacheConfig<KimiK2Arch>::CachePageAlignment(
    const config::ModelConfig& /*cfg*/, std::size_t /*position*/) {
  return 1;
}

std::size_t KvCacheConfig<KimiK2Arch>::CacheScratchWidthPerToken(
    const config::ModelConfig& cfg, std::size_t tp) {
  const auto& kimi = Specific(cfg.kimik2_specific);
  const std::size_t heads_per_rank =
      cfg.num_attention_heads / (tp == 0 ? 1 : tp);
  return kimi.kv_lora_rank + kimi.qk_rope_head_dim +
         heads_per_rank * kimi.qk_nope_head_dim +
         heads_per_rank * kimi.v_head_dim;
}

std::size_t KvCacheConfig<KimiK2Arch>::CachePagesRequired(
    const config::ModelConfig& /*cfg*/, std::size_t /*position*/,
    std::size_t prompt_len) {
  return kv_geometry_internal::DefaultCachePagesRequired(prompt_len);
}

absl::StatusOr<bool> ParseKimiFp8Cache(std::optional<std::string_view> value) {
  if (!value.has_value() || *value == "0") {
    return false;
  }
  if (*value == "1") {
    return true;
  }
  return absl::InvalidArgumentError(
      absl::StrCat(kKimiFp8CacheEnv, " must be 0 or 1, got \"", *value, "\""));
}

absl::StatusOr<bool> KimiFp8CacheEnabled(const base::Env& env) {
  const auto value = env.Get(kKimiFp8CacheEnv);
  if (!value.ok()) {
    return value.status();
  }
  return ParseKimiFp8Cache(*value);
}

std::size_t KvCacheConfig<QwenArch>::CachePageLayers(
    const config::ModelConfig& cfg) {
  const std::vector<config::LayerMixer>& layers =
      Specific(cfg.qwen_specific).layer_types;
  return static_cast<std::size_t>(
      std::ranges::count(layers, config::LayerMixer::kFullAttention));
}

std::size_t KvCacheConfig<QwenArch>::CacheKeyBytesPerToken(
    const config::ModelConfig& cfg) {
  return CacheKeyWidth(cfg) * config::ByteSize(cfg.torch_dtype).value_or(0);
}

std::size_t KvCacheConfig<QwenArch>::CachePageAlignment(
    const config::ModelConfig& /*cfg*/, std::size_t /*position*/) {
  return 1;
}

std::size_t KvCacheConfig<QwenArch>::CacheScratchWidthPerToken(
    const config::ModelConfig& /*cfg*/, std::size_t /*tp*/) {
  return 0;
}

std::size_t KvCacheConfig<QwenArch>::CachePagesRequired(
    const config::ModelConfig& /*cfg*/, std::size_t /*position*/,
    std::size_t prompt_len) {
  return kv_geometry_internal::DefaultCachePagesRequired(prompt_len);
}

std::size_t KvCacheConfig<QwenArch>::StateLayers(
    const config::ModelConfig& cfg) {
  const std::vector<config::LayerMixer>& layers =
      Specific(cfg.qwen_specific).layer_types;
  return static_cast<std::size_t>(
      std::ranges::count(layers, config::LayerMixer::kLinearAttention));
}

std::size_t KvCacheConfig<QwenArch>::ConvStateBytesPerSlot(
    const config::ModelConfig& cfg, std::size_t tp) {
  const config::LinearAttentionConfig& linear =
      Specific(Specific(cfg.qwen_specific).linear_attention);
  const std::size_t width = tp == 0 ? 1 : tp;
  const std::size_t key_channels =
      2 * (linear.num_key_heads / width) * linear.key_head_dim;
  const std::size_t value_channels =
      (linear.num_value_heads / width) * linear.value_head_dim;
  const std::size_t elements =
      (key_channels + value_channels) * (linear.conv_kernel_dim - 1);
  return elements * config::ByteSize(cfg.torch_dtype).value_or(0);
}

std::size_t KvCacheConfig<QwenArch>::RecurrentStateBytesPerSlot(
    const config::ModelConfig& cfg, std::size_t tp) {
  const config::LinearAttentionConfig& linear =
      Specific(Specific(cfg.qwen_specific).linear_attention);
  const std::size_t width = tp == 0 ? 1 : tp;
  const std::size_t elements = (linear.num_value_heads / width) *
                               linear.key_head_dim * linear.value_head_dim;
  return elements * config::ByteSize(linear.recurrent_state_dtype).value_or(0);
}

std::size_t KvCacheConfig<QwenArch>::HybridStateBytesPerSlot(
    const config::ModelConfig& cfg, std::size_t tp) {
  const std::size_t state_layers = StateLayers(cfg);
  if (state_layers == 0) {
    // Dense models carry no linear-attention config and no state budget.
    return 0;
  }
  return state_layers *
         (ConvStateBytesPerSlot(cfg, tp) + RecurrentStateBytesPerSlot(cfg, tp));
}

absl::StatusOr<std::vector<QwenStageGeometry>> QwenStages(
    const config::ModelConfig& cfg, std::size_t tp, std::size_t pp) {
  const auto& qwen = cfg.qwen_specific;
  if (!qwen || qwen->layer_types.size() != cfg.num_hidden_layers || pp == 0 ||
      pp > cfg.num_hidden_layers || cfg.num_attention_heads == 0) {
    return absl::InvalidArgumentError("invalid Qwen cache topology");
  }
  const auto& linear = qwen->linear_attention;
  if (KvCacheConfig<QwenArch>::StateLayers(cfg) != 0 &&
      (!linear || linear->conv_kernel_dim < 2)) {
    return absl::InvalidArgumentError("invalid Qwen linear attention shape");
  }
  // The config module owns sharding and layer placement for both the engine
  // and the PD protocol. Count only the regions physically present per rank.
  OPENINFER_ASSIGN_OR_RETURN(const auto layouts,
                             config::DescribeStateLayout(cfg, tp, pp));
  std::vector<QwenStageGeometry> stages(pp);
  std::size_t row_bytes = 0;
  for (const auto& layout : layouts) {
    auto& stage = stages[layout.stage];
    stage.first_layer = layout.layers.front();
    for (const auto& region : layout.regions) {
      const auto layers = region.layers.size();
      const auto bytes = CheckedMul(layers, region.bytes_per_layer);
      if (!bytes || *bytes == 0) {
        return absl::InvalidArgumentError("invalid Qwen region size");
      }
      switch (region.kind) {
        case config::StateRegionKind::kKvCache:
          row_bytes = region.bytes_per_layer;
          stage.kv_layers = layers;
          stage.page_bytes = CheckedMul(*bytes, kTokensPerPage).value_or(0);
          if (stage.page_bytes == 0) {
            return absl::InvalidArgumentError("Qwen page size overflow");
          }
          break;
        case config::StateRegionKind::kConvState:
          stage.state_layers = layers;
          stage.conv_bytes = *bytes;
          break;
        case config::StateRegionKind::kRecurrentState:
          stage.recurrent_bytes = *bytes;
          break;
      }
    }
  }
  for (auto& stage : stages) {
    stage.row_bytes = row_bytes;
  }
  return stages;
}

}  // namespace openinfer::engine
