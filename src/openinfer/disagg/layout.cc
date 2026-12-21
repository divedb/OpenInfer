#include "openinfer/disagg/layout.h"

#include <algorithm>
#include <limits>
#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/config/dtype.h"

namespace openinfer::disagg {
namespace {

// One page's bytes across `stages` pipeline stages: layers per stage,
// tokens per page, row bytes.
absl::StatusOr<std::uint64_t> CachePageBytes(std::uint32_t layers,
                                             std::uint32_t row_bytes,
                                             std::uint32_t tokens_per_page,
                                             std::uint32_t stages) {
  if (stages == 0) {
    return absl::InvalidArgumentError(
        "unsupported Kimi prefill cache topology");
  }
  const std::uint64_t layer_count =
      (static_cast<std::uint64_t>(layers) + stages - 1) / stages;
  const auto tokens = static_cast<std::uint64_t>(tokens_per_page);
  const auto bytes = static_cast<std::uint64_t>(row_bytes);
  const std::uint64_t product = layer_count * tokens * bytes;
  if (tokens != 0 && bytes != 0 &&
      (product / (tokens * bytes) != layer_count)) {
    return absl::InvalidArgumentError("Kimi cache page stride overflows u64");
  }
  return product;
}

absl::Status Invalid(std::string_view message) {
  return absl::InvalidArgumentError(std::string(message));
}

}  // namespace

std::string_view CacheDtypeName(CacheDtype dtype) {
  switch (dtype) {
    case CacheDtype::kFp8E4m3:
      return "fp8_e4m3";
    case CacheDtype::kBfloat16:
      return "bf16";
    case CacheDtype::kFloat32:
      return "f32";
  }
  return "fp8_e4m3";
}

std::optional<CacheDtype> ParseCacheDtype(std::string_view name) {
  if (name == "fp8_e4m3") {
    return CacheDtype::kFp8E4m3;
  }
  if (name == "bf16") {
    return CacheDtype::kBfloat16;
  }
  if (name == "f32") {
    return CacheDtype::kFloat32;
  }
  return std::nullopt;
}

absl::StatusOr<KimiCacheLayout> KimiCacheLayout::FromModelConfig(
    const config::ModelConfig& config) {
  if (config.model_type != config::ModelType::kKimiK2) {
    return Invalid("disaggregated KV transfer requires a Kimi K2 model");
  }
  if (!config.kimik2_specific.has_value()) {
    return Invalid("Kimi MLA cache dimensions are missing");
  }
  const auto& kimi = *config.kimik2_specific;
  const std::size_t width = kimi.kv_lora_rank + kimi.qk_rope_head_dim;
  if (width == 0 || width > 0xFFFFFFFFU) {
    return Invalid("invalid Kimi FP8 cache row width");
  }
  if (config.num_hidden_layers == 0 || config.num_hidden_layers > 0xFFFFFFFFU) {
    return Invalid("invalid Kimi layer count");
  }
  return KimiCacheLayout{
      .layer_count = static_cast<std::uint32_t>(config.num_hidden_layers),
      .row_width = static_cast<std::uint32_t>(width)};
}

engine::QwenStageGeometry CacheLayout::RankGeometry(std::size_t rank) const {
  engine::QwenStageGeometry result;
  result.row_bytes = row_bytes;
  if (!qwen) {
    result.page_bytes = page_bytes;
    return result;
  }
  const auto& layers = qwen->stages.at(rank / tensor_parallel_size);
  result.kv_layers = static_cast<std::size_t>(std::ranges::count(layers, 'F'));
  result.state_layers = layers.size() - result.kv_layers;
  result.page_bytes = result.kv_layers * tokens_per_page * row_bytes;
  if (state) {
    result.conv_bytes = result.state_layers * state->regions.at(0).layer_stride;
    result.recurrent_bytes =
        result.state_layers * state->regions.at(1).layer_stride;
  }
  return result;
}

namespace {
absl::Status AddStateLayout(const config::ModelConfig& config,
                            std::size_t tensor_parallel_size, QwenLayout& shape,
                            CacheLayout& layout) {
  using QwenGeometry = engine::KvCacheConfig<engine::QwenArch>;
  if (!config.qwen_specific) {
    return Invalid("missing Qwen fields");
  }
  if (QwenGeometry::StateLayers(config) == 0) {
    return absl::OkStatus();
  }
  const auto& linear = config.qwen_specific->linear_attention;
  if (!linear || (linear->recurrent_state_dtype != config::DType::kBfloat16 &&
                  linear->recurrent_state_dtype != config::DType::kFloat32)) {
    return Invalid("missing or unsupported Qwen linear-attention state");
  }
  shape.key_heads = linear->num_key_heads / tensor_parallel_size;
  shape.value_heads = linear->num_value_heads / tensor_parallel_size;
  shape.history = linear->conv_kernel_dim - 1;
  shape.key_dim = linear->key_head_dim;
  shape.value_dim = linear->value_head_dim;
  if (QwenGeometry::ConvStateBytesPerSlot(config, tensor_parallel_size) >
          std::numeric_limits<std::uint32_t>::max() ||
      QwenGeometry::RecurrentStateBytesPerSlot(config, tensor_parallel_size) >
          std::numeric_limits<std::uint32_t>::max()) {
    return Invalid("Qwen state stride overflows");
  }
  StateLayout state;
  state.version = 1;
  StateRegion conv;
  conv.kind = "conv";
  conv.layer_count =
      static_cast<std::uint32_t>(QwenGeometry::StateLayers(config));
  conv.layer_stride = static_cast<std::uint32_t>(
      QwenGeometry::ConvStateBytesPerSlot(config, tensor_parallel_size));
  conv.dtype = std::string(CacheDtypeName(
      config.torch_dtype == config::DType::kFloat32 ? CacheDtype::kFloat32
                                                    : CacheDtype::kBfloat16));
  StateRegion recurrent;
  recurrent.kind = "recurrent";
  recurrent.layer_count = conv.layer_count;
  recurrent.layer_stride = static_cast<std::uint32_t>(
      QwenGeometry::RecurrentStateBytesPerSlot(config, tensor_parallel_size));
  recurrent.dtype = std::string(
      CacheDtypeName(linear->recurrent_state_dtype == config::DType::kBfloat16
                         ? CacheDtype::kBfloat16
                         : CacheDtype::kFloat32));
  if (conv.layer_stride == 0 || recurrent.layer_stride == 0) {
    return Invalid("Qwen state regions must be non-empty");
  }
  state.bytes_per_slot =
      static_cast<std::uint64_t>(conv.layer_count) *
      (std::uint64_t{conv.layer_stride} + recurrent.layer_stride);
  state.regions = {std::move(conv), std::move(recurrent)};
  layout.state = std::move(state);
  return absl::OkStatus();
}

absl::Status CheckQwenArenas(std::span<const engine::KvCacheArena> arenas,
                             std::span<const engine::QwenStageGeometry> stages,
                             std::size_t tensor_parallel_size) {
  std::optional<std::size_t> count;
  for (std::size_t rank = 0; rank < arenas.size(); ++rank) {
    const auto& arena = arenas[rank];
    const auto stride = stages[rank / tensor_parallel_size].page_bytes;
    if (arena.rank != rank || arena.page_bytes != stride ||
        (stride == 0 && arena.length != 0)) {
      return Invalid("unsupported Qwen cache page stride or rank");
    }
    if (stride != 0) {
      if (!arena.PageAddress(0) || arena.length % stride != 0 ||
          (count && *count != arena.PageCount())) {
        return Invalid("invalid Qwen page arena");
      }
      count = arena.PageCount();
    }
  }
  return absl::OkStatus();
}

absl::Status ValidateQwen(const CacheLayout& layout, const QwenLayout& shape) {
  if (shape.checkpoint.empty() ||
      shape.stages.size() != layout.pipeline_parallel_size ||
      shape.head_dim == 0 || layout.layout_version != 2 ||
      (layout.architecture != "qwen3" && layout.architecture != "qwen3_moe" &&
       layout.architecture != "qwen3_5_moe")) {
    return Invalid("invalid Qwen checkpoint or stages");
  }
  std::size_t full = 0;
  std::size_t linear = 0;
  std::size_t max_full = 0;
  for (const auto& layers : shape.stages) {
    if (layers.empty() || layers.find_first_not_of("FL") != std::string::npos) {
      return Invalid("invalid Qwen layer mapping");
    }
    const auto count =
        static_cast<std::size_t>(std::ranges::count(layers, 'F'));
    full += count;
    linear += layers.size() - count;
    max_full = std::max(max_full, count);
  }
  if (full != layout.layer_count ||
      max_full * layout.tokens_per_page * layout.row_bytes !=
          layout.page_bytes ||
      (linear != 0) != layout.state.has_value()) {
    return Invalid("inconsistent Qwen geometry");
  }
  if (layout.state) {
    const auto& state = *layout.state;
    if (state.version != 1 || state.regions.size() != 2) {
      return Invalid("invalid Qwen state layout");
    }
    const auto& conv = state.regions[0];
    const auto& rec = state.regions[1];
    if (conv.kind != "conv" || rec.kind != "recurrent" ||
        conv.layer_count != linear || rec.layer_count != linear ||
        conv.layer_stride == 0 || rec.layer_stride == 0 ||
        state.bytes_per_slot !=
            linear * (std::size_t{conv.layer_stride} + rec.layer_stride)) {
      return Invalid("invalid Qwen state regions");
    }
  }
  return absl::OkStatus();
}
}  // namespace

absl::StatusOr<CacheLayout> CacheLayout::DecodedLayout() const {
  if (protocol_version != 1 || tensor_parallel_size == 0 ||
      pipeline_parallel_size == 0 || layer_count == 0 || row_bytes == 0 ||
      tokens_per_page != engine::kTokensPerPage) {
    return Invalid("invalid cache geometry");
  }
  if (qwen) {
    OPENINFER_RETURN_IF_ERROR(ValidateQwen(*this, *qwen));
    return *this;
  }
  if (architecture != "kimi_k2" || state || layout_version != 1 ||
      cache_dtype != CacheDtype::kFp8E4m3 || row_bytes != row_width ||
      layer_count < pipeline_parallel_size) {
    return Invalid("invalid Kimi layout");
  }
  CacheLayout decoded = *this;
  const auto source_page_bytes = CachePageBytes(
      layer_count, row_bytes, tokens_per_page, pipeline_parallel_size);
  if (!source_page_bytes.ok()) {
    return source_page_bytes.status();
  }
  if (page_bytes != *source_page_bytes) {
    return Invalid("unsupported Kimi prefill cache topology");
  }
  switch (tensor_parallel_size) {
    case 8: {
      if (pipeline_parallel_size != 1) {
        return Invalid("unsupported Kimi prefill cache topology");
      }
      return decoded;
    }
    case 4: {
      if (pipeline_parallel_size != 2) {
        return Invalid("unsupported Kimi prefill cache topology");
      }
      const auto single_stage =
          CachePageBytes(layer_count, row_bytes, tokens_per_page, 1);
      if (!single_stage.ok()) {
        return single_stage.status();
      }
      decoded.page_bytes = *single_stage;
      decoded.tensor_parallel_size = 8;
      decoded.pipeline_parallel_size = 1;
      return decoded;
    }
    default:
      return Invalid("unsupported Kimi prefill cache topology");
  }
}

absl::StatusOr<CacheLayout> KimiFp8Layout(
    const KimiCacheLayout& kimi_layout,
    std::span<const engine::KvCacheArena> arenas,
    std::size_t pipeline_parallel_size) {
  if (arenas.size() != 8) {
    return Invalid("Kimi disaggregated cache requires eight GPU arenas");
  }
  std::uint32_t tensor_parallel_size = 0;
  switch (pipeline_parallel_size) {
    case 1:
      tensor_parallel_size = 8;
      break;
    case 2:
      tensor_parallel_size = 4;
      break;
    default:
      return Invalid("Kimi disaggregated cache requires PP1 or PP2");
  }
  const auto expected_page_bytes =
      CachePageBytes(kimi_layout.layer_count, kimi_layout.row_width, 64,
                     static_cast<std::uint32_t>(pipeline_parallel_size));
  if (!expected_page_bytes.ok()) {
    return expected_page_bytes.status();
  }
  const std::size_t page_bytes = arenas.front().page_bytes;
  if (static_cast<std::uint64_t>(page_bytes) != *expected_page_bytes) {
    return Invalid("unsupported Kimi FP8 cache page stride");
  }
  const std::size_t page_count = arenas.front().PageCount();
  if (page_count == 0 ||
      std::any_of(arenas.begin(), arenas.end(),
                  [&arenas](const engine::KvCacheArena& arena) {
                    return arena.rank != static_cast<std::size_t>(
                                             &arena - arenas.data()) ||
                           arena.page_bytes != arenas.front().page_bytes ||
                           arena.length % arenas.front().page_bytes != 0 ||
                           arena.PageCount() != arenas.front().PageCount();
                  })) {
    return Invalid(
        "Kimi cache arenas have invalid rank ordering or page geometry");
  }
  CacheLayout layout;
  layout.protocol_version = 1;
  layout.layout_version = 1;
  layout.architecture = "kimi_k2";
  layout.cache_dtype = CacheDtype::kFp8E4m3;
  layout.tokens_per_page = 64;
  layout.layer_count = kimi_layout.layer_count;
  layout.row_width = kimi_layout.row_width;
  layout.row_bytes = kimi_layout.row_width;
  layout.page_bytes = *expected_page_bytes;
  layout.tensor_parallel_size = tensor_parallel_size;
  layout.pipeline_parallel_size =
      static_cast<std::uint32_t>(pipeline_parallel_size);
  OPENINFER_RETURN_IF_ERROR(layout.DecodedLayout().status());
  return layout;
}

absl::StatusOr<CacheLayout> QwenCacheLayout(
    const config::ModelConfig& config,
    std::span<const engine::KvCacheArena> arenas,
    std::size_t tensor_parallel_size, std::size_t pipeline_parallel_size,
    std::string_view checkpoint) {
  if (!config.IsQwen() || !config.qwen_specific || checkpoint.empty() ||
      tensor_parallel_size == 0 || pipeline_parallel_size == 0 ||
      arenas.size() / tensor_parallel_size != pipeline_parallel_size ||
      arenas.size() % tensor_parallel_size != 0 ||
      (config.torch_dtype != config::DType::kBfloat16 &&
       config.torch_dtype != config::DType::kFloat32)) {
    return Invalid("invalid Qwen checkpoint, dtype or topology");
  }
  OPENINFER_ASSIGN_OR_RETURN(
      const auto stages,
      engine::QwenStages(config, tensor_parallel_size, pipeline_parallel_size));
  using QwenGeometry = engine::KvCacheConfig<engine::QwenArch>;
  const auto cache_layers = QwenGeometry::CachePageLayers(config);
  const auto row_bytes = stages.front().row_bytes;
  if (row_bytes > std::numeric_limits<std::uint32_t>::max() ||
      QwenGeometry::CacheKeyWidth(config) >
          std::numeric_limits<std::uint32_t>::max() / 2) {
    return Invalid("Qwen row size overflows");
  }
  QwenLayout shape;
  shape.checkpoint = checkpoint;
  shape.head_dim = config.HeadDim();
  std::size_t expected_page_bytes = 0;
  for (const auto& stage : stages) {
    auto& mixers = shape.stages.emplace_back();
    for (std::size_t i = 0; i < stage.kv_layers + stage.state_layers; ++i) {
      mixers.push_back(
          config.qwen_specific->layer_types[stage.first_layer + i] ==
                  config::LayerMixer::kFullAttention
              ? 'F'
              : 'L');
    }
    expected_page_bytes = std::max(expected_page_bytes, stage.page_bytes);
  }
  OPENINFER_RETURN_IF_ERROR(
      CheckQwenArenas(arenas, stages, tensor_parallel_size));
  CacheLayout layout;
  layout.protocol_version = 1;
  layout.layout_version = 2;
  // The config.json spelling of the model type: the wire tag matches the
  // checkpoint's own names.
  switch (config.model_type) {
    case config::ModelType::kQwen3:
      layout.architecture = "qwen3";
      break;
    case config::ModelType::kQwen3Moe:
      layout.architecture = "qwen3_moe";
      break;
    case config::ModelType::kQwen3_5Moe:
      layout.architecture = "qwen3_5_moe";
      break;
    default:
      return Invalid("disaggregated Qwen transfer requires a Qwen model");
  }
  layout.cache_dtype = config.torch_dtype == config::DType::kFloat32
                           ? CacheDtype::kFloat32
                           : CacheDtype::kBfloat16;
  layout.tokens_per_page = 64;
  layout.layer_count = static_cast<std::uint32_t>(cache_layers);
  layout.row_width =
      static_cast<std::uint32_t>((QwenGeometry::CacheKeyWidth(config) +
                                  QwenGeometry::CacheValueWidth(config)));
  layout.row_bytes = static_cast<std::uint32_t>(row_bytes);
  layout.page_bytes = expected_page_bytes;
  layout.tensor_parallel_size =
      static_cast<std::uint32_t>(tensor_parallel_size);
  layout.pipeline_parallel_size =
      static_cast<std::uint32_t>(pipeline_parallel_size);

  OPENINFER_RETURN_IF_ERROR(
      AddStateLayout(config, tensor_parallel_size, shape, layout));
  layout.qwen = std::move(shape);
  return layout.DecodedLayout();
}

}  // namespace openinfer::disagg
