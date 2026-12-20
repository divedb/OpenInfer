#include "openinfer/config/model_config.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "nlohmann/json.hpp"
#include "openinfer/base/status_macros.h"

namespace openinfer::config {
namespace {

// Document order matters: serde visits the fields of an object in the order
// they appear and reports the first failure.
using Json = nlohmann::ordered_json;

// --- serde-style errors -----------------------------------------------------
//
// The reference's errors come from serde; the texts below reproduce serde's
// wording without serde_json's position suffix.

std::string RustDebugString(std::string_view text) {
  std::string out = "\"";
  for (const char c : text) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        out += c;
    }
  }
  return out + "\"";
}

std::string FloatText(double value) {
  if (std::isnan(value)) {
    return "NaN";
  }
  if (std::isinf(value)) {
    return value > 0 ? "inf" : "-inf";
  }
  std::array<char, 64> buffer{};
  const auto [end, ec] =
      std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
  std::string text(buffer.data(), end);
  // serde prints floats with a decimal point (`32.0`, not `32`).
  if (text.find_first_of(".e") == std::string::npos) {
    text += ".0";
  }
  return text;
}

std::string Unexpected(const Json& value) {
  switch (value.type()) {
    case Json::value_t::null:
      return "null";
    case Json::value_t::boolean:
      return absl::StrCat("boolean `", value.get<bool>() ? "true" : "false",
                          "`");
    case Json::value_t::number_unsigned:
      return absl::StrCat("integer `", value.get<std::uint64_t>(), "`");
    case Json::value_t::number_integer:
      return absl::StrCat("integer `", value.get<std::int64_t>(), "`");
    case Json::value_t::number_float:
      return absl::StrCat("floating point `", FloatText(value.get<double>()),
                          "`");
    case Json::value_t::string:
      return absl::StrCat("string ",
                          RustDebugString(value.get_ref<const std::string&>()));
    case Json::value_t::array:
      return "sequence";
    default:
      return "map";
  }
}

absl::Status InvalidType(const Json& value, std::string_view expected) {
  return absl::InvalidArgumentError(absl::StrCat(
      "invalid type: ", Unexpected(value), ", expected ", expected));
}

absl::Status MissingField(std::string_view name) {
  return absl::InvalidArgumentError(absl::StrCat("missing field `", name, "`"));
}

std::string ExpectedVariants(const std::vector<std::string_view>& names) {
  std::vector<std::string> quoted;
  quoted.reserve(names.size());
  for (const std::string_view name : names) {
    quoted.push_back(absl::StrCat("`", name, "`"));
  }
  if (quoted.size() == 1) {
    return quoted[0];
  }
  if (quoted.size() == 2) {
    return absl::StrCat(quoted[0], " or ", quoted[1]);
  }
  return absl::StrCat("one of ", absl::StrJoin(quoted, ", "));
}

// --- scalar readers ---------------------------------------------------------

absl::StatusOr<std::size_t> ReadUsize(const Json& value) {
  if (value.is_number_unsigned()) {
    return static_cast<std::size_t>(value.get<std::uint64_t>());
  }
  if (value.is_number_integer()) {
    return absl::InvalidArgumentError(
        absl::StrCat("invalid value: ", Unexpected(value), ", expected usize"));
  }
  return InvalidType(value, "usize");
}

absl::StatusOr<std::uint32_t> ReadU32(const Json& value) {
  if (value.is_number_unsigned() &&
      value.get<std::uint64_t>() <= std::numeric_limits<std::uint32_t>::max()) {
    return static_cast<std::uint32_t>(value.get<std::uint64_t>());
  }
  if (value.is_number_integer()) {
    return absl::InvalidArgumentError(
        absl::StrCat("invalid value: ", Unexpected(value), ", expected u32"));
  }
  return InvalidType(value, "u32");
}

// serde reads every JSON number into an f32 with a plain `as` cast: integers
// directly, floats through f64. static_cast rounds to nearest the same way.
absl::StatusOr<float> ReadF32(const Json& value) {
  if (value.is_number_unsigned()) {
    return static_cast<float>(value.get<std::uint64_t>());
  }
  if (value.is_number_integer()) {
    return static_cast<float>(value.get<std::int64_t>());
  }
  if (value.is_number_float()) {
    return static_cast<float>(value.get<double>());
  }
  return InvalidType(value, "f32");
}

absl::StatusOr<bool> ReadBool(const Json& value) {
  if (value.is_boolean()) {
    return value.get<bool>();
  }
  return InvalidType(value, "a boolean");
}

// Reads a unit-variant enum spelled as a string. `names` is in declaration
// order, which serde's message follows.
absl::StatusOr<std::size_t> ReadVariant(
    const Json& value, const std::vector<std::string_view>& names) {
  if (!value.is_string()) {
    return InvalidType(value, "variant identifier");
  }
  const auto& text = value.get_ref<const std::string&>();
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (names[i] == text) {
      return i;
    }
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "unknown variant `", text, "`, expected ", ExpectedVariants(names)));
}

absl::StatusOr<std::vector<std::size_t>> ReadUsizeList(const Json& value) {
  if (!value.is_array()) {
    return InvalidType(value, "a sequence");
  }
  std::vector<std::size_t> out;
  for (const Json& item : value) {
    OPENINFER_ASSIGN_OR_RETURN(const std::size_t entry, ReadUsize(item));
    out.push_back(entry);
  }
  return out;
}

// `VecOrSingle<u32>`: untagged, a single number tried before a list.
absl::StatusOr<std::vector<std::uint32_t>> ReadEos(const Json& value) {
  if (auto single = ReadU32(value); single.ok()) {
    return std::vector<std::uint32_t>{*single};
  }
  if (value.is_array()) {
    std::vector<std::uint32_t> out;
    bool ok = true;
    for (const Json& item : value) {
      auto entry = ReadU32(item);
      if (!entry.ok()) {
        ok = false;
        break;
      }
      out.push_back(*entry);
    }
    if (ok) {
      return out;
    }
  }
  return absl::InvalidArgumentError(
      "data did not match any variant of untagged enum VecOrSingle");
}

// --- struct readers ---------------------------------------------------------

// One field of a struct: its JSON names, whether it must be present, and the
// handler that stores it.
struct Field {
  std::string_view name;
  std::string_view alias;
  bool required;
  std::function<absl::Status(const Json&)> read;
};

// Visits `object` like a serde-derived struct deserializer: entries in
// document order, unknown keys skipped, a field named twice (directly or
// through its alias) rejected, then the first missing required field in
// declaration order reported. `waived` may excuse a required field once all
// entries are read.
absl::Status ReadStruct(
    const Json& object, std::string_view struct_name,
    std::vector<Field>& fields,
    const std::function<bool(std::string_view)>& waived = nullptr) {
  if (!object.is_object()) {
    return InvalidType(object, absl::StrCat("struct ", struct_name));
  }
  std::vector<bool> seen(fields.size(), false);
  for (const auto& [key, value] : object.items()) {
    for (std::size_t i = 0; i < fields.size(); ++i) {
      const Field& field = fields[i];
      if (key != field.name && (field.alias.empty() || key != field.alias)) {
        continue;
      }
      if (seen[i]) {
        return absl::InvalidArgumentError(
            absl::StrCat("duplicate field `", field.name, "`"));
      }
      seen[i] = true;
      OPENINFER_RETURN_IF_ERROR(field.read(value));
      break;
    }
  }
  for (std::size_t i = 0; i < fields.size(); ++i) {
    if (fields[i].required && !seen[i] && !(waived && waived(fields[i].name))) {
      return MissingField(fields[i].name);
    }
  }
  return absl::OkStatus();
}

template <typename T, typename Reader>
std::function<absl::Status(const Json&)> Store(T& target, Reader reader) {
  return [&target, reader](const Json& value) -> absl::Status {
    OPENINFER_ASSIGN_OR_RETURN(target, reader(value));
    return absl::OkStatus();
  };
}

// An `Option<T>` field: null is None.
template <typename T, typename Reader>
std::function<absl::Status(const Json&)> StoreOptional(std::optional<T>& target,
                                                       Reader reader) {
  return [&target, reader](const Json& value) -> absl::Status {
    if (value.is_null()) {
      target.reset();
      return absl::OkStatus();
    }
    OPENINFER_ASSIGN_OR_RETURN(T parsed, reader(value));
    target = std::move(parsed);
    return absl::OkStatus();
  };
}

absl::StatusOr<RopeScalingLlama3> ReadRopeLlama3(const Json& object) {
  RopeScalingLlama3 out;
  std::vector<Field> fields = {
      {"factor", "", true, Store(out.factor, ReadF32)},
      {"low_freq_factor", "", true, Store(out.low_freq_factor, ReadF32)},
      {"high_freq_factor", "", true, Store(out.high_freq_factor, ReadF32)},
      {"original_max_position_embeddings", "", true,
       Store(out.original_max_position_embeddings, ReadUsize)},
  };
  OPENINFER_RETURN_IF_ERROR(ReadStruct(object, "RopeScalingLLama3", fields));
  return out;
}

absl::StatusOr<RopeScalingYarn> ReadRopeYarn(const Json& object) {
  RopeScalingYarn out;
  std::vector<Field> fields = {
      {"beta_fast", "", true, Store(out.beta_fast, ReadF32)},
      {"beta_slow", "", true, Store(out.beta_slow, ReadF32)},
      {"factor", "", true, Store(out.factor, ReadF32)},
      {"mscale", "", true, Store(out.mscale, ReadF32)},
      {"mscale_all_dim", "", true, Store(out.mscale_all_dim, ReadF32)},
      {"original_max_position_embeddings", "", true,
       Store(out.original_max_position_embeddings, ReadUsize)},
  };
  OPENINFER_RETURN_IF_ERROR(ReadStruct(object, "RopeScalingYarn", fields));
  return out;
}

absl::StatusOr<RopeScalingConfig> ReadRopeScaling(const Json& value) {
  if (auto llama3 = ReadRopeLlama3(value); llama3.ok()) {
    return RopeScalingConfig(*llama3);
  }
  if (auto yarn = ReadRopeYarn(value); yarn.ok()) {
    return RopeScalingConfig(*yarn);
  }
  return absl::InvalidArgumentError(
      "data did not match any variant of untagged enum RopeScalingConfig");
}

// The `#[serde(flatten)] Option<...>` groups see the whole object and become
// None when any of their fields is missing or malformed.
std::optional<Llama3SpecificConfig> ReadLlama3Specific(const Json& object) {
  Llama3SpecificConfig out;
  std::vector<Field> fields = {
      {"tie_word_embeddings", "", true,
       Store(out.tie_word_embeddings, ReadBool)},
  };
  if (!ReadStruct(object, "Llama3SpecificConfig", fields).ok()) {
    return std::nullopt;
  }
  return out;
}

std::optional<Llama4SpecificConfig> ReadLlama4Specific(const Json& object) {
  Llama4SpecificConfig out;
  std::vector<Field> fields = {
      {"attention_chunk_size", "", true,
       Store(out.attention_chunk_size, ReadUsize)},
      {"interleave_moe_layer_step", "", true,
       Store(out.interleave_moe_layer_step, ReadUsize)},
      {"intermediate_size_mlp", "", true,
       Store(out.intermediate_size_mlp, ReadUsize)},
      {"num_experts_per_tok", "", true,
       Store(out.num_experts_per_tok, ReadUsize)},
      {"num_local_experts", "", true, Store(out.num_local_experts, ReadUsize)},
      {"output_router_logits", "", true,
       Store(out.output_router_logits, ReadBool)},
      {"router_aux_loss_coef", "", true,
       Store(out.router_aux_loss_coef, ReadF32)},
      {"router_jitter_noise", "", true,
       Store(out.router_jitter_noise, ReadF32)},
      {"use_qk_norm", "", true, Store(out.use_qk_norm, ReadBool)},
  };
  if (!ReadStruct(object, "Llama4SpecificConfig", fields).ok()) {
    return std::nullopt;
  }
  return out;
}

absl::StatusOr<Kimi2SpecificConfig> ReadKimiSpecific(const Json& object) {
  Kimi2SpecificConfig out;
  const auto scoring =
      [](const Json& value) -> absl::StatusOr<MoeScoringFunction> {
    OPENINFER_ASSIGN_OR_RETURN(const std::size_t index,
                               ReadVariant(value, {"softmax", "sigmoid"}));
    return index == 0 ? MoeScoringFunction::kSoftmax
                      : MoeScoringFunction::kSigmoid;
  };
  std::vector<Field> fields = {
      {"q_lora_rank", "", true, Store(out.q_lora_rank, ReadUsize)},
      {"kv_lora_rank", "", true, Store(out.kv_lora_rank, ReadUsize)},
      {"qk_rope_head_dim", "", true, Store(out.qk_rope_head_dim, ReadUsize)},
      {"qk_nope_head_dim", "", true, Store(out.qk_nope_head_dim, ReadUsize)},
      {"v_head_dim", "", true, Store(out.v_head_dim, ReadUsize)},
      {"n_routed_experts", "", true, Store(out.n_routed_experts, ReadUsize)},
      {"n_shared_experts", "", true, Store(out.n_shared_experts, ReadUsize)},
      {"moe_intermediate_size", "", true,
       Store(out.moe_intermediate_size, ReadUsize)},
      {"num_experts_per_tok", "", true,
       Store(out.num_experts_per_tok, ReadUsize)},
      {"first_k_dense_replace", "", true,
       Store(out.first_k_dense_replace, ReadUsize)},
      {"scoring_func", "", true, Store(out.scoring_func, scoring)},
      {"routed_scaling_factor", "", false,
       Store(out.routed_scaling_factor, ReadF32)},
      {"norm_topk_prob", "", false, Store(out.norm_topk_prob, ReadBool)},
  };
  OPENINFER_RETURN_IF_ERROR(ReadStruct(object, "Kimi2SpecificConfig", fields));
  return out;
}

// --- model types ------------------------------------------------------------

// The reference's four spellings first, in its declaration order: an unknown
// type is reported with exactly the reference's list.
constexpr std::array<std::string_view, 4> kInfireModelTypes = {
    "llama", "llama4_text", "mistral", "kimi_k2"};

std::optional<ModelType> ParseModelType(std::string_view name) {
  static constexpr std::array<std::pair<std::string_view, ModelType>, 8> kAll =
      {{
          {"llama", ModelType::kLlama},
          {"llama4_text", ModelType::kLlama4Text},
          {"mistral", ModelType::kMistral},
          {"kimi_k2", ModelType::kKimiK2},
          {"qwen3", ModelType::kQwen3},
          {"qwen3_moe", ModelType::kQwen3Moe},
          {"qwen3_5_moe", ModelType::kQwen3_5Moe},
          {"qwen3_5_moe_text", ModelType::kQwen3_5Moe},
      }};
  for (const auto& [spelling, type] : kAll) {
    if (spelling == name) {
      return type;
    }
  }
  return std::nullopt;
}

absl::StatusOr<ModelType> ReadModelType(const Json& value) {
  if (!value.is_string()) {
    return InvalidType(value, "variant identifier");
  }
  const auto& text = value.get_ref<const std::string&>();
  if (const auto type = ParseModelType(text)) {
    return *type;
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "unknown variant `", text, "`, expected ",
      ExpectedVariants({kInfireModelTypes.begin(), kInfireModelTypes.end()}),
      " or a Qwen type (`qwen3`, `qwen3_moe`, `qwen3_5_moe`)"));
}

absl::StatusOr<DType> ReadDType(const Json& value) {
  static const std::vector<std::string_view> kNames = {
      "bfloat16", "float16", "float32", "float8e4m3", "int32",
      "uint8",    "uint32",  "uint64",  "custom"};
  OPENINFER_ASSIGN_OR_RETURN(const std::size_t index,
                             ReadVariant(value, kNames));
  // Every name in kNames parses.
  return ParseDTypeConfigName(kNames[index]).value_or(DType::kCustom);
}

// --- Qwen -------------------------------------------------------------------

absl::Status QwenError(std::string_view message) {
  return absl::InvalidArgumentError(absl::StrCat("qwen config: ", message));
}

absl::StatusOr<std::vector<LayerMixer>> ReadLayerTypes(const Json& value) {
  if (!value.is_array()) {
    return InvalidType(value, "a sequence");
  }
  std::vector<LayerMixer> out;
  for (const Json& item : value) {
    OPENINFER_ASSIGN_OR_RETURN(
        const std::size_t index,
        ReadVariant(item, {"full_attention", "linear_attention"}));
    out.push_back(index == 0 ? LayerMixer::kFullAttention
                             : LayerMixer::kLinearAttention);
  }
  return out;
}

// torch spellings of the recurrent-state dtype.
absl::StatusOr<DType> ReadTorchDType(const Json& value) {
  OPENINFER_ASSIGN_OR_RETURN(
      const std::size_t index,
      ReadVariant(value, {"float32", "bfloat16", "float16"}));
  constexpr std::array<DType, 3> kTypes = {DType::kFloat32, DType::kBfloat16,
                                           DType::kFloat16};
  return kTypes.at(index);
}

struct RopeParameters {
  std::optional<float> rope_theta;
  std::optional<float> partial_rotary_factor;
  std::vector<std::size_t> mrope_section;
  bool mrope_interleaved = false;
};

absl::StatusOr<RopeParameters> ReadRopeParameters(const Json& object) {
  RopeParameters out;
  std::size_t rope_type = 0;
  std::vector<Field> fields = {
      {"rope_type", "", false,
       Store(rope_type,
             [](const Json& v) { return ReadVariant(v, {"default"}); })},
      {"rope_theta", "", false, StoreOptional(out.rope_theta, ReadF32)},
      {"partial_rotary_factor", "", false,
       StoreOptional(out.partial_rotary_factor, ReadF32)},
      {"mrope_section", "", false, Store(out.mrope_section, ReadUsizeList)},
      {"mrope_interleaved", "", false, Store(out.mrope_interleaved, ReadBool)},
  };
  OPENINFER_RETURN_IF_ERROR(ReadStruct(object, "RopeParameters", fields))
      << "rope_parameters";
  return out;
}

// The Qwen keys of a text config, as written; absent keys stay unset.
struct QwenFields {
  std::optional<std::vector<LayerMixer>> layer_types;
  std::optional<std::size_t> full_attention_interval;
  std::optional<bool> attn_output_gate;
  std::optional<float> partial_rotary_factor;
  std::optional<RopeParameters> rope_parameters;
  std::optional<std::size_t> conv_kernel;
  std::optional<std::size_t> key_heads;
  std::optional<std::size_t> value_heads;
  std::optional<std::size_t> key_head_dim;
  std::optional<std::size_t> value_head_dim;
  std::optional<DType> ssm_dtype;
  std::optional<std::size_t> num_experts;
  std::optional<std::size_t> experts_per_tok;
  std::optional<std::size_t> moe_intermediate;
  std::optional<std::size_t> shared_intermediate;
  std::optional<bool> norm_topk_prob;
  std::optional<std::size_t> sparse_step;
  std::optional<std::vector<std::size_t>> mlp_only;
  std::optional<std::size_t> mtp_layers;
  std::optional<bool> tie;
};

absl::StatusOr<QwenFields> ReadQwenFields(const Json& object,
                                          const Json* parent) {
  QwenFields f;
  std::vector<Field> fields = {
      {"layer_types", "", false, StoreOptional(f.layer_types, ReadLayerTypes)},
      {"full_attention_interval", "", false,
       StoreOptional(f.full_attention_interval, ReadUsize)},
      {"attn_output_gate", "", false,
       StoreOptional(f.attn_output_gate, ReadBool)},
      {"partial_rotary_factor", "", false,
       StoreOptional(f.partial_rotary_factor, ReadF32)},
      {"rope_parameters", "", false,
       StoreOptional(f.rope_parameters, ReadRopeParameters)},
      {"linear_conv_kernel_dim", "", false,
       StoreOptional(f.conv_kernel, ReadUsize)},
      {"linear_num_key_heads", "", false,
       StoreOptional(f.key_heads, ReadUsize)},
      {"linear_num_value_heads", "", false,
       StoreOptional(f.value_heads, ReadUsize)},
      {"linear_key_head_dim", "", false,
       StoreOptional(f.key_head_dim, ReadUsize)},
      {"linear_value_head_dim", "", false,
       StoreOptional(f.value_head_dim, ReadUsize)},
      {"mamba_ssm_dtype", "", false,
       StoreOptional(f.ssm_dtype, ReadTorchDType)},
      {"num_experts", "", false, StoreOptional(f.num_experts, ReadUsize)},
      {"num_experts_per_tok", "", false,
       StoreOptional(f.experts_per_tok, ReadUsize)},
      {"moe_intermediate_size", "", false,
       StoreOptional(f.moe_intermediate, ReadUsize)},
      {"shared_expert_intermediate_size", "", false,
       StoreOptional(f.shared_intermediate, ReadUsize)},
      {"norm_topk_prob", "", false, StoreOptional(f.norm_topk_prob, ReadBool)},
      {"decoder_sparse_step", "", false,
       StoreOptional(f.sparse_step, ReadUsize)},
      {"mlp_only_layers", "", false, StoreOptional(f.mlp_only, ReadUsizeList)},
      {"mtp_num_hidden_layers", "", false,
       StoreOptional(f.mtp_layers, ReadUsize)},
      {"tie_word_embeddings", "", false, StoreOptional(f.tie, ReadBool)},
  };
  OPENINFER_RETURN_IF_ERROR(ReadStruct(object, "QwenConfig", fields));
  if (!f.tie.has_value() && parent != nullptr &&
      parent->contains("tie_word_embeddings")) {
    OPENINFER_ASSIGN_OR_RETURN(f.tie,
                               ReadBool(parent->at("tie_word_embeddings")));
  }
  return f;
}

// The mixer of every layer: `layer_types`, else derived from
// `full_attention_interval` (Qwen 3.5), else full attention.
absl::StatusOr<std::vector<LayerMixer>> LayerSchedule(const QwenFields& f,
                                                      ModelType type,
                                                      std::size_t layers) {
  std::vector<LayerMixer> mixers;
  if (f.layer_types.has_value()) {
    mixers = *f.layer_types;
  } else if (type != ModelType::kQwen3_5Moe) {
    mixers.assign(layers, LayerMixer::kFullAttention);
  } else if (!f.full_attention_interval.has_value() ||
             *f.full_attention_interval == 0) {
    return QwenError(
        "qwen3_5_moe needs layer_types or a positive full_attention_interval");
  } else {
    for (std::size_t i = 0; i < layers; ++i) {
      mixers.push_back((i + 1) % *f.full_attention_interval == 0
                           ? LayerMixer::kFullAttention
                           : LayerMixer::kLinearAttention);
    }
  }
  if (mixers.size() != layers) {
    return QwenError(absl::StrCat("layer_types has ", mixers.size(),
                                  " entries but num_hidden_layers is ",
                                  layers));
  }
  return mixers;
}

absl::Status CheckInterval(const QwenFields& f,
                           const std::vector<LayerMixer>& mixers) {
  if (!f.full_attention_interval.has_value()) {
    return absl::OkStatus();
  }
  const std::size_t interval = *f.full_attention_interval;
  if (interval == 0) {
    return QwenError("full_attention_interval must be positive");
  }
  for (std::size_t i = 0; i < mixers.size(); ++i) {
    const bool full = (i + 1) % interval == 0;
    if (full != (mixers[i] == LayerMixer::kFullAttention)) {
      return QwenError(absl::StrCat(
          "layer_types disagrees with full_attention_interval at layer ", i));
    }
  }
  return absl::OkStatus();
}

absl::Status CheckHeads(const ModelConfig& config) {
  if (config.num_attention_heads == 0 || config.num_key_value_heads == 0) {
    return QwenError("attention head counts must be positive");
  }
  if (config.num_attention_heads % config.num_key_value_heads != 0) {
    return QwenError(absl::StrCat("num_attention_heads ",
                                  config.num_attention_heads,
                                  " is not a multiple of num_key_value_heads ",
                                  config.num_key_value_heads));
  }
  if (!config.head_dim.has_value() &&
      config.hidden_size % config.num_attention_heads != 0) {
    return QwenError("hidden_size is not a multiple of num_attention_heads");
  }
  if (config.HeadDim() == 0) {
    return QwenError("head_dim must be positive");
  }
  return absl::OkStatus();
}

// RoPE: theta from `rope_parameters` when the top level lacks it, the
// partial rotary factor and the multimodal sections.
absl::Status ReadQwenRope(const QwenFields& f, bool has_rope_theta,
                          ModelConfig& config, QwenSpecificConfig& qwen) {
  std::optional<float> factor = f.partial_rotary_factor;
  std::optional<float> theta;
  if (f.rope_parameters.has_value()) {
    const RopeParameters& rope = *f.rope_parameters;
    factor = rope.partial_rotary_factor.has_value() ? rope.partial_rotary_factor
                                                    : factor;
    qwen.mrope_section = rope.mrope_section;
    qwen.mrope_interleaved = rope.mrope_interleaved;
    theta = rope.rope_theta;
  }
  if (!has_rope_theta) {
    if (!theta.has_value()) {
      return MissingField("rope_theta");
    }
    config.rope_theta = *theta;
  }
  qwen.partial_rotary_factor = factor.value_or(1.0F);
  if (std::isnan(qwen.partial_rotary_factor) ||
      qwen.partial_rotary_factor <= 0.0F || qwen.partial_rotary_factor > 1.0F) {
    return QwenError("partial_rotary_factor must be in (0, 1]");
  }
  const std::size_t head_dim = config.HeadDim();
  const double rotary = static_cast<double>(head_dim) *
                        static_cast<double>(qwen.partial_rotary_factor);
  if (rotary != std::floor(rotary) ||
      static_cast<std::size_t>(rotary) % 2 != 0 || rotary < 2) {
    return QwenError(absl::StrCat(
        "head_dim ", head_dim, " times partial_rotary_factor ",
        qwen.partial_rotary_factor, " is not a positive even integer"));
  }
  qwen.rotary_dim = static_cast<std::size_t>(rotary);
  std::size_t pairs = 0;
  for (const std::size_t section : qwen.mrope_section) {
    pairs += section;
  }
  if (!qwen.mrope_section.empty() && 2 * pairs != qwen.rotary_dim) {
    return QwenError(absl::StrCat("mrope_section covers ", 2 * pairs,
                                  " rotary dims, rotary_dim is ",
                                  qwen.rotary_dim));
  }
  return absl::OkStatus();
}

absl::StatusOr<LinearAttentionConfig> ReadLinearAttention(const QwenFields& f) {
  if (!f.conv_kernel || !f.key_heads || !f.value_heads || !f.key_head_dim ||
      !f.value_head_dim) {
    return QwenError(
        "linear_attention layers need linear_conv_kernel_dim, "
        "linear_num_key_heads, linear_num_value_heads, linear_key_head_dim "
        "and linear_value_head_dim");
  }
  const LinearAttentionConfig linear{
      .conv_kernel_dim = *f.conv_kernel,
      .num_key_heads = *f.key_heads,
      .num_value_heads = *f.value_heads,
      .key_head_dim = *f.key_head_dim,
      .value_head_dim = *f.value_head_dim,
      .recurrent_state_dtype = f.ssm_dtype.value_or(DType::kFloat32),
  };
  if (linear.conv_kernel_dim < 2 || linear.num_key_heads == 0 ||
      linear.num_value_heads == 0 || linear.key_head_dim == 0 ||
      linear.value_head_dim == 0) {
    return QwenError(
        "linear attention dimensions must be positive and the "
        "convolution at least 2 wide");
  }
  if (linear.num_value_heads % linear.num_key_heads != 0) {
    return QwenError(
        "linear_num_value_heads is not a multiple of linear_num_key_heads");
  }
  return linear;
}

// Expert counts and routing of the MoE types.
absl::Status ReadExperts(const QwenFields& f, ModelType type,
                         QwenSpecificConfig& qwen) {
  if (!f.num_experts || !f.experts_per_tok || !f.moe_intermediate) {
    return QwenError(
        "MoE models need num_experts, num_experts_per_tok and "
        "moe_intermediate_size");
  }
  qwen.num_experts = *f.num_experts;
  qwen.num_experts_per_tok = *f.experts_per_tok;
  qwen.moe_intermediate_size = *f.moe_intermediate;
  qwen.shared_expert_intermediate_size = f.shared_intermediate.value_or(0);
  // Qwen3-MoE's HF default is false; the Qwen 3.5 router normalises.
  qwen.norm_topk_prob =
      f.norm_topk_prob.value_or(type == ModelType::kQwen3_5Moe);
  if (qwen.num_experts == 0 || qwen.num_experts_per_tok == 0 ||
      qwen.num_experts_per_tok > qwen.num_experts) {
    return QwenError(
        absl::StrCat("num_experts_per_tok ", qwen.num_experts_per_tok,
                     " must be in [1, num_experts ", qwen.num_experts, "]"));
  }
  if (qwen.moe_intermediate_size == 0) {
    return QwenError("moe_intermediate_size must be positive");
  }
  return absl::OkStatus();
}

// The FFN kind of every layer.
absl::Status ReadFfns(const QwenFields& f, const ModelConfig& config,
                      QwenSpecificConfig& qwen) {
  const ModelType type = config.model_type;
  const std::size_t layers = config.num_hidden_layers;
  qwen.mlp_only_layers = f.mlp_only.value_or(std::vector<std::size_t>{});
  for (const std::size_t layer : qwen.mlp_only_layers) {
    if (layer >= layers) {
      return QwenError(
          absl::StrCat("mlp_only_layers names layer ", layer, " of ", layers));
    }
  }
  qwen.decoder_sparse_step = f.sparse_step.value_or(1);
  if (qwen.decoder_sparse_step == 0) {
    return QwenError("decoder_sparse_step must be positive");
  }
  if (type != ModelType::kQwen3) {
    OPENINFER_RETURN_IF_ERROR(ReadExperts(f, type, qwen));
  }
  for (std::size_t i = 0; i < layers; ++i) {
    const bool mlp_only = std::ranges::find(qwen.mlp_only_layers, i) !=
                          qwen.mlp_only_layers.end();
    const bool sparse = type == ModelType::kQwen3_5Moe ||
                        (i + 1) % qwen.decoder_sparse_step == 0;
    const bool moe = type != ModelType::kQwen3 && !mlp_only && sparse;
    qwen.ffn_kinds.push_back(moe ? FfnKind::kMoe : FfnKind::kDense);
  }
  const bool has_dense = std::ranges::find(qwen.ffn_kinds, FfnKind::kDense) !=
                         qwen.ffn_kinds.end();
  if (has_dense && config.intermediate_size.value_or(0) == 0) {
    return QwenError("dense FFN layers need a positive intermediate_size");
  }
  return absl::OkStatus();
}

// Reads and validates the Qwen fields of `object` (the text config) into
// `config`; `parent` is the outer object of a nested config, or null.
absl::Status ReadQwen(const Json& object, const Json* parent,
                      ModelConfig& config, bool has_rope_theta) {
  OPENINFER_ASSIGN_OR_RETURN(const QwenFields f,
                             ReadQwenFields(object, parent));
  if (config.num_hidden_layers == 0) {
    return QwenError("num_hidden_layers must be positive");
  }
  QwenSpecificConfig qwen;
  OPENINFER_ASSIGN_OR_RETURN(
      qwen.layer_types,
      LayerSchedule(f, config.model_type, config.num_hidden_layers));
  OPENINFER_RETURN_IF_ERROR(CheckInterval(f, qwen.layer_types));
  const bool has_linear =
      std::ranges::find(qwen.layer_types, LayerMixer::kLinearAttention) !=
      qwen.layer_types.end();
  if (has_linear && config.model_type != ModelType::kQwen3_5Moe) {
    return QwenError("linear_attention layers need model_type qwen3_5_moe");
  }
  OPENINFER_RETURN_IF_ERROR(CheckHeads(config));
  qwen.attn_output_gate =
      f.attn_output_gate.value_or(config.model_type == ModelType::kQwen3_5Moe);
  OPENINFER_RETURN_IF_ERROR(ReadQwenRope(f, has_rope_theta, config, qwen));
  if (has_linear) {
    OPENINFER_ASSIGN_OR_RETURN(qwen.linear_attention, ReadLinearAttention(f));
  }
  OPENINFER_RETURN_IF_ERROR(ReadFfns(f, config, qwen));
  qwen.mtp_num_hidden_layers = f.mtp_layers.value_or(0);
  qwen.tie_word_embeddings = f.tie.value_or(false);
  config.qwen_specific = std::move(qwen);
  return absl::OkStatus();
}

// Stores a value that may be absent from the JSON; unlike StoreOptional, a
// JSON null is a type error, as for serde's plain fields.
template <typename T, typename Reader>
std::function<absl::Status(const Json&)> StorePresent(std::optional<T>& target,
                                                      Reader reader) {
  return [&target, reader](const Json& value) -> absl::Status {
    OPENINFER_ASSIGN_OR_RETURN(T parsed, reader(value));
    target = std::move(parsed);
    return absl::OkStatus();
  };
}

absl::StatusOr<ActivationType> ReadActivation(const Json& value) {
  OPENINFER_RETURN_IF_ERROR(ReadVariant(value, {"silu"}).status());
  return ActivationType::kSilu;
}

// Parses one config object (flat, or the `text_config` of a nested one).
absl::StatusOr<ModelConfig> ParseObject(const Json& object,
                                        const Json* parent) {
  ModelConfig config;
  std::optional<float> rope_theta;
  std::vector<Field> fields = {
      {"model_type", "", true, Store(config.model_type, ReadModelType)},
      {"attention_dropout", "", true, Store(config.attention_dropout, ReadF32)},
      {"bos_token_id", "", true, StorePresent(config.bos_token_id, ReadUsize)},
      {"eos_token_id", "", true, Store(config.eos_token_id, ReadEos)},
      {"head_dim", "", false, StoreOptional(config.head_dim, ReadUsize)},
      {"hidden_act", "", true, Store(config.hidden_act, ReadActivation)},
      {"hidden_size", "", true, Store(config.hidden_size, ReadUsize)},
      {"initializer_range", "", true, Store(config.initializer_range, ReadF32)},
      {"intermediate_size", "", true,
       StorePresent(config.intermediate_size, ReadUsize)},
      {"max_position_embeddings", "", true,
       Store(config.max_position_embeddings, ReadUsize)},
      {"mlp_bias", "", false, StoreOptional(config.mlp_bias, ReadBool)},
      {"num_attention_heads", "", true,
       Store(config.num_attention_heads, ReadUsize)},
      {"num_hidden_layers", "", true,
       Store(config.num_hidden_layers, ReadUsize)},
      {"num_key_value_heads", "", true,
       Store(config.num_key_value_heads, ReadUsize)},
      {"rms_norm_eps", "", true, Store(config.rms_norm_eps, ReadF32)},
      {"rope_scaling", "", false,
       StoreOptional(config.rope_scaling, ReadRopeScaling)},
      {"rope_theta", "", true, StorePresent(rope_theta, ReadF32)},
      {"torch_dtype", "dtype", true, Store(config.torch_dtype, ReadDType)},
      {"use_cache", "", true, Store(config.use_cache, ReadBool)},
      {"vocab_size", "", true, Store(config.vocab_size, ReadUsize)},
  };
  // Optional only for Qwen; serde requires them for the reference's types.
  const auto qwen_optional = [&config](std::string_view name) {
    return config.IsQwen() &&
           (name == "bos_token_id" || name == "intermediate_size" ||
            name == "rope_theta");
  };
  OPENINFER_RETURN_IF_ERROR(
      ReadStruct(object, "ModelConfig", fields, qwen_optional));
  config.rope_theta = rope_theta.value_or(0.0F);
  config.llama3_specific = ReadLlama3Specific(object);
  config.llama4_specific = ReadLlama4Specific(object);
  if (config.IsQwen()) {
    OPENINFER_RETURN_IF_ERROR(
        ReadQwen(object, parent, config, rope_theta.has_value()));
  }
  return config;
}

std::optional<ModelType> NestedModelType(const Json& root) {
  if (!root.is_object() || !root.contains("text_config")) {
    return std::nullopt;
  }
  const Json& text = root.at("text_config");
  if (!text.is_object() || !text.contains("model_type") ||
      !text.at("model_type").is_string()) {
    return std::nullopt;
  }
  return ParseModelType(text.at("model_type").get<std::string>());
}

}  // namespace

std::string_view ModelTypeDebugName(ModelType type) {
  switch (type) {
    case ModelType::kLlama:
      return "Llama";
    case ModelType::kLlama4Text:
      return "Llama4Text";
    case ModelType::kMistral:
      return "Mistral";
    case ModelType::kKimiK2:
      return "KimiK2";
    case ModelType::kQwen3:
      return "Qwen3";
    case ModelType::kQwen3Moe:
      return "Qwen3Moe";
    case ModelType::kQwen3_5Moe:
      return "Qwen3_5Moe";
  }
  return "Unknown";
}

absl::StatusOr<ModelConfig> ModelConfig::Parse(std::string_view json_text) {
  Json root;
  try {
    root = Json::parse(json_text);
  } catch (const Json::parse_error& error) {
    return absl::InvalidArgumentError(
        absl::StrCat("invalid JSON: ", error.what()));
  }

  // Nested `text_config` first, then the flat object, as in the reference:
  // a nested failure is dropped and the flat error reported. A Qwen
  // `text_config` keeps its own error, which the flat retry would hide.
  absl::StatusOr<ModelConfig> config =
      absl::InvalidArgumentError("no text_config");
  if (root.is_object() && root.contains("text_config")) {
    config = ParseObject(root.at("text_config"), &root);
    if (!config.ok()) {
      if (const auto nested = NestedModelType(root);
          nested.has_value() && config::IsQwen(*nested)) {
        return std::move(config).status();
      }
    }
  }
  if (!config.ok()) {
    config = ParseObject(root, nullptr);
  }
  if (!config.ok()) {
    return config;
  }
  if (config->IsKimiK2()) {
    const Json& kimi =
        root.contains("text_config") ? root.at("text_config") : root;
    auto specific = ReadKimiSpecific(kimi);
    if (!specific.ok()) {
      return absl::InvalidArgumentError(
          absl::StrCat("kimi_k2 config lacks its Kimi K2 fields: ",
                       specific.status().message()));
    }
    config->kimik2_specific = *specific;
  }
  return config;
}

absl::StatusOr<ModelConfig> ModelConfig::ParseFile(std::string_view path) {
  const std::ifstream in{std::string(path), std::ios::binary};
  if (!in) {
    return absl::NotFoundError(absl::StrCat("opening ", path, ": cannot read"));
  }
  std::ostringstream contents;
  contents << in.rdbuf();
  if (in.bad()) {
    return absl::DataLossError(absl::StrCat("reading ", path, " failed"));
  }
  auto config = Parse(contents.str());
  if (!config.ok()) {
    return base::WithContext(config.status(), "parsing ", path);
  }
  return config;
}

std::size_t ModelConfig::HeadDim() const {
  return head_dim.value_or(
      num_attention_heads == 0 ? 0 : hidden_size / num_attention_heads);
}

std::size_t ModelConfig::RotaryDim() const {
  if (kimik2_specific.has_value()) {
    return kimik2_specific->qk_rope_head_dim;
  }
  if (qwen_specific.has_value()) {
    return qwen_specific->rotary_dim;
  }
  return HeadDim();
}

std::optional<std::size_t> ModelConfig::NopeLayerInterval() const {
  // The HF configs do not describe the NoPE layers usably; every Llama 4
  // model uses an interval of 4.
  if (model_type == ModelType::kLlama4Text) {
    return 4;
  }
  return std::nullopt;
}

bool ModelConfig::UseQkNorm() const {
  if (IsQwen()) {
    return true;
  }
  return llama4_specific.has_value() && llama4_specific->use_qk_norm;
}

std::optional<std::size_t> ModelConfig::NumLocalExperts() const {
  if (llama4_specific.has_value()) {
    return llama4_specific->num_local_experts;
  }
  if (kimik2_specific.has_value()) {
    return kimik2_specific->n_routed_experts;
  }
  if (qwen_specific.has_value() && qwen_specific->num_experts > 0) {
    return qwen_specific->num_experts;
  }
  return std::nullopt;
}

std::optional<std::size_t> ModelConfig::NumExpertsPerTok() const {
  if (llama4_specific.has_value()) {
    return llama4_specific->num_experts_per_tok;
  }
  if (kimik2_specific.has_value()) {
    return kimik2_specific->num_experts_per_tok;
  }
  if (qwen_specific.has_value() && qwen_specific->num_experts > 0) {
    return qwen_specific->num_experts_per_tok;
  }
  return std::nullopt;
}

std::optional<std::size_t> ModelConfig::IntermediateSizeMlp() const {
  if (llama4_specific.has_value()) {
    return llama4_specific->intermediate_size_mlp;
  }
  if (kimik2_specific.has_value()) {
    return kimik2_specific->moe_intermediate_size;
  }
  if (qwen_specific.has_value() && qwen_specific->num_experts > 0) {
    return qwen_specific->moe_intermediate_size;
  }
  return std::nullopt;
}

bool ModelConfig::TieWordEmbeddings() const {
  if (qwen_specific.has_value()) {
    return qwen_specific->tie_word_embeddings;
  }
  return llama3_specific.has_value() && llama3_specific->tie_word_embeddings;
}

bool ModelConfig::IsEos(std::uint32_t token) const {
  return std::ranges::find(eos_token_id, token) != eos_token_id.end();
}

}  // namespace openinfer::config
