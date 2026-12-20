#ifndef OPENINFER_CONFIG_MODEL_CONFIG_H_
#define OPENINFER_CONFIG_MODEL_CONFIG_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <variant>
#include <vector>

#include "absl/status/statusor.h"
#include "openinfer/config/dtype.h"

namespace openinfer::config {

/// \brief The `model_type` values the engine accepts.
///
/// The first four are the reference's; the Qwen types extend it. A nested
/// Qwen 3.5 config names its text model `qwen3_5_moe_text`, which maps to
/// `kQwen3_5Moe` as does `qwen3_5_moe`.
enum class ModelType {
  kLlama,
  kLlama4Text,
  kMistral,
  kKimiK2,
  /// Qwen3 dense: full attention with QK norm and a dense FFN in every layer.
  kQwen3,
  /// Qwen3 MoE: full attention with QK norm and routed experts.
  kQwen3Moe,
  /// Qwen 3.5/3.6 MoE: gated DeltaNet linear attention interleaved with
  /// gated full attention, routed plus shared experts.
  kQwen3_5Moe,
};

/// \brief Returns the variant name as the reference prints it (`"Llama"`).
///
/// \param type The model type.
/// \return Its Debug spelling; Qwen types follow the same pattern.
[[nodiscard]] std::string_view ModelTypeDebugName(ModelType type);

/// \brief Tells whether a model type belongs to the Qwen family.
///
/// \param type The model type.
/// \return True for `kQwen3`, `kQwen3Moe` and `kQwen3_5Moe`.
[[nodiscard]] constexpr bool IsQwen(ModelType type) {
  return type == ModelType::kQwen3 || type == ModelType::kQwen3Moe ||
         type == ModelType::kQwen3_5Moe;
}

/// \brief The FFN activation; the reference supports SiLU only.
enum class ActivationType { kSilu };

/// \brief Kimi K2 router scoring.
enum class MoeScoringFunction { kSoftmax, kSigmoid };

/// \brief Llama 3 frequency-band RoPE scaling.
struct RopeScalingLlama3 {
  float factor = 0;
  float low_freq_factor = 0;
  float high_freq_factor = 0;
  std::size_t original_max_position_embeddings = 0;

  bool operator==(const RopeScalingLlama3&) const = default;
};

/// \brief YaRN RoPE scaling.
struct RopeScalingYarn {
  float beta_fast = 0;
  float beta_slow = 0;
  float factor = 0;
  float mscale = 0;
  float mscale_all_dim = 0;
  std::size_t original_max_position_embeddings = 0;

  bool operator==(const RopeScalingYarn&) const = default;
};

/// \brief `rope_scaling`, resolved like the reference's untagged enum: the
/// Llama 3 shape is tried first, then YaRN.
using RopeScalingConfig = std::variant<RopeScalingLlama3, RopeScalingYarn>;

/// \brief Fields the reference reads for Llama 3 when present.
struct Llama3SpecificConfig {
  bool tie_word_embeddings = false;

  bool operator==(const Llama3SpecificConfig&) const = default;
};

/// \brief Llama 4 fields; present only when all of them parse.
struct Llama4SpecificConfig {
  std::size_t attention_chunk_size = 0;
  std::size_t interleave_moe_layer_step = 0;
  std::size_t intermediate_size_mlp = 0;
  std::size_t num_experts_per_tok = 0;
  std::size_t num_local_experts = 0;
  bool output_router_logits = false;
  float router_aux_loss_coef = 0;
  float router_jitter_noise = 0;
  bool use_qk_norm = false;

  bool operator==(const Llama4SpecificConfig&) const = default;
};

/// \brief Kimi K2 (DeepSeek-V3 style) fields.
struct Kimi2SpecificConfig {
  std::size_t q_lora_rank = 0;
  std::size_t kv_lora_rank = 0;
  std::size_t qk_rope_head_dim = 0;
  std::size_t qk_nope_head_dim = 0;
  std::size_t v_head_dim = 0;
  std::size_t n_routed_experts = 0;
  std::size_t n_shared_experts = 0;
  std::size_t moe_intermediate_size = 0;
  std::size_t num_experts_per_tok = 0;
  /// Number of leading layers that use a dense MLP instead of MoE.
  std::size_t first_k_dense_replace = 0;
  MoeScoringFunction scoring_func = MoeScoringFunction::kSoftmax;
  float routed_scaling_factor = 1.0F;
  bool norm_topk_prob = true;

  bool operator==(const Kimi2SpecificConfig&) const = default;
};

/// \brief The token mixer of one decoder layer.
enum class LayerMixer {
  /// Softmax attention over the paged KV cache.
  kFullAttention,
  /// Gated DeltaNet: a causal convolution plus a recurrent state per
  /// sequence, no KV cache.
  kLinearAttention,
};

/// \brief The feed-forward block of one decoder layer.
enum class FfnKind { kDense, kMoe };

/// \brief Gated DeltaNet dimensions of a hybrid Qwen model.
struct LinearAttentionConfig {
  std::size_t conv_kernel_dim = 0;
  std::size_t num_key_heads = 0;
  std::size_t num_value_heads = 0;
  std::size_t key_head_dim = 0;
  std::size_t value_head_dim = 0;
  /// Element type of the recurrent state (`mamba_ssm_dtype`, float32 when
  /// the config omits it).
  DType recurrent_state_dtype = DType::kFloat32;

  /// \brief Returns the channels of the convolution: queries, keys, values.
  ///
  /// \return `2 * num_key_heads * key_head_dim + num_value_heads *
  ///         value_head_dim`.
  [[nodiscard]] std::size_t ConvChannels() const {
    return (2 * num_key_heads * key_head_dim) +
           (num_value_heads * value_head_dim);
  }

  bool operator==(const LinearAttentionConfig&) const = default;
};

/// \brief Qwen-family fields, validated when the config is parsed.
struct QwenSpecificConfig {
  /// Mixer of every decoder layer, `num_hidden_layers` entries. From
  /// `layer_types`, else derived from `full_attention_interval`, else full
  /// attention throughout.
  std::vector<LayerMixer> layer_types;
  /// FFN of every decoder layer, derived from the model type, `num_experts`,
  /// `decoder_sparse_step` and `mlp_only_layers`.
  std::vector<FfnKind> ffn_kinds;
  /// Full attention multiplies its output by a sigmoid gate computed from
  /// the query projection, which is twice as wide.
  bool attn_output_gate = false;
  /// Rotated fraction of each head (`partial_rotary_factor`).
  float partial_rotary_factor = 1.0F;
  /// `head_dim * partial_rotary_factor`, checked to be a positive even
  /// integer.
  std::size_t rotary_dim = 0;
  /// Multimodal RoPE sections in rotary pairs (empty when absent). For text,
  /// all sections see the same position, so they reduce to plain RoPE.
  std::vector<std::size_t> mrope_section;
  bool mrope_interleaved = false;
  std::optional<LinearAttentionConfig> linear_attention;
  /// Routed experts; 0 for dense models.
  std::size_t num_experts = 0;
  std::size_t num_experts_per_tok = 0;
  std::size_t moe_intermediate_size = 0;
  /// Width of the always-on shared expert; 0 when there is none.
  std::size_t shared_expert_intermediate_size = 0;
  bool norm_topk_prob = false;
  std::size_t decoder_sparse_step = 1;
  std::vector<std::size_t> mlp_only_layers;
  /// Multi-token-prediction layers shipped with the checkpoint; not
  /// executed.
  std::size_t mtp_num_hidden_layers = 0;
  bool tie_word_embeddings = false;

  bool operator==(const QwenSpecificConfig&) const = default;
};

/// \brief A model's `config.json`, parsed as the reference parses it, plus
/// the Qwen family.
///
/// For the reference's model types the fields and their acceptance rules
/// are those of `infire-model-bundle`'s `ModelConfig`: unknown fields are
/// ignored, `eos_token_id` is a number or a list, `dtype` is an alias of
/// `torch_dtype`, the Llama 3/Llama 4 groups are present only when complete,
/// and a nested `text_config` is tried before the flat object. One
/// deliberate difference: a `kimi_k2` config whose Kimi fields do not parse
/// is rejected instead of failing later.
///
/// Qwen types read their own fields into `qwen_specific` and are validated
/// on parse: layer schedule, head and rotary dimensions, linear-attention
/// geometry and routing parameters. `bos_token_id` and `intermediate_size`
/// are optional for them (Qwen 3.5 has neither), `rope_theta` may come from
/// `rope_parameters`, and `tie_word_embeddings` falls back to the outer
/// object of a nested config.
///
/// A plain value: copyable, immutable by convention once parsed.
struct ModelConfig {
  ModelType model_type = ModelType::kLlama;
  float attention_dropout = 0;
  /// Always set for the reference's model types.
  std::optional<std::size_t> bos_token_id;
  std::vector<std::uint32_t> eos_token_id;
  std::optional<std::size_t> head_dim;
  ActivationType hidden_act = ActivationType::kSilu;
  std::size_t hidden_size = 0;
  float initializer_range = 0;
  /// Always set for the reference's model types and for Qwen models with a
  /// dense layer.
  std::optional<std::size_t> intermediate_size;
  std::size_t max_position_embeddings = 0;
  std::optional<bool> mlp_bias;
  std::size_t num_attention_heads = 0;
  std::size_t num_hidden_layers = 0;
  std::size_t num_key_value_heads = 0;
  float rms_norm_eps = 0;
  std::optional<RopeScalingConfig> rope_scaling;
  float rope_theta = 0;
  DType torch_dtype = DType::kBfloat16;
  bool use_cache = false;
  std::size_t vocab_size = 0;
  std::optional<Llama3SpecificConfig> llama3_specific;
  std::optional<Llama4SpecificConfig> llama4_specific;
  std::optional<Kimi2SpecificConfig> kimik2_specific;
  std::optional<QwenSpecificConfig> qwen_specific;

  /// \brief Parses the text of a `config.json`.
  ///
  /// \param json_text The file contents.
  /// \return The config, or `InvalidArgument` naming the offending field.
  ///         Messages for the reference's types follow serde's wording
  ///         (`missing field \`use_cache\``).
  static absl::StatusOr<ModelConfig> Parse(std::string_view json_text);

  /// \brief Reads and parses a `config.json`.
  ///
  /// \param path The file to read.
  /// \return The config, a read error (`NotFound`, ...) naming `path`, or a
  ///         parse error as for `Parse`.
  static absl::StatusOr<ModelConfig> ParseFile(std::string_view path);

  [[nodiscard]] bool IsLlama3() const {
    return model_type == ModelType::kLlama;
  }
  [[nodiscard]] bool IsLlama4() const {
    return model_type == ModelType::kLlama4Text;
  }
  [[nodiscard]] bool IsKimiK2() const {
    return model_type == ModelType::kKimiK2;
  }
  [[nodiscard]] bool IsQwen() const { return config::IsQwen(model_type); }

  /// \brief Returns the per-head dimension.
  ///
  /// \return `head_dim`, else `hidden_size / num_attention_heads`.
  [[nodiscard]] std::size_t HeadDim() const;

  /// \brief Returns the rotated part of each query/key head.
  ///
  /// \return `qk_rope_head_dim` for Kimi K2, `QwenSpecificConfig::rotary_dim`
  ///         for Qwen, the head dimension otherwise.
  [[nodiscard]] std::size_t RotaryDim() const;

  /// \brief Returns the interval of RoPE-free layers.
  ///
  /// \return 4 for Llama 4 (hard-coded as in the reference), nullopt
  ///         otherwise.
  [[nodiscard]] std::optional<std::size_t> NopeLayerInterval() const;

  /// \brief Tells whether queries and keys are RMS-normalised per head.
  ///
  /// \return Llama 4's `use_qk_norm`; true for every Qwen type.
  [[nodiscard]] bool UseQkNorm() const;

  /// \brief Returns the routed expert count.
  ///
  /// \return Llama 4's `num_local_experts`, Kimi's `n_routed_experts`, a
  ///         Qwen MoE's `num_experts`; nullopt for dense models.
  [[nodiscard]] std::optional<std::size_t> NumLocalExperts() const;

  /// \brief Returns the experts each token is routed to.
  ///
  /// \return The top-k of MoE models; nullopt for dense models.
  [[nodiscard]] std::optional<std::size_t> NumExpertsPerTok() const;

  /// \brief Returns the expert FFN width.
  ///
  /// \return Llama 4's `intermediate_size_mlp`, else the MoE intermediate
  ///         size of Kimi or Qwen; nullopt for dense models.
  [[nodiscard]] std::optional<std::size_t> IntermediateSizeMlp() const;

  /// \brief Tells whether the LM head shares the embedding matrix.
  ///
  /// \return The Qwen value, else the Llama 3 group's, else false.
  [[nodiscard]] bool TieWordEmbeddings() const;

  /// \brief Tells whether a token ends generation.
  ///
  /// \param token A token id.
  /// \return True when `token` is in `eos_token_id`.
  [[nodiscard]] bool IsEos(std::uint32_t token) const;

  bool operator==(const ModelConfig&) const = default;
};

}  // namespace openinfer::config

#endif  // OPENINFER_CONFIG_MODEL_CONFIG_H_
