#ifndef OPENINFER_ENGINE_KV_GEOMETRY_H_
#define OPENINFER_ENGINE_KV_GEOMETRY_H_

#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

#include "absl/status/statusor.h"
#include "openinfer/base/env.h"
#include "openinfer/config/model_config.h"
#include "openinfer/engine/tokens_per_page.h"

namespace openinfer::engine {

/// \brief Architecture tags selecting a KV cache geometry.
///
/// One value per model family the engine executes. The geometry of each
/// is `KvCacheConfig<Tag>`; the tag carries no state.
struct Llama3Arch {};
struct Llama4Arch {};
struct KimiK2Arch {};
/// The Qwen family; hybrid models mix paged full-attention layers with
/// per-slot linear-attention state.
struct QwenArch {};

/// \brief The KV cache geometry of one architecture, as pure functions of
/// the model config.
///
/// The primary template is declared but not defined: every architecture
/// must provide the full set. Defaults shared by the symmetric GQA
/// layouts (key and value widths, raw-key flag, alignment, scratch,
/// page-count formula, no replication) live in `kv_geometry_internal`
/// and are inlined by the architectures that use them.
///
/// All functions are pure; the config is read-only. Thread-safe.
template <typename Arch>
struct KvCacheConfig;

/// \brief Reports whether an architecture tag accepts a model type, as
/// the reference's executor factory maps them.
///
/// `kLlama` and `kMistral` select `Llama3Arch`, `kLlama4Text` selects
/// `Llama4Arch`, `kKimiK2` selects `KimiK2Arch`, and every Qwen type
/// selects `QwenArch`. The primary template is declared but not defined:
/// every architecture must provide a specialization.
template <typename Arch>
[[nodiscard]] bool ArchitectureAccepts(config::ModelType type);

template <>
[[nodiscard]] inline bool ArchitectureAccepts<Llama3Arch>(
    config::ModelType type) {
  return type == config::ModelType::kLlama ||
         type == config::ModelType::kMistral;
}

template <>
[[nodiscard]] inline bool ArchitectureAccepts<Llama4Arch>(
    config::ModelType type) {
  return type == config::ModelType::kLlama4Text;
}

template <>
[[nodiscard]] inline bool ArchitectureAccepts<KimiK2Arch>(
    config::ModelType type) {
  return type == config::ModelType::kKimiK2;
}

template <>
[[nodiscard]] inline bool ArchitectureAccepts<QwenArch>(
    config::ModelType type) {
  return config::IsQwen(type);
}

namespace kv_geometry_internal {
// The reference's trait defaults, shared by the architectures that do not
// override them.

// kv_heads * head_dim; the symmetric Key and Value row width.
[[nodiscard]] std::size_t DefaultCacheKeyWidth(const config::ModelConfig& cfg);

// prompt_len.div_ceil(TOKENS_PER_PAGE).
[[nodiscard]] std::size_t DefaultCachePagesRequired(std::size_t prompt_len);

}  // namespace kv_geometry_internal

/// \brief Llama 3 (and Mistral): every layer caches, symmetric GQA rows.
template <>
struct KvCacheConfig<Llama3Arch> {
  /// \brief Returns the number of cached layers.
  ///
  /// \param cfg The model config.
  /// \return    `num_hidden_layers`.
  [[nodiscard]] static std::size_t CachePageLayers(
      const config::ModelConfig& cfg) {
    return cfg.num_hidden_layers;
  }

  /// \brief Returns the Key elements stored per token per cache layer.
  [[nodiscard]] static std::size_t CacheKeyWidth(
      const config::ModelConfig& cfg) {
    return kv_geometry_internal::DefaultCacheKeyWidth(cfg);
  }

  /// \brief Returns the Value elements stored per token per cache layer.
  [[nodiscard]] static std::size_t CacheValueWidth(
      const config::ModelConfig& cfg) {
    return kv_geometry_internal::DefaultCacheKeyWidth(cfg);
  }

  /// \brief Returns the Key bytes stored per token per cache layer.
  [[nodiscard]] static std::size_t CacheKeyBytesPerToken(
      const config::ModelConfig& cfg);

  /// \brief Tells whether the Key cache holds raw 8-bit rows.
  [[nodiscard]] static bool CacheKeyIsRaw(const config::ModelConfig& /*cfg*/) {
    return false;
  }

  /// \brief Returns the page alignment for a sequence position.
  [[nodiscard]] static std::size_t CachePageAlignment(
      const config::ModelConfig& cfg, std::size_t position);

  /// \brief Returns the per-token scratch width of the compute arena.
  [[nodiscard]] static std::size_t CacheScratchWidthPerToken(
      const config::ModelConfig& cfg, std::size_t tp);

  /// \brief Returns the pages a prompt tail needs.
  [[nodiscard]] static std::size_t CachePagesRequired(
      const config::ModelConfig& cfg, std::size_t position,
      std::size_t prompt_len);

  /// \brief Tells whether the cache is replicated per tensor-parallel
  /// rank instead of head-sharded.
  [[nodiscard]] static bool KvCacheReplicated() { return false; }
};

/// \brief Llama 4: only every `nope_layer_interval`-th layer caches;
/// tokens below `attention_chunk_size` occupy every cache layer.
template <>
struct KvCacheConfig<Llama4Arch> {
  [[nodiscard]] static std::size_t CachePageLayers(
      const config::ModelConfig& cfg);

  [[nodiscard]] static std::size_t CacheKeyWidth(
      const config::ModelConfig& cfg) {
    return kv_geometry_internal::DefaultCacheKeyWidth(cfg);
  }

  [[nodiscard]] static std::size_t CacheValueWidth(
      const config::ModelConfig& cfg) {
    return kv_geometry_internal::DefaultCacheKeyWidth(cfg);
  }

  [[nodiscard]] static std::size_t CacheKeyBytesPerToken(
      const config::ModelConfig& cfg);

  [[nodiscard]] static bool CacheKeyIsRaw(const config::ModelConfig& /*cfg*/) {
    return false;
  }

  /// \brief Returns the page alignment for a sequence position.
  ///
  /// Positions below `attention_chunk_size` need every cache layer
  /// resident together, so their pages are `nope_layer_interval`-aligned.
  [[nodiscard]] static std::size_t CachePageAlignment(
      const config::ModelConfig& cfg, std::size_t position);

  [[nodiscard]] static std::size_t CacheScratchWidthPerToken(
      const config::ModelConfig& cfg, std::size_t tp);

  /// \brief Returns the pages a prompt tail needs.
  ///
  /// Tokens below `attention_chunk_size` count against every cache layer
  /// (`nope_layer_interval` pages per 64 tokens); the rest count against
  /// one.
  [[nodiscard]] static std::size_t CachePagesRequired(
      const config::ModelConfig& cfg, std::size_t position,
      std::size_t prompt_len);

  [[nodiscard]] static bool KvCacheReplicated() { return false; }
};

/// \brief Kimi K2: one compact MLA latent row per token (MQA), optionally
/// quantised to raw FP8; the latent is replicated per rank.
template <>
struct KvCacheConfig<KimiK2Arch> {
  [[nodiscard]] static std::size_t CachePageLayers(
      const config::ModelConfig& cfg) {
    return cfg.num_hidden_layers;
  }

  /// \brief Returns the latent elements per token per cache layer:
  /// `kv_lora_rank + qk_rope_head_dim`.
  [[nodiscard]] static std::size_t CacheKeyWidth(
      const config::ModelConfig& cfg);

  /// \brief Absorbed attention reads values from the latent, so no
  /// separate Value cache exists.
  [[nodiscard]] static std::size_t CacheValueWidth(
      const config::ModelConfig& /*cfg*/) {
    return 0;
  }

  /// \brief Returns the latent bytes per token per cache layer; one byte
  /// per element when the FP8 cache is enabled.
  [[nodiscard]] static std::size_t CacheKeyBytesPerToken(
      const config::ModelConfig& cfg, bool fp8);

  /// \brief Tells whether the Key cache holds raw 8-bit rows.
  [[nodiscard]] static bool CacheKeyIsRaw(bool fp8) { return fp8; }

  [[nodiscard]] static std::size_t CachePageAlignment(
      const config::ModelConfig& cfg, std::size_t position);

  /// \brief Returns the per-token scratch width of the compute arena:
  /// the non-absorbed prefill fast path materialises dense per-head K/V
  /// sized to the whole cache, per rank.
  [[nodiscard]] static std::size_t CacheScratchWidthPerToken(
      const config::ModelConfig& cfg, std::size_t tp);

  [[nodiscard]] static std::size_t CachePagesRequired(
      const config::ModelConfig& cfg, std::size_t position,
      std::size_t prompt_len);

  /// The latent is a single shared vector; every query-head shard on
  /// every rank reads it in full.
  [[nodiscard]] static bool KvCacheReplicated() { return true; }
};

/// \brief The environment variable selecting the Kimi FP8 KV cache.
inline constexpr std::string_view kKimiFp8CacheEnv = "INFIRE_KIMI_FP8_KV_CACHE";

/// \brief Parses the Kimi FP8 cache flag.
///
/// \param value The variable's value, nullopt when unset.
/// \return      True only for "1", false for unset or "0"; an error
///              naming the variable for any other value.
[[nodiscard]] absl::StatusOr<bool> ParseKimiFp8Cache(
    std::optional<std::string_view> value);

/// \brief Reads the Kimi FP8 cache flag from the environment.
///
/// \param env The environment source.
/// \return    The flag, or the parse error.
[[nodiscard]] absl::StatusOr<bool> KimiFp8CacheEnabled(const base::Env& env);

/// \brief Qwen: full-attention layers page as Llama 3 does (GQA rows,
/// head-sharded), while linear-attention layers keep per-slot
/// convolution and recurrent state outside the page pool.
template <>
struct KvCacheConfig<QwenArch> {
  /// \brief Returns the number of cached layers.
  ///
  /// \param cfg The model config.
  /// \return    The count of `kFullAttention` mixer layers.
  [[nodiscard]] static std::size_t CachePageLayers(
      const config::ModelConfig& cfg);

  /// \brief Returns the Key elements stored per token per cache layer.
  [[nodiscard]] static std::size_t CacheKeyWidth(
      const config::ModelConfig& cfg) {
    return kv_geometry_internal::DefaultCacheKeyWidth(cfg);
  }

  [[nodiscard]] static std::size_t CacheValueWidth(
      const config::ModelConfig& cfg) {
    return kv_geometry_internal::DefaultCacheKeyWidth(cfg);
  }

  [[nodiscard]] static std::size_t CacheKeyBytesPerToken(
      const config::ModelConfig& cfg);

  [[nodiscard]] static bool CacheKeyIsRaw(const config::ModelConfig& /*cfg*/) {
    return false;
  }

  [[nodiscard]] static std::size_t CachePageAlignment(
      const config::ModelConfig& cfg, std::size_t position);

  [[nodiscard]] static std::size_t CacheScratchWidthPerToken(
      const config::ModelConfig& cfg, std::size_t tp);

  [[nodiscard]] static std::size_t CachePagesRequired(
      const config::ModelConfig& cfg, std::size_t position,
      std::size_t prompt_len);

  [[nodiscard]] static bool KvCacheReplicated() { return false; }

  /// \brief Returns the number of linear-attention layers.
  ///
  /// \param cfg The model config; `linear_attention` must be present.
  /// \return    The count of `kLinearAttention` mixer layers.
  [[nodiscard]] static std::size_t StateLayers(const config::ModelConfig& cfg);

  /// \brief Returns the per-slot convolution-state bytes of one
  /// linear-attention layer, per tensor-parallel rank.
  ///
  /// The state is `[conv_channels, kernel_dim - 1]` in the model dtype;
  /// rank sharding splits the query, key and value channel groups.
  ///
  /// \param cfg The model config; `linear_attention` must be present.
  /// \param tp  The tensor-parallel width; clamped to at least one.
  /// \return    The byte count.
  [[nodiscard]] static std::size_t ConvStateBytesPerSlot(
      const config::ModelConfig& cfg, std::size_t tp);

  /// \brief Returns the per-slot recurrent-state bytes of one
  /// linear-attention layer, per tensor-parallel rank.
  ///
  /// The state is `[num_value_heads, key_head_dim,
  /// value_head_dim]` in `recurrent_state_dtype`; TP splits value heads.
  ///
  /// \param cfg The model config; `linear_attention` must be present.
  /// \param tp  The tensor-parallel width; clamped to at least one.
  /// \return    The byte count.
  [[nodiscard]] static std::size_t RecurrentStateBytesPerSlot(
      const config::ModelConfig& cfg, std::size_t tp);

  /// \brief Returns the per-slot state bytes of all linear-attention
  /// layers, per rank.
  ///
  /// \param cfg The model config; `linear_attention` must be present.
  /// \param tp  The tensor-parallel width; clamped to at least one.
  /// \return    `StateLayers * (ConvStateBytesPerSlot +
  ///             RecurrentStateBytesPerSlot)`.
  [[nodiscard]] static std::size_t HybridStateBytesPerSlot(
      const config::ModelConfig& cfg, std::size_t tp);
};

/// Per rank. A slot stores its local convolution layers followed by its
/// recurrent layers, both in increasing decoder-layer order.
struct QwenStageGeometry {
  std::size_t first_layer = 0;
  std::size_t kv_layers = 0;
  std::size_t state_layers = 0;
  std::size_t row_bytes = 0;
  std::size_t page_bytes = 0;
  std::size_t conv_bytes = 0;
  std::size_t recurrent_bytes = 0;
  bool operator==(const QwenStageGeometry&) const = default;
};

/// Short first pipeline stage, whole KV heads replicated when TP exceeds
/// the KV head count. Rejects topologies that cannot shard exactly.
[[nodiscard]] absl::StatusOr<std::vector<QwenStageGeometry>> QwenStages(
    const config::ModelConfig& cfg, std::size_t tp, std::size_t pp);

}  // namespace openinfer::engine

#endif  // OPENINFER_ENGINE_KV_GEOMETRY_H_
