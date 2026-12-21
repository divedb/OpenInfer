#ifndef OPENINFER_DISAGG_LAYOUT_H_
#define OPENINFER_DISAGG_LAYOUT_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "absl/status/statusor.h"
#include "openinfer/config/model_config.h"
#include "openinfer/engine/kv_cache_arena.h"
#include "openinfer/engine/kv_geometry.h"

namespace openinfer::disagg {

/// \brief The cache element format of a transferred state.
enum class CacheDtype {
  /// Eight-bit E4M3 rows, one byte per element.
  kFp8E4m3,
  /// Sixteen-bit brain floats, two bytes per element.
  kBfloat16,
  /// Thirty-two-bit floats, four bytes per element.
  kFloat32,
};

/// \brief Returns the wire spelling (`"fp8_e4m3"`, `"bf16"`, `"f32"`).
///
/// \param dtype The cache dtype.
/// \return      Its snake_case name.
[[nodiscard]] std::string_view CacheDtypeName(CacheDtype dtype);

/// \brief Parses a wire spelling.
///
/// \param name The `cache_dtype` string.
/// \return     The dtype, or nullopt for an unknown name.
[[nodiscard]] std::optional<CacheDtype> ParseCacheDtype(std::string_view name);

/// \brief The Kimi K2 cache dimensions a transfer topology must agree on.
struct KimiCacheLayout {
  std::uint32_t layer_count = 0;
  std::uint32_t row_width = 0;

  /// \brief Derives the layout from a model config.
  ///
  /// \param config The model config.
  /// \return       The layout, or `InvalidArgument` for a non-Kimi model,
  ///               missing Kimi dimensions, a zero or overflowing row
  ///               width, or an invalid layer count.
  [[nodiscard]] static absl::StatusOr<KimiCacheLayout> FromModelConfig(
      const config::ModelConfig& config);
};

/// \brief One per-sequence state region transferred beside the KV pages.
///
/// Hybrid Qwen models keep their linear-attention layers' convolution
/// and recurrent state outside the page pool; each region is described
/// so a destination can validate what it is asked to receive.
struct StateRegion {
  /// `"conv"` or `"recurrent"`.
  std::string kind;
  /// Linear-attention layers contributing to the region.
  std::uint32_t layer_count = 0;
  /// Bytes of one layer's per-slot region on one rank.
  std::uint32_t layer_stride = 0;
  /// Element format, as `CacheDtypeName` spells it.
  std::string dtype;

  bool operator==(const StateRegion&) const = default;
};

/// \brief Versioned metadata for a hybrid model's per-sequence state.
struct StateLayout {
  std::uint32_t version = 1;
  /// Regions in transfer order (convolution first, then recurrent).
  std::vector<StateRegion> regions;
  /// Bytes one slot's whole state occupies on one rank.
  std::uint64_t bytes_per_slot = 0;

  bool operator==(const StateLayout&) const = default;
};

/// Identity and rank-local shapes for transfers between identical Qwen
/// checkpoints. Each stage records the decoder order (F full, L linear).
struct QwenLayout {
  std::string checkpoint;
  std::vector<std::string> stages;
  std::size_t head_dim = 0;
  std::size_t key_heads = 0;
  std::size_t value_heads = 0;
  std::size_t key_dim = 0;
  std::size_t value_dim = 0;
  std::size_t history = 0;
  bool operator==(const QwenLayout&) const = default;
};

/// \brief The cache layout one side of a transfer advertises.
///
/// The Kimi fields reproduce the reference protocol byte for byte; the
/// optional hybrid `state` extends it for models whose sequence state
/// lives outside the page pool and is absent (and omitted from the JSON)
/// for pure attention architectures.
class CacheLayout {
 public:
  std::uint32_t protocol_version = 1;
  std::uint32_t layout_version = 1;
  /// `"kimi_k2"`, a Qwen model type spelling, or another architecture
  /// tag.
  std::string architecture;
  CacheDtype cache_dtype{};
  std::uint32_t tokens_per_page = 0;
  std::uint32_t layer_count = 0;
  std::uint32_t row_width = 0;
  std::uint32_t row_bytes = 0;
  std::uint64_t page_bytes = 0;
  std::uint32_t tensor_parallel_size = 0;
  std::uint32_t pipeline_parallel_size = 0;
  /// Present only for architectures with per-slot state regions.
  std::optional<StateLayout> state;

  std::optional<QwenLayout> qwen;

  /// Local bytes in a validated rank's page, convolution and recurrent
  /// regions. Kimi uses the full physical page stride.
  [[nodiscard]] engine::QwenStageGeometry RankGeometry(std::size_t rank) const;

  bool operator==(const CacheLayout&) const = default;

  /// \brief Maps this layout onto the receiver's expectations.
  ///
  /// A TP4/PP2 source is accepted by a TP8/PP1 destination: the page
  /// stride is recomputed for a single stage. Any other topology
  /// mismatch is an error.
  ///
  /// \return The decoded copy of this layout, or `InvalidArgument` for
  ///         an unsupported topology or a stride that disagrees with the
  ///         field values.
  [[nodiscard]] absl::StatusOr<CacheLayout> DecodedLayout() const;
};

/// \brief Builds the FP8 latent layout of a Kimi prefill server.
///
/// \param kimi_layout The Kimi cache dimensions.
/// \param arenas      The prefill server's exported arenas, eight ranks
///                    in rank order with identical page geometry.
/// \param pipeline_parallel_size The prefill topology (1 or 2).
/// \return             The layout, or `InvalidArgument` when the arenas
///                     are not eight, the topology is unsupported, the
///                     page stride disagrees with the model dimensions,
///                     or the arena geometry is inconsistent.
[[nodiscard]] absl::StatusOr<CacheLayout> KimiFp8Layout(
    const KimiCacheLayout& kimi_layout,
    std::span<const engine::KvCacheArena> arenas,
    std::size_t pipeline_parallel_size);

/// \brief Builds the layout a Qwen prefill server advertises.
///
/// The attention KV pages follow the head-sharded GQA geometry (row
/// width in elements, bytes per rank); the linear-attention convolution
/// and recurrent regions are described per rank so the destination can
/// validate them. Matching topologies only: the destination must run
/// the same TP/PP and the same checkpoint.
///
/// \param config The model config.
/// \param arenas The prefill server's exported arenas, one per rank in
///               rank order with stage-local page geometry.
/// \param checkpoint Immutable checkpoint revision shared by both roles.
/// \param tensor_parallel_size The tensor-parallel width.
/// \param pipeline_parallel_size The pipeline-parallel width.
/// \return       The layout, or `InvalidArgument` for a non-Qwen model,
///               a missing Qwen config, an unsupported parallelism, a
///               zero page or state geometry, or inconsistent arenas.
[[nodiscard]] absl::StatusOr<CacheLayout> QwenCacheLayout(
    const config::ModelConfig& config,
    std::span<const engine::KvCacheArena> arenas,
    std::size_t tensor_parallel_size, std::size_t pipeline_parallel_size,
    std::string_view checkpoint);

}  // namespace openinfer::disagg

#endif  // OPENINFER_DISAGG_LAYOUT_H_
