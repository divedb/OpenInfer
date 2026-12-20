#ifndef OPENINFER_CONFIG_TOPOLOGY_H_
#define OPENINFER_CONFIG_TOPOLOGY_H_

#include <cstddef>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/config/dtype.h"
#include "openinfer/config/model_config.h"

namespace openinfer::config {

/// \brief Splits decoder layers over pipeline stages as the reference does.
///
/// Layers are cut from the end in chunks of `ceil(layers / stages)`, so the
/// first stage gets the remainder and the fewest layers.
///
/// \param layers Decoder layer count.
/// \param stages Pipeline stage count.
/// \return The layer count of each stage, first stage first; fewer than
///         `stages` entries when the chunking cannot fill every stage, empty
///         when either argument is 0.
[[nodiscard]] std::vector<std::size_t> StageLayerCounts(std::size_t layers,
                                                        std::size_t stages);

/// \brief Checks that a model shards evenly over a TP × PP topology.
///
/// Query heads, linear-attention key and value heads and every FFN width
/// must divide by TP; key/value heads either divide by TP or divide TP (and
/// are replicated). PP must give every stage at least one layer under
/// `StageLayerCounts`. Memory fit is not checked.
///
/// \param config The model.
/// \param tp     Tensor-parallel size.
/// \param pp     Pipeline-parallel size.
/// \return OK, or `FailedPrecondition` naming the dimension that does not
///         divide.
absl::Status CheckTopology(const ModelConfig& config, std::size_t tp,
                           std::size_t pp);

/// \brief The kinds of per-sequence state a prefill hands to decode.
enum class StateRegionKind {
  /// Paged key/value cache of full-attention layers, sized per token.
  kKvCache,
  /// Convolution history of linear-attention layers, sized per sequence.
  kConvState,
  /// Recurrent DeltaNet state of linear-attention layers, sized per sequence.
  kRecurrentState,
};

/// \brief One state region of one pipeline stage, as one TP rank holds it.
struct StateRegion {
  StateRegionKind kind = StateRegionKind::kKvCache;
  DType dtype = DType::kBfloat16;
  /// Global indices of the stage's layers that own this region.
  std::vector<std::size_t> layers;
  /// Per-layer, per-rank element shape: `[2, kv_heads, head_dim]` per token
  /// for the KV cache, `[channels, history]` for the convolution,
  /// `[heads, key_head_dim, value_head_dim]` for the recurrent state.
  std::vector<std::size_t> shape;
  /// Bytes of `shape` per layer: per token for the KV cache, per sequence
  /// otherwise.
  std::size_t bytes_per_layer = 0;

  bool operator==(const StateRegion&) const = default;
};

/// \brief The state of one pipeline stage.
struct StageStateLayout {
  std::size_t stage = 0;
  std::vector<std::size_t> layers;
  std::vector<StateRegion> regions;

  bool operator==(const StageStateLayout&) const = default;
};

/// \brief Version of the state-layout description; prefill and decode must
/// agree on it before comparing layouts.
inline constexpr int kStateLayoutVersion = 1;

/// \brief Describes the per-rank state every stage keeps for a sequence.
///
/// KV heads are split over TP or replicated when there are fewer heads than
/// ranks; linear-attention heads and convolution channels are split over
/// TP. This is what a PD handoff must transfer and what both sides compare.
///
/// \param config A Qwen model (Infire KV layouts arrive with their models).
/// \param tp     Tensor-parallel size.
/// \param pp     Pipeline-parallel size.
/// \return One entry per stage; the `CheckTopology` error, or
///         `FailedPrecondition` for a non-Qwen model.
absl::StatusOr<std::vector<StageStateLayout>> DescribeStateLayout(
    const ModelConfig& config, std::size_t tp, std::size_t pp);

}  // namespace openinfer::config

#endif  // OPENINFER_CONFIG_TOPOLOGY_H_
