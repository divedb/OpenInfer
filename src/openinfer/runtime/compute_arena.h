#ifndef OPENINFER_RUNTIME_COMPUTE_ARENA_H_
#define OPENINFER_RUNTIME_COMPUTE_ARENA_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "openinfer/base/bfloat16.h"
#include "openinfer/base/logging.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/config/model_config.h"
#include "openinfer/engine/rope.h"
#include "openinfer/engine/tokens_per_page.h"
#include "openinfer/kernels/device_abi.h"
#include "openinfer/kernels/peer_allreduce.h"
#include "openinfer/runtime/cuda_context.h"
#include "openinfer/runtime/tensor_descriptor.h"
#include "openinfer/runtime/tensor_view.h"

namespace openinfer::runtime {

/// \brief The `config::DType` of a view's element type.
///
/// Specialised for every supported element type; custom device ABI
/// types map to `kCustom`.
template <typename T>
[[nodiscard]] constexpr config::DType DTypeOf() = delete;

template <>
[[nodiscard]] constexpr config::DType DTypeOf<std::uint8_t>() {
  return config::DType::kUint8;
}

template <>
[[nodiscard]] constexpr config::DType DTypeOf<std::uint32_t>() {
  return config::DType::kUint32;
}

template <>
[[nodiscard]] constexpr config::DType DTypeOf<float>() {
  return config::DType::kFloat32;
}

template <>
[[nodiscard]] constexpr config::DType DTypeOf<base::BFloat16>() {
  return config::DType::kBfloat16;
}

template <>
[[nodiscard]] constexpr config::DType DTypeOf<kernels::PromptParams>() {
  return config::DType::kCustom;
}

template <>
[[nodiscard]] constexpr config::DType DTypeOf<kernels::PrefillInstruction>() {
  return config::DType::kCustom;
}

/// \brief The compute arena's allocation alignment.
inline constexpr std::size_t kArenaAlignment = 128;

/// \brief Rounds an arena offset up to the allocation alignment.
[[nodiscard]] inline std::size_t AlignArenaOffset(std::size_t offset) {
  return (offset + kArenaAlignment - 1) / kArenaAlignment * kArenaAlignment;
}

/// \brief The key- and value-cache tensors of one rank.
///
/// \tparam C The cache element type.
template <typename C>
struct CacheTensors {
  /// \brief The key cache (typed view over the raw bytes when the
  /// architecture keeps a typed cache).
  TensorView<C> key_cache;
  /// \brief The raw key-cache bytes (the allocation).
  TensorView<std::uint8_t> key_cache_raw;
  /// \brief The value cache.
  TensorView<C> value_cache;
};

/// \brief One rank's compute tensors: the transform scratch arena plus
/// the fixed tensors the runtime owns directly.
///
/// The arena packs, in order: tensors shared by the forward and output
/// stages (one copy, used by both), then forward-only tensors, then
/// output-only tensors. Forward-only and output-only tensors do not
/// overlap: the output stage writes its result tensors while
/// forward-only scratch may still hold live data reachable through an
/// unsynced stream, so aliasing them would silently corrupt the output.
/// Only tensors genuinely used by both stages share memory.
///
/// \tparam C The activation element type.
template <typename C>
class ComputeArena {
 public:
  /// \brief Returns a typed view of a descriptor's arena slot.
  ///
  /// \tparam T The view's element type; must match the descriptor's
  ///           dtype.
  /// \param tensor The descriptor as the packing inserted it.
  ///
  /// \return The view, or `NotFound` when the descriptor has no slot.
  template <typename T>
  [[nodiscard]] absl::StatusOr<TensorView<T>> GetTensor(
      const TensorDescriptor& tensor) const;

  /// \brief The device-side per-task prompt parameters, one per
  /// pipeline stage.
  std::vector<TensorView<kernels::PromptParams>> params;
  /// \brief The device-side prefill instructions, one per stage.
  std::vector<TensorView<kernels::PrefillInstruction>> prefill_params;
  /// \brief The sampler's output slots, one per stage.
  std::vector<TensorView<std::uint32_t>> sample_slots;
  /// \brief The double-buffered parameter inputs, one per stage.
  std::vector<TensorView<kernels::PromptParams>> params_in;
  /// \brief The double-buffered prefill inputs, one per stage.
  std::vector<TensorView<kernels::PrefillInstruction>> prefill_params_in;
  /// \brief The cache-page allocation map.
  TensorView<std::uint32_t> alloc_map;
  /// \brief The token-frequency counters for penalty calculations.
  TensorView<std::uint32_t> frequencies;
  /// \brief The precomputed RoPE frequencies.
  TensorView<float> rope_frequencies;

  /// \brief The hidden state.
  TensorView<C> hidden_state;
  /// \brief The dense output scratch for sparsely sampled rows, parity A.
  TensorView<C> compact_hidden_state;
  /// \brief The dense output scratch for sparsely sampled rows, parity B
  /// (the peer path defers the final parity-B reduction).
  TensorView<C> compact_hidden_state_b;
  /// \brief The sampled rows' prompt parameters.
  TensorView<kernels::PromptParams> compact_params;
  /// \brief The sampled rows' tokens.
  TensorView<std::uint32_t> compact_tokens;
  /// \brief The parity-B residual buffer for the fused peer
  /// allreduce+RMSNorm decode path.
  TensorView<C> hidden_state_b;
  /// \brief The hidden state coming from a previous pipeline stage.
  TensorView<C> hidden_state_in;
  /// \brief The hidden state buffered for the next pipeline stage.
  TensorView<C> hidden_state_out;
  /// \brief The sampled output tokens.
  TensorView<std::uint32_t> tokens;

  /// \brief The key- and value-cache tensors.
  CacheTensors<C> cache;

  /// \brief Builds one rank's tensors.
  ///
  /// The scratch arena's allocation kind: VMM-mapped when the CPU sampler
  /// reads it host-side; plain device memory when the peer collectives
  /// run single-stage (peers can only map plain device memory); pool
  /// memory otherwise. The hidden-state buffers follow the same split
  /// (host-mapped for the pipeline handoff and the CPU sampler).
  ///
  /// \param core                    The rank's execution context.
  /// \param cfg                     The model configuration.
  /// \param max_batch_size          The batch row capacity.
  /// \param max_tasks               The active task capacity.
  /// \param pipeline_depth          The pipeline stage count.
  /// \param key_cache_bytes         The key-cache byte budget.
  /// \param key_cache_is_raw        Whether the architecture hands the
  ///                                raw key bytes to the kernels.
  /// \param value_cache_len         The value-cache element capacity.
  /// \param needs_frequencies       Whether the output stage counts
  ///                                token frequencies.
  /// \param required_tensors        The forward stage's scratch
  ///                                descriptors.
  /// \param required_output_tensors The output stage's descriptors;
  ///                                nullopt when the output stage runs
  ///                                elsewhere.
  /// \param cpu_output              Whether sampling runs host-side.
  ///
  /// \return The tensors; the device is synchronised before returning.
  [[nodiscard]] static absl::StatusOr<ComputeArena> New(
      const CudaContextCore& core, const config::ModelConfig& cfg,
      std::size_t max_batch_size, std::size_t max_tasks,
      std::size_t pipeline_depth, std::size_t key_cache_bytes,
      bool key_cache_is_raw, std::size_t value_cache_len,
      bool needs_frequencies,
      std::span<const TensorDescriptor> required_tensors,
      std::optional<std::span<const TensorDescriptor>> required_output_tensors,
      bool cpu_output);

  /// \brief Estimates one rank's byte size, for admission planning.
  ///
  /// \param cfg                   The model configuration.
  /// \param max_batch_size        The batch row capacity.
  /// \param max_tasks             The active task capacity.
  /// \param pipeline_depth        The pipeline stage count.
  /// \param needs_frequencies     Whether frequency counting runs.
  /// \param output_tensor_size    The output-stage scratch bytes.
  /// \param forward_arena_scratch The forward arena's
  ///                               batch-proportional scratch bytes.
  ///
  /// \return The per-GPU byte estimate.
  [[nodiscard]] static std::size_t EstimatePerGpuSize(
      const config::ModelConfig& cfg, std::size_t max_batch_size,
      std::size_t max_tasks, std::size_t pipeline_depth, bool needs_frequencies,
      std::size_t output_tensor_size, std::size_t forward_arena_scratch);

  /// \brief Estimates the full pipeline's byte size across ranks.
  ///
  /// \param cfg                   The model configuration.
  /// \param max_batch_size        The batch row capacity.
  /// \param max_tasks             The active task capacity.
  /// \param pipeline_depth        The pipeline stage count.
  /// \param tensor_parallelism    The rank count per stage.
  /// \param cpu_output            Whether sampling runs host-side.
  /// \param output_tensor_size    The output-stage scratch bytes.
  /// \param forward_arena_scratch The forward arena's
  ///                               batch-proportional scratch bytes.
  ///
  /// \return The total byte estimate.
  [[nodiscard]] static std::size_t EstimateSize(
      const config::ModelConfig& cfg, std::size_t max_batch_size,
      std::size_t max_tasks, std::size_t pipeline_depth,
      std::size_t tensor_parallelism, bool cpu_output,
      std::size_t output_tensor_size, std::size_t forward_arena_scratch);

 private:
  ComputeArena(absl::flat_hash_map<TensorDescriptor, std::size_t,
                                   TensorDescriptor::HashByname>
                   alloc_mapping,
               TensorView<std::uint8_t> allocation)
      : alloc_mapping_(std::move(alloc_mapping)),
        allocation_(std::move(allocation)) {}

  absl::flat_hash_map<TensorDescriptor, std::size_t,
                      TensorDescriptor::HashByname>
      alloc_mapping_;
  TensorView<std::uint8_t> allocation_;
};

template <typename C>
template <typename T>
absl::StatusOr<TensorView<T>> ComputeArena<C>::GetTensor(
    const TensorDescriptor& tensor) const {
  CHECK_EQ(DTypeOf<T>(), tensor.dtype())
      << "tensor " << tensor.name() << " requested with a mismatched dtype";
  const auto slot = alloc_mapping_.find(tensor);
  if (slot == alloc_mapping_.end()) {
    return absl::NotFoundError(
        absl::StrCat("no arena slot for tensor ", tensor.name()));
  }
  return allocation_.slice(slot->second, slot->second + tensor.byte_len())
      .template view<T>(tensor.shape());
}

template <typename C>
absl::StatusOr<ComputeArena<C>> ComputeArena<C>::New(
    const CudaContextCore& core, const config::ModelConfig& cfg,
    std::size_t max_batch_size, std::size_t max_tasks,
    std::size_t pipeline_depth, std::size_t key_cache_bytes,
    bool key_cache_is_raw, std::size_t value_cache_len, bool needs_frequencies,
    std::span<const TensorDescriptor> required_tensors,
    std::optional<std::span<const TensorDescriptor>> required_output_tensors,
    bool cpu_output) {
  OPENINFER_RETURN_IF_ERROR(core.SetCurrent());
  const cuda::Stream& s = core.main_stream();

  const std::size_t embeddings = cfg.max_position_embeddings;
  const std::size_t rotary_dim = cfg.RotaryDim();
  const bool has_output_tensors = required_output_tensors.has_value();

  std::vector<TensorView<kernels::PromptParams>> params;
  std::vector<TensorView<kernels::PrefillInstruction>> prefill_params;
  std::vector<TensorView<std::uint32_t>> sample_slots;
  std::vector<TensorView<kernels::PromptParams>> params_in;
  std::vector<TensorView<kernels::PrefillInstruction>> prefill_params_in;

  // The packing order: shared (forward and output) tensors first, then
  // the forward-only ones, then the output-only ones. Insertion order is
  // the caller's descriptor order (the reference's set iteration order is
  // process-random; the port is deterministic).
  std::size_t alloc_offset = 0;
  absl::flat_hash_map<TensorDescriptor, std::size_t,
                      TensorDescriptor::HashByname>
      alloc_mapping;

  auto insert_tensor = [&](const TensorDescriptor& tensor) {
    if (alloc_mapping.contains(tensor)) {
      return;
    }
    alloc_offset = AlignArenaOffset(alloc_offset);
    alloc_mapping.emplace(tensor, alloc_offset);
    alloc_offset += tensor.byte_len();
  };

  if (required_output_tensors.has_value()) {
    for (const TensorDescriptor& tensor : required_tensors) {
      // Only tensors present in both stages share a slot.
      const auto output_slot =
          std::find(required_output_tensors->begin(),
                    required_output_tensors->end(), tensor);
      if (output_slot != required_output_tensors->end()) {
        insert_tensor(tensor);
      }
    }
  }

  for (const TensorDescriptor& tensor : required_tensors) {
    insert_tensor(tensor);
  }

  // No offset reset: output-only tensors pack after the forward-only
  // ones so the two never alias.
  if (required_output_tensors.has_value()) {
    for (const TensorDescriptor& tensor : *required_output_tensors) {
      insert_tensor(tensor);
    }
  }

  // CUDA rejects zero-byte allocations; a descriptor-free arena (the
  // degenerate case) still needs one addressable byte, like the caches.
  const std::size_t alloc_size =
      std::max(AlignArenaOffset(alloc_offset), std::size_t{1});
  // The arena holds the transform scratch; only the CPU-output path
  // reads it host-side, so it stays device-resident whenever the CPU
  // sampler is off.
  absl::StatusOr<TensorView<std::uint8_t>> allocated_block =
      has_output_tensors && cpu_output
          ? TensorView<std::uint8_t>::calloc_mapped(s, Shape{alloc_size})
      : kernels::PeerAllreduceEnabled() && pipeline_depth == 1
          ? TensorView<std::uint8_t>::calloc_device(s, Shape{alloc_size})
          : TensorView<std::uint8_t>::calloc(s, Shape{alloc_size});
  OPENINFER_RETURN_IF_ERROR(allocated_block.status());

  for (std::size_t stage = 0; stage < pipeline_depth; ++stage) {
    OPENINFER_ASSIGN_OR_RETURN(
        auto stage_params,
        TensorView<kernels::PromptParams>::calloc(s, Shape{max_batch_size}));
    params.push_back(std::move(stage_params));
    OPENINFER_ASSIGN_OR_RETURN(auto stage_prefill,
                               TensorView<kernels::PrefillInstruction>::calloc(
                                   s, Shape{max_batch_size}));
    prefill_params.push_back(std::move(stage_prefill));
    OPENINFER_ASSIGN_OR_RETURN(
        auto stage_slots,
        TensorView<std::uint32_t>::calloc(s, Shape{max_batch_size}));
    sample_slots.push_back(std::move(stage_slots));
    OPENINFER_ASSIGN_OR_RETURN(
        auto stage_params_in,
        TensorView<kernels::PromptParams>::calloc(s, Shape{max_batch_size}));
    params_in.push_back(std::move(stage_params_in));
    OPENINFER_ASSIGN_OR_RETURN(auto stage_prefill_in,
                               TensorView<kernels::PrefillInstruction>::calloc(
                                   s, Shape{max_batch_size}));
    prefill_params_in.push_back(std::move(stage_prefill_in));
  }

  TensorView<std::uint32_t> frequencies_view;
  if (needs_frequencies) {
    OPENINFER_ASSIGN_OR_RETURN(
        frequencies_view,
        TensorView<std::uint32_t>::calloc(s, Shape{max_tasks, cfg.vocab_size}));
  } else {
    OPENINFER_ASSIGN_OR_RETURN(
        frequencies_view, TensorView<std::uint32_t>::calloc(s, Shape{1, 1}));
  }

  // Device-resident hidden state when the decode peer collectives run:
  // peers can only map plain device memory, and NCCL is faster off
  // host-pinned pages. Pipeline handoff and the CPU sampler read the
  // hidden state host-side, so those modes keep the mapped layout. The
  // reference consults the CPU-output process global here; the port uses
  // the caller-resolved option.
  const bool hs_device =
      kernels::PeerAllreduceEnabled() && pipeline_depth == 1 && !cpu_output;
  TensorView<C> hidden_state;
  TensorView<C> hidden_state_b;
  TensorView<C> hidden_state_in;
  TensorView<C> hidden_state_out;
  for (TensorView<C>* view :
       {&hidden_state, &hidden_state_b, &hidden_state_in, &hidden_state_out}) {
    OPENINFER_ASSIGN_OR_RETURN(
        *view, hs_device ? TensorView<C>::calloc_device(
                               s, Shape{max_batch_size, cfg.hidden_size})
                         : TensorView<C>::calloc_mapped(
                               s, Shape{max_batch_size, cfg.hidden_size}));
  }

  // Sampling selects at most one row per active task; the scratch stays
  // task-sized while prefill batches hold tens of thousands of rows.
  OPENINFER_ASSIGN_OR_RETURN(
      TensorView<C> compact_hidden,
      TensorView<C>::calloc(s, Shape{max_tasks, cfg.hidden_size}));
  OPENINFER_ASSIGN_OR_RETURN(
      TensorView<C> compact_hidden_b,
      TensorView<C>::calloc(s, Shape{max_tasks, cfg.hidden_size}));
  OPENINFER_ASSIGN_OR_RETURN(
      TensorView<kernels::PromptParams> compact_params,
      TensorView<kernels::PromptParams>::calloc(s, Shape{max_tasks}));
  OPENINFER_ASSIGN_OR_RETURN(
      TensorView<std::uint32_t> compact_tokens,
      TensorView<std::uint32_t>::calloc(s, Shape{max_tasks}));
  OPENINFER_ASSIGN_OR_RETURN(
      TensorView<std::uint32_t> alloc_map,
      TensorView<std::uint32_t>::calloc_mapped(
          s, Shape{max_tasks, (embeddings + engine::kTokensPerPage - 1) /
                                  engine::kTokensPerPage}));
  OPENINFER_ASSIGN_OR_RETURN(
      TensorView<std::uint32_t> tokens_view,
      hs_device
          ? TensorView<std::uint32_t>::calloc_device(s, Shape{max_batch_size})
          : TensorView<std::uint32_t>::calloc(s, Shape{max_batch_size}));

  OPENINFER_ASSIGN_OR_RETURN(
      TensorView<float> rope_frequencies,
      TensorView<float>::load(s, engine::ComputeRopeFactors(cfg),
                              Shape{rotary_dim / 2}));

  // A valid allocation even when an architecture omits one cache side:
  // CUDA rejects zero-byte requests.
  OPENINFER_ASSIGN_OR_RETURN(
      TensorView<std::uint8_t> key_cache_raw,
      TensorView<std::uint8_t>::calloc(
          s, Shape{key_cache_bytes > 0 ? key_cache_bytes : 1}));
  TensorView<C> key_cache;
  if (!key_cache_is_raw) {
    const std::size_t key_elements =
        (key_cache_bytes + sizeof(C) - 1) / sizeof(C);
    key_cache =
        key_cache_raw.view<C>(Shape{key_elements > 0 ? key_elements : 1});
  } else {
    OPENINFER_ASSIGN_OR_RETURN(key_cache, TensorView<C>::calloc(s, Shape{1}));
  }
  OPENINFER_ASSIGN_OR_RETURN(
      TensorView<C> value_cache,
      TensorView<C>::calloc(s,
                            Shape{value_cache_len > 0 ? value_cache_len : 1}));

  ComputeArena arena(std::move(alloc_mapping), std::move(*allocated_block));
  arena.params = std::move(params);
  arena.prefill_params = std::move(prefill_params);
  arena.sample_slots = std::move(sample_slots);
  arena.params_in = std::move(params_in);
  arena.prefill_params_in = std::move(prefill_params_in);
  arena.frequencies = std::move(frequencies_view);
  arena.hidden_state = std::move(hidden_state);
  arena.compact_hidden_state = std::move(compact_hidden);
  arena.compact_hidden_state_b = std::move(compact_hidden_b);
  arena.compact_params = std::move(compact_params);
  arena.compact_tokens = std::move(compact_tokens);
  arena.hidden_state_b = std::move(hidden_state_b);
  arena.hidden_state_in = std::move(hidden_state_in);
  arena.hidden_state_out = std::move(hidden_state_out);
  arena.alloc_map = std::move(alloc_map);
  arena.tokens = std::move(tokens_view);
  arena.rope_frequencies = std::move(rope_frequencies);
  arena.cache = CacheTensors<C>{std::move(key_cache), std::move(key_cache_raw),
                                std::move(value_cache)};

  OPENINFER_RETURN_IF_ERROR(core.Sync());
  return arena;
}

template <typename C>
std::size_t ComputeArena<C>::EstimatePerGpuSize(
    const config::ModelConfig& cfg, std::size_t max_batch_size,
    std::size_t max_tasks, std::size_t pipeline_depth, bool needs_frequencies,
    std::size_t output_tensor_size, std::size_t forward_arena_scratch) {
  const std::size_t embeddings = cfg.max_position_embeddings;
  const std::size_t rotary_dim = cfg.RotaryDim();

  // params + params_in + prefill_params + prefill_params_in
  std::size_t total =
      max_batch_size * pipeline_depth *
      (sizeof(kernels::PromptParams) + sizeof(kernels::PrefillInstruction)) * 2;
  total += max_batch_size * pipeline_depth * sizeof(std::uint32_t);
  // alloc_map
  total +=
      max_tasks *
      ((embeddings + engine::kTokensPerPage - 1) / engine::kTokensPerPage) *
      sizeof(std::uint32_t);
  // frequencies
  total += needs_frequencies
               ? max_tasks * cfg.vocab_size * sizeof(std::uint32_t)
               : sizeof(std::uint32_t);
  // rope
  total += rotary_dim / 2 * sizeof(float);
  total += max_batch_size * cfg.hidden_size * sizeof(C) * 4;
  // Sparse sampled-row output scratch: both residual parities plus the
  // dense params/tokens.
  total += max_tasks * cfg.hidden_size * sizeof(C) * 2;
  total += max_tasks * (sizeof(kernels::PromptParams) + sizeof(std::uint32_t));
  // output-only tensors
  total += output_tensor_size;
  // tokens
  total += max_batch_size * sizeof(std::uint32_t);
  // The forward arena's batch-proportional scratch; the
  // cache-proportional prefill scratch is reserved per-page in the cache
  // solve instead.
  total += forward_arena_scratch;

  return total;
}

template <typename C>
std::size_t ComputeArena<C>::EstimateSize(
    const config::ModelConfig& cfg, std::size_t max_batch_size,
    std::size_t max_tasks, std::size_t pipeline_depth,
    std::size_t tensor_parallelism, bool cpu_output,
    std::size_t output_tensor_size, std::size_t forward_arena_scratch) {
  const std::size_t output_stage_idx = cpu_output ? pipeline_depth - 1 : 0;

  std::size_t total = 0;
  for (std::size_t stage_idx = 0; stage_idx < pipeline_depth; ++stage_idx) {
    const bool is_output_stage = stage_idx == output_stage_idx;
    const bool stage_needs_frequencies =
        !cpu_output && (stage_idx == 0 || is_output_stage);
    const std::size_t stage_output_tensor_size =
        is_output_stage ? output_tensor_size : 0;

    total +=
        EstimatePerGpuSize(cfg, max_batch_size, max_tasks, pipeline_depth,
                           stage_needs_frequencies, stage_output_tensor_size,
                           forward_arena_scratch) *
        tensor_parallelism;
  }
  return total;
}

}  // namespace openinfer::runtime

#endif  // OPENINFER_RUNTIME_COMPUTE_ARENA_H_
