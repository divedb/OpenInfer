#ifndef OPENINFER_ENGINE_MEMORY_PLANNER_H_
#define OPENINFER_ENGINE_MEMORY_PLANNER_H_

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "absl/status/statusor.h"
#include "openinfer/config/model_config.h"

namespace openinfer::engine {

/// \brief The cache page geometry the planner solves against.
///
/// Pure numbers derived from the architecture's `KvCacheConfig` (and, for
/// the scratch page size, the prefill policy): the aggregate page stride
/// across all pipeline stages, the per-GPU stride, the layers one page
/// spans and the model's decoder-layer count that sets the reshape
/// alignment.
struct CachePageGeometry {
  /// Bytes of one page across every stage, cache-proportional scratch
  /// included.
  std::size_t page_size = 0;
  /// Bytes of one page on a single GPU, scratch included.
  std::size_t page_size_per_gpu = 0;
  /// Cache layers one page spans (the architecture's `CachePageLayers`).
  std::size_t cache_page_layers = 0;
  /// The model's `num_hidden_layers`.
  std::size_t num_hidden_layers = 0;
};

/// \brief Measured or estimated memory the planner allocates against.
///
/// The per-stage free memory is the minimum over the stage's
/// tensor-parallel ranks, optionally capped by the process-wide
/// `gpu_memory_limit` divided by the GPU count. Model and context sizes
/// are the caller's estimates (weights by stage placement, the compute
/// context from `EstimateContextSize` or the runtime's arena
/// descriptors); the planner only does arithmetic on them.
struct MemoryPlannerInput {
  std::size_t tensor_parallelism = 1;
  std::size_t pipeline_parallelism = 1;
  /// Optional process-wide GPU memory budget in bytes.
  std::optional<std::size_t> gpu_memory_limit;
  /// Free device memory per pipeline stage, minimum over its ranks.
  std::vector<std::size_t> stage_free_memory;
  /// Aggregate weight bytes, CPU-output offload already subtracted.
  std::size_t model_size = 0;
  /// Weight bytes per pipeline stage, embed/lm_head/norm placement and
  /// CPU-output adjustments applied.
  std::vector<std::size_t> stage_model_sizes;
  /// Aggregate compute-context bytes (all stages, all ranks).
  std::size_t context_size = 0;
  /// Compute-context bytes per stage, per GPU.
  std::vector<std::size_t> stage_context_sizes;
  CachePageGeometry geometry;
  /// Optional local page sizes for uneven partitions. A stage without
  /// full attention needs only its fixed state.
  std::vector<std::size_t> stage_page_sizes;
  /// Per-rank fixed state for all slots. Includes reserved slots.
  std::vector<std::size_t> stage_state_sizes;
  std::size_t max_slots = 0;
  std::size_t reserved_slots = 0;
  std::size_t reserved_pages = 0;
};

/// \brief The solved cache size and its diagnostic.
struct MemoryPlan {
  /// Pages the cache is allocated with, aligned and capped.
  std::size_t cache_page_cnt = 0;
  /// Capacity available for new tasks after outstanding PD reservations.
  std::size_t available_pages = 0;
  std::size_t available_slots = 0;
  std::size_t fixed_state_bytes = 0;
  /// Pages the aggregate free memory alone allows.
  std::size_t aggregate_cache_page_cnt = 0;
  /// Pages each stage's own budget allows; the plan takes the minimum.
  std::vector<std::size_t> stage_cache_page_cnt;
  /// `cache_page_cnt * page_size`, the log line's cache memory.
  std::size_t estimated_cache_mem = 0;
  /// The startup log line, identical in wording to the reference's.
  std::string diagnostic;
};

/// \brief Solves the KV cache page count for the measured inputs.
///
/// Reproduces the reference solve: 95 percent of the available memory
/// minus weights, compute context and a fixed per-GPU communication
/// reserve, both in aggregate and per pipeline stage; the page count is
/// the smaller of the two, floored to the layer-reduction alignment
/// (`num_hidden_layers / gcd(cache_page_layers, num_hidden_layers)`) and
/// capped to a `std::uint16_t`-safe bound, kept aligned.
///
/// \param input The measured inputs; one entry per pipeline stage.
/// \return      The plan, or `ResourceExhausted` carrying the reference's
///              insufficient-memory message (aggregate or stage).
[[nodiscard]] absl::StatusOr<MemoryPlan> PlanCacheMemory(
    const MemoryPlannerInput& input);

/// \brief Inputs of the compute-context size estimate.
struct ContextEstimateInput {
  /// Tokens per forward pass, including prefill chunks.
  std::size_t max_batch_size = 0;
  /// Concurrent tasks after tensor-parallel scaling.
  std::size_t max_tasks = 0;
  /// Pipeline and tensor parallelism.
  std::size_t pipeline_parallelism = 1;
  std::size_t tensor_parallelism = 1;
  /// Element width of the compute dtype (two for bf16).
  std::size_t dtype_byte_size = 2;
  /// Whether the LM head and sampler run on the CPU.
  bool cpu_output = false;
  /// The output-phase and sampler tensors, zero in CPU-output mode.
  std::size_t output_tensor_size = 0;
  /// The forward arena's batch-proportional scratch, per rank.
  std::size_t forward_arena_scratch = 0;
};

/// \brief Device ABI struct sizes the context estimate scales with.
///
/// `PromptParams` and `PrefillInstruction` as laid out for the kernels;
/// the device ABI header statically asserts these once it exists.
inline constexpr std::size_t kPromptParamsSize = 48;
inline constexpr std::size_t kPrefillInstructionSize = 12;

/// \brief Estimates one pipeline stage's per-GPU compute-context bytes.
///
/// Params tables (both parities), token rows, the alloc map, RoPE
/// frequencies on the stages that need them, hidden-state scratch, the
/// sparse sampled-output rows, the output tensors and the forward arena
/// scratch.
///
/// \param cfg              The model config.
/// \param options          The batch, task and dtype inputs.
/// \param pipeline_depth   The pipeline-parallel width.
/// \param needs_frequencies Whether the stage samples (vocab-sized
///                         frequency table) or not.
/// \param output_tensor_size The stage's output tensors, zero except the
///                         output stage.
/// \return                 The per-GPU byte estimate, saturated at SIZE_MAX.
[[nodiscard]] std::size_t EstimatePerGpuContextSize(
    const config::ModelConfig& cfg, const ContextEstimateInput& options,
    std::size_t pipeline_depth, bool needs_frequencies,
    std::size_t output_tensor_size);

/// \brief Estimates the aggregate compute-context bytes of all stages.
///
/// Sums the per-GPU estimate over the pipeline stages — the output stage
/// is stage 0, or the last stage in CPU-output mode — times the
/// tensor-parallel width.
///
/// \param cfg     The model config.
/// \param options The batch, task, dtype and parallelism inputs;
///                arena scratch applies to every stage, output tensors
///                only to the output stage.
/// \return        The aggregate byte estimate, saturated at SIZE_MAX.
[[nodiscard]] std::size_t EstimateContextSize(
    const config::ModelConfig& cfg, const ContextEstimateInput& options);

/// Tensor metadata borrowed for the duration of planning. Include all
/// resident experts, independent of how many are active per token.
struct WeightSize {
  std::string_view name;
  std::size_t bytes;
};

/// Bytes for padded logits, output norm and distributed candidates.
/// Saturates at SIZE_MAX on overflow.
[[nodiscard]] std::size_t EstimateGpuOutputTensorSize(
    const config::ModelConfig& cfg, const ContextEstimateInput& options,
    std::size_t requested_top_k = 512);

/// Derives stage-local weights, context and Qwen cache geometry, then
/// runs the same budget solve as PlanCacheMemory. The caller supplies
/// limits, free bytes, reservations and non-Qwen page geometry in input.
/// TP, PP, task count, CPU offload and injected arena bytes come from options.
[[nodiscard]] absl::StatusOr<MemoryPlan> PlanModelMemory(
    const config::ModelConfig& cfg, std::span<const WeightSize> weights,
    ContextEstimateInput options, MemoryPlannerInput input,
    std::size_t requested_top_k = 512);

}  // namespace openinfer::engine

#endif  // OPENINFER_ENGINE_MEMORY_PLANNER_H_
