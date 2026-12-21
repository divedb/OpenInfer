#include "openinfer/engine/memory_planner.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/engine/kv_cache_arena.h"
#include "openinfer/engine/kv_geometry.h"
#include "openinfer/engine/tokens_per_page.h"

namespace openinfer::engine {
namespace {

// Free memory headroom for allocations the estimates do not account for,
// most importantly NCCL's lazily allocated per-collective channel buffers;
// a fixed reserve per GPU.
constexpr std::size_t kCommReservePerGpu = std::size_t{4} << 30;
constexpr std::size_t kMemoryUsagePercent = 95;

std::string GiB(std::size_t bytes) {
  return absl::StrFormat("%.2f", static_cast<double>(bytes) /
                                     static_cast<double>(std::size_t{1} << 30));
}

// The largest page count addressable in the kernels' page fields, kept a
// multiple of the alignment.
std::size_t MaxCachePages(std::size_t page_alignment) {
  return 0xFFFF / page_alignment * page_alignment;
}

bool AddBytes(std::size_t& total, std::size_t bytes, std::size_t copies = 1) {
  if (copies != 0 &&
      bytes > (std::numeric_limits<std::size_t>::max() - total) / copies) {
    return false;
  }
  total += bytes * copies;
  return true;
}

// The public byte estimates saturate so an impossible allocation can
// never wrap into a small, apparently affordable context.
constexpr auto kOverflow = std::numeric_limits<std::size_t>::max();

bool AddTensor(std::size_t& total, std::initializer_list<std::size_t> dims) {
  std::size_t bytes = 1;
  for (const auto dim : dims) {
    const auto product = CheckedMul(bytes, dim);
    if (!product) {
      return false;
    }
    bytes = *product;
  }
  return AddBytes(total, bytes);
}

std::optional<std::size_t> Remaining(std::size_t available, std::size_t weights,
                                     std::size_t context, std::size_t reserve) {
  auto bytes = available / 100 * kMemoryUsagePercent;
  for (const auto cost : {weights, context, reserve}) {
    if (cost > bytes) {
      return std::nullopt;
    }
    bytes -= cost;
  }
  return bytes;
}

absl::Status ValidateInput(const MemoryPlannerInput& input) {
  const auto pp = input.pipeline_parallelism;
  const auto tp = input.tensor_parallelism;
  if (pp == 0 || tp == 0 ||
      pp > std::numeric_limits<std::size_t>::max() / kCommReservePerGpu / tp ||
      input.stage_free_memory.size() != pp ||
      input.stage_model_sizes.size() != pp ||
      input.stage_context_sizes.size() != pp ||
      (!input.stage_page_sizes.empty() &&
       input.stage_page_sizes.size() != pp) ||
      (!input.stage_state_sizes.empty() &&
       input.stage_state_sizes.size() != pp)) {
    return absl::InvalidArgumentError("invalid pipeline memory inputs");
  }
  const auto& geometry = input.geometry;
  if (geometry.page_size == 0 || geometry.page_size_per_gpu == 0 ||
      geometry.cache_page_layers == 0 || geometry.num_hidden_layers == 0 ||
      input.max_slots > 0xffff) {
    return absl::InvalidArgumentError("invalid cache geometry");
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<std::size_t>> StagePageCounts(
    const MemoryPlannerInput& input,
    std::span<const std::size_t> stage_available) {
  const auto pp = input.pipeline_parallelism;
  std::vector<std::size_t> stage_cache_page_cnt(pp);
  for (std::size_t stage = 0; stage < pp; ++stage) {
    const auto stage_cache_mem =
        Remaining(stage_available[stage], input.stage_model_sizes[stage],
                  input.stage_context_sizes[stage], kCommReservePerGpu);
    const auto fixed =
        input.stage_state_sizes.empty() ? 0 : input.stage_state_sizes[stage];
    if (!stage_cache_mem || *stage_cache_mem < fixed) {
      return absl::ResourceExhaustedError(
          absl::StrCat("Insufficient memory on pipeline stage ", stage,
                       "; have ", GiB(stage_available[stage]), "; model size ",
                       GiB(input.stage_model_sizes[stage]), "; context_size ",
                       GiB(input.stage_context_sizes[stage]), "; comm_reserve ",
                       GiB(kCommReservePerGpu)));
    }
    const auto page_size = input.stage_page_sizes.empty()
                               ? input.geometry.page_size_per_gpu
                               : input.stage_page_sizes[stage];
    stage_cache_page_cnt[stage] = page_size == 0
                                      ? MaxCachePages(1)
                                      : (*stage_cache_mem - fixed) / page_size;
  }

  return stage_cache_page_cnt;
}

}  // namespace

absl::StatusOr<MemoryPlan> PlanCacheMemory(const MemoryPlannerInput& input) {
  const std::size_t pp = input.pipeline_parallelism;
  const std::size_t tp = input.tensor_parallelism;
  OPENINFER_RETURN_IF_ERROR(ValidateInput(input));
  const std::size_t num_gpus = pp * tp;
  std::size_t state_bytes = 0;
  for (const auto bytes : input.stage_state_sizes) {
    if (!AddBytes(state_bytes, bytes, tp)) {
      return absl::ResourceExhaustedError("state memory overflow");
    }
  }

  // The process-wide limit is shared by every GPU.
  const std::optional<std::size_t> per_gpu_limit =
      input.gpu_memory_limit.has_value()
          ? std::optional<std::size_t>(*input.gpu_memory_limit / num_gpus)
          : std::nullopt;

  std::vector<std::size_t> stage_available(pp);
  for (std::size_t stage = 0; stage < pp; ++stage) {
    stage_available[stage] = input.stage_free_memory[stage];
    if (per_gpu_limit.has_value()) {
      stage_available[stage] = std::min(stage_available[stage], *per_gpu_limit);
    }
  }

  std::size_t memory_available = 0;
  for (const std::size_t stage : stage_available) {
    if (!AddBytes(memory_available, stage, tp)) {
      return absl::InvalidArgumentError("free memory overflow");
    }
  }

  const std::size_t comm_reserve = kCommReservePerGpu * num_gpus;
  const std::optional<std::size_t> aggregate_cache_mem = Remaining(
      memory_available, input.model_size, input.context_size, comm_reserve);
  if (!aggregate_cache_mem || *aggregate_cache_mem < state_bytes) {
    return absl::ResourceExhaustedError(absl::StrCat(
        "Insufficient memory; have ", GiB(memory_available), "; model size ",
        GiB(input.model_size), "; context_size ", GiB(input.context_size),
        "; comm_reserve ", GiB(comm_reserve)));
  }
  const std::size_t aggregate_cache_page_cnt =
      (*aggregate_cache_mem - state_bytes) / input.geometry.page_size;

  OPENINFER_ASSIGN_OR_RETURN(auto stage_cache_page_cnt,
                             StagePageCounts(input, stage_available));
  const std::size_t unaligned_page_cnt = std::accumulate(
      stage_cache_page_cnt.begin(), stage_cache_page_cnt.end(),
      aggregate_cache_page_cnt, [](std::size_t best, std::size_t pages) {
        return std::min(best, pages);
      });

  // The pool is reshaped as num_hidden_layers/pp decoder layers over a
  // page count scaled by cache_page_layers/num_hidden_layers; that
  // reshape must be exact, which the layer-reduction factor guarantees.
  const std::size_t page_alignment = input.geometry.num_hidden_layers /
                                     std::gcd(input.geometry.cache_page_layers,
                                              input.geometry.num_hidden_layers);
  const std::size_t cache_page_cnt =
      std::min(unaligned_page_cnt / page_alignment * page_alignment,
               MaxCachePages(page_alignment));

  if (cache_page_cnt == 0 || input.reserved_pages > cache_page_cnt ||
      input.reserved_slots > input.max_slots) {
    return absl::ResourceExhaustedError(
        "insufficient cache capacity for aligned pages and reservations");
  }
  MemoryPlan plan;
  plan.fixed_state_bytes = state_bytes;
  plan.available_pages = cache_page_cnt - input.reserved_pages;
  plan.available_slots = input.max_slots - input.reserved_slots;
  plan.cache_page_cnt = cache_page_cnt;
  plan.aggregate_cache_page_cnt = aggregate_cache_page_cnt;
  plan.stage_cache_page_cnt = std::move(stage_cache_page_cnt);
  plan.estimated_cache_mem = cache_page_cnt * input.geometry.page_size;
  plan.diagnostic = absl::StrFormat(
      "Available memory %s GiB; model size %s GiB; context size %s GiB; "
      "cache memory %s GiB; cache pages %zu",
      GiB(memory_available), GiB(input.model_size), GiB(input.context_size),
      GiB(plan.estimated_cache_mem), cache_page_cnt);
  return plan;
}

std::size_t EstimatePerGpuContextSize(const config::ModelConfig& cfg,
                                      const ContextEstimateInput& options,
                                      std::size_t pipeline_depth,
                                      bool needs_frequencies,
                                      std::size_t output_tensor_size) {
  const auto batch = options.max_batch_size;
  const auto tasks = options.max_tasks;
  const auto width = options.dtype_byte_size;
  const auto pages =
      cfg.max_position_embeddings / kTokensPerPage +
      (cfg.max_position_embeddings % kTokensPerPage != 0 ? 1U : 0U);
  constexpr auto word = sizeof(std::uint32_t);
  constexpr auto row = 2 * (kPromptParamsSize + kPrefillInstructionSize) + word;

  // Double-buffered params and token rows, page map, frequency table
  // (one placeholder on non-sampling stages), RoPE and hidden state.
  std::size_t total = 0;
  if (!AddTensor(total, {batch, pipeline_depth, row}) ||
      !AddTensor(total, {tasks, pages, word}) ||
      !AddTensor(total, {needs_frequencies ? tasks : 1,
                         needs_frequencies ? cfg.vocab_size : 1, word}) ||
      !AddBytes(total, cfg.RotaryDim() / 2, sizeof(float)) ||
      !AddTensor(total, {batch, cfg.hidden_size, width, 4}) ||
      !AddTensor(total, {tasks, cfg.hidden_size, width, 2}) ||
      !AddBytes(total, tasks, kPromptParamsSize + word) ||
      !AddBytes(total, batch, word) || !AddBytes(total, output_tensor_size) ||
      !AddBytes(total, options.forward_arena_scratch)) {
    return kOverflow;
  }
  return total;
}

std::size_t EstimateContextSize(const config::ModelConfig& cfg,
                                const ContextEstimateInput& options) {
  const std::size_t pipeline_depth = options.pipeline_parallelism;
  const std::size_t output_stage_idx =
      options.cpu_output ? pipeline_depth - 1 : 0;

  std::size_t total = 0;
  for (std::size_t stage = 0; stage < pipeline_depth; ++stage) {
    const bool is_output_stage = stage == output_stage_idx;
    const bool needs_frequencies =
        !options.cpu_output && (stage == 0 || is_output_stage);
    const std::size_t output_tensor_size =
        is_output_stage ? options.output_tensor_size : 0;
    const auto bytes = EstimatePerGpuContextSize(
        cfg, options, pipeline_depth, needs_frequencies, output_tensor_size);
    if (!AddBytes(total, bytes, options.tensor_parallelism)) {
      return kOverflow;
    }
  }
  return total;
}

std::size_t EstimateGpuOutputTensorSize(const config::ModelConfig& cfg,
                                        const ContextEstimateInput& options,
                                        std::size_t requested_top_k) {
  const auto tp = options.tensor_parallelism;
  if (options.cpu_output || tp == 0 || cfg.vocab_size == 0) {
    return 0;
  }
  const auto cols = (cfg.vocab_size - 1) / tp + 1;
  const auto width = options.dtype_byte_size;
  std::size_t bytes = 0;
  if (!AddBytes(bytes, cfg.hidden_size, width) ||
      !AddTensor(bytes, {cols, tp, width})) {
    return kOverflow;
  }
  if (tp > 1) {
    const auto cluster = cols > std::size_t{128} * 1024 ? 16U : 8U;
    const auto top_k = std::clamp(requested_top_k, std::size_t{16},
                                  std::max(std::size_t{16}, cols / cluster)) /
                       16 * 16;
    if (tp == kOverflow || width > kOverflow - sizeof(std::uint32_t) ||
        !AddTensor(bytes, {top_k, tp + 1, width + sizeof(std::uint32_t)})) {
      return kOverflow;
    }
  }
  return CheckedMul(options.max_tasks, bytes).value_or(kOverflow);
}

namespace {

absl::StatusOr<std::size_t> LayerIndex(std::string_view suffix,
                                       std::size_t num_layers) {
  const auto dot = suffix.find('.');
  const auto index = suffix.substr(0, dot);
  std::size_t layer = 0;
  const auto result = std::from_chars(index.data(), index.end(), layer);
  if (dot == std::string_view::npos || result.ec != std::errc{} ||
      result.ptr != index.end() || layer >= num_layers) {
    return absl::InvalidArgumentError("invalid layer tensor name");
  }
  return layer;
}

std::string TensorPrefix(const config::ModelConfig& cfg) {
  if (cfg.IsLlama4() || cfg.IsKimiK2()) {
    return "language_model.model.";
  }
  if (cfg.model_type == config::ModelType::kQwen3_5Moe) {
    return "model.language_model.";
  }
  return "model.";
}

absl::Status PlaceWeights(const config::ModelConfig& cfg,
                          std::span<const WeightSize> weights, bool cpu_output,
                          MemoryPlannerInput& input) {
  const auto pp = input.pipeline_parallelism;
  const auto tp = input.tensor_parallelism;
  const auto chunk = (cfg.num_hidden_layers - 1) / pp + 1;
  if ((cfg.num_hidden_layers - 1) / chunk + 1 != pp) {
    return absl::InvalidArgumentError("empty model stage");
  }
  const auto prefix = TensorPrefix(cfg);
  const std::string layers = prefix + "layers.";
  const std::string embed = prefix + "embed_tokens.weight";
  const std::string norm = prefix + "norm.weight";
  const std::string_view head = prefix == "language_model.model."
                                    ? "language_model.lm_head.weight"
                                    : "lm_head.weight";
  input.stage_model_sizes.assign(pp, 0);
  input.model_size = 0;
  std::size_t replicated = 0;
  std::size_t output_bytes = 0;
  for (const auto& [name, bytes] : weights) {
    if (cpu_output && (name == norm || name == head)) {
      continue;
    }
    if (!AddBytes(input.model_size, bytes)) {
      return absl::ResourceExhaustedError("weight size overflow");
    }
    if (name == embed || name == norm) {
      replicated += bytes;
    } else if (name == head) {
      output_bytes += bytes;
    } else if (name.starts_with(layers)) {
      OPENINFER_ASSIGN_OR_RETURN(
          const auto layer,
          LayerIndex(name.substr(layers.size()), cfg.num_hidden_layers));
      input.stage_model_sizes[pp - 1 -
                              (cfg.num_hidden_layers - 1 - layer) / chunk] +=
          bytes;
    } else {
      return absl::InvalidArgumentError(
          absl::StrCat("unplaced resident tensor ", name));
    }
  }
  for (auto& bytes : input.stage_model_sizes) {
    bytes = bytes / tp + (bytes % tp != 0 ? 1U : 0U);
  }
  input.stage_model_sizes.front() +=
      replicated + output_bytes / tp + (output_bytes % tp != 0 ? 1U : 0U);
  return absl::OkStatus();
}

absl::Status BudgetQwen(const config::ModelConfig& cfg,
                        MemoryPlannerInput& input) {
  OPENINFER_ASSIGN_OR_RETURN(
      const auto stages,
      QwenStages(cfg, input.tensor_parallelism, input.pipeline_parallelism));
  input.stage_page_sizes.clear();
  input.stage_state_sizes.clear();
  // Qwen allocates its attention layers directly, without the Llama 4 reshape.
  input.geometry = {0, 0, 1, 1};
  for (const auto& part : stages) {
    std::size_t fixed = 0;
    if (!AddBytes(fixed, part.conv_bytes, input.max_slots) ||
        !AddBytes(fixed, part.recurrent_bytes, input.max_slots) ||
        !AddBytes(input.geometry.page_size, part.page_bytes,
                  input.tensor_parallelism)) {
      return absl::ResourceExhaustedError("Qwen allocation overflow");
    }
    input.stage_state_sizes.push_back(fixed);
    input.stage_page_sizes.push_back(part.page_bytes);
    input.geometry.page_size_per_gpu =
        std::max(input.geometry.page_size_per_gpu, part.page_bytes);
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<MemoryPlan> PlanModelMemory(const config::ModelConfig& cfg,
                                           std::span<const WeightSize> weights,
                                           ContextEstimateInput options,
                                           MemoryPlannerInput input,
                                           std::size_t requested_top_k) {
  const auto pp = options.pipeline_parallelism;
  const auto tp = options.tensor_parallelism;
  if (tp == 0 || pp == 0 || pp > cfg.num_hidden_layers ||
      pp != input.stage_free_memory.size() || options.max_tasks == 0 ||
      options.max_tasks > 0xffff || options.max_batch_size == 0 ||
      options.dtype_byte_size == 0) {
    return absl::InvalidArgumentError("invalid model planning options");
  }
  input.pipeline_parallelism = pp;
  input.tensor_parallelism = tp;
  input.max_slots = options.max_tasks;
  OPENINFER_RETURN_IF_ERROR(
      PlaceWeights(cfg, weights, options.cpu_output, input));
  if (cfg.IsQwen()) {
    OPENINFER_RETURN_IF_ERROR(BudgetQwen(cfg, input));
  }
  if (options.cpu_output) {
    options.output_tensor_size = 0;
  } else if (options.output_tensor_size == 0) {
    options.output_tensor_size =
        EstimateGpuOutputTensorSize(cfg, options, requested_top_k);
  }
  input.context_size = 0;
  input.stage_context_sizes.clear();
  for (std::size_t stage = 0; stage < pp; ++stage) {
    const bool output = stage == 0 && !options.cpu_output;
    const auto bytes = EstimatePerGpuContextSize(
        cfg, options, pp, output, output ? options.output_tensor_size : 0);
    if (!AddBytes(input.context_size, bytes, tp)) {
      return absl::ResourceExhaustedError("context overflow");
    }
    input.stage_context_sizes.push_back(bytes);
  }
  return PlanCacheMemory(input);
}

}  // namespace openinfer::engine
