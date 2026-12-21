#include "openinfer/engine/memory_planner.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "absl/log/check.h"
#include "openinfer/config/model_config.h"
#include "openinfer/engine/kv_geometry.h"

namespace openinfer::engine {
namespace {

using config::ModelConfig;

constexpr std::size_t kGiB = std::size_t{1} << 30;

ModelConfig TestConfig() {
  const std::string json = R"json({
    "model_type": "llama", "attention_dropout": 0.0,
    "bos_token_id": 1, "eos_token_id": 2,
    "hidden_act": "silu", "hidden_size": 4096,
    "initializer_range": 0.02, "intermediate_size": 14336,
    "max_position_embeddings": 8192, "num_attention_heads": 32,
    "num_hidden_layers": 32, "num_key_value_heads": 8,
    "rms_norm_eps": 1e-05, "rope_theta": 500000.0,
    "torch_dtype": "bfloat16", "use_cache": true, "vocab_size": 128256
  })json";
  auto parsed = ModelConfig::Parse(json);
  CHECK(parsed.ok()) << parsed.status();
  return *parsed;
}

TEST(MemoryPlannerTest, SingleGpuLlama3Solve) {
  // 8 kv heads x 128 head_dim = 1024 elements each way, bf16: 4096 bytes
  // per token; 64 tokens x 32 layers = one 8 MiB page.
  MemoryPlannerInput input;
  input.stage_free_memory = {80 * kGiB};
  input.model_size = 16 * kGiB;
  input.stage_model_sizes = {16 * kGiB};
  input.context_size = 1 * kGiB;
  input.stage_context_sizes = {1 * kGiB};
  input.geometry =
      CachePageGeometry{.page_size = std::size_t{64} * 4096 * 32,
                        .page_size_per_gpu = std::size_t{64} * 4096 * 32,
                        .cache_page_layers = 32,
                        .num_hidden_layers = 32};

  const auto planned = PlanCacheMemory(input);
  ASSERT_TRUE(planned.ok()) << planned.status();

  // 95% of 80 GiB (integer: (80 GiB / 100) * 95), minus 16 GiB model,
  // 1 GiB context and the 4 GiB reserve leaves 59_055_800_320 bytes;
  // over one 8 MiB page that floors to 7039 pages (alignment 1).
  EXPECT_EQ(planned->aggregate_cache_page_cnt, 7039U);
  EXPECT_EQ(planned->stage_cache_page_cnt, (std::vector<std::size_t>{7039}));
  EXPECT_EQ(planned->cache_page_cnt, 7039U);
  EXPECT_EQ(planned->estimated_cache_mem, std::size_t{7039} * 8'388'608);
  EXPECT_EQ(planned->diagnostic,
            "Available memory 80.00 GiB; model size 16.00 GiB; "
            "context size 1.00 GiB; cache memory 54.99 GiB; "
            "cache pages 7039");
}

TEST(MemoryPlannerTest, StageBudgetCapsTheAggregate) {
  MemoryPlannerInput input;
  input.stage_free_memory = {80 * kGiB, 60 * kGiB};
  input.model_size = 32 * kGiB;
  input.stage_model_sizes = {16 * kGiB, 16 * kGiB};
  input.context_size = 2 * kGiB;
  input.stage_context_sizes = {1 * kGiB, 1 * kGiB};
  input.pipeline_parallelism = 2;
  input.geometry = CachePageGeometry{
      .page_size = std::size_t{64} * 4096 * 16,  // 4 MiB aggregate
      .page_size_per_gpu =
          std::size_t{64} * 4096 * 16,  // no TP shard, no scratch
      .cache_page_layers = 32,
      .num_hidden_layers = 32};

  const auto planned = PlanCacheMemory(input);
  ASSERT_TRUE(planned.ok()) << planned.status();

  // Integer percentages: aggregate (140 GiB / 100) * 95 - 32 - 2 - 8 GiB
  // is 23295 pages of 4 MiB; stage 0 allows 14079, stage 1 only 9215.
  // The stage minimum wins.
  EXPECT_EQ(planned->aggregate_cache_page_cnt, 23295U);
  EXPECT_EQ(planned->stage_cache_page_cnt,
            (std::vector<std::size_t>{14079, 9215}));
  EXPECT_EQ(planned->cache_page_cnt, 9215U);
  EXPECT_NE(planned->cache_page_cnt, planned->aggregate_cache_page_cnt);
}

TEST(MemoryPlannerTest, MemoryLimitCapsStageBudgets) {
  MemoryPlannerInput input;
  input.stage_free_memory = {80 * kGiB};
  input.model_size = 16 * kGiB;
  input.stage_model_sizes = {16 * kGiB};
  input.context_size = 1 * kGiB;
  input.stage_context_sizes = {1 * kGiB};
  input.gpu_memory_limit = 40 * kGiB;  // 40 GiB across the one GPU
  input.geometry =
      CachePageGeometry{.page_size = std::size_t{64} * 4096 * 32,
                        .page_size_per_gpu = std::size_t{64} * 4096 * 32,
                        .cache_page_layers = 32,
                        .num_hidden_layers = 32};

  const auto planned = PlanCacheMemory(input);
  ASSERT_TRUE(planned.ok()) << planned.status();

  // The limit replaces the free reading: (40 GiB / 100) * 95 - 21 GiB
  // floors to 2175 pages.
  EXPECT_EQ(planned->cache_page_cnt, 2175U);
  EXPECT_EQ(planned->diagnostic,
            "Available memory 40.00 GiB; model size 16.00 GiB; "
            "context size 1.00 GiB; cache memory 16.99 GiB; "
            "cache pages " +
                std::to_string(planned->cache_page_cnt));
}

TEST(MemoryPlannerTest, LayerReductionAlignsThePageCount) {
  MemoryPlannerInput input;
  input.stage_free_memory = {80 * kGiB};
  input.model_size = 4 * kGiB;
  input.stage_model_sizes = {4 * kGiB};
  input.context_size = 1 * kGiB;
  input.stage_context_sizes = {1 * kGiB};
  // Llama 4 shape: 48 decoder layers over 12 cache layers -> the page
  // count must be a multiple of 48 / gcd(12, 48) = 4.
  input.geometry = CachePageGeometry{.page_size = 8 * kGiB,
                                     .page_size_per_gpu = 8 * kGiB,
                                     .cache_page_layers = 12,
                                     .num_hidden_layers = 48};

  const auto planned = PlanCacheMemory(input);
  ASSERT_TRUE(planned.ok()) << planned.status();

  // (80 GiB / 100) * 95 - 9 GiB = 67 GiB: 8 whole 8-GiB pages, aligned.
  EXPECT_EQ(planned->aggregate_cache_page_cnt, 8U);
  EXPECT_EQ(planned->cache_page_cnt, 8U);

  // A 7-GiB page leaves 9 raw pages; alignment 4 floors them to 8.
  input.geometry.page_size = 7 * kGiB;
  input.geometry.page_size_per_gpu = 7 * kGiB;
  const auto nine = PlanCacheMemory(input);
  ASSERT_TRUE(nine.ok()) << nine.status();
  EXPECT_EQ(nine->aggregate_cache_page_cnt, 9U);
  EXPECT_EQ(nine->cache_page_cnt, 8U);
}

TEST(MemoryPlannerTest, PageCountCappedForU16Addressing) {
  MemoryPlannerInput input;
  input.stage_free_memory = {80 * kGiB};
  input.model_size = 1 * kGiB;
  input.stage_model_sizes = {1 * kGiB};
  input.context_size = 0;
  input.stage_context_sizes = {0};
  // Tiny pages: 64 tokens x 576 bytes x one layer = 36_864 bytes.
  input.geometry = CachePageGeometry{.page_size = 36'864,
                                     .page_size_per_gpu = 36'864,
                                     .cache_page_layers = 1,
                                     .num_hidden_layers = 1};

  const auto planned = PlanCacheMemory(input);
  ASSERT_TRUE(planned.ok()) << planned.status();

  // Alignment 1; the cap is 0xFFFF pages.
  EXPECT_GT(planned->aggregate_cache_page_cnt, 0xFFFFU);
  EXPECT_EQ(planned->cache_page_cnt, 0xFFFFU);
}

TEST(MemoryPlannerTest, InsufficientMemoryFailsWithReferenceText) {
  MemoryPlannerInput input;
  input.stage_free_memory = {4 * kGiB};
  input.model_size = 5 * kGiB;
  input.stage_model_sizes = {5 * kGiB};
  input.context_size = 0;
  input.stage_context_sizes = {0};
  input.geometry = CachePageGeometry{.page_size = 1,
                                     .page_size_per_gpu = 1,
                                     .cache_page_layers = 1,
                                     .num_hidden_layers = 1};

  const auto planned = PlanCacheMemory(input);
  ASSERT_FALSE(planned.ok());
  EXPECT_EQ(planned.status().code(), absl::StatusCode::kResourceExhausted);
  EXPECT_EQ(planned.status().message(),
            "Insufficient memory; have 4.00; model size 5.00; "
            "context_size 0.00; comm_reserve 4.00");
}

TEST(MemoryPlannerTest, InsufficientStageMemoryNamesTheStage) {
  MemoryPlannerInput input;
  input.pipeline_parallelism = 2;
  // The aggregate budget is fine (100 GiB free in all), but stage 1
  // cannot fit its own share.
  input.stage_free_memory = {80 * kGiB, 4 * kGiB};
  input.model_size = 6 * kGiB;
  input.stage_model_sizes = {3 * kGiB, 3 * kGiB};
  input.context_size = 0;
  input.stage_context_sizes = {0, 0};
  input.geometry = CachePageGeometry{.page_size = 1,
                                     .page_size_per_gpu = 1,
                                     .cache_page_layers = 1,
                                     .num_hidden_layers = 1};

  const auto planned = PlanCacheMemory(input);
  ASSERT_FALSE(planned.ok());
  EXPECT_EQ(planned.status().code(), absl::StatusCode::kResourceExhausted);
  EXPECT_EQ(planned.status().message(),
            "Insufficient memory on pipeline stage 1; have 4.00; "
            "model size 3.00; context_size 0.00; comm_reserve 4.00");
}

TEST(MemoryPlannerTest, RejectsZeroOrUnalignedPoolAndExcessReservations) {
  MemoryPlannerInput input;
  input.stage_free_memory = {10 * kGiB};
  input.model_size = 5 * kGiB;
  input.stage_model_sizes = {input.model_size};
  input.stage_context_sizes = {0};
  input.geometry = {kGiB, kGiB, 32, 32};
  EXPECT_EQ(PlanCacheMemory(input).status().code(),
            absl::StatusCode::kResourceExhausted);
  input.geometry = {kGiB / 4, kGiB / 4, 12, 48};
  EXPECT_FALSE(PlanCacheMemory(input).ok());
  input.geometry = {kGiB / 4, kGiB / 4, 32, 32};
  input.reserved_pages = 2;
  EXPECT_FALSE(PlanCacheMemory(input).ok());
  input.reserved_pages = 1;
  input.max_slots = 2;
  input.reserved_slots = 3;
  EXPECT_FALSE(PlanCacheMemory(input).ok());
  input.reserved_slots = 1;
  auto plan = PlanCacheMemory(input);
  ASSERT_TRUE(plan.ok());
  EXPECT_EQ(plan->available_pages, 0U);
  EXPECT_EQ(plan->available_slots, 1U);
  input.stage_free_memory.clear();
  EXPECT_FALSE(PlanCacheMemory(input).ok());
}

TEST(MemoryPlannerTest, ResidentExpertsAndOutputPlacement) {
  auto cfg = TestConfig();
  cfg.num_hidden_layers = 5;
  ContextEstimateInput options;
  options.pipeline_parallelism = 2;
  options.tensor_parallelism = 2;
  options.max_tasks = 2;
  options.max_batch_size = 8;
  MemoryPlannerInput input;
  input.stage_free_memory = {20 * kGiB, 20 * kGiB};
  input.geometry = {4 * kGiB, kGiB, 5, 5};
  const std::vector<WeightSize> weights = {
      {"model.embed_tokens.weight", 2 * kGiB},
      {"lm_head.weight", 2 * kGiB},
      {"model.norm.weight", kGiB},
      {"model.layers.1.mlp.experts.0.weight", 4 * kGiB},
      {"model.layers.1.mlp.experts.1.weight", 4 * kGiB},
      {"model.layers.2.mlp.weight", 2 * kGiB}};
  auto gpu = PlanModelMemory(cfg, weights, options, input);
  ASSERT_TRUE(gpu.ok()) << gpu.status();
  // Short first stage owns layers 0,1. Replicated embed/norm, sharded
  // output head and both expert tensors use 8 GiB on each rank.
  EXPECT_EQ(gpu->stage_cache_page_cnt, (std::vector<std::size_t>{6, 13}));
  options.cpu_output = true;
  auto cpu = PlanModelMemory(cfg, weights, options, input);
  ASSERT_TRUE(cpu.ok()) << cpu.status();
  EXPECT_EQ(cpu->stage_cache_page_cnt, (std::vector<std::size_t>{8, 13}));
  input.stage_free_memory[0] = 12 * kGiB;
  options.cpu_output = false;
  EXPECT_FALSE(PlanModelMemory(cfg, weights, options, input).ok());
}

TEST(MemoryPlannerTest, HybridStateIncludesReservedSlotsOnce) {
  const auto cfg = ModelConfig::ParseFile(std::string(OPENINFER_QWEN_DIR) +
                                          "/qwen3_5_122b_a10b/config.json");
  ASSERT_TRUE(cfg.ok());
  ContextEstimateInput options;
  options.pipeline_parallelism = 2;
  options.tensor_parallelism = 2;
  options.max_tasks = 8;
  options.max_batch_size = 8;
  MemoryPlannerInput input;
  input.stage_free_memory = {16 * kGiB, 16 * kGiB};
  input.reserved_slots = 2;
  input.reserved_pages = 5;
  const std::vector<WeightSize> weights = {
      {"model.language_model.layers.0.mlp.experts.gate_up_proj", kGiB}};
  auto plan = PlanModelMemory(*cfg, weights, options, input);
  ASSERT_TRUE(plan.ok()) << plan.status();
  EXPECT_EQ(plan->fixed_state_bytes, 8ULL * 36 * (73728 + 4194304));
  EXPECT_EQ(plan->available_slots, 6U);
  EXPECT_EQ(plan->available_pages + 5, plan->cache_page_cnt);
  options.max_tasks = 512;
  EXPECT_EQ(PlanModelMemory(*cfg, weights, options, input).status().code(),
            absl::StatusCode::kResourceExhausted);
}

TEST(MemoryPlannerTest, RejectsOverflowInInjectedArena) {
  MemoryPlannerInput input;
  input.stage_free_memory = {80 * kGiB};
  input.geometry = {kGiB, kGiB, 1, 1};
  ContextEstimateInput options;
  options.max_tasks = 1;
  options.max_batch_size = 1;
  options.forward_arena_scratch = std::numeric_limits<std::size_t>::max();
  EXPECT_EQ(PlanModelMemory(TestConfig(), {}, options, input).status().code(),
            absl::StatusCode::kResourceExhausted);
}

TEST(MemoryPlannerTest, RejectsOverflowInContextAndOutput) {
  const auto cfg = TestConfig();
  constexpr auto limit = std::numeric_limits<std::size_t>::max();
  MemoryPlannerInput input;
  input.stage_free_memory = {80 * kGiB};
  input.geometry = {kGiB, kGiB, 1, 1};
  ContextEstimateInput options;
  options.max_tasks = 1;
  options.max_batch_size = 1;
  const auto base = EstimatePerGpuContextSize(cfg, options, 1, true, 0);
  options.output_tensor_size = limit - base + 1;
  EXPECT_EQ(PlanModelMemory(cfg, {}, options, input).status().code(),
            absl::StatusCode::kResourceExhausted);

  options.output_tensor_size = 0;
  options.max_batch_size = limit / 2 + 1;
  EXPECT_EQ(EstimateContextSize(cfg, options), limit);
  EXPECT_EQ(PlanModelMemory(cfg, {}, options, input).status().code(),
            absl::StatusCode::kResourceExhausted);
  options.tensor_parallelism = 2;
  options.dtype_byte_size = limit;
  EXPECT_EQ(EstimateGpuOutputTensorSize(cfg, options), limit);
}

TEST(ContextEstimateTest, PaddedLogitsAndDistributedSampler) {
  auto cfg = TestConfig();
  cfg.vocab_size = 128255;
  ContextEstimateInput options;
  options.max_tasks = 3;
  EXPECT_EQ(EstimateGpuOutputTensorSize(cfg, options),
            3U * 2 * (128255 + 4096));
  options.tensor_parallelism = 4;
  EXPECT_EQ(EstimateGpuOutputTensorSize(cfg, options, 33),
            3U * (2 * (128256 + 4096) + 32 * 5 * 6));
  options.cpu_output = true;
  EXPECT_EQ(EstimateGpuOutputTensorSize(cfg, options), 0U);
}

TEST(ContextEstimateTest, PerGpuFormulaMatchesTheReferenceLayout) {
  const ModelConfig cfg = TestConfig();

  ContextEstimateInput options;
  options.max_batch_size = 64;
  options.max_tasks = 512;
  options.dtype_byte_size = 2;
  options.output_tensor_size = 1'000'000;
  options.forward_arena_scratch = 10'000'000;

  // Stage 0 with frequencies and the output tensors.
  const std::size_t with_output = EstimatePerGpuContextSize(
      cfg, options, 1, true, options.output_tensor_size);
  // A middle stage: one frequency placeholder, no output tensors.
  const std::size_t middle =
      EstimatePerGpuContextSize(cfg, options, 1, false, 0);

  std::size_t expected = 0;
  // params + params_in + prefill_params + prefill_params_in, and one u32
  // token row per batch row.
  expected += std::size_t{64} * 1 * (48 + 12) * 2;
  expected += std::size_t{64} * 1 * 4;
  // alloc_map: tasks x ceil(8192 / 64) pages.
  expected += std::size_t{512} * 128 * 4;
  // frequency placeholder on non-sampling stages.
  expected += 4;
  // frequencies only on sampling stages; the output stage also carries
  // the output tensors.
  EXPECT_EQ(with_output - middle,
            static_cast<std::size_t>(512) * 128256 * 4 - 4 + 1'000'000);
  // rope factors: rotary_dim 128 -> 64 floats.
  expected += std::size_t{64} * 4;
  // hidden-state scratch (4x) and output rows (2x).
  expected += std::size_t{64} * 4096 * 2 * 4;
  expected += std::size_t{512} * 4096 * 2 * 2;
  expected += std::size_t{512} * (48 + 4);
  expected += std::size_t{64} * 4;
  expected += 10'000'000;

  EXPECT_EQ(middle, expected);
  // The sampling stage replaces the 4-byte placeholder with the
  // frequency table and adds the output tensors.
  EXPECT_EQ(
      with_output,
      expected - 4 + static_cast<std::size_t>(512) * 128256 * 4 + 1'000'000);
}

TEST(ContextEstimateTest, AggregateSumsStagesTimesTensorParallelism) {
  const ModelConfig cfg = TestConfig();

  ContextEstimateInput single;
  single.max_batch_size = 64;
  single.max_tasks = 512;
  single.output_tensor_size = 1'000'000;
  single.forward_arena_scratch = 10'000'000;

  ContextEstimateInput staged = single;
  staged.pipeline_parallelism = 2;
  staged.tensor_parallelism = 4;

  const std::size_t one = EstimateContextSize(cfg, single);
  // Stage 0 is the output stage; stage 1 adds a non-sampling copy.
  const std::size_t aggregate = EstimateContextSize(cfg, staged);
  EXPECT_EQ(aggregate,
            (EstimatePerGpuContextSize(cfg, staged, 2, true, 1'000'000) +
             EstimatePerGpuContextSize(cfg, staged, 2, false, 0)) *
                4);
  EXPECT_GT(aggregate, one * 4);

  // CPU output moves the sampler to the last stage and drops the output
  // tensors: every stage loses its frequency table except none of them
  // sample on GPU.
  ContextEstimateInput cpu_output = staged;
  cpu_output.cpu_output = true;
  cpu_output.output_tensor_size = 0;
  const std::size_t cpu_aggregate = EstimateContextSize(cfg, cpu_output);
  EXPECT_EQ(cpu_aggregate,
            2 * EstimatePerGpuContextSize(cfg, cpu_output, 2, false, 0) * 4);
  EXPECT_LT(cpu_aggregate, aggregate);
}

}  // namespace
}  // namespace openinfer::engine
