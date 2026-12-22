#include "openinfer/runtime/compute_arena.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <span>
#include <vector>

#include "absl/status/statusor.h"
#include "openinfer/base/bfloat16.h"
#include "openinfer/config/model_config.h"
#include "openinfer/runtime/cuda_context.h"
#include "openinfer/runtime/tensor_descriptor.h"
#include "openinfer/runtime/tensor_view.h"
#include "unit/cuda/test_support.h"

namespace openinfer::runtime {
namespace {

using base::BFloat16;

config::ModelConfig TestConfig() {
  config::ModelConfig cfg;
  cfg.hidden_size = 8;
  cfg.max_position_embeddings = 128;
  cfg.vocab_size = 64;
  // A config with a rotary dimension: head dim 8, rope heads dim 4.
  cfg.num_attention_heads = 2;
  cfg.head_dim = 8;
  cfg.rope_theta = 10000.0F;
  return cfg;
}

std::vector<TensorDescriptor> ForwardTensors() {
  return {
      TensorDescriptor("temp_hs", config::DType::kBfloat16, Shape{8, 8}),
      TensorDescriptor("expert_hs", config::DType::kBfloat16, Shape{8, 9}),
  };
}

std::vector<TensorDescriptor> OutputTensors() {
  return {
      TensorDescriptor("logits", config::DType::kBfloat16, Shape{4, 64}),
      TensorDescriptor("temp_hs", config::DType::kBfloat16, Shape{8, 8}),
  };
}

TEST(ComputeArenaTest, PacksSharedThenForwardThenOutput) {
  OPENINFER_REQUIRE_GPU();

  const auto core = CudaContextCore::New(0).value();
  const config::ModelConfig cfg = TestConfig();

  const std::vector<TensorDescriptor> forward = ForwardTensors();
  const std::vector<TensorDescriptor> output = OutputTensors();

  const auto arena = ComputeArena<BFloat16>::New(
                         core, cfg, /*max_batch_size=*/4, /*max_tasks=*/2,
                         /*pipeline_depth=*/1, /*key_cache_bytes=*/1024,
                         /*key_cache_is_raw=*/false, /*value_cache_len=*/256,
                         /*needs_frequencies=*/false,
                         std::span<const TensorDescriptor>(forward),
                         std::optional<std::span<const TensorDescriptor>>(
                             std::span<const TensorDescriptor>(output)),
                         /*cpu_output=*/false)
                         .value();

  // The shared tensor (temp_hs) comes first, then the forward-only one,
  // then the output-only one; the shared tensor is the same slot for both
  // stages.
  const auto temp_forward = arena.GetTensor<BFloat16>(forward[0]).value();
  const auto temp_output = arena.GetTensor<BFloat16>(output[1]).value();
  EXPECT_EQ(temp_forward.device_ptr(), temp_output.device_ptr());
  EXPECT_EQ(temp_forward.shape(), (Shape{8, 8}));

  // Forward-only and output-only tensors never alias.
  const auto expert = arena.GetTensor<BFloat16>(forward[1]).value();
  const auto logits = arena.GetTensor<BFloat16>(output[0]).value();
  // The shared slot takes 128 bytes. Round the 144-byte forward slot
  // up to 256 bytes before placing the output.
  EXPECT_EQ(temp_forward.device_ptr() % 128, 0);
  EXPECT_EQ(expert.device_ptr() - temp_forward.device_ptr(), 128);
  EXPECT_EQ(logits.device_ptr() - temp_forward.device_ptr(), 384);

  // Unknown descriptors report NotFound.
  const auto missing = arena.GetTensor<BFloat16>(
      TensorDescriptor("no_such", config::DType::kBfloat16, Shape{4}));
  ASSERT_FALSE(missing.ok());
  EXPECT_EQ(missing.status().code(), absl::StatusCode::kNotFound);
}

TEST(ComputeArenaTest, FixedTensorsHaveTheConfiguredShapes) {
  OPENINFER_REQUIRE_GPU();

  const auto core = CudaContextCore::New(0).value();
  const config::ModelConfig cfg = TestConfig();

  const std::vector<TensorDescriptor> forward = ForwardTensors();
  const auto arena =
      ComputeArena<BFloat16>::New(
          core, cfg, /*max_batch_size=*/4, /*max_tasks=*/2,
          /*pipeline_depth=*/2, /*key_cache_bytes=*/1024,
          /*key_cache_is_raw=*/false, /*value_cache_len=*/256,
          /*needs_frequencies=*/true,
          std::span<const TensorDescriptor>(forward), std::nullopt,
          /*cpu_output=*/false)
          .value();

  EXPECT_EQ(arena.params.size(), 2);
  EXPECT_EQ(arena.prefill_params.size(), 2);
  EXPECT_EQ(arena.sample_slots.size(), 2);
  EXPECT_EQ(arena.params_in.size(), 2);
  EXPECT_EQ(arena.prefill_params_in.size(), 2);
  EXPECT_EQ(arena.params[0].shape(), (Shape{4}));

  EXPECT_EQ(arena.hidden_state.shape(), (Shape{4, 8}));
  EXPECT_EQ(arena.hidden_state_b.shape(), (Shape{4, 8}));
  EXPECT_EQ(arena.hidden_state_in.shape(), (Shape{4, 8}));
  EXPECT_EQ(arena.hidden_state_out.shape(), (Shape{4, 8}));
  EXPECT_EQ(arena.compact_hidden_state.shape(), (Shape{2, 8}));
  EXPECT_EQ(arena.compact_params.shape(), (Shape{2}));
  EXPECT_EQ(arena.compact_tokens.shape(), (Shape{2}));
  EXPECT_EQ(arena.tokens.shape(), (Shape{4}));

  EXPECT_EQ(arena.frequencies.shape(), (Shape{2, cfg.vocab_size}));
  // alloc_map: one u32 per page of the embedding budget.
  EXPECT_EQ(arena.alloc_map.shape(), (Shape{2, 128 / 64}));
  // rope frequencies: one f32 per rotary pair.
  EXPECT_EQ(arena.rope_frequencies.shape(), Shape{cfg.RotaryDim() / 2});
  EXPECT_EQ(arena.cache.key_cache.shape(), (Shape{1024 / 2}));
  EXPECT_EQ(arena.cache.key_cache_raw.shape(), (Shape{1024}));
  EXPECT_EQ(arena.cache.value_cache.shape(), (Shape{256}));
}

TEST(ComputeArenaTest, EmptyCachesKeepOneElementAllocations) {
  // Architectures that keep no cache side hand the kernels the raw bytes
  // (the typed key view only exists for typed caches); a typed view of a
  // zero-byte raw allocation cannot exist, as in the reference.
  OPENINFER_REQUIRE_GPU();

  const auto core = CudaContextCore::New(0).value();
  const config::ModelConfig cfg = TestConfig();

  const std::vector<TensorDescriptor> forward;
  const auto arena =
      ComputeArena<BFloat16>::New(
          core, cfg, 4, 2, 1, /*key_cache_bytes=*/0,
          /*key_cache_is_raw=*/true, /*value_cache_len=*/0, false,
          std::span<const TensorDescriptor>(forward), std::nullopt, false)
          .value();

  EXPECT_EQ(arena.cache.key_cache_raw.shape(), (Shape{1}));
  EXPECT_EQ(arena.cache.key_cache.shape(), (Shape{1}));
  EXPECT_EQ(arena.cache.value_cache.shape(), (Shape{1}));
}

TEST(ComputeArenaEstimateTest, PerGpuSizeFollowsTheFormula) {
  const config::ModelConfig cfg = TestConfig();
  const std::size_t rotary_dim = cfg.RotaryDim();

  const std::size_t size = ComputeArena<BFloat16>::EstimatePerGpuSize(
      cfg, /*max_batch_size=*/4, /*max_tasks=*/2, /*pipeline_depth=*/1,
      /*needs_frequencies=*/false, /*output_tensor_size=*/512,
      /*forward_arena_scratch=*/256);

  std::size_t expected =
      4 * 1 *
      (sizeof(kernels::PromptParams) + sizeof(kernels::PrefillInstruction)) * 2;
  expected += 4 * 1 * sizeof(std::uint32_t);
  // alloc_map: 128 embeddings / 64 tokens per page = 2 pages per task.
  expected += 2 * 2 * sizeof(std::uint32_t);
  // frequencies off: the one-element slot.
  expected += sizeof(std::uint32_t);
  // rope: one f32 per rotary pair.
  expected += rotary_dim / 2 * sizeof(float);
  // hidden state quartet.
  expected += 4 * 8 * sizeof(BFloat16) * 4;
  // compact scratch: both parities + params + tokens.
  expected += 2 * 8 * sizeof(BFloat16) * 2;
  expected += 2 * (sizeof(kernels::PromptParams) + sizeof(std::uint32_t));
  // output-only tensors, tokens, forward scratch.
  expected += 512;
  expected += 4 * sizeof(std::uint32_t);
  expected += 256;

  EXPECT_EQ(size, expected);
}

TEST(ComputeArenaEstimateTest, SizeSumsStagesTimesRanks) {
  const config::ModelConfig cfg = TestConfig();

  const std::size_t two_stages = ComputeArena<BFloat16>::EstimateSize(
      cfg, 4, 2, /*pipeline_depth=*/2, /*tensor_parallelism=*/1,
      /*cpu_output=*/false, /*output_tensor_size=*/512,
      /*forward_arena_scratch=*/256);
  const std::size_t one_stage = ComputeArena<BFloat16>::EstimateSize(
      cfg, 4, 2, /*pipeline_depth=*/1, /*tensor_parallelism=*/1,
      /*cpu_output=*/false, 512, 256);

  // A two-stage pipeline without CPU output doubles the fixed tensors
  // but keeps one frequency table (stage 0 only) and one output scratch
  // (the output stage is stage 0), so it lands below the double.
  EXPECT_GT(two_stages, one_stage);
  EXPECT_LT(two_stages, 2 * one_stage);

  const std::size_t two_ranks = ComputeArena<BFloat16>::EstimateSize(
      cfg, 4, 2, 1, /*tensor_parallelism=*/2, false, 512, 256);
  EXPECT_EQ(two_ranks, 2 * one_stage);
}

}  // namespace
}  // namespace openinfer::runtime
