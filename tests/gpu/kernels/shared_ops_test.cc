#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <span>
#include <string_view>
#include <vector>

#include "absl/status/statusor.h"
#include "openinfer/base/bfloat16.h"
#include "openinfer/cuda/kernel_call.h"
#include "openinfer/cuda/stream.h"
#include "openinfer/kernels/device_abi.h"
#include "openinfer/kernels/jit/kernel_compiler.h"
#include "openinfer/runtime/cuda_context.h"
#include "openinfer/runtime/cuda_kernels.h"
#include "openinfer/runtime/kernel_launchers/gemv.h"
#include "openinfer/runtime/kernel_launchers/merge_params.h"
#include "openinfer/runtime/kernel_launchers/rmsnorm.h"
#include "openinfer/runtime/kernel_launchers/rope.h"
#include "openinfer/runtime/kernel_launchers/silu.h"
#include "unit/cuda/test_support.h"

namespace openinfer::kernels {
namespace {

using base::BFloat16;
using openinfer::runtime::CudaContextCore;
using openinfer::runtime::CudaKernels;
using openinfer::runtime::TensorView;

// The reference test model's dimensions (llama_3_mock_cfg).
constexpr std::size_t kHiddenSize = 4096;
constexpr std::size_t kIntermediateSize = 14336;
constexpr std::size_t kHeadDim = 128;
constexpr std::size_t kMaxPositionEmbeddings = 8192;
constexpr float kRmsNormEps = 1e-5F;

std::vector<BFloat16> RandVec(std::size_t size) {
  // Fixed seed for reproducible CPU/GPU comparisons.
  // NOLINTNEXTLINE(cert-msc32-c,cert-msc51-cpp)
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> distribution(-8.5F, 8.5F);
  std::vector<BFloat16> values(size);
  for (BFloat16& value : values) {
    value = BFloat16::FromFloat(distribution(rng));
  }
  return values;
}

void CompareRelative(const std::vector<BFloat16>& expected,
                     const std::vector<BFloat16>& actual, float rel_tol,
                     float abs_tol) {
  ASSERT_EQ(expected.size(), actual.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (expected[i].ToBits() == actual[i].ToBits()) {
      continue;
    }
    const float delta = std::abs(actual[i].ToFloat() - expected[i].ToFloat());
    const float reference = std::abs(expected[i].ToFloat());
    EXPECT_TRUE(delta <= rel_tol * reference || delta < abs_tol)
        << "difference at element " << i << ": " << actual[i].ToFloat() << " - "
        << expected[i].ToFloat() << " = " << delta;
  }
}

class SharedOpsTest : public ::testing::TestWithParam<const char*> {
 protected:
  void SetUp() override {
    if (!cuda::testing::GpuAvailable()) {
      GTEST_SKIP() << "no CUDA device available";
    }
    if (std::string_view(GetParam()) == "sm90a" &&
        cuda::testing::DeviceNvrtcArch() != cuda::NvrtcArch::kSm90a) {
      GTEST_SKIP() << "requires Hopper";
    }
    core_ = CudaContextCore::New(0).value();
  }

  [[nodiscard]] CudaKernels LoadKernels(
      std::initializer_list<KernelSpec> specs) const {
    return CudaKernels::Load(jit::KernelCompiler::Create(
                                 GetParam(), std::vector<KernelSpec>(specs))
                                 .value(),
                             core_.device())
        .value();
  }

  [[nodiscard]] const cuda::Stream& stream() const {
    return core_.main_stream();
  }

 private:
  CudaContextCore core_;
};

INSTANTIATE_TEST_SUITE_P(Families, SharedOpsTest,
                         ::testing::Values("sm80", "sm90a"),
                         [](const auto& test_case) { return test_case.param; });

TEST_P(SharedOpsTest, RmsnormMatchesTheCpuOracle) {
  constexpr std::size_t kBatch = 64;

  const std::vector<BFloat16> hidden_state = RandVec(kHiddenSize * kBatch);
  const std::vector<BFloat16> weights = RandVec(kHiddenSize);

  const RMSNormLauncher launcher(kHiddenSize, kRmsNormEps);
  const CudaKernels kernels = LoadKernels({launcher.Spec()});

  const TensorView<BFloat16> state =
      TensorView<BFloat16>::load(stream(), hidden_state,
                                 runtime::Shape{kBatch, kHiddenSize})
          .value();
  const TensorView<BFloat16> temp_hs =
      TensorView<BFloat16>::calloc(stream(),
                                   runtime::Shape{kBatch, kHiddenSize})
          .value();
  const TensorView<BFloat16> weight_view =
      TensorView<BFloat16>::load(stream(), weights, runtime::Shape{kHiddenSize})
          .value();
  ASSERT_TRUE(stream().Sync().ok());

  ASSERT_TRUE(
      launcher.Launch(kernels, stream(), temp_hs, state, weight_view, kBatch)
          .ok());

  const auto result = temp_hs.to_page_locked(stream()).value();
  ASSERT_TRUE(stream().Sync().ok());

  // The CPU oracle, in f32 like the reference's.
  std::vector<BFloat16> expected(kHiddenSize * kBatch);
  for (std::size_t row = 0; row < kBatch; ++row) {
    float mean = 0.0F;
    for (std::size_t i = 0; i < kHiddenSize; ++i) {
      const float v = hidden_state[row * kHiddenSize + i].ToFloat();
      mean += v * v;
    }
    mean /= static_cast<float>(kHiddenSize);
    const float rms = std::sqrt(mean + kRmsNormEps);
    for (std::size_t i = 0; i < kHiddenSize; ++i) {
      expected[row * kHiddenSize + i] =
          BFloat16::FromFloat(hidden_state[row * kHiddenSize + i].ToFloat() /
                              rms * weights[i].ToFloat());
    }
  }

  CompareRelative(
      expected,
      std::vector<BFloat16>(result.data().begin(), result.data().end()), 0.06F,
      0.002F);
}

TEST_P(SharedOpsTest, SiluMatchesTheCpuOracle) {
  constexpr std::size_t kBatch = 64;

  const std::vector<BFloat16> gate = RandVec(kIntermediateSize * kBatch);
  const std::vector<BFloat16> up = RandVec(kIntermediateSize * kBatch);

  const SiluLauncher launcher(kIntermediateSize);
  const CudaKernels kernels = LoadKernels({launcher.Spec()});

  const TensorView<BFloat16> gate_view =
      TensorView<BFloat16>::load(stream(), gate,
                                 runtime::Shape{kBatch, kIntermediateSize})
          .value();
  const TensorView<BFloat16> up_view =
      TensorView<BFloat16>::load(stream(), up,
                                 runtime::Shape{kBatch, kIntermediateSize})
          .value();
  ASSERT_TRUE(stream().Sync().ok());

  ASSERT_TRUE(
      launcher.Launch(kernels, stream(), gate_view, up_view, kBatch).ok());

  const auto result = gate_view.to_page_locked(stream()).value();
  ASSERT_TRUE(stream().Sync().ok());

  std::vector<BFloat16> expected(gate.size());
  for (std::size_t i = 0; i < gate.size(); ++i) {
    const float x = gate[i].ToFloat();
    const float silu = x / (1.0F + std::exp(-x));
    expected[i] = BFloat16::FromFloat(silu * up[i].ToFloat());
  }

  // The kernel's f32 math rounds to bf16 once; the oracle rounds twice
  // (silu then multiply), so accept a small tolerance.
  CompareRelative(
      expected,
      std::vector<BFloat16>(result.data().begin(), result.data().end()), 0.02F,
      0.002F);
}

std::vector<float> TestRopeFrequencies() {
  std::vector<float> freq(kHeadDim / 2);
  for (std::size_t i = 0; i < freq.size(); ++i) {
    freq[i] = std::pow(
        10000.0F, -2.0F * static_cast<float>(i) / static_cast<float>(kHeadDim));
  }
  return freq;
}

TEST_P(SharedOpsTest, RopeRotatesLikeTheCpuOracle) {
  constexpr std::size_t kBatch = 16;

  const std::vector<BFloat16> state = RandVec(kHiddenSize * kBatch);
  const std::vector<float> freq = TestRopeFrequencies();

  std::vector<PromptParams> params(kBatch);
  for (std::size_t i = 0; i < kBatch; ++i) {
    params[i].token = static_cast<std::uint32_t>(i);
    params[i].position = static_cast<std::uint32_t>(100 + i);
  }

  const RopeLauncher launcher(kHiddenSize, kHeadDim, RopeStyle::kRegular,
                              KqNormStyle{});
  const CudaKernels kernels = LoadKernels({launcher.Spec()});

  const TensorView<BFloat16> state_view =
      TensorView<BFloat16>::load(stream(), state,
                                 runtime::Shape{kBatch, kHiddenSize})
          .value();
  const TensorView<float> freq_view =
      TensorView<float>::load(stream(), freq, runtime::Shape{kHeadDim / 2})
          .value();
  const TensorView<PromptParams> params_view =
      TensorView<PromptParams>::load(stream(), params, runtime::Shape{kBatch})
          .value();
  ASSERT_TRUE(stream().Sync().ok());

  ASSERT_TRUE(
      launcher
          .Launch(kernels, stream(), state_view, freq_view, params_view, kBatch)
          .ok());

  const auto result = state_view.to_page_locked(stream()).value();
  ASSERT_TRUE(stream().Sync().ok());

  // The CPU oracle: per head, per pair, the complex rotation.
  std::vector<BFloat16> expected = state;
  for (std::size_t row = 0; row < kBatch; ++row) {
    const auto position = static_cast<float>(params[row].position);
    for (std::size_t head = 0; head < kHiddenSize / kHeadDim; ++head) {
      for (std::size_t pair = 0; pair < kHeadDim / 2; ++pair) {
        const float w = freq[pair] * position;
        const float wcos = std::cos(w);
        const float wsin = std::sin(w);
        const std::size_t base = row * kHiddenSize + head * kHeadDim + 2 * pair;
        const float vr = state[base].ToFloat();
        const float vi = state[base + 1].ToFloat();
        expected[base] = BFloat16::FromFloat(wcos * vr - wsin * vi);
        expected[base + 1] = BFloat16::FromFloat(wsin * vr + wcos * vi);
      }
    }
  }

  CompareRelative(
      expected,
      std::vector<BFloat16>(result.data().begin(), result.data().end()), 0.01F,
      0.002F);
}

TEST_P(SharedOpsTest, MergeParamsCarriesTheTable) {
  constexpr std::size_t kBatch = 32;
  constexpr std::size_t kMaxTasks = 8;
  constexpr std::size_t kAllocMapSize = (kMaxPositionEmbeddings + 63) / 64;

  std::vector<PromptParams> params_prev(kBatch);
  std::vector<PromptParams> params_in(kBatch);
  for (std::size_t i = 0; i < kBatch; ++i) {
    params_prev[i].token = 1;
    params_prev[i].position = 10;
    params_prev[i].top_p = 0.9F;
    params_prev[i].rand = 0.5F;
    params_prev[i].slot = 0;
    params_prev[i].cache_slot = static_cast<std::uint16_t>(i % kMaxTasks);
    params_prev[i].new_prompt = false;

    params_in[i].token = 7;
    params_in[i].position = 100;
    params_in[i].page = -1;
    params_in[i].temperature = 0.6F;
    params_in[i].rand = 0.75F;
    params_in[i].slot = static_cast<std::uint16_t>(i % kBatch);
    params_in[i].cache_slot = static_cast<std::uint16_t>(i % kMaxTasks);
    params_in[i].new_prompt = false;
  }
  params_in[3].new_prompt = true;
  params_in[3].page = 55;

  const MergeParamsLauncher launcher(kMaxPositionEmbeddings);
  const CudaKernels kernels = LoadKernels({launcher.Spec()});

  const TensorView<PromptParams> params_view =
      TensorView<PromptParams>::calloc(stream(), runtime::Shape{kBatch})
          .value();
  const TensorView<PromptParams> prev_view =
      TensorView<PromptParams>::load(stream(), params_prev,
                                     runtime::Shape{kBatch})
          .value();
  const TensorView<PromptParams> in_view =
      TensorView<PromptParams>::load(stream(), params_in,
                                     runtime::Shape{kBatch})
          .value();
  const TensorView<std::uint32_t> alloc_map =
      TensorView<std::uint32_t>::calloc(
          stream(), runtime::Shape{kMaxTasks, kAllocMapSize})
          .value();
  ASSERT_TRUE(stream().Sync().ok());

  ASSERT_TRUE(launcher
                  .Launch(kernels, stream(), params_view, prev_view, in_view,
                          alloc_map, kBatch, false)
                  .ok());
  ASSERT_TRUE(stream().Sync().ok());

  const auto merged = params_view.to_page_locked(stream()).value();
  const auto pages = alloc_map.to_page_locked(stream()).value();
  ASSERT_TRUE(stream().Sync().ok());

  for (std::size_t i = 0; i < kBatch; ++i) {
    const PromptParams& row = merged.data()[i];
    if (params_in[i].new_prompt) {
      EXPECT_EQ(row.token, params_in[i].token);
      EXPECT_EQ(row.position, params_in[i].position);
    } else {
      EXPECT_EQ(row.token, params_prev[params_in[i].slot].token);
      EXPECT_EQ(row.position, params_prev[params_in[i].slot].position + 1);
    }
    EXPECT_EQ(row.rand, params_in[i].rand);
  }
  const std::size_t map_row = params_in[3].cache_slot;
  const std::size_t map_col = params_in[3].position / 64;
  EXPECT_EQ(pages.data()[map_row * kAllocMapSize + map_col], 55);
}

TEST_P(SharedOpsTest, InPlaceContinuationUsesMergedSlotAndPosition) {
  // Permute predecessors across warps in a ragged batch. Only the predecessor
  // carries the cache slot and position for an ordinary continuation.
  constexpr std::size_t kRows = 65;
  const MergeParamsLauncher launcher(128);
  const auto kernels = LoadKernels({launcher.Spec()});
  std::vector<PromptParams> prev(kRows);
  std::vector<PromptParams> incoming(kRows);
  for (std::uint32_t i = 0; i < kRows; ++i) {
    prev[i].token = 100 + i;
    prev[i].position = 63;
    prev[i].cache_slot = static_cast<std::uint16_t>(i);
    incoming[i].slot = static_cast<std::uint16_t>((i + 32) % kRows);
    incoming[i].page = -1;
    incoming[i].token = 200 + i;
  }
  incoming[0].page = 42;
  incoming[1].explicit_host_continuation = true;
  incoming[1].position = 17;
  incoming[1].slot = 65535;
  const auto input =
      TensorView<PromptParams>::load(stream(), incoming, runtime::Shape{kRows})
          .value();
  for (bool const relay : {false, true}) {
    const auto table =
        TensorView<PromptParams>::load(stream(), prev, runtime::Shape{kRows})
            .value();
    const auto map =
        TensorView<std::uint32_t>::calloc(stream(), runtime::Shape{kRows, 2})
            .value();
    ASSERT_TRUE(
        launcher
            .Launch(kernels, stream(), table, table, input, map, kRows, relay)
            .ok());
    const auto merged = table.to_page_locked(stream()).value();
    const auto pages = map.to_page_locked(stream()).value();
    for (std::size_t i = 0; i < kRows; ++i) {
      const auto& row = merged.data()[i];
      EXPECT_EQ(row.position, i == 1 ? 17U : 64U);
      EXPECT_EQ(row.token, relay || i == 1 ? incoming[i].token
                                           : prev[incoming[i].slot].token);
      EXPECT_EQ(pages.data()[2 * i], 0U);
      EXPECT_EQ(pages.data()[2 * i + 1], i == incoming[0].slot ? 42U : 0U);
    }
  }
}

TEST_P(SharedOpsTest, PrefillGatherAndSingleRankNorm) {
  constexpr unsigned rows = 3;
  constexpr unsigned width = 4096;
  constexpr auto merge = "merge_params_prefill<2>";
  constexpr auto gather = "gather_embeddings<bf16,4096,4,true>";
  constexpr auto reg = "rmsnorm_reg<1,4096>";
  constexpr auto peer = "peer_reduce_rmsnorm<1,4096,1>";
  const auto kernels = LoadKernels(
      {{.name = merge}, {.name = gather}, {.name = reg}, {.name = peer}});
  std::vector<PromptParams> input(rows);
  input[0].token = 2;
  input[0].page = 11;
  input[1].token = 2;
  input[1].position = 1;
  input[1].page = -1;
  input[2].token = 3;
  input[2].cache_slot = 1;
  input[2].position = 64;
  input[2].page = 17;
  const auto src =
      TensorView<PromptParams>::load(stream(), input, runtime::Shape{rows})
          .value();
  const auto table =
      TensorView<PromptParams>::calloc(stream(), runtime::Shape{rows}).value();
  const auto map =
      TensorView<std::uint32_t>::calloc(stream(), runtime::Shape{2, 2}).value();
  const auto counts =
      TensorView<std::uint32_t>::calloc(stream(), runtime::Shape{2, 4}).value();
  const auto embedding = RandVec(4UL * width);
  const auto weights = RandVec(width);
  const auto emb =
      TensorView<BFloat16>::load(stream(), embedding, runtime::Shape{4, width})
          .value();
  const auto w =
      TensorView<BFloat16>::load(stream(), weights, runtime::Shape{width})
          .value();
  const auto allocate = [&] {
    return TensorView<BFloat16>::calloc(stream(), runtime::Shape{rows, width})
        .value();
  };
  const auto state = allocate();
  const auto residual = allocate();
  const auto normalized = allocate();
  const auto registered = allocate();
  const std::vector<std::uint64_t> ptrs{state.device_ptr()};
  const auto peers =
      TensorView<std::uint64_t>::load(stream(), ptrs, runtime::Shape{1})
          .value();
  ASSERT_TRUE(cuda::Gpu(kernels.module(), merge, table, src, map, rows, 2U)
                  .BlockX(32)
                  .CallIn(stream())
                  .ok());
  ASSERT_TRUE(cuda::Gpu(kernels.module(), gather, state, emb, table, counts)
                  .GridX(rows)
                  .BlockX(256)
                  .CallIn(stream())
                  .ok());
  ASSERT_TRUE(
      cuda::Gpu(kernels.module(), reg, registered, state, w, kRmsNormEps, width)
          .GridX(rows)
          .BlockX(256)
          .CallIn(stream())
          .ok());
  ASSERT_TRUE(cuda::Gpu(kernels.module(), peer, normalized, residual, peers, w,
                        kRmsNormEps)
                  .GridY(rows)
                  .BlockX(1024)
                  .CallIn(stream())
                  .ok());
  const auto pages = map.to_page_locked(stream()).value();
  const auto freq = counts.to_page_locked(stream()).value();
  EXPECT_EQ(pages.data()[0], 11U);
  EXPECT_EQ(pages.data()[3], 17U);
  EXPECT_EQ(freq.data()[2], 2U);
  EXPECT_EQ(freq.data()[7], 1U);
  const auto reduced = residual.to_page_locked(stream()).value();
  const auto reg_out = registered.to_page_locked(stream()).value();
  const auto peer_out = normalized.to_page_locked(stream()).value();
  for (unsigned i = 0; i < rows; ++i) {
    const auto x = std::span(embedding).subspan(
        std::size_t{input[i].token} * width, width);
    float sum = 0;
    for (unsigned j = 0; j < width; ++j) {
      sum += x[j].ToFloat() * x[j].ToFloat();
    }
    const float rms = std::sqrt(sum / width + kRmsNormEps);
    for (unsigned j = 0; j < width; ++j) {
      const auto idx = i * width + j;
      ASSERT_EQ(reduced.data()[idx].ToBits(), x[j].ToBits());
      const float expected = x[j].ToFloat() * weights[j].ToFloat() / rms;
      const float tol = 0.005F * std::abs(expected) + 0.002F;
      ASSERT_NEAR(reg_out.data()[idx].ToFloat(), expected, tol);
      ASSERT_NEAR(peer_out.data()[idx].ToFloat(), expected, tol);
    }
  }
}

TEST_P(SharedOpsTest, GemvMatchesTheCpuOracle) {
  constexpr std::size_t kRows = 2;
  constexpr std::size_t kN = 256;
  constexpr std::size_t kK = 1024;

  const std::vector<BFloat16> input = RandVec(kRows * kK);
  const std::vector<BFloat16> weight = RandVec(kN * kK);

  const GemvDecodeLauncher launcher;
  const CudaKernels kernels = LoadKernels({launcher.Spec()});

  const TensorView<BFloat16> out =
      TensorView<BFloat16>::calloc(stream(), runtime::Shape{kRows, kN}).value();
  const TensorView<BFloat16> in_view =
      TensorView<BFloat16>::load(stream(), input, runtime::Shape{kRows, kK})
          .value();
  const TensorView<BFloat16> weight_view =
      TensorView<BFloat16>::load(stream(), weight, runtime::Shape{kN, kK})
          .value();
  ASSERT_TRUE(stream().Sync().ok());

  ASSERT_TRUE(
      launcher.Launch(kernels, stream(), out, in_view, weight_view, kRows)
          .ok());
  ASSERT_TRUE(stream().Sync().ok());

  const auto result = out.to_page_locked(stream()).value();
  ASSERT_TRUE(stream().Sync().ok());

  for (std::size_t row = 0; row < kRows; ++row) {
    for (std::size_t o = 0; o < kN; ++o) {
      float acc = 0.0F;
      for (std::size_t t = 0; t < kK; ++t) {
        acc += input[row * kK + t].ToFloat() * weight[o * kK + t].ToFloat();
      }
      const float got = result.data()[row * kN + o].ToFloat();
      EXPECT_NEAR(got, acc, std::abs(acc) * 0.01F + 0.01F)
          << "row " << row << " output " << o;
    }
  }
}

}  // namespace
}  // namespace openinfer::kernels
