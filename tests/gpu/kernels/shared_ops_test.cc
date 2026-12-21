#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "absl/status/statusor.h"
#include "openinfer/base/bfloat16.h"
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

class SharedOpsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    OPENINFER_REQUIRE_GPU();
    core_ = CudaContextCore::New(0).value();
    stream_ = &core_.main_stream();
  }

  [[nodiscard]] CudaKernels LoadKernels(
      std::initializer_list<KernelSpec> specs) const {
    return CudaKernels::Load(jit::KernelCompiler::Create(
                                 "sm80", std::vector<KernelSpec>(specs))
                                 .value(),
                             core_.device())
        .value();
  }

  CudaContextCore core_;
  const cuda::Stream* stream_ = nullptr;
};

TEST_F(SharedOpsTest, RmsnormMatchesTheCpuOracle) {
  constexpr std::size_t kBatch = 64;

  const std::vector<BFloat16> hidden_state = RandVec(kHiddenSize * kBatch);
  const std::vector<BFloat16> weights = RandVec(kHiddenSize);

  const RMSNormLauncher launcher(kHiddenSize, kRmsNormEps);
  const CudaKernels kernels = LoadKernels({launcher.Spec()});

  const TensorView<BFloat16> state =
      TensorView<BFloat16>::load(*stream_, hidden_state,
                                 runtime::Shape{kBatch, kHiddenSize})
          .value();
  const TensorView<BFloat16> temp_hs =
      TensorView<BFloat16>::calloc(*stream_,
                                   runtime::Shape{kBatch, kHiddenSize})
          .value();
  const TensorView<BFloat16> weight_view =
      TensorView<BFloat16>::load(*stream_, weights, runtime::Shape{kHiddenSize})
          .value();
  ASSERT_TRUE(stream_->Sync().ok());

  ASSERT_TRUE(
      launcher.Launch(kernels, *stream_, temp_hs, state, weight_view, kBatch)
          .ok());

  const auto result = temp_hs.to_page_locked(*stream_).value();
  ASSERT_TRUE(stream_->Sync().ok());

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

TEST_F(SharedOpsTest, SiluMatchesTheCpuOracle) {
  constexpr std::size_t kBatch = 64;

  const std::vector<BFloat16> gate = RandVec(kIntermediateSize * kBatch);
  const std::vector<BFloat16> up = RandVec(kIntermediateSize * kBatch);

  const SiluLauncher launcher(kIntermediateSize);
  const CudaKernels kernels = LoadKernels({launcher.Spec()});

  const TensorView<BFloat16> gate_view =
      TensorView<BFloat16>::load(*stream_, gate,
                                 runtime::Shape{kBatch, kIntermediateSize})
          .value();
  const TensorView<BFloat16> up_view =
      TensorView<BFloat16>::load(*stream_, up,
                                 runtime::Shape{kBatch, kIntermediateSize})
          .value();
  ASSERT_TRUE(stream_->Sync().ok());

  ASSERT_TRUE(
      launcher.Launch(kernels, *stream_, gate_view, up_view, kBatch).ok());

  const auto result = gate_view.to_page_locked(*stream_).value();
  ASSERT_TRUE(stream_->Sync().ok());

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

TEST_F(SharedOpsTest, RopeRotatesLikeTheCpuOracle) {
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
      TensorView<BFloat16>::load(*stream_, state,
                                 runtime::Shape{kBatch, kHiddenSize})
          .value();
  const TensorView<float> freq_view =
      TensorView<float>::load(*stream_, freq, runtime::Shape{kHeadDim / 2})
          .value();
  const TensorView<PromptParams> params_view =
      TensorView<PromptParams>::load(*stream_, params, runtime::Shape{kBatch})
          .value();
  ASSERT_TRUE(stream_->Sync().ok());

  ASSERT_TRUE(
      launcher
          .Launch(kernels, *stream_, state_view, freq_view, params_view, kBatch)
          .ok());

  const auto result = state_view.to_page_locked(*stream_).value();
  ASSERT_TRUE(stream_->Sync().ok());

  // The CPU oracle: per head, per pair, the complex rotation.
  std::vector<BFloat16> expected = state;
  for (std::size_t row = 0; row < kBatch; ++row) {
    const float position = static_cast<float>(params[row].position);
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

TEST_F(SharedOpsTest, MergeParamsCarriesTheTable) {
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
      TensorView<PromptParams>::calloc(*stream_, runtime::Shape{kBatch})
          .value();
  const TensorView<PromptParams> prev_view =
      TensorView<PromptParams>::load(*stream_, params_prev,
                                     runtime::Shape{kBatch})
          .value();
  const TensorView<PromptParams> in_view =
      TensorView<PromptParams>::load(*stream_, params_in,
                                     runtime::Shape{kBatch})
          .value();
  const TensorView<std::uint32_t> alloc_map =
      TensorView<std::uint32_t>::calloc(
          *stream_, runtime::Shape{kMaxTasks, kAllocMapSize})
          .value();
  ASSERT_TRUE(stream_->Sync().ok());

  ASSERT_TRUE(launcher
                  .Launch(kernels, *stream_, params_view, prev_view, in_view,
                          alloc_map, kBatch, false)
                  .ok());
  ASSERT_TRUE(stream_->Sync().ok());

  const auto merged = params_view.to_page_locked(*stream_).value();
  const auto pages = alloc_map.to_page_locked(*stream_).value();
  ASSERT_TRUE(stream_->Sync().ok());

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

TEST_F(SharedOpsTest, GemvMatchesTheCpuOracle) {
  constexpr std::size_t kRows = 2;
  constexpr std::size_t kN = 256;
  constexpr std::size_t kK = 1024;

  const std::vector<BFloat16> input = RandVec(kRows * kK);
  const std::vector<BFloat16> weight = RandVec(kN * kK);

  const GemvDecodeLauncher launcher;
  const CudaKernels kernels = LoadKernels({launcher.Spec()});

  const TensorView<BFloat16> out =
      TensorView<BFloat16>::calloc(*stream_, runtime::Shape{kRows, kN}).value();
  const TensorView<BFloat16> in_view =
      TensorView<BFloat16>::load(*stream_, input, runtime::Shape{kRows, kK})
          .value();
  const TensorView<BFloat16> weight_view =
      TensorView<BFloat16>::load(*stream_, weight, runtime::Shape{kN, kK})
          .value();
  ASSERT_TRUE(stream_->Sync().ok());

  ASSERT_TRUE(
      launcher.Launch(kernels, *stream_, out, in_view, weight_view, kRows)
          .ok());
  ASSERT_TRUE(stream_->Sync().ok());

  const auto result = out.to_page_locked(*stream_).value();
  ASSERT_TRUE(stream_->Sync().ok());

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
