#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <string_view>
#include <vector>

#include "absl/status/statusor.h"
#include "openinfer/base/bfloat16.h"
#include "openinfer/kernels/jit/kernel_compiler.h"
#include "openinfer/runtime/cuda_context.h"
#include "openinfer/runtime/cuda_kernels.h"
#include "openinfer/runtime/kernel_launchers/gemv.h"
#include "openinfer/runtime/kernel_launchers/rmsnorm.h"
#include "unit/cuda/test_support.h"

namespace openinfer::runtime {
namespace {

using base::BFloat16;
using openinfer::kernels::GemvDecodeLauncher;
using openinfer::kernels::KernelSpec;
using openinfer::kernels::RMSNormLauncher;

std::vector<BFloat16> RandVec(std::size_t size) {
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> distribution(-1.0F, 1.0F);
  std::vector<BFloat16> values(size);
  for (BFloat16& value : values) {
    value = BFloat16::FromFloat(distribution(rng));
  }
  return values;
}

class MatmulTest : public ::testing::TestWithParam<const char*> {
 protected:
  void SetUp() override {
    OPENINFER_REQUIRE_GPU();
    if (std::string_view(GetParam()) == "sm90a" &&
        cuda::testing::DeviceNvrtcArch() != cuda::NvrtcArch::kSm90a) {
      GTEST_SKIP() << "requires Hopper";
    }
    core_ = CudaContextCore::New(0).value();
    stream_ = &core_.main_stream();

    // The GEMV + rmsnorm kernel set for the dispatch.
    const GemvDecodeLauncher gemv;
    const RMSNormLauncher rmsnorm(64, 1e-5F);
    kernels_.emplace(
        CudaKernels::Load(
            openinfer::kernels::jit::KernelCompiler::Create(
                GetParam(),
                std::vector<KernelSpec>{gemv.Spec(), rmsnorm.Spec()})
                .value(),
            core_.device())
            .value());
  }

  CudaContextCore core_;
  const cuda::Stream* stream_ = nullptr;
  std::optional<CudaKernels> kernels_;
};

INSTANTIATE_TEST_SUITE_P(Families, MatmulTest,
                         ::testing::Values("sm80", "sm90a"),
                         [](const auto& test_case) { return test_case.param; });

TEST_P(MatmulTest, SmallBatchTakesTheGemvPath) {
  if (!kernels_) {
    FAIL() << "kernel setup failed";
  }
  // batch <= 2, n <= 3072, k % 8 == 0, contiguous operands: the GEMV
  // kernel covers the product.
  constexpr std::size_t kBatch = 2;
  constexpr std::size_t kN = 128;
  constexpr std::size_t kK = 512;

  const std::vector<BFloat16> a = RandVec(kBatch * kK);
  const std::vector<BFloat16> b = RandVec(kN * kK);

  const TensorView<BFloat16> r =
      TensorView<BFloat16>::calloc(*stream_, Shape{kBatch, kN}).value();
  const TensorView<BFloat16> a_view =
      TensorView<BFloat16>::load(*stream_, a, Shape{kBatch, kK}).value();
  const TensorView<BFloat16> b_view =
      TensorView<BFloat16>::load(*stream_, b, Shape{kN, kK}).value();
  ASSERT_TRUE(stream_->Sync().ok());

  ASSERT_TRUE(
      kernels_->Matmul<BFloat16>(r, a_view, b_view, kBatch, *stream_).ok());
  ASSERT_TRUE(stream_->Sync().ok());

  const auto result = r.to_page_locked(*stream_).value();
  for (std::size_t row = 0; row < kBatch; ++row) {
    for (std::size_t o = 0; o < kN; ++o) {
      float acc = 0.0F;
      for (std::size_t t = 0; t < kK; ++t) {
        acc += a[row * kK + t].ToFloat() * b[o * kK + t].ToFloat();
      }
      EXPECT_NEAR(result.data()[row * kN + o].ToFloat(), acc,
                  std::abs(acc) * 0.01F + 0.01F)
          << "row " << row << " output " << o;
    }
  }
}

TEST_P(MatmulTest, LargeBatchTakesTheCublasltPath) {
  if (!kernels_) {
    FAIL() << "kernel setup failed";
  }
  constexpr std::size_t kBatch = 64;
  constexpr std::size_t kN = 128;
  constexpr std::size_t kK = 512;

  const std::vector<BFloat16> a = RandVec(kBatch * kK);
  const std::vector<BFloat16> b = RandVec(kN * kK);

  const TensorView<BFloat16> r =
      TensorView<BFloat16>::calloc(*stream_, Shape{kBatch, kN}).value();
  const TensorView<BFloat16> a_view =
      TensorView<BFloat16>::load(*stream_, a, Shape{kBatch, kK}).value();
  const TensorView<BFloat16> b_view =
      TensorView<BFloat16>::load(*stream_, b, Shape{kN, kK}).value();
  ASSERT_TRUE(stream_->Sync().ok());

  ASSERT_TRUE(
      kernels_->Matmul<BFloat16>(r, a_view, b_view, kBatch, *stream_).ok());
  ASSERT_TRUE(stream_->Sync().ok());

  const auto result = r.to_page_locked(*stream_).value();
  for (std::size_t row = 0; row < kBatch; ++row) {
    for (std::size_t o = 0; o < kN; ++o) {
      float acc = 0.0F;
      for (std::size_t t = 0; t < kK; ++t) {
        acc += a[row * kK + t].ToFloat() * b[o * kK + t].ToFloat();
      }
      EXPECT_NEAR(result.data()[row * kN + o].ToFloat(), acc,
                  std::abs(acc) * 0.02F + 0.05F)
          << "row " << row << " output " << o;
    }
  }
}

TEST_P(MatmulTest, AccumulateAddsIntoTheResult) {
  if (!kernels_) {
    FAIL() << "kernel setup failed";
  }
  constexpr std::size_t kBatch = 64;
  constexpr std::size_t kN = 128;
  constexpr std::size_t kK = 512;

  const std::vector<BFloat16> a = RandVec(kBatch * kK);
  const std::vector<BFloat16> b = RandVec(kN * kK);
  std::vector<BFloat16> initial(kBatch * kN);
  for (std::size_t i = 0; i < initial.size(); ++i) {
    initial[i] = BFloat16::FromFloat(0.5F);
  }

  const TensorView<BFloat16> r =
      TensorView<BFloat16>::load(*stream_, initial, Shape{kBatch, kN}).value();
  const TensorView<BFloat16> a_view =
      TensorView<BFloat16>::load(*stream_, a, Shape{kBatch, kK}).value();
  const TensorView<BFloat16> b_view =
      TensorView<BFloat16>::load(*stream_, b, Shape{kN, kK}).value();
  ASSERT_TRUE(stream_->Sync().ok());

  ASSERT_TRUE(
      kernels_
          ->Matmul<BFloat16>(r, a_view, b_view, kBatch, *stream_, /*add=*/true)
          .ok());
  ASSERT_TRUE(stream_->Sync().ok());

  const auto result = r.to_page_locked(*stream_).value();
  for (std::size_t row = 0; row < kBatch; ++row) {
    for (std::size_t o = 0; o < kN; ++o) {
      float acc = 0.5F;
      for (std::size_t t = 0; t < kK; ++t) {
        acc += a[row * kK + t].ToFloat() * b[o * kK + t].ToFloat();
      }
      EXPECT_NEAR(result.data()[row * kN + o].ToFloat(), acc,
                  std::abs(acc) * 0.02F + 0.05F)
          << "row " << row << " output " << o;
    }
  }
}

}  // namespace
}  // namespace openinfer::runtime
