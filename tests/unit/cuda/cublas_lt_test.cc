#include "openinfer/cuda/cublas_lt.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "openinfer/base/bfloat16.h"
#include "openinfer/cuda/device.h"
#include "openinfer/cuda/host_alloc.h"
#include "openinfer/cuda/memory.h"
#include "openinfer/cuda/stream.h"
#include "test_support.h"

namespace openinfer::cuda {
namespace {

TEST(CublasLtTest, FloatMatmulMatchesTheCpuReference) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  constexpr std::size_t kM = 16;
  constexpr std::size_t kN = 12;
  constexpr std::size_t kK = 8;

  // a: m x k row major; b: k x n column major (so b[i + j * k]).
  std::vector<float> a(kM * kK);
  std::vector<float> b(kK * kN);
  for (std::size_t i = 0; i < a.size(); ++i) {
    a[i] = static_cast<float>(i % 7) - 3.0F;
  }
  for (std::size_t i = 0; i < b.size(); ++i) {
    b[i] = static_cast<float>(i % 5) - 2.0F;
  }

  std::vector<float> expected(kM * kN, 0.0F);
  for (std::size_t row = 0; row < kM; ++row) {
    for (std::size_t col = 0; col < kN; ++col) {
      float sum = 0.0F;
      for (std::size_t inner = 0; inner < kK; ++inner) {
        sum += a[row * kK + inner] * b[inner + col * kK];
      }
      expected[row * kN + col] = sum;
    }
  }

  const absl::StatusOr<DevBox<float>> a_box = stream->AllocFromSlice<float>(a);
  ASSERT_TRUE(a_box.ok()) << a_box.status();
  const absl::StatusOr<DevBox<float>> b_box = stream->AllocFromSlice<float>(b);
  ASSERT_TRUE(b_box.ok()) << b_box.status();
  const absl::StatusOr<DevBox<float>> c_box = stream->Calloc<float>(kM * kN);
  ASSERT_TRUE(c_box.ok()) << c_box.status();
  ASSERT_TRUE(stream->Sync().ok());

  const absl::StatusOr<CublasLt> cublas = CublasLt::Create();
  ASSERT_TRUE(cublas.ok()) << cublas.status();

  ASSERT_TRUE((cublas
                   ->Matmul<float, float>(
                       c_box->device_ptr(), 1.0F, a_box->device_ptr(),
                       b_box->device_ptr(), kM, kN, kK, std::nullopt,
                       std::nullopt, std::nullopt, false)
                   .CallIn(*stream))
                  .ok());
  ASSERT_TRUE(stream->Sync().ok());

  const absl::StatusOr<PageLockedBuffer<float>> result =
      c_box->ToPageLocked(*stream);
  ASSERT_TRUE(result.ok()) << result.status();
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(result->data()[i], expected[i], 1e-3F);
  }
}

TEST(CublasLtTest, BFloat16MatmulWithHeuristicAlgo) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  constexpr std::size_t kM = 32;
  constexpr std::size_t kN = 16;
  constexpr std::size_t kK = 16;

  std::vector<base::BFloat16> a(kM * kK);
  std::vector<base::BFloat16> b(kK * kN);
  for (std::size_t i = 0; i < a.size(); ++i) {
    a[i] = base::BFloat16::FromFloat(static_cast<float>(i % 3) - 1.0F);
  }
  for (std::size_t i = 0; i < b.size(); ++i) {
    b[i] = base::BFloat16::FromFloat(static_cast<float>(i % 2));
  }

  const absl::StatusOr<DevBox<base::BFloat16>> a_box =
      stream->AllocFromSlice<base::BFloat16>(a);
  ASSERT_TRUE(a_box.ok()) << a_box.status();
  const absl::StatusOr<DevBox<base::BFloat16>> b_box =
      stream->AllocFromSlice<base::BFloat16>(b);
  ASSERT_TRUE(b_box.ok()) << b_box.status();
  const absl::StatusOr<DevBox<base::BFloat16>> c_box =
      stream->Calloc<base::BFloat16>(kM * kN);
  ASSERT_TRUE(c_box.ok()) << c_box.status();
  ASSERT_TRUE(stream->Sync().ok());

  const absl::StatusOr<CublasLt> cublas = CublasLt::Create();
  ASSERT_TRUE(cublas.ok()) << cublas.status();

  CublasLtMatmul<base::BFloat16, base::BFloat16> matmul =
      cublas->Matmul<base::BFloat16, base::BFloat16>(
          c_box->device_ptr(), 1.0F, a_box->device_ptr(), b_box->device_ptr(),
          kM, kN, kK, std::nullopt, std::nullopt, std::nullopt, false);
  const absl::StatusOr<std::optional<CublasLtAlgo>> algo = matmul.Heuristic();
  ASSERT_TRUE(algo.ok()) << algo.status();

  // With or without a heuristic algorithm the call must succeed and give
  // the same (deterministic) result.
  std::vector<base::BFloat16> first;
  {
    ASSERT_TRUE(std::move(matmul).CallIn(*stream, *algo).ok());
    ASSERT_TRUE(stream->Sync().ok());
    const absl::StatusOr<PageLockedBuffer<base::BFloat16>> result =
        c_box->ToPageLocked(*stream);
    ASSERT_TRUE(result.ok()) << result.status();
    first.assign(result->data().begin(), result->data().end());
  }

  ASSERT_TRUE(
      stream->Memzero(c_box->device_ptr(), kM * kN * sizeof(base::BFloat16))
          .ok());
  ASSERT_TRUE(stream->Sync().ok());
  ASSERT_TRUE((cublas
                   ->Matmul<base::BFloat16, base::BFloat16>(
                       c_box->device_ptr(), 1.0F, a_box->device_ptr(),
                       b_box->device_ptr(), kM, kN, kK, std::nullopt,
                       std::nullopt, std::nullopt, false)
                   .CallIn(*stream, std::nullopt))
                  .ok());
  ASSERT_TRUE(stream->Sync().ok());
  const absl::StatusOr<PageLockedBuffer<base::BFloat16>> second =
      c_box->ToPageLocked(*stream);
  ASSERT_TRUE(second.ok()) << second.status();
  EXPECT_EQ(
      std::vector<base::BFloat16>(second->data().begin(), second->data().end()),
      first);
}

TEST(CublasLtTest, BatchedMatmulComputesEveryBatchEntry) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  constexpr std::size_t kBatch = 3;
  constexpr std::size_t kM = 4;
  constexpr std::size_t kN = 4;
  constexpr std::size_t kK = 4;

  // Batch b of a is all (b + 1); batch b of b is all (b + 2); the
  // expected product of batch b is 4 * (b + 1) * (b + 2) per element.
  std::vector<float> a(kBatch * kM * kK);
  std::vector<float> b(kBatch * kK * kN);
  for (std::size_t batch = 0; batch < kBatch; ++batch) {
    for (std::size_t i = 0; i < kM * kK; ++i) {
      a[batch * kM * kK + i] = static_cast<float>(batch + 1);
    }
    for (std::size_t i = 0; i < kK * kN; ++i) {
      b[batch * kK * kN + i] = static_cast<float>(batch + 2);
    }
  }

  const absl::StatusOr<DevBox<float>> a_box = stream->AllocFromSlice<float>(a);
  ASSERT_TRUE(a_box.ok()) << a_box.status();
  const absl::StatusOr<DevBox<float>> b_box = stream->AllocFromSlice<float>(b);
  ASSERT_TRUE(b_box.ok()) << b_box.status();
  const absl::StatusOr<DevBox<float>> c_box =
      stream->Calloc<float>(kBatch * kM * kN);
  ASSERT_TRUE(c_box.ok()) << c_box.status();
  ASSERT_TRUE(stream->Sync().ok());

  const absl::StatusOr<CublasLt> cublas = CublasLt::Create();
  ASSERT_TRUE(cublas.ok()) << cublas.status();

  ASSERT_TRUE(
      (cublas
           ->MatmulBatched<float, float>(
               c_box->device_ptr(), 1.0F, a_box->device_ptr(),
               b_box->device_ptr(), kM, kN, kK, std::nullopt, std::nullopt,
               std::nullopt, kBatch, kM * kK, kK * kN, kM * kN)
           .CallIn(*stream))
          .ok());
  ASSERT_TRUE(stream->Sync().ok());

  const absl::StatusOr<PageLockedBuffer<float>> result =
      c_box->ToPageLocked(*stream);
  ASSERT_TRUE(result.ok()) << result.status();
  for (std::size_t batch = 0; batch < kBatch; ++batch) {
    const float expected =
        4.0F * static_cast<float>(batch + 1) * static_cast<float>(batch + 2);
    for (std::size_t i = 0; i < kM * kN; ++i) {
      EXPECT_EQ(result->data()[batch * kM * kN + i], expected);
    }
  }
}

TEST(CublasLtTest, TransposeFlipsRowsAndColumns) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  constexpr std::size_t kRows = 3;
  constexpr std::size_t kCols = 5;

  std::vector<float> mat(kRows * kCols);
  for (std::size_t i = 0; i < mat.size(); ++i) {
    mat[i] = static_cast<float>(i);
  }

  const absl::StatusOr<DevBox<float>> mat_box =
      stream->AllocFromSlice<float>(mat);
  ASSERT_TRUE(mat_box.ok()) << mat_box.status();
  const absl::StatusOr<DevBox<float>> res_box =
      stream->Calloc<float>(kRows * kCols);
  ASSERT_TRUE(res_box.ok()) << res_box.status();
  ASSERT_TRUE(stream->Sync().ok());

  const absl::StatusOr<CublasLt> cublas = CublasLt::Create();
  ASSERT_TRUE(cublas.ok()) << cublas.status();

  ASSERT_TRUE(
      (cublas
           ->Transpose<float>(res_box->device_ptr(), mat_box->device_ptr(),
                              kRows, kCols, kCols)
           .CallIn(*stream))
          .ok());
  ASSERT_TRUE(stream->Sync().ok());

  const absl::StatusOr<PageLockedBuffer<float>> result =
      res_box->ToPageLocked(*stream);
  ASSERT_TRUE(result.ok()) << result.status();
  // The result is kCols x kRows row-major: res[col * kRows + row].
  for (std::size_t row = 0; row < kRows; ++row) {
    for (std::size_t col = 0; col < kCols; ++col) {
      EXPECT_EQ(result->data()[col * kRows + row], mat[row * kCols + col]);
    }
  }
}

}  // namespace
}  // namespace openinfer::cuda
