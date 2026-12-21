#ifndef OPENINFER_CUDA_INTERNAL_CUBLAS_RAW_H_
#define OPENINFER_CUDA_INTERNAL_CUBLAS_RAW_H_

#include <cublasLt.h>
#include <cuda.h>

#include <array>
#include <cstddef>
#include <optional>

#include "absl/status/status.h"
#include "absl/status/statusor.h"

namespace openinfer::cuda::internal {

/// \brief The matmul geometry of one call, with runtime dtypes.
struct MatmulArgs {
  cublasLtHandle_t handle;
  CUdeviceptr res;
  float alpha;
  CUdeviceptr a;
  CUdeviceptr b;
  std::size_t m;
  std::size_t n;
  std::size_t k;
  std::optional<std::size_t> a_ld;
  std::optional<std::size_t> b_ld;
  std::optional<std::size_t> c_ld;
  bool accumulate;
  // (count, stride per matrix in elements) for a, b and c; nullopt is a
  // plain single GEMM.
  std::optional<std::array<std::size_t, 4>> batch;
  cudaDataType_t w_dtype;
  cudaDataType_t t_dtype;
};

/// \brief Runs one matmul described by `args` on `stream`.
absl::Status MatmulRaw(const MatmulArgs& args, const cublasLtMatmulAlgo_t* algo,
                       CUstream stream);

/// \brief Returns the best deterministic heuristic algorithm for `args`.
absl::StatusOr<std::optional<cublasLtMatmulAlgo_t>> MatmulHeuristicRaw(
    const MatmulArgs& args);

/// \brief The transposition geometry of one call.
struct TransposeArgs {
  cublasLtHandle_t handle;
  CUdeviceptr res;
  CUdeviceptr mat;
  std::size_t m;
  std::size_t k;
  std::size_t ld;
  cudaDataType_t dtype;
};

/// \brief Runs one transposition described by `args` on `stream`.
absl::Status TransposeRaw(const TransposeArgs& args, CUstream stream);

}  // namespace openinfer::cuda::internal

#endif  // OPENINFER_CUDA_INTERNAL_CUBLAS_RAW_H_
