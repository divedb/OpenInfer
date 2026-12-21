#ifndef OPENINFER_CUDA_CUBLAS_LT_H_
#define OPENINFER_CUDA_CUBLAS_LT_H_

#include <cublasLt.h>
#include <cuda.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/base/bfloat16.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/internal/cublas_raw.h"
#include "openinfer/cuda/stream.h"

namespace openinfer::cuda {

class CublasLt;
template <typename T, typename W>
class CublasLtMatmul;
template <typename T>
class CublasLtTranspose;

/// \brief Returns the `cudaDataType_t` for `T`.
///
/// Supported element types: `std::uint8_t`, `std::uint32_t`, `float` and
/// `openinfer::base::BFloat16`.
template <typename T>
[[nodiscard]] cudaDataType_t CublasTypeFor();

template <>
[[nodiscard]] inline cudaDataType_t CublasTypeFor<std::uint8_t>() {
  return CUDA_R_8U;
}

template <>
[[nodiscard]] inline cudaDataType_t CublasTypeFor<std::uint32_t>() {
  return CUDA_R_32U;
}

template <>
[[nodiscard]] inline cudaDataType_t CublasTypeFor<float>() {
  return CUDA_R_32F;
}

template <>
[[nodiscard]] inline cudaDataType_t CublasTypeFor<base::BFloat16>() {
  return CUDA_R_16BF;
}

/// \brief A cuBLASLt matmul algorithm selected by a heuristic.
struct CublasLtAlgo {
  /// \brief The opaque algorithm descriptor.
  cublasLtMatmulAlgo_t algo = {};
};

/// \brief A cuBLASLt context.
///
/// The handle is safe to use from any thread that owns its stream's
/// ordering; it keeps no state between calls.
class CublasLt {
 public:
  /// \brief Creates the handle.
  ///
  /// \return The handle, or `Internal` when creation fails.
  [[nodiscard]] static absl::StatusOr<CublasLt> Create();

  CublasLt(const CublasLt&) = delete;
  CublasLt& operator=(const CublasLt&) = delete;

  /// \brief Takes over the handle; `other` is left empty.
  CublasLt(CublasLt&& other) noexcept;
  CublasLt& operator=(CublasLt&& other) noexcept;
  ~CublasLt();

  /// \brief Starts a single-precision matmul.
  ///
  /// Computes `res (+)= alpha * (a x b)` where `a` is an `m x k` row-major
  /// matrix, `b` is a `k x n` column-major matrix and `res` is an `m x n`
  /// row-major matrix; `T` is the result dtype, `W` the operand dtype.
  ///
  /// \param res        Device pointer of the result.
  /// \param alpha      Scale for the product.
  /// \param a          Device pointer of the left operand.
  /// \param b          Device pointer of the right operand.
  /// \param m          Rows of `a` and `res`.
  /// \param n          Columns of `b` and `res`.
  /// \param k          Columns of `a`, rows of `b`.
  /// \param a_ld       Row stride of `a` in elements; defaults to `k`.
  /// \param b_ld       Column stride of `b` in elements; defaults to `k`.
  /// \param c_ld       Row stride of `res` in elements; defaults to `n`.
  /// \param accumulate Add to `res` instead of overwriting it.
  ///
  /// \return The pending matmul; call `CallIn` or `Heuristic` on it.
  template <typename T, typename W>
  [[nodiscard]] CublasLtMatmul<T, W> Matmul(
      CUdeviceptr res, float alpha, CUdeviceptr a, CUdeviceptr b, std::size_t m,
      std::size_t n, std::size_t k, std::optional<std::size_t> a_ld,
      std::optional<std::size_t> b_ld, std::optional<std::size_t> c_ld,
      bool accumulate) const;

  /// \brief Starts a strided-batched matmul.
  ///
  /// `batch` independent `m x k @ k x n` products whose `a`, `b` and `res`
  /// base pointers advance by `stride_a`, `stride_b` and `stride_c`
  /// elements per batch entry. The result is always overwritten.
  template <typename T, typename W>
  [[nodiscard]] CublasLtMatmul<T, W> MatmulBatched(
      CUdeviceptr res, float alpha, CUdeviceptr a, CUdeviceptr b, std::size_t m,
      std::size_t n, std::size_t k, std::optional<std::size_t> a_ld,
      std::optional<std::size_t> b_ld, std::optional<std::size_t> c_ld,
      std::size_t batch, std::size_t stride_a, std::size_t stride_b,
      std::size_t stride_c) const;

  /// \brief Starts a matrix transposition.
  ///
  /// \param res Device pointer of the result (`k x m` when `mat` is
  ///            `m x k`).
  /// \param mat Device pointer of the source, row-major with leading
  ///            dimension `ld`.
  /// \param m   Rows of `mat`.
  /// \param k   Columns of `mat`.
  /// \param ld  Leading dimension of `mat` in elements.
  template <typename T>
  [[nodiscard]] CublasLtTranspose<T> Transpose(CUdeviceptr res, CUdeviceptr mat,
                                               std::size_t m, std::size_t k,
                                               std::size_t ld) const;

  /// \brief Returns the raw handle.
  [[nodiscard]] cublasLtHandle_t handle() const { return handle_; }

 private:
  explicit CublasLt(cublasLtHandle_t handle) : handle_(handle) {}

  void Destroy();

  cublasLtHandle_t handle_ = nullptr;
};

/// \brief A pending cuBLASLt matmul.
///
/// The buffers must stay valid until the operation completes on its
/// stream.
template <typename T, typename W>
class CublasLtMatmul {
 public:
  /// \brief Runs the matmul on `stream`.
  ///
  /// \param stream The stream to run on.
  /// \param algo   A heuristic algorithm from `Heuristic`, or none to let
  ///               the library choose.
  ///
  /// \return `Internal` when the library rejects the call.
  [[nodiscard]] absl::Status CallIn(
      const Stream& stream,
      const std::optional<CublasLtAlgo>& algo = std::nullopt) && {
    internal::MatmulArgs args{cublaslt_->handle(),
                              res_,
                              alpha_,
                              a_,
                              b_,
                              m_,
                              n_,
                              k_,
                              a_ld_,
                              b_ld_,
                              c_ld_,
                              accumulate_,
                              batch_,
                              CublasTypeFor<W>(),
                              CublasTypeFor<T>()};
    return internal::MatmulRaw(args, algo.has_value() ? &algo->algo : nullptr,
                               stream.handle());
  }

  /// \brief Returns the best deterministic algorithm for this matmul.
  ///
  /// Deterministic: the heuristic rejects algorithms that split the
  /// reduction, so repeated runs give bit-identical results.
  ///
  /// \return The algorithm, `nullopt` when no algorithm matches the
  ///         preference, or `Internal` on a library failure.
  [[nodiscard]] absl::StatusOr<std::optional<CublasLtAlgo>> Heuristic() const {
    internal::MatmulArgs args{cublaslt_->handle(),
                              res_,
                              alpha_,
                              a_,
                              b_,
                              m_,
                              n_,
                              k_,
                              a_ld_,
                              b_ld_,
                              c_ld_,
                              accumulate_,
                              batch_,
                              CublasTypeFor<W>(),
                              CublasTypeFor<T>()};
    OPENINFER_ASSIGN_OR_RETURN(std::optional<cublasLtMatmulAlgo_t> algo,
                               internal::MatmulHeuristicRaw(args));
    if (!algo.has_value()) {
      return std::optional<CublasLtAlgo>(std::nullopt);
    }
    CublasLtAlgo result;
    result.algo = *algo;
    return std::optional<CublasLtAlgo>(result);
  }

 private:
  friend class CublasLt;

  CublasLtMatmul(const CublasLt* cublaslt, CUdeviceptr res, float alpha,
                 CUdeviceptr a, CUdeviceptr b, std::size_t m, std::size_t n,
                 std::size_t k, std::optional<std::size_t> a_ld,
                 std::optional<std::size_t> b_ld,
                 std::optional<std::size_t> c_ld, bool accumulate,
                 std::optional<std::array<std::size_t, 4>> batch)
      : cublaslt_(cublaslt),
        res_(res),
        alpha_(alpha),
        a_(a),
        b_(b),
        m_(m),
        n_(n),
        k_(k),
        a_ld_(a_ld),
        b_ld_(b_ld),
        c_ld_(c_ld),
        accumulate_(accumulate),
        batch_(batch) {}

  const CublasLt* cublaslt_;
  CUdeviceptr res_;
  float alpha_;
  CUdeviceptr a_;
  CUdeviceptr b_;
  std::size_t m_;
  std::size_t n_;
  std::size_t k_;
  std::optional<std::size_t> a_ld_;
  std::optional<std::size_t> b_ld_;
  std::optional<std::size_t> c_ld_;
  bool accumulate_;
  std::optional<std::array<std::size_t, 4>> batch_;
};

/// \brief A pending cuBLASLt transposition.
template <typename T>
class CublasLtTranspose {
 public:
  /// \brief Runs the transposition on `stream`.
  [[nodiscard]] absl::Status CallIn(const Stream& stream) && {
    internal::TransposeArgs args{cublaslt_->handle(), res_, mat_, m_, k_, ld_,
                                 CublasTypeFor<T>()};
    return internal::TransposeRaw(args, stream.handle());
  }

 private:
  friend class CublasLt;

  CublasLtTranspose(const CublasLt* cublaslt, CUdeviceptr res, CUdeviceptr mat,
                    std::size_t m, std::size_t k, std::size_t ld)
      : cublaslt_(cublaslt), res_(res), mat_(mat), m_(m), k_(k), ld_(ld) {}

  const CublasLt* cublaslt_;
  CUdeviceptr res_;
  CUdeviceptr mat_;
  std::size_t m_;
  std::size_t k_;
  std::size_t ld_;
};

template <typename T, typename W>
CublasLtMatmul<T, W> CublasLt::Matmul(
    CUdeviceptr res, float alpha, CUdeviceptr a, CUdeviceptr b, std::size_t m,
    std::size_t n, std::size_t k, std::optional<std::size_t> a_ld,
    std::optional<std::size_t> b_ld, std::optional<std::size_t> c_ld,
    bool accumulate) const {
  return CublasLtMatmul<T, W>(this, res, alpha, a, b, m, n, k, a_ld, b_ld, c_ld,
                              accumulate, std::nullopt);
}

template <typename T, typename W>
CublasLtMatmul<T, W> CublasLt::MatmulBatched(
    CUdeviceptr res, float alpha, CUdeviceptr a, CUdeviceptr b, std::size_t m,
    std::size_t n, std::size_t k, std::optional<std::size_t> a_ld,
    std::optional<std::size_t> b_ld, std::optional<std::size_t> c_ld,
    std::size_t batch, std::size_t stride_a, std::size_t stride_b,
    std::size_t stride_c) const {
  return CublasLtMatmul<T, W>(
      this, res, alpha, a, b, m, n, k, a_ld, b_ld, c_ld, false,
      std::optional<std::array<std::size_t, 4>>(
          std::array<std::size_t, 4>{batch, stride_a, stride_b, stride_c}));
}

template <typename T>
CublasLtTranspose<T> CublasLt::Transpose(CUdeviceptr res, CUdeviceptr mat,
                                         std::size_t m, std::size_t k,
                                         std::size_t ld) const {
  return CublasLtTranspose<T>(this, res, mat, m, k, ld);
}

}  // namespace openinfer::cuda

#endif  // OPENINFER_CUDA_CUBLAS_LT_H_
