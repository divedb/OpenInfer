#ifndef OPENINFER_RUNTIME_CUDA_KERNELS_H_
#define OPENINFER_RUNTIME_CUDA_KERNELS_H_

#include <cstddef>
#include <cstdint>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/cuda/cublas_lt.h"
#include "openinfer/cuda/device.h"
#include "openinfer/cuda/module.h"
#include "openinfer/cuda/program.h"
#include "openinfer/cuda/stream.h"
#include "openinfer/kernels/jit/kernel_spec.h"
#include "openinfer/runtime/tensor_view.h"

namespace openinfer::kernels::jit {
class KernelCompiler;
}  // namespace openinfer::kernels::jit

namespace openinfer::runtime {

/// \brief One device's loaded kernel set: the module, its cuBLASLt
/// handle and the GEMM dispatch.
class CudaKernels {
 public:
  /// \brief Compiles `compiler` and loads its kernels onto `device`.
  ///
  /// Every registered kernel is looked up; smem ceilings are raised and
  /// non-portable cluster sizes allowed as the specification says.
  ///
  /// \param compiler The prepared compiler (kernels collected).
  /// \param device   The device to load onto.
  ///
  /// \return The loaded kernel set.
  [[nodiscard]] static absl::StatusOr<CudaKernels> Load(
      const kernels::jit::KernelCompiler& compiler, const cuda::Device& device);

  CudaKernels(cuda::Module module, cuda::CublasLt cublaslt,
              std::size_t prefill_batch)
      : module_(std::move(module)),
        cublaslt_(std::move(cublaslt)),
        prefill_batch_(prefill_batch) {}

  CudaKernels(CudaKernels&& other) noexcept = default;
  CudaKernels& operator=(CudaKernels&& other) noexcept = default;

  /// \brief Returns the loaded module.
  [[nodiscard]] const cuda::Module& module() const { return module_; }

  /// \brief Returns the cuBLASLt handle.
  [[nodiscard]] const cuda::CublasLt& cublaslt() const { return cublaslt_; }

  /// \brief Returns the prefill batch the family launches with.
  [[nodiscard]] std::size_t prefill_batch() const { return prefill_batch_; }

  /// \brief Computes `r = a x b` (or accumulates into `r`) over
  /// batch-viewed matrices.
  ///
  /// `r`: `[batch, n]` row-major; `a`: `[batch, k]` row-major; `b`:
  /// `[n, k]` column-major. Decode-sized batches take the dense GEMV
  /// kernel, which beats cuBLASLt's nvjet kernels by 2-11x at the
  /// small-n/tall-skinny shapes (measured in the reference: the
  /// 384x7168 router 3.7us vs 42us, q_b 1536x1536 4.3 vs 8.6, qkv_down
  /// 2112x7168 8.6 vs 14.0); large-n shapes stay on cuBLASLt, which is
  /// at the roofline there.
  ///
  /// \param r       The result view.
  /// \param a       The left operand.
  /// \param b       The right operand.
  /// \param batch_sz The batch row count.
  /// \param stream  The stream to run on.
  /// \param add     Add to `r` instead of overwriting it.
  template <typename C>
  [[nodiscard]] absl::Status Matmul(const TensorView<C>& r,
                                    const runtime::TensorView<C>& a,
                                    const runtime::TensorView<C>& b,
                                    std::size_t batch_sz,
                                    const cuda::Stream& stream,
                                    bool add = false) const;

  /// \brief Strided-batched GEMM: `batch` independent
  /// `C_b = A_b @ B_b^T` products with base pointers advancing by the
  /// strides per batch entry.
  ///
  /// No accumulate, no GEMV dispatch. Determinism: the same
  /// `ReductionSchemeNone` heuristic discipline as `Matmul` (cache keyed
  /// on the full shape).
  template <typename C>
  [[nodiscard]] absl::Status MatmulBatched(
      const TensorView<C>& r, const TensorView<C>& a, const TensorView<C>& b,
      std::size_t batch_sz, std::size_t batch, std::size_t stride_a,
      std::size_t stride_b, std::size_t stride_c,
      const cuda::Stream& stream) const;

 private:
  /// \brief The deterministic heuristic for one matmul shape, cached
  /// per shape per process.
  template <typename C>
  absl::StatusOr<std::optional<cuda::CublasLtAlgo>> Heuristic(
      const cuda::CublasLtMatmul<C, C>& matmul,
      const std::tuple<std::size_t, std::size_t, std::size_t, std::size_t>& key)
      const;

  cuda::Module module_;
  cuda::CublasLt cublaslt_;
  std::size_t prefill_batch_ = 1;
};

}  // namespace openinfer::runtime

#endif  // OPENINFER_RUNTIME_CUDA_KERNELS_H_
