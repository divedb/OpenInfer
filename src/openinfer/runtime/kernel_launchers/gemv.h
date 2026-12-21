#ifndef OPENINFER_RUNTIME_KERNEL_LAUNCHERS_GEMV_H_
#define OPENINFER_RUNTIME_KERNEL_LAUNCHERS_GEMV_H_

#include <cstddef>
#include <cstdint>

#include "absl/status/status.h"
#include "openinfer/cuda/kernel_call.h"
#include "openinfer/cuda/stream.h"
#include "openinfer/kernels/jit/kernel_spec.h"
#include "openinfer/runtime/cuda_kernels.h"
#include "openinfer/runtime/tensor_view.h"

namespace openinfer::kernels {

/// \brief Dense bf16 decode GEMV: `out[row, o] = in[row, :] ·
/// weight[o, :]`, f32 accumulation.
///
/// cuBLASLt's m=1 nvjet kernels sit 2-8x off the memory roofline at the
/// decode projections' tall/skinny shapes (measured in the reference: the
/// 384x7168 router GEMV at 12.6us vs a 1.6us bandwidth floor, 1536x1536
/// q_b at 7.1 vs 1.3); this one-block-per-output kernel covers those.
class GemvDecodeLauncher : public KernelLauncher {
 public:
  GemvDecodeLauncher() = default;

  /// \brief Runs the GEMV.
  ///
  /// `k` must be a multiple of 8 (every row base stays 16-byte aligned
  /// for the uint4 path); the weight must be contiguous.
  ///
  /// \param kernels The loaded kernel set.
  /// \param stream  The stream to run on.
  /// \param out     `[rows, n]` result view.
  /// \param input   `[rows, k]` operand view.
  /// \param weight  `[n, k]` contiguous weight view.
  /// \param rows    The row count.
  [[nodiscard]] absl::Status Launch(
      const runtime::CudaKernels& kernels, const cuda::Stream& stream,
      const runtime::TensorView<base::BFloat16>& out,
      const runtime::TensorView<base::BFloat16>& input,
      const runtime::TensorView<base::BFloat16>& weight,
      std::size_t rows) const {
    const std::size_t n = weight.shape()[0];
    const std::size_t k = weight.shape()[1];
    CHECK_EQ(weight.stride()[0], k)
        << "gemv_decode_bf16 weight must be contiguous";
    CHECK_EQ(k % 8, 0) << "gemv_decode_bf16 k must be a multiple of 8";
    CHECK_EQ(input.shape()[1], k);
    CHECK_EQ(out.shape()[1], n);
    CHECK_LE(rows, input.shape()[0]);
    CHECK_LE(rows, out.shape()[0]);

    const std::size_t out_stride = out.stride()[0];
    const std::size_t in_stride = input.stride()[0];
    const std::size_t n_arg = n;
    const std::size_t k_arg = k;

    // Outputs on grid_x (max 2^31-1), rows on grid_y (the 65535 cap is
    // plenty: the decode GEMV path only runs below the peer row cap).
    // Adaptive block width: the kernel splits k/8 vector loads across 8
    // warps, so at short k a 256-thread block leaves most warps with zero
    // work. Size the block to the kvec count instead (still
    // warp-aligned; the kernel strides safely when threads < kvec).
    const std::size_t kvec = k / 8;
    const std::size_t block_x =
        std::clamp(kvec, std::size_t{32}, std::size_t{256}) / 32 * 32;

    return cuda::Gpu(kernels.module(), "gemv_decode_bf16", out, out_stride,
                     input, in_stride, weight, n_arg, k_arg)
        .GridX(n)
        .GridY(rows)
        .BlockX(block_x)
        .CallIn(stream);
  }

  /// \brief Returns the launcher's kernel specification.
  [[nodiscard]] KernelSpec Spec() const override {
    return KernelSpec{.name = "gemv_decode_bf16"};
  }
};

}  // namespace openinfer::kernels

#endif  // OPENINFER_RUNTIME_KERNEL_LAUNCHERS_GEMV_H_
