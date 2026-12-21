#ifndef OPENINFER_RUNTIME_KERNEL_LAUNCHERS_SILU_H_
#define OPENINFER_RUNTIME_KERNEL_LAUNCHERS_SILU_H_

#include <cstddef>
#include <string>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "openinfer/cuda/kernel_call.h"
#include "openinfer/cuda/stream.h"
#include "openinfer/kernels/jit/kernel_spec.h"
#include "openinfer/runtime/cuda_kernels.h"
#include "openinfer/runtime/tensor_view.h"

namespace openinfer::kernels {

/// \brief SiLU-gated activation: `gate = silu(gate) * up`, in place.
class SiluLauncher : public KernelLauncher {
 public:
  /// \brief Configures the launcher.
  ///
  /// \param intermediate_size The row width; a multiple of 8.
  explicit SiluLauncher(std::size_t intermediate_size)
      : intermediate_size_(intermediate_size) {}

  /// \brief Runs the activation.
  ///
  /// The kernel always takes the 128-bit (uint4 = 8 bf16) path, which
  /// requires every row base to stay 16-byte aligned: both row strides
  /// must be multiples of 8.
  ///
  /// \param kernels  The loaded kernel set.
  /// \param stream   The stream to run on.
  /// \param gate     The gate view, `[>= batch, intermediate]`, updated
  ///                 in place.
  /// \param up       The up view, `[>= batch, intermediate]`.
  /// \param batch_sz The row count (routed tokens; rides grid_x, whose
  ///                 2^31-1 cap covers batch * top_k).
  [[nodiscard]] absl::Status Launch(
      const runtime::CudaKernels& kernels, const cuda::Stream& stream,
      const runtime::TensorView<base::BFloat16>& gate,
      const runtime::TensorView<base::BFloat16>& up,
      std::size_t batch_sz) const {
    CHECK_EQ(gate.shape()[1], intermediate_size_);
    CHECK_EQ(up.shape()[1], intermediate_size_);
    CHECK_LE(batch_sz, gate.shape()[0]);
    CHECK_LE(batch_sz, up.shape()[0]);

    const std::size_t gate_stride = gate.stride()[0];
    const std::size_t up_stride = up.stride()[0];
    CHECK_EQ(gate_stride % 8, 0)
        << "silu gate row stride must be a multiple of 8";
    CHECK_EQ(up_stride % 8, 0) << "silu up row stride must be a multiple of 8";

    return cuda::Gpu(kernels.module(), kernel_name(), gate, gate_stride, up,
                     up_stride)
        .GridX(batch_sz)
        .GridY(ColTiles())
        .BlockX(kBlockX)
        .CallIn(stream);
  }

  /// \brief Returns the launcher's kernel specification.
  [[nodiscard]] KernelSpec Spec() const override {
    return KernelSpec{.name = kernel_name()};
  }

 private:
  [[nodiscard]] std::string kernel_name() const {
    return absl::StrCat("silu<", intermediate_size_, ">");
  }

  // 256 threads/block: maps exactly to the uint4 count
  // (intermediate/8) for the intermediate=2048 expert activation, one
  // 128-bit element per thread (the reference's measurement: ~2.8 TB/s,
  // ~85% of peak at batch=8192).
  static constexpr std::size_t kBlockX = 256;

  /// \brief Covers one element per thread for the work unit the kernel
  /// uses: uint4 (8 bf16) when the intermediate is a multiple of 8, else
  /// bf16x2.
  [[nodiscard]] std::size_t ColTiles() const {
    const std::size_t work = intermediate_size_ % 8 == 0
                                 ? intermediate_size_ / 8
                                 : (intermediate_size_ + 1) / 2;
    return (work + kBlockX - 1) / kBlockX;
  }

  std::size_t intermediate_size_;
};

}  // namespace openinfer::kernels

#endif  // OPENINFER_RUNTIME_KERNEL_LAUNCHERS_SILU_H_
