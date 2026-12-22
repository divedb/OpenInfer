#ifndef OPENINFER_RUNTIME_KERNEL_LAUNCHERS_RMSNORM_H_
#define OPENINFER_RUNTIME_KERNEL_LAUNCHERS_RMSNORM_H_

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

/// \brief Root Mean Square Layer Normalization over batched rows.
///
/// The register-cached variant (`rmsnorm_reg`, clusters in the reference
/// family) serves hidden sizes up to 8192 there; the SM80 family ships
/// the shared-memory variant for every size.
class RMSNormLauncher : public KernelLauncher {
 public:
  /// \brief Configures the launcher.
  ///
  /// \param hidden_size The row width; a multiple of 8.
  /// \param eps         The norm epsilon.
  RMSNormLauncher(std::size_t hidden_size, float eps)
      : hidden_size_(hidden_size), eps_(eps) {}

  /// \brief Normalizes `hidden_state` into `temp_hs`.
  ///
  /// Input and output must share the row stride (the kernel indexes both
  /// with it); the 128-bit load path requires the stride to be a
  /// multiple of 8.
  ///
  /// \param kernels      The loaded kernel set.
  /// \param stream       The stream to run on.
  /// \param temp_hs      The output view, `[>= batch, hidden]`.
  /// \param hidden_state The input view, `[>= batch, hidden]`.
  /// \param weights      The weight view, `[hidden]`.
  /// \param batch_sz     The row count.
  [[nodiscard]] absl::Status Launch(
      const runtime::CudaKernels& kernels, const cuda::Stream& stream,
      const runtime::TensorView<base::BFloat16>& temp_hs,
      const runtime::TensorView<base::BFloat16>& hidden_state,
      const runtime::TensorView<base::BFloat16>& weights,
      std::size_t batch_sz) const {
    CHECK_EQ(temp_hs.shape()[1], hidden_size_);
    CHECK_EQ(hidden_state.shape()[1], hidden_size_);
    CHECK_LE(batch_sz, temp_hs.shape()[0]);
    CHECK_LE(batch_sz, hidden_state.shape()[0]);

    // Row stride (in elements): normally `hidden_size` for contiguous
    // rows, but larger when normalizing a sub-field of a wider packed
    // row.
    const std::size_t row_stride = hidden_state.stride()[0];
    CHECK_EQ(row_stride, temp_hs.stride()[0])
        << "rmsnorm in/out row strides must match";
    CHECK_EQ(row_stride % 8, 0) << "rmsnorm row stride must be a multiple of 8";

    return cuda::Gpu(kernels.module(), kernel_name(), temp_hs, hidden_state,
                     weights, eps_, row_stride)
        .GridX(batch_sz)
        .BlockX(kBlockX)
        .CallIn(stream);
  }

  /// \brief Returns the launcher's kernel specification.
  [[nodiscard]] KernelSpec Spec() const override {
    return KernelSpec{.name = kernel_name()};
  }

 private:
  [[nodiscard]] std::string kernel_name() const {
    // The reference family's template signature: cluster size (one here)
    // then hidden size.
    return absl::StrCat("rmsnorm<1, ", hidden_size_, ">");
  }

  // 256 threads/block benchmarked fastest for the 128-bit (uint4) path
  // (the reference's measurement: 2638 GB/s vs 2506 at 128 and 2281 at
  // 512, batch=8192, hidden=5120).
  static constexpr std::size_t kBlockX = 256;

  std::size_t hidden_size_;
  float eps_;
};

}  // namespace openinfer::kernels

#endif  // OPENINFER_RUNTIME_KERNEL_LAUNCHERS_RMSNORM_H_
