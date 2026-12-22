#ifndef OPENINFER_RUNTIME_KERNEL_LAUNCHERS_ROPE_H_
#define OPENINFER_RUNTIME_KERNEL_LAUNCHERS_ROPE_H_

#include <cstddef>
#include <optional>
#include <string>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "openinfer/cuda/kernel_call.h"
#include "openinfer/cuda/stream.h"
#include "openinfer/kernels/device_abi.h"
#include "openinfer/kernels/jit/kernel_spec.h"
#include "openinfer/runtime/cuda_kernels.h"
#include "openinfer/runtime/tensor_view.h"

namespace openinfer::kernels {

/// \brief The rotary style the RoPE kernel applies.
enum class RopeStyle {
  kRegular,
  kNeox,
};

/// \brief Whether the query/key norm runs with the RoPE.
struct KqNormStyle {
  /// \brief The norm epsilon; nullopt disables the norm.
  std::optional<float> eps;
};

/// \brief Rotary Position Embedding over batched rows, optionally fused
/// with the query/key RMS norm.
class RopeLauncher : public KernelLauncher {
 public:
  /// \brief Configures the launcher.
  ///
  /// \param hidden_size The row width.
  /// \param head_dim    The per-head dimension.
  /// \param style       The rotary style (the kernel covers both).
  /// \param kq_norm     The query/key norm configuration.
  RopeLauncher(std::size_t hidden_size, std::size_t head_dim, RopeStyle style,
               KqNormStyle kq_norm)
      : hidden_size_(hidden_size),
        head_dim_(head_dim),
        rms_norm_eps_(kq_norm.eps.value_or(0.0F)) {
    CHECK(style == RopeStyle::kRegular || style == RopeStyle::kNeox)
        << "rope requires a rotary style";
  }

  /// \brief Applies the rotation.
  ///
  /// \param kernels  The loaded kernel set.
  /// \param stream   The stream to run on.
  /// \param v        The state view, `[>= batch, hidden]`, rotated in
  ///                 place.
  /// \param freq     The RoPE frequencies, `[head_dim / 2]`.
  /// \param params   The per-task parameters (positions).
  /// \param batch_sz The row count.
  [[nodiscard]] absl::Status Launch(
      const runtime::CudaKernels& kernels, const cuda::Stream& stream,
      const runtime::TensorView<base::BFloat16>& v,
      const runtime::TensorView<float>& freq,
      const runtime::TensorView<PromptParams>& params,
      std::size_t batch_sz) const {
    CHECK_EQ(v.shape()[1], hidden_size_);
    CHECK_EQ(freq.shape()[0], head_dim_ / 2);

    const std::size_t state_stride = v.stride()[0];

    return cuda::Gpu(kernels.module(), kernel_name(), v, freq, params,
                     rms_norm_eps_, state_stride)
        .GridX(1)
        .GridY(batch_sz)
        .BlockX(BlockX())
        .CallIn(stream);
  }

  /// \brief Returns the launcher's kernel specification.
  [[nodiscard]] KernelSpec Spec() const override {
    return KernelSpec{.name = kernel_name()};
  }

 private:
  [[nodiscard]] std::string kernel_name() const {
    return absl::StrCat("rope<", head_dim_, ",", hidden_size_, ",",
                        with_norm() ? "true" : "false", ">");
  }

  [[nodiscard]] bool with_norm() const { return rms_norm_eps_ != 0.0F; }

  [[nodiscard]] std::size_t BlockX() const {
    return std::min((hidden_size_ + 1) / 2, std::size_t{1024});
  }

  std::size_t hidden_size_;
  std::size_t head_dim_;
  float rms_norm_eps_;
};

}  // namespace openinfer::kernels

#endif  // OPENINFER_RUNTIME_KERNEL_LAUNCHERS_ROPE_H_
