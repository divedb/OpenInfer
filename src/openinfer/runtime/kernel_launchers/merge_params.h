#ifndef OPENINFER_RUNTIME_KERNEL_LAUNCHERS_MERGE_PARAMS_H_
#define OPENINFER_RUNTIME_KERNEL_LAUNCHERS_MERGE_PARAMS_H_

#include <cstddef>
#include <cstdint>
#include <string>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "openinfer/cuda/kernel_call.h"
#include "openinfer/cuda/stream.h"
#include "openinfer/engine/tokens_per_page.h"
#include "openinfer/kernels/device_abi.h"
#include "openinfer/kernels/jit/kernel_spec.h"
#include "openinfer/runtime/cuda_kernels.h"
#include "openinfer/runtime/tensor_view.h"

namespace openinfer::kernels {

/// \brief Merges an incoming batch's parameters into the per-task
/// tables, assigning new cache pages.
class MergeParamsLauncher : public KernelLauncher {
 public:
  /// \brief Configures the launcher.
  ///
  /// \param max_position_embeddings The model's position budget; bounds
  ///                                the allocation map.
  explicit MergeParamsLauncher(std::size_t max_position_embeddings)
      : max_position_embeddings_(max_position_embeddings) {}

  /// \brief Runs the merge.
  ///
  /// \param kernels      The loaded kernel set.
  /// \param stream       The stream to run on.
  /// \param params       The outgoing parameter table.
  /// \param params_prev  The previous batch's table (predecessors).
  /// \param params_in    The incoming table.
  /// \param alloc_map    The page allocation map, `[max_tasks, map]`.
  /// \param batch_sz     The incoming row count (one block, up to 1024
  ///                     rows).
  /// \param relay_tokens Whether continuation rows take the incoming
  ///                     token (pipeline handoff).
  [[nodiscard]] absl::Status Launch(
      const runtime::CudaKernels& kernels, const cuda::Stream& stream,
      const runtime::TensorView<PromptParams>& params,
      const runtime::TensorView<PromptParams>& params_prev,
      const runtime::TensorView<PromptParams>& params_in,
      const runtime::TensorView<std::uint32_t>& alloc_map, std::size_t batch_sz,
      bool relay_tokens) const {
    CHECK_LE(batch_sz, kMaxBatch)
        << "the SM80 merge serves at most one block of rows";
    CHECK_EQ(alloc_map.shape().dim(), 2) << "alloc_map must be 2D";

    const std::uint32_t relay = relay_tokens ? 1 : 0;
    const std::size_t batch_size = batch_sz;
    const std::size_t max_tasks = alloc_map.shape()[0];

    return cuda::Gpu(kernels.module(), kernel_name(), params, params_prev,
                     params_in, alloc_map, batch_size, max_tasks, relay)
        .GridX(1)
        .BlockX(batch_sz)
        .CallIn(stream);
  }

  /// \brief Returns the launcher's kernel specification.
  [[nodiscard]] KernelSpec Spec() const override {
    return KernelSpec{.name = kernel_name()};
  }

 private:
  /// \brief The single-block row ceiling of the family's scheme.
  static constexpr std::size_t kMaxBatch = 1024;

  [[nodiscard]] std::string kernel_name() const {
    return absl::StrCat("merge_params<", AllocMapSize(), ">");
  }

  [[nodiscard]] std::size_t AllocMapSize() const {
    return (max_position_embeddings_ + engine::kTokensPerPage - 1) /
           engine::kTokensPerPage;
  }

  std::size_t max_position_embeddings_;
};

}  // namespace openinfer::kernels

#endif  // OPENINFER_RUNTIME_KERNEL_LAUNCHERS_MERGE_PARAMS_H_
