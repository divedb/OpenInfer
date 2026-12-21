#ifndef OPENINFER_CUDA_NVTX_H_
#define OPENINFER_CUDA_NVTX_H_

#include <cuda.h>
#include <cuda_profiler_api.h>
#include <nvtx3/nvToolsExt.h>

#include <string>
#include <string_view>

#include "absl/status/status.h"

namespace openinfer::cuda {

/// \brief An NVTX range for the current thread.
///
/// Constructs push a named range onto the profiler's stack; destruction
/// pops it. Ranges are visible to Nsight Systems and other NVTX
/// consumers; with no profiler attached they cost one stack push and
/// pop. Non-copyable, non-movable: the guard's scope is the range.
class NvtxRange {
 public:
  /// \brief Pushes a range named `message`.
  ///
  /// \param message The range name, already formatted.
  explicit NvtxRange(std::string_view message) : message_(message) {
    nvtxRangePushA(message_.c_str());
  }

  NvtxRange(const NvtxRange&) = delete;
  NvtxRange& operator=(const NvtxRange&) = delete;
  NvtxRange(NvtxRange&&) = delete;
  NvtxRange& operator=(NvtxRange&&) = delete;

  /// \brief Pops the range.
  ~NvtxRange() { nvtxRangePop(); }

 private:
  std::string message_;
};

/// \brief Starts CUDA profiling for the process.
///
/// With the profiler already attached this enables collection; it is a
/// no-op otherwise.
[[nodiscard]] inline absl::Status ProfilerStart() {
  cudaProfilerStart();
  return absl::OkStatus();
}

/// \brief Stops CUDA profiling for the process.
[[nodiscard]] inline absl::Status ProfilerStop() {
  cudaProfilerStop();
  return absl::OkStatus();
}

}  // namespace openinfer::cuda

#endif  // OPENINFER_CUDA_NVTX_H_
