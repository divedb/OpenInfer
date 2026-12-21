#ifndef OPENINFER_CUDA_INTERNAL_CONTEXT_H_
#define OPENINFER_CUDA_INTERNAL_CONTEXT_H_

#include <cuda.h>

#include <utility>

#include "absl/status/status.h"
#include "openinfer/base/logging.h"
#include "openinfer/cuda/internal/error.h"

namespace openinfer::cuda::internal {

/// \brief A retained primary CUDA context for one device.
///
/// The context is kept alive through `std::shared_ptr` ownership: `Device`,
/// `Stream`, `Event`, module and graph handles all hold a reference, so the
/// underlying `CUcontext` outlives every object issued from it. Dropping the
/// last reference releases the primary context.
///
/// Thread safety: the underlying context is thread-safe, but
/// `SetCurrent` binds it to the *calling thread*; two threads issuing work
/// must each bind the context before driver calls that need a current
/// context.
class Context {
 public:
  Context(CUcontext context, int device) : context_(context), device_(device) {}

  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  ~Context() {
    const absl::Status release =
        CuStatus(cuDevicePrimaryCtxRelease(static_cast<CUdevice>(device_)),
                 "cuDevicePrimaryCtxRelease");
    if (!release.ok()) {
      LOG(ERROR) << release;
    }
  }

  /// \brief Makes this context current on the calling thread.
  ///
  /// \return `Internal` when the driver rejects the binding.
  [[nodiscard]] absl::Status SetCurrent() const {
    return CuStatus(cuCtxSetCurrent(context_), "cuCtxSetCurrent");
  }

  /// \brief Returns the device ordinal this context belongs to.
  [[nodiscard]] int device() const { return device_; }

  /// \brief Returns the raw context handle.
  [[nodiscard]] CUcontext handle() const { return context_; }

 private:
  CUcontext context_;
  int device_;
};

}  // namespace openinfer::cuda::internal

#endif  // OPENINFER_CUDA_INTERNAL_CONTEXT_H_
