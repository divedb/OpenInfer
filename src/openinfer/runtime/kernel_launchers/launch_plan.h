#ifndef OPENINFER_RUNTIME_KERNEL_LAUNCHERS_LAUNCH_PLAN_H_
#define OPENINFER_RUNTIME_KERNEL_LAUNCHERS_LAUNCH_PLAN_H_

#include "openinfer/cuda/kernel_call.h"
#include "openinfer/kernels/jit/kernel_spec.h"

namespace openinfer::kernels {

// Geometry and registration metadata share a single source. All dimensions
// are in blocks except threads (the x dimension of a one-dimensional CTA).
struct LaunchPlan {
  KernelSpec spec;
  std::size_t threads;
  std::size_t x = 1, y = 1, z = 1;

  template <class... Args>
  absl::Status Launch(const cuda::Module& module, const cuda::Stream& stream,
                      const Args&... args) const {
    return cuda::Gpu(module, spec.name, args...)
        .GridX(x)
        .GridY(y)
        .GridZ(z)
        .BlockX(threads)
        .Smem(spec.smem.value_or(0))
        .ClusterX(spec.cluster_size.value_or(1))
        .CallIn(stream);
  }
};
}  // namespace openinfer::kernels
#endif
