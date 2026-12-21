#ifndef OPENINFER_CUDA_INTERNAL_PTR_H_
#define OPENINFER_CUDA_INTERNAL_PTR_H_

#include <cuda.h>
#include <cuda_runtime_api.h>

namespace openinfer::cuda::internal {

/// \brief Converts a device address to the pointer the C APIs take.
///
/// `CUdeviceptr` is an integer; these are the module's sanctioned
/// integer-to-pointer casts, in one place.
[[nodiscard]] inline void* VoidPtr(CUdeviceptr dptr) {
  // NOLINTNEXTLINE(performance-no-int-to-ptr,cppcoreguidelines-pro-type-reinterpret-cast)
  return reinterpret_cast<void*>(dptr);
}

/// \brief Converts a device address to the const pointer the C APIs take.
[[nodiscard]] inline const void* ConstVoidPtr(CUdeviceptr dptr) {
  // NOLINTNEXTLINE(performance-no-int-to-ptr,cppcoreguidelines-pro-type-reinterpret-cast)
  return reinterpret_cast<const void*>(dptr);
}

/// \brief Converts a driver stream to the runtime spelling the C APIs
/// of cuBLASLt and NCCL take.
///
/// `CUstream` and `cudaStream_t` name the same object; this is the one
/// sanctioned cast point.
[[nodiscard]] inline cudaStream_t RuntimeStream(CUstream stream) {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  return reinterpret_cast<cudaStream_t>(stream);
}

}  // namespace openinfer::cuda::internal

#endif  // OPENINFER_CUDA_INTERNAL_PTR_H_
