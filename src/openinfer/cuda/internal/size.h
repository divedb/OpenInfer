#ifndef OPENINFER_CUDA_INTERNAL_SIZE_H_
#define OPENINFER_CUDA_INTERNAL_SIZE_H_

#include <cstddef>
#include <limits>

#include "absl/status/status.h"
#include "absl/status/statusor.h"

namespace openinfer::cuda::internal {

template <typename T>
[[nodiscard]] absl::StatusOr<std::size_t> CheckedBytes(std::size_t count) {
  if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
    return absl::InvalidArgumentError("CUDA allocation size overflows size_t");
  }
  return count * sizeof(T);
}

[[nodiscard]] inline absl::StatusOr<std::size_t> RoundUpTo(
    std::size_t size, std::size_t granularity) {
  if (granularity == 0) {
    return absl::InvalidArgumentError("CUDA allocation granularity is zero");
  }
  const std::size_t remainder = size % granularity;
  if (remainder == 0) {
    return size;
  }
  const std::size_t padding = granularity - remainder;
  if (size > std::numeric_limits<std::size_t>::max() - padding) {
    return absl::InvalidArgumentError(
        "Rounded CUDA allocation size overflows size_t");
  }
  return size + padding;
}

}  // namespace openinfer::cuda::internal

#endif  // OPENINFER_CUDA_INTERNAL_SIZE_H_
