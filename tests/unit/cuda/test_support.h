// Shared support for CUDA unit tests: a GPU-availability probe so the
// suite skips cleanly on machines with a toolkit but no device.
#ifndef OPENINFER_CUDA_TEST_SUPPORT_H_
#define OPENINFER_CUDA_TEST_SUPPORT_H_

#include <gtest/gtest.h>

#include "absl/status/statusor.h"
#include "openinfer/cuda/device.h"

namespace openinfer::cuda::testing {

/// \brief Returns whether the driver reports at least one device.
///
/// Memoised: the first call initialises the driver and counts devices;
/// later calls return the cached answer.
inline bool GpuAvailable() {
  static const bool available = [] {
    const absl::StatusOr<std::size_t> count = Device::Count();
    return count.ok() && *count > 0;
  }();
  return available;
}

/// \brief Skips the test when no CUDA device is present.
#define OPENINFER_REQUIRE_GPU()                      \
  do {                                               \
    if (!openinfer::cuda::testing::GpuAvailable()) { \
      GTEST_SKIP() << "no CUDA device available";    \
    }                                                \
  } while (false)

}  // namespace openinfer::cuda::testing

#endif  // OPENINFER_CUDA_TEST_SUPPORT_H_
