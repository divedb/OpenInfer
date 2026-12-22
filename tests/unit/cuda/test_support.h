// Shared support for CUDA unit tests: a GPU-availability probe so the
// suite skips cleanly on machines with a toolkit but no device.
#ifndef OPENINFER_CUDA_TEST_SUPPORT_H_
#define OPENINFER_CUDA_TEST_SUPPORT_H_

#include <gtest/gtest.h>

#include "absl/status/statusor.h"
#include "openinfer/cuda/device.h"
#include "openinfer/cuda/program.h"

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

/// \brief Returns the number of CUDA devices, zero when the driver reports
/// none.
inline std::size_t GpuCount() {
  static const std::size_t count = [] {
    const absl::StatusOr<std::size_t> devices = Device::Count();
    return devices.ok() ? *devices : std::size_t{0};
  }();
  return count;
}

/// \brief Skips the test when fewer than `n` CUDA devices are present.
#define OPENINFER_REQUIRE_GPUS(n)                         \
  do {                                                    \
    if (openinfer::cuda::testing::GpuCount() < (n)) {     \
      GTEST_SKIP() << "needs " << (n) << " CUDA devices"; \
    }                                                     \
  } while (false)

/// \brief Returns the NVRTC target that runs on device `ordinal`.
///
/// Aborts the test binary when the device's capability has no target: the
/// suite cannot run kernels there.
inline NvrtcArch DeviceNvrtcArch(int ordinal = 0) {
  int major = 0;
  int minor = 0;
  CHECK_EQ(cuDeviceGetAttribute(
               &major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, ordinal),
           CUDA_SUCCESS);
  CHECK_EQ(cuDeviceGetAttribute(
               &minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, ordinal),
           CUDA_SUCCESS);
  const absl::StatusOr<NvrtcArch> arch = NvrtcArchFor(major, minor);
  CHECK(arch.ok()) << arch.status();
  return *arch;
}

}  // namespace openinfer::cuda::testing

#endif  // OPENINFER_CUDA_TEST_SUPPORT_H_
