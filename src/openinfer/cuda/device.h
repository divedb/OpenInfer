#ifndef OPENINFER_CUDA_DEVICE_H_
#define OPENINFER_CUDA_DEVICE_H_

#include <cuda.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/cuda/internal/context.h"
#include "openinfer/cuda/stream.h"

namespace openinfer::cuda {

class Device;
class Event;
class GraphCapture;
class Module;
class Program;
class Stream;

/// \brief The static properties of a device.
struct DeviceAttributes {
  /// \brief Device name, as the driver reports it.
  std::string name;
  /// \brief Total device memory in bytes.
  std::size_t total_mem = 0;
  /// \brief Maximum threads per block.
  std::size_t max_threads_per_block = 0;
  /// \brief Maximum static shared memory per block, in bytes.
  std::size_t max_smem_per_block = 0;
  /// \brief Maximum registers per block.
  std::size_t max_regs_per_block = 0;
  /// \brief Warp size in threads.
  std::size_t warp_size = 0;
  /// \brief Number of streaming multiprocessors.
  std::size_t sm_count = 0;
  /// \brief Maximum shared memory per multiprocessor, in bytes.
  std::size_t max_smem_per_sm = 0;
  /// \brief Maximum registers per multiprocessor.
  std::size_t max_regs_per_sm = 0;
  /// \brief L2 cache size in bytes.
  std::size_t l2_cache_size = 0;
  /// \brief Compute capability as `major + minor / 10`.
  float compute_capability = 0.0F;
};

/// \brief Peer-to-peer properties between two devices.
struct PeerAccessAttributes {
  /// \brief Relative performance of the peer link (lower is better).
  int performance_rank = 0;
  /// \brief Whether peer memory access is supported.
  bool is_supported = false;
  /// \brief Whether native peer atomics are supported.
  bool native_atomics_supported = false;
  /// \brief Whether peer array access is supported.
  bool array_access_supported = false;
};

/// \brief A compute device with its retained primary context.
///
/// The device holds its primary context; every stream, event and module
/// issued from the device shares that context. All work-issuing methods
/// bind the context to the calling thread first.
///
/// Thread safety: const access only. The context itself is thread-safe;
/// `SetCurrent` affects the calling thread.
class Device {
 public:
  /// \brief Initialises the driver API.
  ///
  /// Safe to call repeatedly; the first call does the work.
  ///
  /// \return `Internal` when `cuInit` fails.
  [[nodiscard]] static absl::Status InitDriver();

  /// \brief Returns the CUDA version the driver supports.
  [[nodiscard]] static absl::StatusOr<std::pair<std::uint32_t, std::uint32_t>>
  CudaVersion();

  /// \brief Returns the number of compute-capable devices.
  [[nodiscard]] static absl::StatusOr<std::size_t> Count();

  /// \brief Opens device `ordinal` and retains its primary context.
  ///
  /// The context is configured for blocking synchronisation
  /// (`CU_CTX_SCHED_BLOCKING_SYNC`): `cuCtxSynchronize` and stream
  /// syncs block the thread instead of spinning.
  ///
  /// \param ordinal Device ordinal; the first device is zero.
  ///
  /// \return The device, or `Internal` for an invalid ordinal or a driver
  ///         failure.
  [[nodiscard]] static absl::StatusOr<Device> Get(int ordinal);

  /// \brief The empty (moved-from) device: no context, ordinal zero.
  /// Only destruction and assignment are valid.
  Device() = default;

  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  /// \brief Takes over the device; `other` is left empty.
  Device(Device&& other) noexcept;
  Device& operator=(Device&& other) noexcept;

  /// \brief Synchronises the device before release.
  ~Device();

  /// \brief Returns the device's static properties.
  [[nodiscard]] const DeviceAttributes& attributes() const {
    return attributes_;
  }

  /// \brief Returns the device ordinal.
  [[nodiscard]] int ordinal() const { return cu_device_; }

  /// \brief Makes the device's context current on the calling thread.
  [[nodiscard]] absl::Status SetCurrent() const;

  /// \brief Makes this device current until the returned guard is destroyed.
  [[nodiscard]] absl::StatusOr<ScopedContext> PushContext() const {
    return ScopedContext::Push(context_);
  }

  /// \brief Returns the scope of hardware ordering for GPUDirect RDMA writes.
  [[nodiscard]] absl::StatusOr<CUGPUDirectRDMAWritesOrdering>
  GpuDirectRdmaWritesOrdering() const;

  /// \brief Loads a compiled program in the device's context.
  ///
  /// Every function of the module is loaded eagerly; symbols that the
  /// program lowered under an alias are filed under that alias.
  ///
  /// \param prog The compiled program.
  ///
  /// \return The module, or `Internal` when loading fails.
  [[nodiscard]] absl::StatusOr<Module> LoadProgram(const Program& prog) const;

  /// \brief Creates a non-blocking stream in the device's context.
  [[nodiscard]] absl::StatusOr<Stream> NewStream() const;

  /// \brief Creates an event without timing support.
  [[nodiscard]] absl::StatusOr<Event> NewEvent() const;

  /// \brief Creates an event with timing support.
  [[nodiscard]] absl::StatusOr<Event> NewEventWithTiming() const;

  /// \brief Creates a stream dedicated to graph capture.
  [[nodiscard]] absl::StatusOr<GraphCapture> NewStreamCapture() const;

  /// \brief Returns the free and total memory of the device.
  ///
  /// \return `(free bytes, total bytes)`.
  [[nodiscard]] absl::StatusOr<std::pair<std::size_t, std::size_t>> GetMem()
      const;

  /// \brief Synchronises the device's context.
  [[nodiscard]] absl::Status Sync() const;

  /// \brief Returns whether this device can access `peer`'s memory
  /// directly.
  [[nodiscard]] absl::StatusOr<bool> CanAccessPeer(const Device& peer) const;

  /// \brief Enables this device's access to `peer`'s memory through the
  /// driver API.
  ///
  /// \return `Internal` when the driver rejects the enable (already
  ///         enabled among them).
  [[nodiscard]] absl::Status EnablePeerAccess(const Device& peer) const;

  /// \brief Enables peer access through the CUDA runtime API.
  ///
  /// Some virtualised hosts reject the driver's `cuCtxEnablePeerAccess`
  /// but accept the runtime's `cudaDeviceEnablePeerAccess`.
  ///
  /// \return `false` when the runtime reports the pair cannot peer;
  ///         `true` on success.
  [[nodiscard]] absl::StatusOr<bool> EnablePeerAccessRuntime(
      const Device& peer) const;

  /// \brief Returns the peer-to-peer attributes between this device and
  /// `peer`.
  [[nodiscard]] absl::StatusOr<PeerAccessAttributes> PeerAccessAttributesFor(
      const Device& peer) const;

 private:
  Device(int cu_device, DeviceAttributes attributes,
         std::shared_ptr<internal::Context> context)
      : cu_device_(cu_device),
        attributes_(std::move(attributes)),
        context_(std::move(context)) {}

  int cu_device_ = 0;
  DeviceAttributes attributes_;
  std::shared_ptr<internal::Context> context_;
};

}  // namespace openinfer::cuda

#endif  // OPENINFER_CUDA_DEVICE_H_
