#ifndef OPENINFER_CUDA_MULTICAST_H_
#define OPENINFER_CUDA_MULTICAST_H_

#include <cuda.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/base/logging.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/device.h"
#include "openinfer/cuda/internal/error.h"
#include "openinfer/cuda/internal/size.h"

namespace openinfer::cuda {

/// \brief A multicast (NVLS) arena: one logical buffer replicated across
/// every device of a multicast team.
///
/// A `multimem.st` store through the multicast virtual address lands in
/// every team member's physical memory (the fabric does the fan-out);
/// each device reads its local copy through its own virtual address
/// mapping. This is the mechanism NCCL's NVLS path uses for low-latency
/// allreduce fan-out.
///
/// Requires at least two team members, each with
/// `CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED`; `New` returns `nullopt` when
/// the team cannot multicast, and the caller falls back to unicast peer
/// writes. The driver rejects single-device teams even on multicast-capable
/// hardware.
class MulticastArena {
 public:
  /// \brief Allocates `size` bytes replicated across `devices`.
  ///
  /// \param devices The multicast team: two or more devices, every one
  ///                supporting multicast.
  /// \param size    Buffer size in bytes; rounded up to the multicast
  ///                granularity.
  ///
  /// \return The arena, `nullopt` for a team of fewer than two devices or
  ///         when multicast is unavailable on this host, or `Internal` when a
  ///         multicast step fails after the support check.
  [[nodiscard]] static absl::StatusOr<std::optional<MulticastArena>> New(
      std::span<const Device> devices, std::size_t size);

  MulticastArena(const MulticastArena&) = delete;
  MulticastArena& operator=(const MulticastArena&) = delete;

  /// \brief Takes over the arena; `other` is left empty.
  MulticastArena(MulticastArena&& other) noexcept = default;
  MulticastArena& operator=(MulticastArena&& other) noexcept = default;

  /// \brief Releases the multicast object, the physical allocations and
  /// every virtual address range.
  ~MulticastArena() = default;

  /// \brief Returns the multicast virtual address: kernel writes through
  /// it land in every team member's memory.
  [[nodiscard]] CUdeviceptr mc_ptr() const {
    return state_ ? state_->mc_va : 0;
  }

  /// \brief Returns device `i`'s local virtual address for reads.
  [[nodiscard]] std::span<const CUdeviceptr> local_ptrs() const {
    return state_ ? std::span<const CUdeviceptr>(state_->local_vas)
                  : std::span<const CUdeviceptr>();
  }

 private:
  // Record each successful acquisition immediately. A reservation may exist
  // without a mapping if the next driver call fails.
  struct State {
    explicit State(std::size_t bytes) : mapped_bytes(bytes) {}
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    ~State();

    std::size_t mapped_bytes;
    CUmemGenericAllocationHandle mc_handle = 0;
    CUdeviceptr mc_va = 0;
    bool mc_mapped = false;
    std::vector<CUmemGenericAllocationHandle> phys_handles;
    std::vector<CUdevice> bound_devices;
    std::vector<CUdeviceptr> local_vas;
    std::size_t local_mapped = 0;
  };

  explicit MulticastArena(std::unique_ptr<State> state)
      : state_(std::move(state)) {}

  std::unique_ptr<State> state_;
};

inline MulticastArena::State::~State() {
  const auto check = [](CUresult result, const char* operation) {
    const auto status = internal::CuStatus(result, operation);
    if (!status.ok()) {
      LOG(ERROR) << status;
    }
  };
  const auto release_va = [&](CUdeviceptr va, bool mapped) {
    if (mapped) {
      check(cuMemUnmap(va, mapped_bytes), "cuMemUnmap");
    }
    check(cuMemAddressFree(va, mapped_bytes), "cuMemAddressFree");
  };
  if (mc_va != 0) {
    release_va(mc_va, mc_mapped);
  }
  for (std::size_t i = 0; i < local_vas.size(); ++i) {
    release_va(local_vas[i], i < local_mapped);
  }
  for (CUdevice device : bound_devices) {
    check(cuMulticastUnbind(mc_handle, device, 0, mapped_bytes),
          "cuMulticastUnbind");
  }
  for (auto handle : phys_handles) {
    check(cuMemRelease(handle), "cuMemRelease");
  }
  if (mc_handle != 0) {
    check(cuMemRelease(mc_handle), "cuMemRelease");
  }
}

inline absl::StatusOr<std::optional<MulticastArena>> MulticastArena::New(
    std::span<const Device> devices, std::size_t size) {
  if (devices.size() < 2) {
    return std::optional<MulticastArena>(std::nullopt);
  }
  for (const Device& device : devices) {
    OPENINFER_RETURN_IF_ERROR(device.SetCurrent());
    int supported = 0;
    OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
        cuDeviceGetAttribute(&supported,
                             CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED,
                             static_cast<CUdevice>(device.ordinal())),
        "cuDeviceGetAttribute(MULTICAST_SUPPORTED)"));
    if (supported == 0) {
      return std::optional<MulticastArena>(std::nullopt);
    }
  }

  // Physical allocation properties (per device).
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;

  std::size_t dev_gran = 0;
  prop.location.id = devices.front().ordinal();
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemGetAllocationGranularity(&dev_gran, &prop,
                                    CU_MEM_ALLOC_GRANULARITY_RECOMMENDED),
      "cuMemGetAllocationGranularity"));

  // The multicast object: one logical `size` replicated over the team.
  CUmulticastObjectProp mc_prop = {};
  mc_prop.numDevices = static_cast<std::uint32_t>(devices.size());
  mc_prop.handleTypes = 0;  // CU_MEM_HANDLE_TYPE_NONE
  mc_prop.flags = 0;
  mc_prop.size = size;

  std::size_t mc_gran = 0;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMulticastGetGranularity(&mc_gran, &mc_prop,
                                CU_MULTICAST_GRANULARITY_RECOMMENDED),
      "cuMulticastGetGranularity"));
  const std::size_t granularity = std::max(dev_gran, mc_gran);
  OPENINFER_ASSIGN_OR_RETURN(const std::size_t mapped_bytes,
                             internal::RoundUpTo(size, granularity));
  mc_prop.size = mapped_bytes;

  auto state = std::make_unique<State>(mapped_bytes);
  state->phys_handles.reserve(devices.size());
  state->bound_devices.reserve(devices.size());
  state->local_vas.reserve(devices.size());
  CUmemGenericAllocationHandle mc_handle = 0;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMulticastCreate(&mc_handle, &mc_prop), "cuMulticastCreate"));
  state->mc_handle = mc_handle;
  for (const Device& device : devices) {
    OPENINFER_RETURN_IF_ERROR(device.SetCurrent());
    OPENINFER_RETURN_IF_ERROR(
        internal::CuStatus(cuMulticastAddDevice(mc_handle, device.ordinal()),
                           "cuMulticastAddDevice"));
  }

  for (const Device& device : devices) {
    OPENINFER_RETURN_IF_ERROR(device.SetCurrent());
    prop.location.id = device.ordinal();
    CUmemGenericAllocationHandle phys = 0;
    OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
        cuMemCreate(&phys, mapped_bytes, &prop, 0), "cuMemCreate"));
    state->phys_handles.push_back(phys);
    OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
        cuMulticastBindMem(mc_handle, 0, phys, 0, mapped_bytes, 0),
        "cuMulticastBindMem"));
    state->bound_devices.push_back(device.ordinal());

    CUdeviceptr va = 0;
    OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
        cuMemAddressReserve(&va, mapped_bytes, granularity, 0, 0),
        "cuMemAddressReserve"));
    state->local_vas.push_back(va);
    OPENINFER_RETURN_IF_ERROR(
        internal::CuStatus(cuMemMap(va, mapped_bytes, 0, phys, 0), "cuMemMap"));
    ++state->local_mapped;
    CUmemAccessDesc desc = {};
    desc.location = prop.location;
    desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
        cuMemSetAccess(va, mapped_bytes, &desc, 1), "cuMemSetAccess"));
  }

  // The multicast virtual address: multimem.st stores to this address
  // land in every bound device's physical memory.
  CUdeviceptr mc_va = 0;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemAddressReserve(&mc_va, mapped_bytes, granularity, 0, 0),
      "cuMemAddressReserve"));
  state->mc_va = mc_va;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemMap(mc_va, mapped_bytes, 0, mc_handle, 0), "cuMemMap"));
  state->mc_mapped = true;
  for (const Device& device : devices) {
    OPENINFER_RETURN_IF_ERROR(device.SetCurrent());
    CUmemAccessDesc desc = {};
    desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    desc.location.id = device.ordinal();
    desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
        cuMemSetAccess(mc_va, mapped_bytes, &desc, 1), "cuMemSetAccess"));
  }

  return std::optional<MulticastArena>(MulticastArena(std::move(state)));
}

}  // namespace openinfer::cuda

#endif  // OPENINFER_CUDA_MULTICAST_H_
