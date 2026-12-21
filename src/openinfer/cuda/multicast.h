#ifndef OPENINFER_CUDA_MULTICAST_H_
#define OPENINFER_CUDA_MULTICAST_H_

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/base/logging.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/device.h"
#include "openinfer/cuda/internal/error.h"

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
/// Requires `CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED` on every team
/// member; `New` returns `nullopt` when the host cannot multicast, and
/// the caller falls back to unicast peer writes.
class MulticastArena {
 public:
  /// \brief Allocates `size` bytes replicated across `devices`.
  ///
  /// \param devices The multicast team; every member must support
  ///                multicast.
  /// \param size    Buffer size in bytes; rounded up to the multicast
  ///                granularity.
  ///
  /// \return The arena, `nullopt` when multicast is unavailable on this
  ///         host, or `Internal` when a multicast step fails after the
  ///         support check.
  [[nodiscard]] static absl::StatusOr<std::optional<MulticastArena>> New(
      std::span<const Device> devices, std::size_t size);

  MulticastArena(const MulticastArena&) = delete;
  MulticastArena& operator=(const MulticastArena&) = delete;

  /// \brief Takes over the arena; `other` is left empty.
  MulticastArena(MulticastArena&& other) noexcept;
  MulticastArena& operator=(MulticastArena&& other) noexcept;

  /// \brief Releases the multicast object, the physical allocations and
  /// every virtual address range.
  ~MulticastArena();

  /// \brief Returns the multicast virtual address: kernel writes through
  /// it land in every team member's memory.
  [[nodiscard]] CUdeviceptr mc_ptr() const { return mc_va_; }

  /// \brief Returns device `i`'s local virtual address for reads.
  [[nodiscard]] std::span<const CUdeviceptr> local_ptrs() const {
    return std::span<const CUdeviceptr>(local_vas_);
  }

 private:
  MulticastArena(CUdeviceptr mc_va, std::vector<CUdeviceptr> local_vas,
                 std::size_t mapped_bytes,
                 CUmemGenericAllocationHandle mc_handle,
                 std::vector<CUmemGenericAllocationHandle> phys_handles)
      : mc_va_(mc_va),
        local_vas_(std::move(local_vas)),
        mapped_bytes_(mapped_bytes),
        mc_handle_(mc_handle),
        phys_handles_(std::move(phys_handles)) {}

  void Release();

  CUdeviceptr mc_va_ = 0;
  std::vector<CUdeviceptr> local_vas_;
  std::size_t mapped_bytes_ = 0;
  CUmemGenericAllocationHandle mc_handle_ = 0;
  std::vector<CUmemGenericAllocationHandle> phys_handles_;
};

namespace internal {

/// \brief Rounds `size` up to a multiple of `granularity`.
[[nodiscard]] inline std::size_t RoundUpTo(std::size_t size,
                                           std::size_t granularity) {
  CHECK_GT(granularity, 0);
  return ((size + granularity - 1) / granularity) * granularity;
}

}  // namespace internal

inline MulticastArena::MulticastArena(MulticastArena&& other) noexcept
    : mc_va_(std::exchange(other.mc_va_, 0)),
      local_vas_(std::move(other.local_vas_)),
      mapped_bytes_(std::exchange(other.mapped_bytes_, 0)),
      mc_handle_(std::exchange(other.mc_handle_, 0)),
      phys_handles_(std::move(other.phys_handles_)) {}

inline MulticastArena& MulticastArena::operator=(
    MulticastArena&& other) noexcept {
  if (this != &other) {
    Release();
    mc_va_ = std::exchange(other.mc_va_, 0);
    local_vas_ = std::move(other.local_vas_);
    mapped_bytes_ = std::exchange(other.mapped_bytes_, 0);
    mc_handle_ = std::exchange(other.mc_handle_, 0);
    phys_handles_ = std::move(other.phys_handles_);
  }
  return *this;
}

inline MulticastArena::~MulticastArena() { Release(); }

inline void MulticastArena::Release() {
  for (CUmemGenericAllocationHandle phys : phys_handles_) {
    const absl::Status release =
        internal::CuStatus(cuMemRelease(phys), "cuMemRelease");
    if (!release.ok()) {
      LOG(ERROR) << release;
    }
  }
  phys_handles_.clear();
  if (mc_handle_ != 0) {
    const absl::Status release =
        internal::CuStatus(cuMemRelease(mc_handle_), "cuMemRelease");
    if (!release.ok()) {
      LOG(ERROR) << release;
    }
    mc_handle_ = 0;
  }
  if (mc_va_ != 0) {
    const absl::Status free = internal::CuStatus(
        cuMemAddressFree(mc_va_, mapped_bytes_), "cuMemAddressFree");
    if (!free.ok()) {
      LOG(ERROR) << free;
    }
    mc_va_ = 0;
  }
  for (CUdeviceptr va : local_vas_) {
    const absl::Status unmap =
        internal::CuStatus(cuMemUnmap(va, mapped_bytes_), "cuMemUnmap");
    if (!unmap.ok()) {
      LOG(ERROR) << unmap;
    }
    const absl::Status free = internal::CuStatus(
        cuMemAddressFree(va, mapped_bytes_), "cuMemAddressFree");
    if (!free.ok()) {
      LOG(ERROR) << free;
    }
  }
  local_vas_.clear();
  mapped_bytes_ = 0;
}

inline absl::StatusOr<std::optional<MulticastArena>> MulticastArena::New(
    std::span<const Device> devices, std::size_t size) {
  if (devices.empty()) {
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
  const std::size_t mapped_bytes = internal::RoundUpTo(size, granularity);
  mc_prop.size = mapped_bytes;

  CUmemGenericAllocationHandle mc_handle = 0;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMulticastCreate(&mc_handle, &mc_prop), "cuMulticastCreate"));
  absl::Status add_result = absl::OkStatus();
  for (const Device& device : devices) {
    OPENINFER_RETURN_IF_ERROR(device.SetCurrent());
    add_result =
        internal::CuStatus(cuMulticastAddDevice(mc_handle, device.ordinal()),
                           "cuMulticastAddDevice");
    if (!add_result.ok()) {
      const absl::Status release =
          internal::CuStatus(cuMemRelease(mc_handle), "cuMemRelease");
      if (!release.ok()) {
        LOG(ERROR) << release;
      }
      return add_result;
    }
  }

  // Per-device physical allocation and local (read-side) mapping, bound
  // into the team object at offset zero.
  std::vector<CUmemGenericAllocationHandle> phys_handles;
  std::vector<CUdeviceptr> local_vas;
  phys_handles.reserve(devices.size());
  local_vas.reserve(devices.size());
  for (const Device& device : devices) {
    OPENINFER_RETURN_IF_ERROR(device.SetCurrent());
    prop.location.id = device.ordinal();
    CUmemGenericAllocationHandle phys = 0;
    OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
        cuMemCreate(&phys, mapped_bytes, &prop, 0), "cuMemCreate"));
    absl::Status bind = internal::CuStatus(
        cuMulticastBindMem(mc_handle, 0, phys, 0, mapped_bytes, 0),
        "cuMulticastBindMem");
    if (!bind.ok()) {
      const absl::Status release =
          internal::CuStatus(cuMemRelease(phys), "cuMemRelease");
      if (!release.ok()) {
        LOG(ERROR) << release;
      }
      return bind;
    }
    CUdeviceptr va = 0;
    OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
        cuMemAddressReserve(&va, mapped_bytes, granularity, 0, 0),
        "cuMemAddressReserve"));
    absl::Status map =
        internal::CuStatus(cuMemMap(va, mapped_bytes, 0, phys, 0), "cuMemMap");
    if (!map.ok()) {
      const absl::Status free = internal::CuStatus(
          cuMemAddressFree(va, mapped_bytes), "cuMemAddressFree");
      if (!free.ok()) {
        LOG(ERROR) << free;
      }
      const absl::Status release =
          internal::CuStatus(cuMemRelease(phys), "cuMemRelease");
      if (!release.ok()) {
        LOG(ERROR) << release;
      }
      return map;
    }
    CUmemAccessDesc desc = {};
    desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    desc.location.id = device.ordinal();
    desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    absl::Status access = internal::CuStatus(
        cuMemSetAccess(va, mapped_bytes, &desc, 1), "cuMemSetAccess");
    if (!access.ok()) {
      const absl::Status unmap =
          internal::CuStatus(cuMemUnmap(va, mapped_bytes), "cuMemUnmap");
      if (!unmap.ok()) {
        LOG(ERROR) << unmap;
      }
      const absl::Status free = internal::CuStatus(
          cuMemAddressFree(va, mapped_bytes), "cuMemAddressFree");
      if (!free.ok()) {
        LOG(ERROR) << free;
      }
      const absl::Status release =
          internal::CuStatus(cuMemRelease(phys), "cuMemRelease");
      if (!release.ok()) {
        LOG(ERROR) << release;
      }
      return access;
    }
    phys_handles.push_back(phys);
    local_vas.push_back(va);
  }

  // The multicast virtual address: multimem.st stores to this address
  // land in every bound device's physical memory.
  CUdeviceptr mc_va = 0;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemAddressReserve(&mc_va, mapped_bytes, granularity, 0, 0),
      "cuMemAddressReserve"));
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemMap(mc_va, mapped_bytes, 0, mc_handle, 0), "cuMemMap"));
  for (const Device& device : devices) {
    OPENINFER_RETURN_IF_ERROR(device.SetCurrent());
    CUmemAccessDesc desc = {};
    desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    desc.location.id = device.ordinal();
    desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
        cuMemSetAccess(mc_va, mapped_bytes, &desc, 1), "cuMemSetAccess"));
  }

  return std::optional<MulticastArena>(
      MulticastArena(mc_va, std::move(local_vas), mapped_bytes, mc_handle,
                     std::move(phys_handles)));
}

}  // namespace openinfer::cuda

#endif  // OPENINFER_CUDA_MULTICAST_H_
