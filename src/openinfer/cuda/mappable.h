#ifndef OPENINFER_CUDA_MAPPABLE_H_
#define OPENINFER_CUDA_MAPPABLE_H_

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/base/logging.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/device.h"
#include "openinfer/cuda/internal/context.h"
#include "openinfer/cuda/internal/error.h"
#include "openinfer/cuda/internal/size.h"
#include "openinfer/cuda/stream.h"

namespace openinfer::cuda {

/// \brief Virtual memory management access modes for a mapping.
enum class Access {
  kNone,
  kRead,
  kReadWrite,
};

/// \brief A device buffer allocated through the virtual memory management
/// API.
///
/// Reserves a virtual address range, creates a physical allocation and
/// maps it, granting read-write access to the owning device. The mapping
/// can be re-permissioned per device (`SetAccessForDevice`), which is how
/// peer-visible staging buffers are built.
///
/// Dropping the box unmaps the range, frees the physical allocation and
/// releases the address range.
template <typename T>
class MappedBox {
 public:
  using value_type = T;

  /// \brief Allocates `count` elements of virtual-address-managed device
  /// memory on device `device_ordinal`.
  ///
  /// \param device_ordinal The device the physical allocation lives on.
  /// \param count          Element count; the allocation is rounded up to
  ///                       the driver's granularity.
  ///
  /// \return The box, or `Internal` when any VMM step fails.
  [[nodiscard]] static absl::StatusOr<MappedBox<T>> Alloc(int device_ordinal,
                                                          std::size_t count);

  MappedBox(const MappedBox&) = delete;
  MappedBox& operator=(const MappedBox&) = delete;

  /// \brief Takes over the mapping; `other` is left empty.
  MappedBox(MappedBox&& other) noexcept;
  MappedBox& operator=(MappedBox&& other) noexcept;
  ~MappedBox();

  /// \brief Returns the mapped device pointer.
  [[nodiscard]] CUdeviceptr device_ptr() const { return reserved_ptr_; }

  /// \brief Returns the element count as allocated (unrounded).
  [[nodiscard]] std::size_t len() const { return count_; }

  /// \brief Returns whether the box holds no elements.
  [[nodiscard]] bool empty() const { return count_ == 0; }

  /// \brief Returns the address of the device pointer for use as a kernel
  /// parameter.
  [[nodiscard]] void* kernel_param() const {
    return const_cast<CUdeviceptr*>(&reserved_ptr_);
  }

  /// \brief Changes the access permissions of the mapping for `device`.
  ///
  /// \param device The device whose access changes.
  /// \param access The new permissions.
  [[nodiscard]] absl::Status SetAccessForDevice(const Device& device,
                                                Access access) const;

 private:
  MappedBox(CUdeviceptr reserved_ptr, std::size_t mapped_bytes,
            CUmemGenericAllocationHandle handle, std::size_t count)
      : reserved_ptr_(reserved_ptr),
        mapped_bytes_(mapped_bytes),
        handle_(handle),
        count_(count) {}

  absl::Status SetAccess(int device_ordinal, Access access) const;
  void Unmap();

  CUdeviceptr reserved_ptr_ = 0;
  std::size_t mapped_bytes_ = 0;
  CUmemGenericAllocationHandle handle_ = 0;
  std::size_t count_ = 0;
};

namespace internal {

/// \brief Fills a `CUmemAllocationProp` for a pinned device allocation on
/// `device_ordinal`.
[[nodiscard]] inline CUmemAllocationProp DeviceAllocationProp(
    int device_ordinal) {
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device_ordinal;
  prop.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_NONE;
  return prop;
}

/// \brief Returns the minimum allocation granularity for `prop`.
[[nodiscard]] inline absl::StatusOr<std::size_t> AllocationGranularity(
    const CUmemAllocationProp& prop) {
  std::size_t granularity = 0;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemGetAllocationGranularity(&granularity, &prop,
                                    CU_MEM_ALLOC_GRANULARITY_MINIMUM),
      "cuMemGetAllocationGranularity"));
  return granularity;
}

}  // namespace internal

template <typename T>
absl::StatusOr<MappedBox<T>> MappedBox<T>::Alloc(int device_ordinal,
                                                 std::size_t count) {
  OPENINFER_ASSIGN_OR_RETURN(const std::size_t bytes,
                             internal::CheckedBytes<T>(count));
  const CUmemAllocationProp prop =
      internal::DeviceAllocationProp(device_ordinal);
  OPENINFER_ASSIGN_OR_RETURN(std::size_t granularity,
                             internal::AllocationGranularity(prop));
  OPENINFER_ASSIGN_OR_RETURN(const std::size_t mapped_bytes,
                             internal::RoundUpTo(bytes, granularity));

  CUdeviceptr reserved_ptr = 0;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemAddressReserve(&reserved_ptr, mapped_bytes, 0, 0, 0),
      "cuMemAddressReserve"));

  CUmemGenericAllocationHandle handle = 0;
  absl::Status create = internal::CuStatus(
      cuMemCreate(&handle, mapped_bytes, &prop, 0), "cuMemCreate");
  if (!create.ok()) {
    const absl::Status release = internal::CuStatus(
        cuMemAddressFree(reserved_ptr, mapped_bytes), "cuMemAddressFree");
    if (!release.ok()) {
      LOG(ERROR) << release;
    }
    return create;
  }

  absl::Status map = internal::CuStatus(
      cuMemMap(reserved_ptr, mapped_bytes, 0, handle, 0), "cuMemMap");
  if (!map.ok()) {
    const absl::Status release =
        internal::CuStatus(cuMemRelease(handle), "cuMemRelease");
    if (!release.ok()) {
      LOG(ERROR) << release;
    }
    const absl::Status free = internal::CuStatus(
        cuMemAddressFree(reserved_ptr, mapped_bytes), "cuMemAddressFree");
    if (!free.ok()) {
      LOG(ERROR) << free;
    }
    return map;
  }

  MappedBox<T> box(reserved_ptr, mapped_bytes, handle, count);
  absl::Status access = box.SetAccess(device_ordinal, Access::kReadWrite);
  if (!access.ok()) {
    box.Unmap();
    return access;
  }
  return box;
}

template <typename T>
MappedBox<T>::MappedBox(MappedBox&& other) noexcept
    : reserved_ptr_(std::exchange(other.reserved_ptr_, 0)),
      mapped_bytes_(std::exchange(other.mapped_bytes_, 0)),
      handle_(std::exchange(other.handle_, 0)),
      count_(std::exchange(other.count_, 0)) {}

template <typename T>
MappedBox<T>& MappedBox<T>::operator=(MappedBox&& other) noexcept {
  if (this != &other) {
    Unmap();
    reserved_ptr_ = std::exchange(other.reserved_ptr_, 0);
    mapped_bytes_ = std::exchange(other.mapped_bytes_, 0);
    handle_ = std::exchange(other.handle_, 0);
    count_ = std::exchange(other.count_, 0);
  }
  return *this;
}

template <typename T>
MappedBox<T>::~MappedBox() {
  Unmap();
}

template <typename T>
void MappedBox<T>::Unmap() {
  if (reserved_ptr_ == 0) {
    return;
  }
  const absl::Status unmap = internal::CuStatus(
      cuMemUnmap(reserved_ptr_, mapped_bytes_), "cuMemUnmap");
  if (!unmap.ok()) {
    LOG(ERROR) << unmap;
  }
  const absl::Status free = internal::CuStatus(
      cuMemAddressFree(reserved_ptr_, mapped_bytes_), "cuMemAddressFree");
  if (!free.ok()) {
    LOG(ERROR) << free;
  }
  if (handle_ != 0) {
    const absl::Status release =
        internal::CuStatus(cuMemRelease(handle_), "cuMemRelease");
    if (!release.ok()) {
      LOG(ERROR) << release;
    }
    handle_ = 0;
  }
  reserved_ptr_ = 0;
}

template <typename T>
absl::Status MappedBox<T>::SetAccess(int device_ordinal, Access access) const {
  CUmemAccessDesc desc = {};
  desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  desc.location.id = device_ordinal;
  switch (access) {
    case Access::kNone:
      desc.flags = CU_MEM_ACCESS_FLAGS_PROT_NONE;
      break;
    case Access::kRead:
      desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READ;
      break;
    case Access::kReadWrite:
      desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
      break;
  }
  return internal::CuStatus(
      cuMemSetAccess(reserved_ptr_, mapped_bytes_, &desc, 1), "cuMemSetAccess");
}

template <typename T>
absl::Status MappedBox<T>::SetAccessForDevice(const Device& device,
                                              Access access) const {
  return SetAccess(device.ordinal(), access);
}

// Stream member templates that return MappedBox; declared in stream.h and
// defined here because MappedBox is complete only in this header.
template <typename T>
absl::StatusOr<MappedBox<T>> Stream::AllocMappedFromSlice(
    std::span<const T> values) const {
  OPENINFER_ASSIGN_OR_RETURN(
      MappedBox<T> box,
      MappedBox<T>::Alloc(context()->device(), values.size()));
  OPENINFER_RETURN_IF_ERROR(context()->SetCurrent());
  OPENINFER_RETURN_IF_ERROR(
      internal::CuStatus(cuMemcpyHtoDAsync_v2(box.device_ptr(), values.data(),
                                              values.size_bytes(), handle()),
                         "cuMemcpyHtoDAsync_v2"));
  return box;
}

template <typename T>
absl::StatusOr<MappedBox<T>> Stream::CallocMapped(std::size_t count) const {
  OPENINFER_ASSIGN_OR_RETURN(MappedBox<T> box,
                             MappedBox<T>::Alloc(context()->device(), count));
  OPENINFER_RETURN_IF_ERROR(context()->SetCurrent());
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemsetD8Async(box.device_ptr(), 0, sizeof(T) * box.len(), handle()),
      "cuMemsetD8Async"));
  return box;
}

}  // namespace openinfer::cuda

#endif  // OPENINFER_CUDA_MAPPABLE_H_
