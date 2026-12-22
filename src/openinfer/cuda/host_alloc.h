#ifndef OPENINFER_CUDA_HOST_ALLOC_H_
#define OPENINFER_CUDA_HOST_ALLOC_H_

#include <cuda.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/base/logging.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/internal/error.h"
#include "openinfer/cuda/internal/size.h"
#include "openinfer/cuda/memory.h"
#include "openinfer/cuda/stream.h"

namespace openinfer::cuda {

/// \brief A page-locked host buffer of `T` elements.
///
/// `cuMemHostAlloc` with the portable flag: the memory is pinned for
/// asynchronous copies from any context, and 256-byte aligned. The buffer
/// keeps no context reference; a context must be current whenever the
/// buffer is created or destroyed.
///
/// The reference's page-locked `Box`/`Vec` collapse into this one type:
/// the element type rides the template parameter and staging buffers never
/// resize.
template <typename T>
class PageLockedBuffer {
 public:
  /// \brief Allocates `count` elements of page-locked memory.
  ///
  /// \param count Element count; may be zero (an empty span).
  ///
  /// \return The buffer, or `Internal` when the allocation fails.
  [[nodiscard]] static absl::StatusOr<PageLockedBuffer<T>> Alloc(
      std::size_t count);

  /// \brief Allocates `count` zeroed elements of page-locked memory.
  ///
  /// \param count Element count; `T` must be valid as an all-zero bit
  ///              pattern.
  [[nodiscard]] static absl::StatusOr<PageLockedBuffer<T>> Zeroed(
      std::size_t count);

  PageLockedBuffer(const PageLockedBuffer&) = delete;
  PageLockedBuffer& operator=(const PageLockedBuffer&) = delete;

  /// \brief Takes over the buffer; `other` is left empty.
  PageLockedBuffer(PageLockedBuffer&& other) noexcept;
  PageLockedBuffer& operator=(PageLockedBuffer&& other) noexcept;
  ~PageLockedBuffer();

  /// \brief Returns a view of the buffer contents.
  [[nodiscard]] std::span<T> data() { return std::span<T>(data_, count_); }

  /// \brief Returns a read-only view of the buffer contents.
  [[nodiscard]] std::span<const T> data() const {
    return std::span<const T>(data_, count_);
  }

  /// \brief Returns the element count.
  [[nodiscard]] std::size_t len() const { return count_; }

  /// \brief Returns the host pointer for copies.
  [[nodiscard]] void* host_ptr() const { return data_; }

 private:
  PageLockedBuffer(T* data, std::size_t count) : data_(data), count_(count) {}

  void Free();

  T* data_ = nullptr;
  std::size_t count_ = 0;
};

/// \brief A managed (unified) memory buffer of `T` elements.
///
/// `cuMemAllocManaged` with global attachment: the pointer is valid on the
/// host and on every device of the process, and the driver migrates pages
/// on access.
template <typename T>
class ManagedBuffer {
 public:
  /// \brief Allocates `count` elements of managed memory.
  ///
  /// \param count Element count; may be zero.
  ///
  /// \return The buffer, or `Internal` when the allocation fails.
  [[nodiscard]] static absl::StatusOr<ManagedBuffer<T>> Alloc(
      std::size_t count);

  ManagedBuffer(const ManagedBuffer&) = delete;
  ManagedBuffer& operator=(const ManagedBuffer&) = delete;

  /// \brief Takes over the buffer; `other` is left empty.
  ManagedBuffer(ManagedBuffer&& other) noexcept;
  ManagedBuffer& operator=(ManagedBuffer&& other) noexcept;
  ~ManagedBuffer();

  /// \brief Returns a view of the buffer contents.
  [[nodiscard]] std::span<T> data() { return std::span<T>(data_, count_); }

  /// \brief Returns a read-only view of the buffer contents.
  [[nodiscard]] std::span<const T> data() const {
    return std::span<const T>(data_, count_);
  }

  /// \brief Returns the element count.
  [[nodiscard]] std::size_t len() const { return count_; }

  /// \brief Returns the pointer, valid as a host and a device address.
  [[nodiscard]] void* ptr() const { return data_; }

  /// \brief Returns the address of the pointer for use as a kernel
  /// parameter.
  [[nodiscard]] void* kernel_param() const {
    return reinterpret_cast<void*>(const_cast<T**>(&data_));
  }

 private:
  ManagedBuffer(T* data, std::size_t count) : data_(data), count_(count) {}

  void Free();

  T* data_ = nullptr;
  std::size_t count_ = 0;
};

template <typename T>
absl::StatusOr<PageLockedBuffer<T>> PageLockedBuffer<T>::Alloc(
    std::size_t count) {
  OPENINFER_ASSIGN_OR_RETURN(const std::size_t bytes,
                             internal::CheckedBytes<T>(count));
  if (count == 0) {
    return PageLockedBuffer<T>(nullptr, 0);
  }
  void* ptr = nullptr;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemHostAlloc(&ptr, bytes,
                     static_cast<unsigned int>(CU_MEMHOSTALLOC_PORTABLE)),
      "cuMemHostAlloc"));
  return PageLockedBuffer<T>(static_cast<T*>(ptr), count);
}

template <typename T>
absl::StatusOr<PageLockedBuffer<T>> PageLockedBuffer<T>::Zeroed(
    std::size_t count) {
  OPENINFER_ASSIGN_OR_RETURN(PageLockedBuffer<T> buffer, Alloc(count));
  std::fill(buffer.data().begin(), buffer.data().end(), T{});
  return buffer;
}

template <typename T>
PageLockedBuffer<T>::PageLockedBuffer(PageLockedBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      count_(std::exchange(other.count_, 0)) {}

template <typename T>
PageLockedBuffer<T>& PageLockedBuffer<T>::operator=(
    PageLockedBuffer&& other) noexcept {
  if (this != &other) {
    Free();
    data_ = std::exchange(other.data_, nullptr);
    count_ = std::exchange(other.count_, 0);
  }
  return *this;
}

template <typename T>
PageLockedBuffer<T>::~PageLockedBuffer() {
  Free();
}

template <typename T>
void PageLockedBuffer<T>::Free() {
  if (data_ != nullptr) {
    const absl::Status free =
        internal::CuStatus(cuMemFreeHost(data_), "cuMemFreeHost");
    if (!free.ok()) {
      LOG(ERROR) << free;
    }
    data_ = nullptr;
  }
}

template <typename T>
absl::StatusOr<ManagedBuffer<T>> ManagedBuffer<T>::Alloc(std::size_t count) {
  OPENINFER_ASSIGN_OR_RETURN(const std::size_t bytes,
                             internal::CheckedBytes<T>(count));
  if (count == 0) {
    return ManagedBuffer<T>(nullptr, 0);
  }
  CUdeviceptr dptr = 0;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemAllocManaged(&dptr, bytes,
                        static_cast<unsigned int>(CU_MEM_ATTACH_GLOBAL)),
      "cuMemAllocManaged"));
  return ManagedBuffer<T>(reinterpret_cast<T*>(dptr), count);
}

template <typename T>
ManagedBuffer<T>::ManagedBuffer(ManagedBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      count_(std::exchange(other.count_, 0)) {}

template <typename T>
ManagedBuffer<T>& ManagedBuffer<T>::operator=(ManagedBuffer&& other) noexcept {
  if (this != &other) {
    Free();
    data_ = std::exchange(other.data_, nullptr);
    count_ = std::exchange(other.count_, 0);
  }
  return *this;
}

template <typename T>
ManagedBuffer<T>::~ManagedBuffer() {
  Free();
}

template <typename T>
void ManagedBuffer<T>::Free() {
  if (data_ != nullptr) {
    const absl::Status free = internal::CuStatus(
        cuMemFree_v2(reinterpret_cast<CUdeviceptr>(data_)), "cuMemFree");
    if (!free.ok()) {
      LOG(ERROR) << free;
    }
    data_ = nullptr;
  }
}

// Defined here because both DevBox and PageLockedBuffer are complete.
template <typename T>
absl::StatusOr<PageLockedBuffer<T>> DevBox<T>::ToPageLocked(
    const Stream& stream) const {
  OPENINFER_ASSIGN_OR_RETURN(PageLockedBuffer<T> buffer,
                             PageLockedBuffer<T>::Alloc(len_));
  OPENINFER_RETURN_IF_ERROR(
      stream
          .Memread<T>(device_ptr(),
                      std::span<T>(buffer.data().data(), buffer.len()))
          .status());
  OPENINFER_RETURN_IF_ERROR(stream.Sync());
  return buffer;
}

}  // namespace openinfer::cuda

#endif  // OPENINFER_CUDA_HOST_ALLOC_H_
