#ifndef OPENINFER_CUDA_MEMORY_H_
#define OPENINFER_CUDA_MEMORY_H_

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/base/logging.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/internal/context.h"
#include "openinfer/cuda/internal/error.h"
#include "openinfer/cuda/internal/size.h"
#include "openinfer/cuda/stream.h"

namespace openinfer::cuda {

template <typename T>
class PageLockedBuffer;
template <typename T>
class DevSlice;

/// \brief A CUDA device allocation of `T` elements.
///
/// Allocations come from the stream-ordered memory pool by default
/// (`cuMemAllocAsync`) or from a plain `cuMemAlloc` when created with
/// `WithBacking(..., sync_backed)` — plain allocations are peer-mappable on
/// hosts where pool memory is not, at the cost of synchronous alloc/free.
///
/// Pool frees are queued on the allocating stream, which the box keeps alive.
/// Before destroying a box used on other streams, synchronize those streams
/// or make the allocating stream wait on their completion events.
///
/// Thread safety: const access only; the destructor must not race any
/// other use.
template <typename T>
class DevBox {
 public:
  using value_type = T;

  /// \brief Allocates `bytes` bytes of pool memory on `stream`.
  ///
  /// \param stream The stream the allocation is ordered on.
  /// \param bytes  Allocation size in bytes.
  ///
  /// \return The box, or `Internal` when the allocation fails.
  [[nodiscard]] static absl::StatusOr<DevBox<T>> WithBacking(
      const Stream& stream, std::size_t bytes, bool sync_backed);

  DevBox(const DevBox&) = delete;
  DevBox& operator=(const DevBox&) = delete;

  /// \brief Takes over the allocation; `other` is left empty.
  DevBox(DevBox&& other) noexcept;
  DevBox& operator=(DevBox&& other) noexcept;
  ~DevBox();

  /// \brief Returns the device pointer.
  [[nodiscard]] CUdeviceptr device_ptr() const { return dptr_; }

  /// \brief Returns the element count.
  [[nodiscard]] std::size_t len() const { return len_; }

  /// \brief Returns whether the box holds no elements.
  [[nodiscard]] bool empty() const { return len_ == 0; }

  /// \brief Returns the address of the device pointer for use as a kernel
  /// parameter.
  [[nodiscard]] void* kernel_param() const {
    return const_cast<CUdeviceptr*>(&dptr_);
  }

  /// \brief Returns a non-owning view of the `[start, end)` element range.
  [[nodiscard]] DevSlice<T> Slice(std::size_t start, std::size_t end) const;

  /// \brief Copies the box contents to host memory.
  ///
  /// \param stream The stream the copy is ordered on; synchronised before
  ///               returning.
  ///
  /// \return The box contents as bytes.
  [[nodiscard]] absl::StatusOr<std::vector<std::uint8_t>> ToHostBytes(
      const Stream& stream) const;

  /// \brief Copies the box contents into a page-locked host buffer.
  ///
  /// Defined in `openinfer/cuda/host_alloc.h`; include it to use this
  /// method.
  ///
  /// \param stream The stream the copy is ordered on; synchronised before
  ///               returning.
  ///
  /// \return The page-locked buffer holding the box contents.
  [[nodiscard]] absl::StatusOr<PageLockedBuffer<T>> ToPageLocked(
      const Stream& stream) const;

 private:
  DevBox(CUdeviceptr dptr, std::size_t len, bool sync_backed,
         std::shared_ptr<internal::StreamState> stream)
      : dptr_(dptr),
        len_(len),
        sync_backed_(sync_backed),
        stream_(std::move(stream)) {}

  void Free();

  CUdeviceptr dptr_ = 0;
  std::size_t len_ = 0;
  bool sync_backed_ = false;
  std::shared_ptr<internal::StreamState> stream_;
};

/// \brief A non-owning view of device memory starting at a device pointer.
///
/// The slice keeps no reference to the box it came from: the box must
/// outlive every use. Kernel parameters take the address of the slice's
/// device pointer, so a slice used as a parameter must itself outlive the
/// launch.
template <typename T>
class DevSlice {
 public:
  using value_type = T;

  DevSlice(CUdeviceptr dptr, std::size_t len) : dptr_(dptr), len_(len) {}

  /// \brief Returns the device pointer of the first element.
  [[nodiscard]] CUdeviceptr device_ptr() const { return dptr_; }

  /// \brief Returns the element count.
  [[nodiscard]] std::size_t len() const { return len_; }

  /// \brief Returns the address of the device pointer for use as a kernel
  /// parameter.
  [[nodiscard]] void* kernel_param() const {
    return const_cast<CUdeviceptr*>(&dptr_);
  }

 private:
  CUdeviceptr dptr_;
  std::size_t len_;
};

/// \brief Page-locks a host memory range for the lifetime of the guard.
///
/// Registration is `PORTABLE | READ_ONLY`: usable with any context of the
/// process, and the kernel side must not write it. Release the guard
/// before the memory it covers goes away.
template <typename T>
class PageLockGuard {
 public:
  /// \brief Registers `data` with the driver.
  ///
  /// \param data The host range to page-lock; it must outlive the guard.
  ///
  /// \return The guard, or `Internal` when registration fails (an
  ///         already-registered range among them).
  [[nodiscard]] static absl::StatusOr<PageLockGuard<T>> Lock(std::span<T> data);

  PageLockGuard(const PageLockGuard&) = delete;
  PageLockGuard& operator=(const PageLockGuard&) = delete;

  /// \brief Takes over the registration; `other` is left empty.
  PageLockGuard(PageLockGuard&& other) noexcept;
  PageLockGuard& operator=(PageLockGuard&& other) noexcept;
  ~PageLockGuard();

 private:
  explicit PageLockGuard(T* data) : data_(data) {}

  void Unlock();

  T* data_ = nullptr;
};

template <typename T>
absl::StatusOr<DevBox<T>> DevBox<T>::WithBacking(const Stream& stream,
                                                 std::size_t bytes,
                                                 bool sync_backed) {
  CUdeviceptr dptr = 0;
  OPENINFER_RETURN_IF_ERROR(stream.context()->SetCurrent());
  if (sync_backed) {
    OPENINFER_RETURN_IF_ERROR(
        internal::CuStatus(cuMemAlloc_v2(&dptr, bytes), "cuMemAlloc"));
  } else {
    OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
        cuMemAllocAsync(&dptr, bytes, stream.handle()), "cuMemAllocAsync"));
  }
  return DevBox<T>(dptr, bytes / sizeof(T), sync_backed, stream.state_);
}

template <typename T>
DevBox<T>::DevBox(DevBox&& other) noexcept
    : dptr_(std::exchange(other.dptr_, 0)),
      len_(std::exchange(other.len_, 0)),
      sync_backed_(std::exchange(other.sync_backed_, false)),
      stream_(std::move(other.stream_)) {}

template <typename T>
DevBox<T>& DevBox<T>::operator=(DevBox&& other) noexcept {
  if (this != &other) {
    Free();
    dptr_ = std::exchange(other.dptr_, 0);
    len_ = std::exchange(other.len_, 0);
    sync_backed_ = std::exchange(other.sync_backed_, false);
    stream_ = std::move(other.stream_);
  }
  return *this;
}

template <typename T>
DevBox<T>::~DevBox() {
  Free();
}

template <typename T>
void DevBox<T>::Free() {
  if (dptr_ == 0 || stream_ == nullptr) {
    return;
  }
  auto current = ScopedContext::Push(stream_->context);
  if (!current.ok()) {
    LOG(ERROR) << current.status();
    return;
  }
  const absl::Status free =
      sync_backed_ ? internal::CuStatus(cuMemFree_v2(dptr_), "cuMemFree")
                   : internal::CuStatus(cuMemFreeAsync(dptr_, stream_->stream),
                                        "cuMemFreeAsync");
  if (!free.ok()) {
    LOG(ERROR) << free;
  }
}

template <typename T>
DevSlice<T> DevBox<T>::Slice(std::size_t start, std::size_t end) const {
  CHECK_LE(start, end);
  CHECK_LE(end, len_);
  const CUdeviceptr dptr = dptr_ + static_cast<CUdeviceptr>(start * sizeof(T));
  return DevSlice<T>(dptr, end - start);
}

template <typename T>
absl::StatusOr<std::vector<std::uint8_t>> DevBox<T>::ToHostBytes(
    const Stream& stream) const {
  std::vector<std::uint8_t> bytes(len_ * sizeof(T));
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemcpyDtoHAsync_v2(bytes.data(), dptr_, bytes.size(), stream.handle()),
      "cuMemcpyDtoHAsync_v2"));
  OPENINFER_RETURN_IF_ERROR(stream.Sync());
  return bytes;
}

template <typename T>
absl::StatusOr<PageLockGuard<T>> PageLockGuard<T>::Lock(std::span<T> data) {
  const unsigned int flags = static_cast<unsigned int>(
      CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_READ_ONLY);
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemHostRegister_v2(data.data(), data.size_bytes(), flags),
      "cuMemHostRegister"));
  return PageLockGuard<T>(data.data());
}

template <typename T>
PageLockGuard<T>::PageLockGuard(PageLockGuard&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)) {}

template <typename T>
PageLockGuard<T>& PageLockGuard<T>::operator=(PageLockGuard&& other) noexcept {
  if (this != &other) {
    Unlock();
    data_ = std::exchange(other.data_, nullptr);
  }
  return *this;
}

template <typename T>
PageLockGuard<T>::~PageLockGuard() {
  Unlock();
}

template <typename T>
void PageLockGuard<T>::Unlock() {
  if (data_ != nullptr) {
    const absl::Status unlock =
        internal::CuStatus(cuMemHostUnregister(data_), "cuMemHostUnregister");
    if (!unlock.ok()) {
      LOG(ERROR) << unlock;
    }
    data_ = nullptr;
  }
}

// Stream member templates that return DevBox; declared in stream.h and
// defined here because DevBox is complete only in this header.
template <typename T>
absl::StatusOr<DevBox<T>> Stream::AllocFromSlice(
    std::span<const T> values) const {
  OPENINFER_ASSIGN_OR_RETURN(
      DevBox<T> box, DevBox<T>::WithBacking(*this, values.size_bytes(), false));
  OPENINFER_RETURN_IF_ERROR(
      internal::CuStatus(cuMemcpyHtoDAsync_v2(box.device_ptr(), values.data(),
                                              values.size_bytes(), handle()),
                         "cuMemcpyHtoDAsync_v2"));
  return box;
}

template <typename T>
absl::StatusOr<DevBox<T>> Stream::Calloc(std::size_t count) const {
  OPENINFER_ASSIGN_OR_RETURN(const std::size_t bytes,
                             internal::CheckedBytes<T>(count));
  OPENINFER_ASSIGN_OR_RETURN(DevBox<T> box,
                             DevBox<T>::WithBacking(*this, bytes, false));
  OPENINFER_RETURN_IF_ERROR(
      internal::CuStatus(cuMemsetD8Async(box.device_ptr(), 0, bytes, handle()),
                         "cuMemsetD8Async"));
  return box;
}

template <typename T>
absl::StatusOr<DevBox<T>> Stream::CallocDevice(std::size_t count) const {
  OPENINFER_ASSIGN_OR_RETURN(const std::size_t bytes,
                             internal::CheckedBytes<T>(count));
  OPENINFER_ASSIGN_OR_RETURN(DevBox<T> box,
                             DevBox<T>::WithBacking(*this, bytes, true));
  OPENINFER_RETURN_IF_ERROR(
      internal::CuStatus(cuMemsetD8Async(box.device_ptr(), 0, bytes, handle()),
                         "cuMemsetD8Async"));
  return box;
}

}  // namespace openinfer::cuda

#endif  // OPENINFER_CUDA_MEMORY_H_
