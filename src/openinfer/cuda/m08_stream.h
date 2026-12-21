#ifndef OPENINFER_CUDA_STREAM_H_
#define OPENINFER_CUDA_STREAM_H_

#include <cuda.h>

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/base/logging.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/internal/context.h"

namespace openinfer::cuda {

template <typename T>
class DevBox;
template <typename T>
class MappedBox;
class CapturedGraph;
class Event;
class Stream;

/// \brief Concept for device buffers that expose a device pointer and an
/// element count: `DevBox<T>`, `DevSlice<T>`, `MappedBox<T>`.
template <typename B>
concept BoxLike = requires(const B b) {
  typename B::value_type;
  { b.device_ptr() } -> std::same_as<CUdeviceptr>;
  { b.len() } -> std::same_as<std::size_t>;
};

/// \brief Concept for a device buffer whose element type is `T`.
template <typename B, typename T>
concept BoxOf = BoxLike<B> && std::same_as<typename B::value_type, T>;

/// \brief A CUDA stream with its owning context.
///
/// All work-issuing methods enqueue asynchronously; `Sync` is the blocking
/// escape hatch. Memory helpers that return a `DevBox` or `MappedBox` are
/// declared here and defined in `openinfer/cuda/memory.h` and
/// `openinfer/cuda/mappable.h`; include those headers to use them.
///
/// Thread safety: a stream may be used from any thread that holds the
/// current context, but work ordering is only guaranteed for operations
/// issued in program order.
class Stream {
 public:
  /// \brief Creates a non-blocking stream in the given context.
  ///
  /// \param context The context the stream is created in; also made
  ///                current on the calling thread.
  ///
  /// \return The stream, or `Internal` when creation fails.
  [[nodiscard]] static absl::StatusOr<Stream> New(
      std::shared_ptr<internal::Context> context);

  /// \brief The empty (moved-from) stream: no handle, no context. Only
  /// destruction and assignment are valid.
  Stream() = default;

  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;

  /// \brief Takes over the stream handle; `other` is left empty.
  Stream(Stream&& other) noexcept;
  Stream& operator=(Stream&& other) noexcept;
  ~Stream();

  /// \brief Returns the raw stream handle.
  [[nodiscard]] CUstream handle() const { return stream_; }

  /// \brief Returns the context this stream was created in.
  [[nodiscard]] const std::shared_ptr<internal::Context>& context() const {
    return context_;
  }

  /// \brief Waits for all outstanding work on the stream.
  ///
  /// \return `Internal` on a driver failure.
  [[nodiscard]] absl::Status Sync() const;

  /// \brief Records `event` on this stream. Asynchronous: the record
  /// happens once earlier work in the stream completes.
  [[nodiscard]] absl::Status RecordEvent(const Event& event) const;
  /// \brief Records `event` as an external event during graph capture.
  [[nodiscard]] absl::Status RecordEventExternal(const Event& event) const;
  /// \brief Makes this stream wait for `event`.
  [[nodiscard]] absl::Status WaitEvent(const Event& event) const;
  /// \brief Makes this stream wait for `event` as an external event during
  /// graph capture.
  [[nodiscard]] absl::Status WaitEventExternal(const Event& event) const;

  /// \brief Returns whether the stream is currently capturing to a graph.
  [[nodiscard]] absl::StatusOr<bool> IsCapturing() const;

  /// \brief Begins capturing work issued to this stream.
  ///
  /// Uses thread-local capture mode so independent captures on other
  /// streams of the same thread do not interfere.
  [[nodiscard]] absl::Status BeginCapture() const;

  /// \brief Ends a capture started with `BeginCapture`.
  ///
  /// All work forked onto other streams must have rejoined this stream
  /// through events first. Defined in `openinfer/cuda/graph.h`; include it
  /// to use this method.
  [[nodiscard]] absl::StatusOr<CapturedGraph> EndCapture() const;

  /// \brief Allocates a `DevBox` and fills it from `values` on this stream.
  ///
  /// \param values The source data; it must stay valid until the copy
  ///               completes (synchronise this stream first).
  ///
  /// \return The box, or `Internal` on an allocation or copy failure.
  template <typename T>
  [[nodiscard]] absl::StatusOr<DevBox<T>> AllocFromSlice(
      std::span<const T> values) const;

  /// \brief Allocates a `MappedBox` and fills it from `values` on this
  /// stream. Defined in `openinfer/cuda/mappable.h`.
  template <typename T>
  [[nodiscard]] absl::StatusOr<MappedBox<T>> AllocMappedFromSlice(
      std::span<const T> values) const;

  /// \brief Allocates a zeroed `DevBox` of `count` elements on this stream.
  ///
  /// \param count Element count; `T` must be valid as an all-zero bit
  ///              pattern.
  template <typename T>
  [[nodiscard]] absl::StatusOr<DevBox<T>> Calloc(std::size_t count) const;

  /// \brief Allocates a zeroed `DevBox` backed by a plain `cuMemAlloc`
  /// allocation (peer-mappable where pool memory is not). Defined in
  /// `openinfer/cuda/memory.h`.
  template <typename T>
  [[nodiscard]] absl::StatusOr<DevBox<T>> CallocDevice(std::size_t count) const;

  /// \brief Allocates a zeroed `MappedBox` of `count` elements. Defined in
  /// `openinfer/cuda/mappable.h`.
  template <typename T>
  [[nodiscard]] absl::StatusOr<MappedBox<T>> CallocMapped(
      std::size_t count) const;

  /// \brief Copies `data` into device memory at `dst` on this stream.
  ///
  /// \param dst  Destination device address; must be writable for
  ///             `data.size()` bytes and stay valid until completion.
  /// \param data Source bytes; must stay valid until completion.
  [[nodiscard]] absl::Status LoadHostSlice(
      CUdeviceptr dst, std::span<const std::uint8_t> data) const;

  /// \brief Copies `src` into `dst`, clipped to the box length.
  ///
  /// \param dst    Destination box.
  /// \param src    Source elements; must stay valid until completion.
  /// \param offset Element offset into `dst`; defaults to zero.
  ///
  /// \return The element count copied.
  template <typename T, BoxOf<T> B>
  [[nodiscard]] absl::StatusOr<std::size_t> Write(
      const B& dst, std::span<const T> src,
      std::optional<std::size_t> offset = std::nullopt) const;

  /// \brief Fills `count` bytes of `value` at `dst` starting at `start`
  /// elements.
  template <typename T>
  [[nodiscard]] absl::StatusOr<std::size_t> Memset(DevBox<T>& dst,
                                                   std::size_t start,
                                                   std::size_t count,
                                                   std::uint8_t value) const;

  /// \brief Zeroes `count` bytes at `dptr` on this stream.
  [[nodiscard]] absl::StatusOr<std::size_t> Memzero(CUdeviceptr dptr,
                                                    std::size_t count) const;

  /// \brief Fills `count` 16-bit elements at `dptr` with `value`.
  [[nodiscard]] absl::StatusOr<std::size_t> MemsetD16(CUdeviceptr dptr,
                                                      std::uint16_t value,
                                                      std::size_t count) const;

  /// \brief Copies `count` bytes from device address `dptr` into `dst`.
  ///
  /// \param dptr Source device address; valid and stable until completion.
  /// \param dst  Destination host buffer; stable until completion.
  ///
  /// \return The element count read.
  template <typename T>
  [[nodiscard]] absl::StatusOr<std::size_t> Memread(CUdeviceptr dptr,
                                                    std::span<T> dst) const;

  /// \brief Copies `src` to device address `dptr` on this stream.
  template <typename T>
  [[nodiscard]] absl::StatusOr<std::size_t> Memwrite(
      CUdeviceptr dptr, std::span<const T> src) const;

  /// \brief Copies the contents of `src` into `dst`, clipped to `limit`
  /// elements. Both buffers must be device memory.
  template <typename T, BoxOf<T> S, BoxOf<T> D>
  [[nodiscard]] absl::Status Memcpy(const S& src, const D& dst,
                                    std::optional<std::size_t> limit) const;

 private:
  explicit Stream(CUstream stream, std::shared_ptr<internal::Context> context)
      : stream_(stream), context_(std::move(context)) {}

  void Destroy();

  CUstream stream_ = nullptr;
  std::shared_ptr<internal::Context> context_;
};

inline Stream::Stream(Stream&& other) noexcept
    : stream_(std::exchange(other.stream_, nullptr)),
      context_(std::move(other.context_)) {}

inline Stream& Stream::operator=(Stream&& other) noexcept {
  if (this != &other) {
    Destroy();
    stream_ = std::exchange(other.stream_, nullptr);
    context_ = std::move(other.context_);
  }
  return *this;
}

inline Stream::~Stream() { Destroy(); }

inline void Stream::Destroy() {
  // Destroying a stream with outstanding work returns immediately; the
  // driver releases the stream's resources once the work completes.
  if (stream_ != nullptr) {
    const absl::Status destroy =
        internal::CuStatus(cuStreamDestroy(stream_), "cuStreamDestroy");
    if (!destroy.ok()) {
      LOG(ERROR) << destroy;
    }
    stream_ = nullptr;
  }
}

inline absl::Status Stream::Sync() const {
  return internal::CuStatus(cuStreamSynchronize(stream_),
                            "cuStreamSynchronize");
}

inline absl::StatusOr<Stream> Stream::New(
    std::shared_ptr<internal::Context> context) {
  CUstream stream = nullptr;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate"));
  return Stream(stream, std::move(context));
}

inline absl::StatusOr<bool> Stream::IsCapturing() const {
  CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
  absl::Status result = internal::CuStatus(
      cuStreamIsCapturing(stream_, &status), "cuStreamIsCapturing");
  if (!result.ok()) {
    return result;
  }
  return status == CU_STREAM_CAPTURE_STATUS_ACTIVE;
}

inline absl::Status Stream::BeginCapture() const {
  OPENINFER_RETURN_IF_ERROR(context()->SetCurrent());
  return internal::CuStatus(
      cuStreamBeginCapture_v2(stream_, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
      "cuStreamBeginCapture");
}

inline absl::Status Stream::LoadHostSlice(
    CUdeviceptr dst, std::span<const std::uint8_t> data) const {
  return internal::CuStatus(
      cuMemcpyHtoDAsync_v2(dst, data.data(), data.size(), stream_),
      "cuMemcpyHtoDAsync_v2");
}

inline absl::StatusOr<std::size_t> Stream::Memzero(CUdeviceptr dptr,
                                                   std::size_t count) const {
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemsetD8Async(dptr, 0, count, stream_), "cuMemsetD8Async"));
  return count;
}

inline absl::StatusOr<std::size_t> Stream::MemsetD16(CUdeviceptr dptr,
                                                     std::uint16_t value,
                                                     std::size_t count) const {
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemsetD16Async(dptr, value, count, stream_), "cuMemsetD16Async"));
  return count;
}

template <typename T>
absl::StatusOr<std::size_t> Stream::Memread(CUdeviceptr dptr,
                                            std::span<T> dst) const {
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemcpyDtoHAsync_v2(dst.data(), dptr, dst.size_bytes(), stream_),
      "cuMemcpyDtoHAsync_v2"));
  return dst.size();
}

template <typename T>
absl::StatusOr<std::size_t> Stream::Memwrite(CUdeviceptr dptr,
                                             std::span<const T> src) const {
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemcpyHtoDAsync_v2(dptr, src.data(), src.size_bytes(), stream_),
      "cuMemcpyHtoDAsync_v2"));
  return src.size();
}

template <typename T, BoxOf<T> B>
absl::StatusOr<std::size_t> Stream::Write(
    const B& dst, std::span<const T> src,
    std::optional<std::size_t> offset) const {
  const std::size_t element_offset = offset.value_or(0);
  const std::size_t count = std::min(
      dst.len() < element_offset ? 0 : dst.len() - element_offset, src.size());
  const CUdeviceptr dst_ptr =
      dst.device_ptr() + static_cast<CUdeviceptr>(element_offset * sizeof(T));
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemcpyHtoDAsync_v2(dst_ptr, src.data(), count * sizeof(T), stream_),
      "cuMemcpyHtoDAsync_v2"));
  return count;
}

template <typename T>
absl::StatusOr<std::size_t> Stream::Memset(DevBox<T>& dst, std::size_t start,
                                           std::size_t count,
                                           std::uint8_t value) const {
  const CUdeviceptr dst_ptr =
      dst.device_ptr() + static_cast<CUdeviceptr>(start * sizeof(T));
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemsetD8Async(dst_ptr, value, count * sizeof(T), stream_),
      "cuMemsetD8Async"));
  return count;
}

template <typename T, BoxOf<T> S, BoxOf<T> D>
absl::Status Stream::Memcpy(const S& src, const D& dst,
                            std::optional<std::size_t> limit) const {
  CHECK_EQ(src.len(), dst.len());
  OPENINFER_RETURN_IF_ERROR(context()->SetCurrent());
  const std::size_t count = std::min(limit.value_or(src.len()), src.len());
  return internal::CuStatus(cuMemcpyAsync(dst.device_ptr(), src.device_ptr(),
                                          count * sizeof(T), stream_),
                            "cuMemcpyAsync");
}

}  // namespace openinfer::cuda

#endif  // OPENINFER_CUDA_STREAM_H_
