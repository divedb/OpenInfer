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

namespace internal {

// Pool allocations retain the stream so their frees follow queued work.
struct StreamState {
  explicit StreamState(std::shared_ptr<Context> owner)
      : context(std::move(owner)) {}
  StreamState(const StreamState&) = delete;
  StreamState& operator=(const StreamState&) = delete;

  ~StreamState() {
    if (stream != nullptr) {
      const auto status = CuStatus(cuStreamDestroy(stream), "cuStreamDestroy");
      if (!status.ok()) {
        LOG(ERROR) << status;
      }
    }
  }

  std::shared_ptr<Context> context;
  CUstream stream = nullptr;
};

}  // namespace internal

/// \brief A CUDA stream with its owning context.
///
/// All work-issuing methods bind the stream's context to the calling thread
/// first, so a stream of any device can be used without a prior
/// `Device::SetCurrent`, and enqueue asynchronously; `Sync` is the blocking
/// escape hatch. Memory helpers that return a `DevBox` or `MappedBox` are
/// declared here and defined in `openinfer/cuda/memory.h` and
/// `openinfer/cuda/mappable.h`; include those headers to use them.
///
/// Thread safety: a stream may be used from any thread, but work ordering
/// is only guaranteed for operations issued in program order.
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
  Stream(Stream&& other) noexcept = default;
  Stream& operator=(Stream&& other) noexcept = default;
  ~Stream() = default;

  /// \brief Returns the raw stream handle.
  [[nodiscard]] CUstream handle() const {
    return state_ ? state_->stream : nullptr;
  }

  /// \brief Returns the context this stream was created in.
  [[nodiscard]] const std::shared_ptr<internal::Context>& context() const {
    return state_->context;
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
  /// Defaults to thread-local capture, with global and relaxed modes available.
  [[nodiscard]] absl::Status BeginCapture(
      CUstreamCaptureMode mode = CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) const;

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

  /// \brief Fills `count` elements with the byte pattern `value` at `dst`
  /// starting at `start` elements.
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
  template <typename T>
  friend class DevBox;
  explicit Stream(std::shared_ptr<internal::StreamState> state)
      : state_(std::move(state)) {}

  std::shared_ptr<internal::StreamState> state_;
};

inline absl::Status Stream::Sync() const {
  return internal::CuStatus(cuStreamSynchronize(handle()),
                            "cuStreamSynchronize");
}

inline absl::StatusOr<Stream> Stream::New(
    std::shared_ptr<internal::Context> context) {
  if (!context) {
    return absl::InvalidArgumentError("Missing CUDA context");
  }
  OPENINFER_RETURN_IF_ERROR(context->SetCurrent());
  auto state = std::make_shared<internal::StreamState>(std::move(context));
  OPENINFER_RETURN_IF_ERROR(
      internal::CuStatus(cuStreamCreate(&state->stream, CU_STREAM_NON_BLOCKING),
                         "cuStreamCreate"));
  return Stream(std::move(state));
}

inline absl::StatusOr<bool> Stream::IsCapturing() const {
  CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
  absl::Status result = internal::CuStatus(
      cuStreamIsCapturing(handle(), &status), "cuStreamIsCapturing");
  if (!result.ok()) {
    return result;
  }
  return status == CU_STREAM_CAPTURE_STATUS_ACTIVE;
}

inline absl::Status Stream::BeginCapture(CUstreamCaptureMode mode) const {
  OPENINFER_RETURN_IF_ERROR(context()->SetCurrent());
  return internal::CuStatus(cuStreamBeginCapture_v2(handle(), mode),
                            "cuStreamBeginCapture");
}

inline absl::Status Stream::LoadHostSlice(
    CUdeviceptr dst, std::span<const std::uint8_t> data) const {
  OPENINFER_RETURN_IF_ERROR(context()->SetCurrent());
  return internal::CuStatus(
      cuMemcpyHtoDAsync_v2(dst, data.data(), data.size(), handle()),
      "cuMemcpyHtoDAsync_v2");
}

inline absl::StatusOr<std::size_t> Stream::Memzero(CUdeviceptr dptr,
                                                   std::size_t count) const {
  OPENINFER_RETURN_IF_ERROR(context()->SetCurrent());
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemsetD8Async(dptr, 0, count, handle()), "cuMemsetD8Async"));
  return count;
}

inline absl::StatusOr<std::size_t> Stream::MemsetD16(CUdeviceptr dptr,
                                                     std::uint16_t value,
                                                     std::size_t count) const {
  OPENINFER_RETURN_IF_ERROR(context()->SetCurrent());
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemsetD16Async(dptr, value, count, handle()), "cuMemsetD16Async"));
  return count;
}

template <typename T>
absl::StatusOr<std::size_t> Stream::Memread(CUdeviceptr dptr,
                                            std::span<T> dst) const {
  OPENINFER_RETURN_IF_ERROR(context()->SetCurrent());
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemcpyDtoHAsync_v2(dst.data(), dptr, dst.size_bytes(), handle()),
      "cuMemcpyDtoHAsync_v2"));
  return dst.size();
}

template <typename T>
absl::StatusOr<std::size_t> Stream::Memwrite(CUdeviceptr dptr,
                                             std::span<const T> src) const {
  OPENINFER_RETURN_IF_ERROR(context()->SetCurrent());
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemcpyHtoDAsync_v2(dptr, src.data(), src.size_bytes(), handle()),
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
  if (count == 0) {
    return 0;
  }
  OPENINFER_RETURN_IF_ERROR(context()->SetCurrent());
  const CUdeviceptr dst_ptr =
      dst.device_ptr() + static_cast<CUdeviceptr>(element_offset * sizeof(T));
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemcpyHtoDAsync_v2(dst_ptr, src.data(), count * sizeof(T), handle()),
      "cuMemcpyHtoDAsync_v2"));
  return count;
}

template <typename T>
absl::StatusOr<std::size_t> Stream::Memset(DevBox<T>& dst, std::size_t start,
                                           std::size_t count,
                                           std::uint8_t value) const {
  if (start > dst.len() || count > dst.len() - start) {
    return absl::InvalidArgumentError("Memset range exceeds device buffer");
  }
  if (count == 0) {
    return 0;
  }
  OPENINFER_RETURN_IF_ERROR(context()->SetCurrent());
  const CUdeviceptr dst_ptr =
      dst.device_ptr() + static_cast<CUdeviceptr>(start * sizeof(T));
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemsetD8Async(dst_ptr, value, count * sizeof(T), handle()),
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
                                          count * sizeof(T), handle()),
                            "cuMemcpyAsync");
}

}  // namespace openinfer::cuda

#endif  // OPENINFER_CUDA_STREAM_H_
