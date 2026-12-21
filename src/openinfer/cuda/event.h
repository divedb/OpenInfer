#ifndef OPENINFER_CUDA_EVENT_H_
#define OPENINFER_CUDA_EVENT_H_

#include <cuda.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/base/logging.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/internal/context.h"
#include "openinfer/cuda/internal/error.h"
#include "openinfer/cuda/stream.h"

namespace openinfer::cuda {

/// \brief Records events without timing information; the cheap default.
constexpr unsigned int kEventDisableTiming =
    static_cast<unsigned int>(CU_EVENT_DISABLE_TIMING);
/// \brief Records events with timing information.
constexpr unsigned int kEventDefault =
    static_cast<unsigned int>(CU_EVENT_DEFAULT);
/// \brief `cuEventRecordWithFlags` flag marking a record as external to a
/// graph capture (`cudaEventRecordExternal`).
constexpr unsigned int kEventRecordExternal = 0x1;
/// \brief `cuStreamWaitEvent` flag marking the wait as external to a graph
/// capture (`CU_EVENT_WAIT_EXTERNAL`).
constexpr unsigned int kEventWaitExternal = 0x1;

/// \brief A CUDA event bound to a device context.
///
/// Events mark points in streams: another stream can wait on them, and
/// timing events measure elapsed time between records. An event may be
/// destroyed while pending; the driver releases its resources when the
/// event completes.
class Event {
 public:
  /// \brief Creates an event in `context` without timing support.
  ///
  /// \param context The context, also made current on the caller's thread.
  [[nodiscard]] static absl::StatusOr<Event> New(
      std::shared_ptr<internal::Context> context);

  /// \brief Creates an event in `context` with timing support.
  [[nodiscard]] static absl::StatusOr<Event> NewWithTiming(
      std::shared_ptr<internal::Context> context);

  /// \brief The empty (moved-from) event: no handle, no context. Only
  /// destruction and assignment are valid.
  Event() = default;

  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;

  /// \brief Takes over the event handle; `other` is left empty.
  Event(Event&& other) noexcept;
  Event& operator=(Event&& other) noexcept;
  ~Event();

  /// \brief Returns the raw event handle.
  [[nodiscard]] CUevent handle() const { return event_; }

  /// \brief Returns the context this event was created in.
  [[nodiscard]] const std::shared_ptr<internal::Context>& context() const {
    return context_;
  }

  /// \brief Blocks until the event has been recorded (and completed).
  [[nodiscard]] absl::Status Sync() const;

  /// \brief Returns the elapsed time from `other`'s record to this event's
  /// record.
  ///
  /// \param other An event recorded before this one on a stream of the
  ///              same device. Both events need timing support.
  [[nodiscard]] absl::StatusOr<std::chrono::nanoseconds> TimeSince(
      const Event& other) const;

  /// \brief Records the event on `stream`. Asynchronous.
  [[nodiscard]] absl::Status RecordOn(const Stream& stream) const;

  /// \brief Records the event on `stream` as an external event during
  /// graph capture.
  [[nodiscard]] absl::Status RecordExternalOn(const Stream& stream) const;

  /// \brief Makes `stream` wait for this event. Asynchronous.
  [[nodiscard]] absl::Status WaitedBy(const Stream& stream) const;

  /// \brief Makes `stream` wait for this event as an external event during
  /// graph capture.
  [[nodiscard]] absl::Status WaitedByExternal(const Stream& stream) const;

 private:
  explicit Event(CUevent event, std::shared_ptr<internal::Context> context)
      : event_(event), context_(std::move(context)) {}

  void Destroy();

  CUevent event_ = nullptr;
  std::shared_ptr<internal::Context> context_;
};

inline Event::Event(Event&& other) noexcept
    : event_(std::exchange(other.event_, nullptr)),
      context_(std::move(other.context_)) {}

inline Event& Event::operator=(Event&& other) noexcept {
  if (this != &other) {
    Destroy();
    event_ = std::exchange(other.event_, nullptr);
    context_ = std::move(other.context_);
  }
  return *this;
}

inline Event::~Event() { Destroy(); }

inline void Event::Destroy() {
  if (event_ != nullptr) {
    const absl::Status destroy =
        internal::CuStatus(cuEventDestroy(event_), "cuEventDestroy");
    if (!destroy.ok()) {
      LOG(ERROR) << destroy;
    }
    event_ = nullptr;
  }
}

inline absl::StatusOr<Event> Event::New(
    std::shared_ptr<internal::Context> context) {
  CUevent event = nullptr;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuEventCreate(&event, kEventDisableTiming), "cuEventCreate"));
  return Event(event, std::move(context));
}

inline absl::StatusOr<Event> Event::NewWithTiming(
    std::shared_ptr<internal::Context> context) {
  CUevent event = nullptr;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuEventCreate(&event, kEventDefault), "cuEventCreate"));
  return Event(event, std::move(context));
}

inline absl::Status Event::Sync() const {
  OPENINFER_RETURN_IF_ERROR(context()->SetCurrent());
  return internal::CuStatus(cuEventSynchronize(event_), "cuEventSynchronize");
}

inline absl::Status Event::RecordOn(const Stream& stream) const {
  return internal::CuStatus(cuEventRecord(event_, stream.handle()),
                            "cuEventRecord");
}

inline absl::Status Event::RecordExternalOn(const Stream& stream) const {
  return internal::CuStatus(
      cuEventRecordWithFlags(event_, stream.handle(), kEventRecordExternal),
      "cuEventRecordWithFlags");
}

inline absl::Status Event::WaitedBy(const Stream& stream) const {
  return internal::CuStatus(cuStreamWaitEvent(stream.handle(), event_, 0),
                            "cuStreamWaitEvent");
}

inline absl::Status Event::WaitedByExternal(const Stream& stream) const {
  return internal::CuStatus(
      cuStreamWaitEvent(stream.handle(), event_, kEventWaitExternal),
      "cuStreamWaitEvent");
}

inline absl::StatusOr<std::chrono::nanoseconds> Event::TimeSince(
    const Event& other) const {
  float elapsed_ms = 0.0F;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuEventElapsedTime(&elapsed_ms, other.handle(), event_),
      "cuEventElapsedTime"));
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::duration<float, std::milli>(elapsed_ms));
}

inline absl::Status Stream::RecordEvent(const Event& event) const {
  OPENINFER_RETURN_IF_ERROR(context()->SetCurrent());
  return event.RecordOn(*this);
}

inline absl::Status Stream::RecordEventExternal(const Event& event) const {
  OPENINFER_RETURN_IF_ERROR(context()->SetCurrent());
  return event.RecordExternalOn(*this);
}

inline absl::Status Stream::WaitEvent(const Event& event) const {
  OPENINFER_RETURN_IF_ERROR(context()->SetCurrent());
  return event.WaitedBy(*this);
}

inline absl::Status Stream::WaitEventExternal(const Event& event) const {
  OPENINFER_RETURN_IF_ERROR(context()->SetCurrent());
  return event.WaitedByExternal(*this);
}

}  // namespace openinfer::cuda

#endif  // OPENINFER_CUDA_EVENT_H_
