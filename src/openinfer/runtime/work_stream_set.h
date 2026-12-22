#ifndef OPENINFER_RUNTIME_WORK_STREAM_SET_H_
#define OPENINFER_RUNTIME_WORK_STREAM_SET_H_

#include <array>
#include <cstddef>
#include <memory>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/device.h"
#include "openinfer/cuda/event.h"
#include "openinfer/cuda/stream.h"

namespace openinfer::runtime {

/// \brief One rank's four work streams and the event that orders them.
///
/// Stream zero is the main stream; it is owned, or borrowed from the
/// caller (`NewWithBorrowed`) — a borrowed stream outlives the set.
/// `Split` yields two child sets over disjoint stream pairs; the parent
/// outlives the children. Each pair has its own preallocated event
/// (TD-09) so one child's record cannot replace the other's pending
/// dependency. Cross-pair ordering is explicit via SyncOnOtherSet.
class WorkStreamSet {
 public:
  /// \brief Creates four owned streams and the parent and child events.
  ///
  /// \param device The device the streams and event are created on.
  ///
  /// \return The set, or the creation failure.
  [[nodiscard]] static absl::StatusOr<WorkStreamSet> New(
      const cuda::Device& device);

  /// \brief Creates the set with stream zero borrowed from the caller.
  ///
  /// \param device      The device for the other streams and the event.
  /// \param main_stream The caller's stream; it outlives the set.
  ///
  /// \return The set, or the creation failure.
  [[nodiscard]] static absl::StatusOr<WorkStreamSet> NewWithBorrowed(
      const cuda::Device& device, const cuda::Stream& main_stream);

  WorkStreamSet() = default;

  WorkStreamSet(const WorkStreamSet&) = delete;
  WorkStreamSet& operator=(const WorkStreamSet&) = delete;

  /// \brief Takes over the set; `other` is left empty.
  WorkStreamSet(WorkStreamSet&& other) noexcept = default;
  WorkStreamSet& operator=(WorkStreamSet&& other) noexcept = default;

  /// \brief Returns stream `index` (0 = main, 1..3 the side streams).
  [[nodiscard]] const cuda::Stream& operator[](std::size_t index) const;

  /// \brief Splits the set into two child sets over streams (0, 1) and
  /// (2, 3).
  ///
  /// The children borrow this set's streams, so this set outlives them.
  ///
  /// \return The two children.
  [[nodiscard]] std::pair<WorkStreamSet, WorkStreamSet> Split() const;

  /// \brief Makes `stream` wait for everything issued on `on_stream`.
  ///
  /// \param stream   The index of the waiting stream.
  /// \param on_stream The index of the stream to wait for.
  [[nodiscard]] absl::Status Sync(std::size_t stream,
                                  std::size_t on_stream) const;

  /// \brief Makes this set's main stream wait for `other`'s main stream.
  ///
  /// \param other The set whose main stream is waited for; its main
  ///              stream must be addressable while this set runs.
  [[nodiscard]] absl::Status SyncOnOtherSet(const WorkStreamSet& other) const;

 private:
  static absl::StatusOr<WorkStreamSet> Create(const cuda::Device& device,
                                              const cuda::Stream* main_stream);

  struct Slot {
    std::shared_ptr<cuda::Stream> owned;
    const cuda::Stream* borrowed = nullptr;
  };

  explicit WorkStreamSet(std::array<Slot, 4> streams,
                         std::shared_ptr<cuda::Event> sync)
      : streams_(std::move(streams)), sync_(std::move(sync)) {}

  [[nodiscard]] const cuda::Stream& StreamAt(std::size_t index) const;

  std::array<Slot, 4> streams_;
  std::shared_ptr<cuda::Event> sync_;
  std::array<std::shared_ptr<cuda::Event>, 2> child_sync_;
};

inline const cuda::Stream& WorkStreamSet::StreamAt(std::size_t index) const {
  CHECK_LT(index, streams_.size());
  const Slot& slot = streams_[index];
  CHECK(slot.owned != nullptr || slot.borrowed != nullptr)
      << "stream slot " << index << " is empty after a split";
  return slot.owned != nullptr ? *slot.owned : *slot.borrowed;
}

inline const cuda::Stream& WorkStreamSet::operator[](std::size_t index) const {
  return StreamAt(index);
}

inline absl::Status WorkStreamSet::Sync(std::size_t stream,
                                        std::size_t on_stream) const {
  OPENINFER_RETURN_IF_ERROR(StreamAt(on_stream).RecordEvent(*sync_));
  return StreamAt(stream).WaitEvent(*sync_);
}

inline absl::Status WorkStreamSet::SyncOnOtherSet(
    const WorkStreamSet& other) const {
  OPENINFER_RETURN_IF_ERROR(other.StreamAt(0).RecordEvent(*other.sync_));
  return StreamAt(0).WaitEvent(*other.sync_);
}

}  // namespace openinfer::runtime

#endif  // OPENINFER_RUNTIME_WORK_STREAM_SET_H_
