#include "openinfer/runtime/work_stream_set.h"

#include <algorithm>
#include <span>
#include <utility>

#include "absl/status/statusor.h"
#include "openinfer/base/status_macros.h"

namespace openinfer::runtime {

absl::StatusOr<WorkStreamSet> WorkStreamSet::New(const cuda::Device& device) {
  return Create(device, nullptr);
}

absl::StatusOr<WorkStreamSet> WorkStreamSet::NewWithBorrowed(
    const cuda::Device& device, const cuda::Stream& main_stream) {
  return Create(device, &main_stream);
}

absl::StatusOr<WorkStreamSet> WorkStreamSet::Create(
    const cuda::Device& device, const cuda::Stream* main_stream) {
  WorkStreamSet set;
  set.streams_.front().borrowed = main_stream;
  for (Slot& slot : std::span(set.streams_).subspan(main_stream ? 1 : 0)) {
    OPENINFER_ASSIGN_OR_RETURN(cuda::Stream stream, device.NewStream());
    slot.owned = std::make_shared<cuda::Stream>(std::move(stream));
  }
  // Keep Split allocation-free, including during CUDA graph capture.
  for (auto* event : {&set.sync_, &set.child_sync_[0], &set.child_sync_[1]}) {
    OPENINFER_ASSIGN_OR_RETURN(cuda::Event sync, device.NewEvent());
    *event = std::make_shared<cuda::Event>(std::move(sync));
  }
  return set;
}

std::pair<WorkStreamSet, WorkStreamSet> WorkStreamSet::Split() const {
  CHECK(child_sync_[0] != nullptr) << "only a four-stream set can split";
  std::array<Slot, 4> first;
  std::array<Slot, 4> second;
  // The children borrow this set's streams (slots keep the shared
  // ownership of the owned ones; borrowed stream zero stays a pointer to
  // the caller's stream, which outlives this set and its children).
  std::copy_n(streams_.begin(), 2, first.begin());
  std::copy_n(streams_.begin() + 2, 2, second.begin());
  return {WorkStreamSet(std::move(first), child_sync_[0]),
          WorkStreamSet(std::move(second), child_sync_[1])};
}

}  // namespace openinfer::runtime
