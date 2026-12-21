#include "openinfer/runtime/work_stream_set.h"

#include <algorithm>
#include <span>
#include <utility>

#include "absl/status/statusor.h"
#include "openinfer/base/status_macros.h"

namespace openinfer::runtime {

absl::StatusOr<WorkStreamSet> WorkStreamSet::New(const cuda::Device& device) {
  std::array<Slot, 4> slots;
  for (Slot& slot : std::span(slots)) {
    OPENINFER_ASSIGN_OR_RETURN(cuda::Stream stream, device.NewStream());
    slot.owned = std::make_shared<cuda::Stream>(std::move(stream));
  }
  OPENINFER_ASSIGN_OR_RETURN(cuda::Event sync, device.NewEvent());
  return WorkStreamSet(std::move(slots),
                       std::make_shared<cuda::Event>(std::move(sync)));
}

absl::StatusOr<WorkStreamSet> WorkStreamSet::NewWithBorrowed(
    const cuda::Device& device, const cuda::Stream& main_stream) {
  std::array<Slot, 4> slots;
  slots.front().borrowed = &main_stream;
  for (Slot& slot : std::span(slots).subspan(1)) {
    OPENINFER_ASSIGN_OR_RETURN(cuda::Stream stream, device.NewStream());
    slot.owned = std::make_shared<cuda::Stream>(std::move(stream));
  }
  OPENINFER_ASSIGN_OR_RETURN(cuda::Event sync, device.NewEvent());
  return WorkStreamSet(std::move(slots),
                       std::make_shared<cuda::Event>(std::move(sync)));
}

std::pair<WorkStreamSet, WorkStreamSet> WorkStreamSet::Split() const {
  std::array<Slot, 4> first;
  std::array<Slot, 4> second;
  // The children borrow this set's streams (slots keep the shared
  // ownership of the owned ones; borrowed stream zero stays a pointer to
  // the caller's stream, which outlives this set and its children).
  std::copy_n(streams_.begin(), 2, first.begin());
  std::copy_n(streams_.begin() + 2, 2, second.begin());
  return {WorkStreamSet(std::move(first), sync_),
          WorkStreamSet(std::move(second), sync_)};
}

}  // namespace openinfer::runtime
