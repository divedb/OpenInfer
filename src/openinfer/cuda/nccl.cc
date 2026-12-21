#include "openinfer/cuda/nccl.h"

#include <nccl.h>

#include <utility>

#include "absl/status/status.h"
#include "openinfer/cuda/device.h"

namespace openinfer::cuda {

absl::StatusOr<std::vector<NcclComm>> NcclComm::ForOrdinals(
    std::span<const int> ordinals) {
  std::vector<ncclComm_t> handles(ordinals.size(), nullptr);
  OPENINFER_RETURN_IF_ERROR(internal::NcclStatus(
      ncclCommInitAll(handles.data(), static_cast<int>(ordinals.size()),
                      ordinals.data()),
      "ncclCommInitAll"));

  std::vector<NcclComm> comms;
  comms.reserve(handles.size());
  for (ncclComm_t handle : handles) {
    comms.push_back(NcclComm(handle));
  }
  return comms;
}

absl::StatusOr<std::vector<NcclComm>> NcclComm::ForDevices(
    std::span<const Device> devices) {
  std::vector<int> ordinals;
  ordinals.reserve(devices.size());
  for (const Device& device : devices) {
    ordinals.push_back(device.ordinal());
  }
  return ForOrdinals(ordinals);
}

NcclComm::NcclComm(NcclComm&& other) noexcept
    : comm_(std::exchange(other.comm_, nullptr)) {}

NcclComm& NcclComm::operator=(NcclComm&& other) noexcept {
  if (this != &other) {
    Destroy();
    comm_ = std::exchange(other.comm_, nullptr);
  }
  return *this;
}

NcclComm::~NcclComm() { Destroy(); }

void NcclComm::Destroy() {
  if (comm_ != nullptr) {
    // Destroys and synchronises: the call returns once the
    // communicator's issued operations are complete.
    ncclCommDestroy(comm_);
    comm_ = nullptr;
  }
}

}  // namespace openinfer::cuda
