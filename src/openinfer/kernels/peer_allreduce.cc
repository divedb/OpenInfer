#include "openinfer/kernels/peer_allreduce.h"

#include <span>

#include "absl/status/status.h"
#include "openinfer/base/status_macros.h"

namespace openinfer::kernels {

namespace {

std::atomic<bool>& PeerDisabled() {
  static std::atomic<bool> disabled{false};
  return disabled;
}

}  // namespace

bool PeerAllreduceEnabled() {
  return !PeerDisabled().load(std::memory_order_relaxed);
}

void DisablePeerAllreduce() {
  PeerDisabled().store(true, std::memory_order_relaxed);
}

absl::StatusOr<bool> EnablePeers(std::span<const cuda::Device* const> devices) {
  if (!PeerAllreduceEnabled()) {
    return false;
  }
  for (std::size_t i = 0; i < devices.size(); ++i) {
    for (std::size_t j = 0; j < devices.size(); ++j) {
      if (i == j) {
        continue;
      }
      OPENINFER_ASSIGN_OR_RETURN(
          const bool enabled, devices[i]->EnablePeerAccessRuntime(*devices[j]));
      if (!enabled) {
        return false;
      }
    }
  }
  return true;
}

}  // namespace openinfer::kernels
