#ifndef OPENINFER_KERNELS_PEER_ALLREDUCE_H_
#define OPENINFER_KERNELS_PEER_ALLREDUCE_H_

#include <cuda.h>

#include <atomic>
#include <span>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/cuda/device.h"

namespace openinfer::kernels {

/// \brief Returns whether the peer collectives are enabled.
///
/// Peer collectives use NVRTC kernels, device-backed buffers, per-rank
/// decode graphs, and fused allreduce/RMSNorm. The kernel state arrives
/// with the kernel layer; the gate governs the runtime's allocation
/// choices already.
[[nodiscard]] bool PeerAllreduceEnabled();

/// \brief Permanently disables the peer collectives.
///
/// Pipeline depth greater than one keeps `hidden_state` host-mapped,
/// which the peer kernels cannot read.
void DisablePeerAllreduce();

/// \brief Enables peer access between every pair of contexts.
///
/// Pool memory allocated before the enable is not peer-mapped on hosts
/// with virtualised NVLink (reading it faults with `ILLEGAL_ADDRESS`),
/// so the enable must happen before any shared buffer is allocated.
///
/// \param devices One device per rank.
///
/// \return True when every pair peers; false when any pair cannot (the
///         caller falls back to NCCL); `Internal` on a driver failure.
[[nodiscard]] absl::StatusOr<bool> EnablePeers(
    std::span<const cuda::Device* const> devices);

}  // namespace openinfer::kernels

#endif  // OPENINFER_KERNELS_PEER_ALLREDUCE_H_
