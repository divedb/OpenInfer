#ifndef OPENINFER_CUDA_NCCL_H_
#define OPENINFER_CUDA_NCCL_H_

#include <cuda.h>
#include <nccl.h>

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "openinfer/base/bfloat16.h"
#include "openinfer/base/logging.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/internal/error.h"
#include "openinfer/cuda/internal/ptr.h"
#include "openinfer/cuda/stream.h"

namespace openinfer::cuda {

namespace internal {

[[nodiscard]] inline absl::Status ValidateGatherCapacity(std::size_t send_count,
                                                         std::size_t recv_count,
                                                         int ranks) {
  // Division avoids overflow even for untrusted buffer lengths.
  if (ranks <= 0 || send_count > recv_count / static_cast<std::size_t>(ranks)) {
    return absl::InvalidArgumentError(
        "gather receive buffer must fit all ranks");
  }
  return absl::OkStatus();
}

}  // namespace internal

class Device;
class NcclComm;

/// \brief A device buffer handed to a collective: a device address and an
/// element count.
struct NcclBuffer {
  /// \brief The device pointer the collective reads or writes.
  CUdeviceptr dptr = 0;
  /// \brief The element count.
  std::size_t count = 0;
};

/// \brief One rank's share of a grouped collective: its communicator,
/// its buffer window and its stream.
struct NcclRank {
  /// \brief The rank's communicator.
  const NcclComm* comm = nullptr;
  /// \brief The rank's buffer window.
  NcclBuffer buffer;
  /// \brief The rank's stream.
  const Stream* stream = nullptr;
};

/// \brief Returns the `ncclDataType_t` for `T`.
///
/// Supported element types: `std::uint8_t`, `std::uint32_t`, `float` and
/// `openinfer::base::BFloat16`. Half-float collectives arrive with the
/// kernels that use them.
template <typename T>
[[nodiscard]] ncclDataType_t NcclTypeFor();

template <>
[[nodiscard]] inline ncclDataType_t NcclTypeFor<std::uint8_t>() {
  return ncclUint8;
}

template <>
[[nodiscard]] inline ncclDataType_t NcclTypeFor<std::uint32_t>() {
  return ncclUint32;
}

template <>
[[nodiscard]] inline ncclDataType_t NcclTypeFor<float>() {
  return ncclFloat32;
}

template <>
[[nodiscard]] inline ncclDataType_t NcclTypeFor<base::BFloat16>() {
  return ncclBfloat16;
}

/// \brief An NCCL communicator over a set of devices.
///
/// A communicator's collectives are safe to issue from one thread at a
/// time; ownership may move between threads. Destroying a communicator
/// blocks until its issued operations complete.
class NcclComm {
 public:
  /// \brief Opens one group: collectives issued between the pair are
  /// aggregated into one launch.
  [[nodiscard]] static absl::Status GroupStart() {
    return internal::NcclStatus(ncclGroupStart(), "ncclGroupStart");
  }

  /// \brief Closes a group opened by `GroupStart`.
  [[nodiscard]] static absl::Status GroupEnd() {
    return internal::NcclStatus(ncclGroupEnd(), "ncclGroupEnd");
  }

  /// \brief Creates one communicator per device ordinal.
  ///
  /// All communicators are created together; a failure destroys every
  /// partially-created communicator.
  ///
  /// \param ordinals Device ordinals of the ranks.
  ///
  /// \return The communicators, one per ordinal, in order.
  [[nodiscard]] static absl::StatusOr<std::vector<NcclComm>> ForOrdinals(
      std::span<const int> ordinals);

  /// \brief Creates one communicator per device.
  [[nodiscard]] static absl::StatusOr<std::vector<NcclComm>> ForDevices(
      std::span<const Device> devices);

  NcclComm(const NcclComm&) = delete;
  NcclComm& operator=(const NcclComm&) = delete;

  /// \brief Takes over the communicator; `other` is left empty.
  NcclComm(NcclComm&& other) noexcept;
  NcclComm& operator=(NcclComm&& other) noexcept;
  ~NcclComm();

  /// \brief Broadcasts `buffer` from `root_rank`.
  template <typename T>
  [[nodiscard]] absl::Status Broadcast(NcclBuffer buffer, int root_rank,
                                       const Stream& stream) const {
    OPENINFER_RETURN_IF_ERROR(stream.context()->SetCurrent());
    return internal::NcclStatus(
        ncclBcast(internal::VoidPtr(buffer.dptr), buffer.count,
                  NcclTypeFor<T>(), root_rank, comm_,
                  internal::RuntimeStream(stream.handle())),
        "ncclBcast");
  }

  /// \brief Gathers every rank's `send` into `recv` on `root_rank`.
  ///
  /// `recv` on the root must hold `send.count` times the communicator's
  /// rank count.
  template <typename T>
  [[nodiscard]] absl::Status Gather(NcclBuffer send, NcclBuffer recv,
                                    int root_rank, const Stream& stream) const {
    OPENINFER_RETURN_IF_ERROR(stream.context()->SetCurrent());

    int comm_size = 0;
    int rank = 0;
    OPENINFER_RETURN_IF_ERROR(internal::NcclStatus(
        ncclCommCount(comm_, &comm_size), "ncclCommCount"));
    OPENINFER_RETURN_IF_ERROR(internal::NcclStatus(
        ncclCommUserRank(comm_, &rank), "ncclCommUserRank"));

    if (root_rank < 0 || root_rank >= comm_size) {
      return absl::InvalidArgumentError("root rank out of range");
    }
    if (rank == root_rank) {
      OPENINFER_RETURN_IF_ERROR(
          internal::ValidateGatherCapacity(send.count, recv.count, comm_size));
    }

    return internal::NcclStatus(
        ncclGather(internal::ConstVoidPtr(send.dptr),
                   internal::VoidPtr(recv.dptr), send.count, NcclTypeFor<T>(),
                   root_rank, comm_, internal::RuntimeStream(stream.handle())),
        "ncclGather");
  }

  /// \brief Gathers every rank's `send` into every rank's `recv`.
  ///
  /// `recv` must hold one contribution per rank of at least `send.count`.
  template <typename T>
  [[nodiscard]] absl::Status AllGather(NcclBuffer send, NcclBuffer recv,
                                       const Stream& stream) const {
    OPENINFER_RETURN_IF_ERROR(stream.context()->SetCurrent());

    int comm_size = 0;
    OPENINFER_RETURN_IF_ERROR(internal::NcclStatus(
        ncclCommCount(comm_, &comm_size), "ncclCommCount"));
    OPENINFER_RETURN_IF_ERROR(
        internal::ValidateGatherCapacity(send.count, recv.count, comm_size));

    return internal::NcclStatus(
        ncclAllGather(internal::ConstVoidPtr(send.dptr),
                      internal::VoidPtr(recv.dptr), send.count,
                      NcclTypeFor<T>(), comm_,
                      internal::RuntimeStream(stream.handle())),
        "ncclAllGather");
  }

  /// \brief Sums `send` into `recv` across all ranks.
  template <typename T>
  [[nodiscard]] absl::Status AllReduceSum(NcclBuffer send, NcclBuffer recv,
                                          const Stream& stream) const {
    OPENINFER_RETURN_IF_ERROR(stream.context()->SetCurrent());
    CHECK_EQ(send.count, recv.count)
        << "all_reduce receive buffer must match send size";

    return internal::NcclStatus(
        ncclAllReduce(internal::ConstVoidPtr(send.dptr),
                      internal::VoidPtr(recv.dptr), send.count,
                      NcclTypeFor<T>(), ncclSum, comm_,
                      internal::RuntimeStream(stream.handle())),
        "ncclAllReduce");
  }

  /// \brief Sums `send` into `recv` on `root_rank` only.
  template <typename T>
  [[nodiscard]] absl::Status ReduceSum(NcclBuffer send, NcclBuffer recv,
                                       int root_rank,
                                       const Stream& stream) const {
    OPENINFER_RETURN_IF_ERROR(stream.context()->SetCurrent());
    CHECK_EQ(send.count, recv.count)
        << "reduce receive buffer must match send size";

    return internal::NcclStatus(
        ncclReduce(internal::ConstVoidPtr(send.dptr),
                   internal::VoidPtr(recv.dptr), send.count, NcclTypeFor<T>(),
                   ncclSum, root_rank, comm_,
                   internal::RuntimeStream(stream.handle())),
        "ncclReduce");
  }

  /// \brief Issues one in-place sum all-reduce group across the ranks.
  template <typename T>
  [[nodiscard]] static absl::Status AllReduceSumInPlace(
      std::span<const NcclRank> ranks) {
    OPENINFER_RETURN_IF_ERROR(GroupStart());
    absl::Status reduced = absl::OkStatus();
    for (const NcclRank& rank : ranks) {
      reduced =
          rank.comm->AllReduceSum<T>(rank.buffer, rank.buffer, *rank.stream);
      if (!reduced.ok()) {
        break;
      }
    }
    const absl::Status ended = GroupEnd();
    OPENINFER_RETURN_IF_ERROR(reduced);
    return ended;
  }

  /// \brief Sums in place at one root, then broadcasts the result.
  ///
  /// Unlike all-reduce's reduce-scatter, every element gets the same
  /// reduction root, which matters for BF16 partials: addition is not
  /// associative. The reduce and the broadcast run in separate groups;
  /// combining them lets NCCL aggregate the two without the required
  /// buffer dependency.
  ///
  /// \param ranks     The ranks, each with its in-place buffer.
  /// \param root_rank The rank that sums.
  template <typename T>
  [[nodiscard]] static absl::Status ReduceSumBroadcast(
      std::span<const NcclRank> ranks, int root_rank) {
    if (root_rank < 0 || static_cast<std::size_t>(root_rank) >= ranks.size()) {
      return absl::InvalidArgumentError(
          absl::StrCat("reduction root rank ", root_rank,
                       " is out of range for ", ranks.size(), " ranks"));
    }

    OPENINFER_RETURN_IF_ERROR(GroupStart());
    absl::Status reduced = absl::OkStatus();
    for (const NcclRank& rank : ranks) {
      reduced = rank.comm->ReduceSum<T>(rank.buffer, rank.buffer, root_rank,
                                        *rank.stream);
      if (!reduced.ok()) {
        break;
      }
    }
    const absl::Status reduced_end = GroupEnd();
    if (!reduced.ok()) {
      return reduced;
    }
    OPENINFER_RETURN_IF_ERROR(reduced_end);

    OPENINFER_RETURN_IF_ERROR(GroupStart());
    absl::Status broadcast = absl::OkStatus();
    for (const NcclRank& rank : ranks) {
      broadcast = rank.comm->Broadcast<T>(rank.buffer, root_rank, *rank.stream);
      if (!broadcast.ok()) {
        break;
      }
    }
    const absl::Status broadcast_end = GroupEnd();
    if (!broadcast.ok()) {
      return broadcast;
    }
    return broadcast_end;
  }

  /// \brief Returns the raw communicator handle.
  [[nodiscard]] ncclComm_t handle() const { return comm_; }

 private:
  explicit NcclComm(ncclComm_t comm) : comm_(comm) {}

  void Destroy();

  ncclComm_t comm_ = nullptr;
};

}  // namespace openinfer::cuda

#endif  // OPENINFER_CUDA_NCCL_H_
