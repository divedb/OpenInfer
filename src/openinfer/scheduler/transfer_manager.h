#ifndef OPENINFER_SCHEDULER_TRANSFER_MANAGER_H_
#define OPENINFER_SCHEDULER_TRANSFER_MANAGER_H_

#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/disagg/kv_transfer.h"
#include "openinfer/disagg/protocol.h"
#include "openinfer/scheduler/task.h"

namespace openinfer::scheduler {

/// \brief One queued KV transfer the manager must complete.
///
/// Mirrors the reference's `TransferWork`: the pages to copy, the
/// receipt to report and the reply channel of the waiting prefill. The
/// batcher keeps the source slot and pages reserved while the work is
/// outstanding.
struct TransferWork {
  std::string request_id;
  std::string endpoint;
  /// The planned copies, in order.
  std::vector<disagg::TransferPage> pages;
  /// The receipt to report on success.
  disagg::TransferReceipt receipt;
  /// Delivers the terminal result to the prefill requester.
  ReplySender<disagg::TransferReceipt> reply;
};

/// \brief The transport the PD batcher submits planned transfers to.
///
/// The production adapter (the transfer engine) runs a worker thread:
/// `Submit` queues work, completion arrives later as a
/// `KvTransferFinishedCommand` on the control channel. Host tests inject
/// their own implementation. Implementations must be callable from the
/// model thread.
class TransferManager {
 public:
  virtual ~TransferManager() = default;

  TransferManager(const TransferManager&) = delete;
  TransferManager& operator=(const TransferManager&) = delete;
  TransferManager(TransferManager&&) = delete;
  TransferManager& operator=(TransferManager&&) = delete;

  /// \brief Returns the transfer endpoint advertised in destinations.
  [[nodiscard]] virtual const std::string& Endpoint() const = 0;

  /// A transport may allocate a per-request staging area and advertise
  /// its unique endpoint. Direct writes use the original arena addresses.
  virtual absl::Status Reserve(const std::string&, disagg::Destination&,
                               std::uint16_t, std::span<const std::size_t>) {
    return absl::OkStatus();
  }
  virtual absl::Status Publish(const disagg::TransferReceipt&) {
    return absl::OkStatus();
  }
  virtual void Cancel(const std::string&) {}

  /// \brief Queues one transfer.
  ///
  /// On failure the work is left untouched so the caller can deliver
  /// the error through `work.reply` itself, exactly as the reference
  /// returns the work with the error.
  ///
  /// \param work The transfer to queue; consumed only on success.
  /// \return     OK, or the queueing failure.
  virtual absl::Status Submit(TransferWork& work) = 0;

 protected:
  TransferManager() = default;
};

/// \brief A manager that is never connected.
///
/// The host-test stand-in for the reference's disconnected Mooncake
/// manager: submits fail immediately with the reference's message and
/// the endpoint is empty.
class DisconnectedTransferManager final : public TransferManager {
 public:
  DisconnectedTransferManager() = default;

  [[nodiscard]] const std::string& Endpoint() const override {
    return endpoint_;
  }

  absl::Status Submit(TransferWork& /*work*/) override {
    return absl::UnavailableError("Mooncake manager stopped");
  }

 private:
  std::string endpoint_;
};

}  // namespace openinfer::scheduler

#endif  // OPENINFER_SCHEDULER_TRANSFER_MANAGER_H_
