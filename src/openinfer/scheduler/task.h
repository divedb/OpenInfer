#ifndef OPENINFER_SCHEDULER_TASK_H_
#define OPENINFER_SCHEDULER_TASK_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "openinfer/base/token_stream.h"
#include "openinfer/disagg/protocol.h"

namespace openinfer::scheduler {

/// \brief One generation request admitted to the scheduler.
///
/// The serving layer fills every field before admission; the scheduler
/// never mutates a task. `response` streams the generated tokens back:
/// dropping it from the task closes the stream and the consumer observes
/// the end.
struct InferenceTask {
  /// Prompt token ids; never empty for an admitted request.
  std::vector<std::uint32_t> prompt;
  float temperature = 0.0f;
  std::uint32_t top_k = 0;
  float top_p = 1.0f;
  std::optional<float> presence_penalty;
  std::optional<float> repetition_penalty;
  std::optional<float> frequency_penalty;
  /// Per-request sampling seed; resolved once here or drawn from the OS.
  std::optional<std::uint64_t> seed;
  /// The task's token output channel.
  base::TokenStream::Sender response;
  /// The generation budget, capped by the model context at admission.
  std::size_t max_tokens = 1;
  bool ignore_eos = false;
};

/// \brief The empty success payload of unit replies.
struct UnitReply {};

namespace internal {

// One reply channel's shared state: the value, or the fact that either
// side is gone. Guarded by its own mutex because the producer (the model
// thread) and the consumer (a handler or test) live on different threads.
template <typename T>
struct ReplyState {
  absl::Mutex mu;
  std::optional<absl::StatusOr<T>> result ABSL_GUARDED_BY(mu);
  bool receiver_gone ABSL_GUARDED_BY(mu) = false;
  bool sender_gone ABSL_GUARDED_BY(mu) = false;
};

}  // namespace internal

template <typename T>
class ReplyReceiver;

template <typename T>
class ReplySender;

/// \brief One half of a one-shot reply channel: the sender the scheduler
/// holds.
///
/// Mirrors the reference's `tokio::sync::oneshot::Sender`: `Send`
/// delivers exactly one value, `IsClosed` reports the consumer gone so a
/// pending command whose requester left can be dropped, and dropping the
/// sender without sending surfaces as `kClosed` on the receiver.
/// Thread-safe.
template <typename T>
class ReplySender {
 public:
  ReplySender() : state_(std::make_shared<internal::ReplyState<T>>()) {}

  ReplySender(ReplySender&&) = default;
  ReplySender& operator=(ReplySender&&) = default;
  ReplySender(const ReplySender&) = delete;
  ReplySender& operator=(const ReplySender&) = delete;

  ~ReplySender() {
    if (state_ != nullptr) {
      absl::MutexLock lock(state_->mu);
      state_->sender_gone = true;
    }
  }

  /// \brief Reports whether the receiver is gone.
  ///
  /// \return True once no reply can be observed.
  [[nodiscard]] bool IsClosed() const {
    absl::MutexLock lock(state_->mu);
    return state_->receiver_gone;
  }

  /// \brief Delivers the reply.
  ///
  /// \param value The success payload or the error.
  /// \return      True when stored; false when the receiver is gone or a
  ///              reply was already delivered.
  bool Send(absl::StatusOr<T> value) {
    absl::MutexLock lock(state_->mu);
    if (state_->receiver_gone || state_->result.has_value()) {
      return false;
    }
    state_->result = std::move(value);
    return true;
  }

 private:
  template <typename U>
  friend class ReplyReceiver;
  template <typename U>
  friend std::pair<ReplySender<U>, ReplyReceiver<U>> MakeReply();

  std::shared_ptr<internal::ReplyState<T>> state_;
};

/// \brief The other half of a one-shot reply channel.
///
/// `TryRecv` distinguishes `kEmpty` (no reply yet) from `kClosed` (the
/// sender dropped without replying). Thread-safe.
template <typename T>
class ReplyReceiver {
 public:
  /// The outcome of one `TryRecv`.
  enum class Try { kEmpty, kClosed, kValue };

  /// \brief One observation of the reply channel.
  struct Result {
    /// The channel's state.
    Try kind = Try::kEmpty;
    /// The delivered reply; engaged only for `kValue`.
    absl::StatusOr<T> value;

    /// \brief Returns the delivered reply's status.
    ///
    /// \return The inner status for `kValue`, or a failed status naming
    ///         the channel state otherwise.
    [[nodiscard]] absl::Status status() const {
      switch (kind) {
        case Try::kValue:
          return value.status();
        case Try::kClosed:
          return absl::FailedPreconditionError("reply sender disconnected");
        case Try::kEmpty:
          return absl::UnavailableError("reply pending");
      }
      return absl::UnavailableError("reply pending");
    }
  };

  ReplyReceiver() = default;

  ReplyReceiver(ReplyReceiver&&) = default;
  ReplyReceiver& operator=(ReplyReceiver&&) = default;
  ReplyReceiver(const ReplyReceiver&) = delete;
  ReplyReceiver& operator=(const ReplyReceiver&) = delete;

  ~ReplyReceiver() {
    if (state_ != nullptr) {
      absl::MutexLock lock(state_->mu);
      state_->receiver_gone = true;
    }
  }

  /// \brief Takes the reply without waiting.
  ///
  /// \param close_if_empty Reject late replies atomically with the last poll.
  /// \return The channel's state and the reply when delivered.
  [[nodiscard]] Result TryRecv(bool close_if_empty = false) {
    absl::MutexLock lock(state_->mu);
    if (state_->result.has_value()) {
      return Result{Try::kValue, std::move(*state_->result)};
    }
    if (close_if_empty) {
      state_->receiver_gone = true;
    }
    if (state_->sender_gone) {
      return Result{Try::kClosed,
                    absl::FailedPreconditionError("reply sender disconnected")};
    }
    return Result{Try::kEmpty, absl::UnavailableError("reply pending")};
  }

 private:
  template <typename U>
  friend class ReplySender;
  template <typename U>
  friend std::pair<ReplySender<U>, ReplyReceiver<U>> MakeReply();

  explicit ReplyReceiver(std::shared_ptr<internal::ReplyState<T>> state)
      : state_(std::move(state)) {}

  std::shared_ptr<internal::ReplyState<T>> state_;
};

/// \brief Creates a one-shot reply channel.
///
/// \return The sender (for the command) and the receiver (for the
///         requester).
template <typename T>
std::pair<ReplySender<T>, ReplyReceiver<T>> MakeReply() {
  auto state = std::make_shared<internal::ReplyState<T>>();
  ReplySender<T> sender;
  ReplyReceiver<T> receiver;
  sender.state_ = state;
  receiver.state_ = std::move(state);
  return {std::move(sender), std::move(receiver)};
}

/// \brief Runs an inference request without disaggregated handoff.
struct GenerateCommand {
  InferenceTask task;
};

/// \brief Admits a prefill request and retains its completion reply.
struct AdmitPrefillCommand {
  std::string request_id;
  InferenceTask task;
  ReplySender<disagg::TransferReceipt> reply;
};

/// \brief Reserves decode KV pages and returns their destination.
struct PrepareDecodeCommand {
  std::string request_id;
  InferenceTask task;
  ReplySender<disagg::Destination> reply;
};

/// \brief Installs transferred KV pages and resumes decode.
struct StartDecodeCommand {
  std::string request_id;
  disagg::TransferReceipt receipt;
  ReplySender<UnitReply> reply;
};

/// \brief Releases a prepared decode session when handoff is cancelled.
struct CancelDecodeCommand {
  std::string request_id;
};

/// \brief Supplies destination addresses to a waiting prefill export.
struct AttachPrefillDestinationCommand {
  std::string request_id;
  disagg::AttachDestinationRequest destination;
  ReplySender<disagg::TransferReceipt> reply;
};

/// \brief Retires a transfer and reports its result to the prefill.
struct KvTransferFinishedCommand {
  std::string request_id;
  absl::StatusOr<disagg::TransferReceipt> result;
};

/// \brief One admission or PD handoff control for the batcher.
///
/// Admissions and controls share one channel type so both queues can be
/// waited on together; only admissions travel on the admission queue and
/// only controls on the control queue, exactly as the reference splits
/// `BatcherCommand` traffic.
using BatcherCommand =
    std::variant<GenerateCommand, AdmitPrefillCommand, PrepareDecodeCommand,
                 StartDecodeCommand, CancelDecodeCommand,
                 AttachPrefillDestinationCommand, KvTransferFinishedCommand>;

}  // namespace openinfer::scheduler

#endif  // OPENINFER_SCHEDULER_TASK_H_
