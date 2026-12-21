#ifndef OPENINFER_SCHEDULER_COMMAND_QUEUE_H_
#define OPENINFER_SCHEDULER_COMMAND_QUEUE_H_

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "async_simple/Executor.h"
#include "async_simple/coro/Lazy.h"
#include "openinfer/base/internal/coroutine_resume.h"
#include "openinfer/scheduler/task.h"

namespace openinfer::scheduler {

/// \brief A shared wake-up event for a batcher that waits on more than
/// one queue.
///
/// Producers bump a monotonically increasing counter; a consumer records
/// the counter, re-checks its queues, and then blocks until the counter
/// moves or a deadline passes. The re-check closes the missed-wakeup
/// race between queue inspection and blocking.
///
/// Thread-safe.
class Wakeup {
 public:
  /// \brief Wakes every waiter.
  ///
  /// Cheap when nobody waits: one lock and a store.
  void Notify() {
    absl::MutexLock lock(mu_);
    ++notifications_;
  }

  /// \brief Returns the current notification counter.
  ///
  /// \return The count of notifications so far.
  [[nodiscard]] std::uint64_t Count() {
    absl::MutexLock lock(mu_);
    return notifications_;
  }

  /// \brief Blocks until the counter moves past `seen` or the timeout
  /// expires.
  ///
  /// \param seen    The counter value the caller already observed.
  /// \param timeout The wait budget, or nullopt to wait indefinitely.
  /// \return        True when the counter moved; false on timeout.
  bool WaitForChange(std::uint64_t seen,
                     std::optional<std::chrono::nanoseconds> timeout) {
    // The predicate state for absl::Condition's C form: the counter
    // moves past the value the caller observed.
    struct WaitState {
      Wakeup* self;
      std::uint64_t seen;
    };
    WaitState state{this, seen};
    auto changed = +[](void* arg) -> bool {
      const WaitState* wait = static_cast<const WaitState*>(arg);
      return wait->self->CountChangedUnlocked(wait->seen);
    };
    absl::MutexLock lock(mu_);
    if (!timeout.has_value()) {
      mu_.Await(absl::Condition(changed, &state));
      return true;
    }
    const absl::Time deadline = absl::Now() + absl::FromChrono(*timeout);
    return mu_.AwaitWithDeadline(absl::Condition(changed, &state), deadline);
  }

 private:
  // Caller holds mu_.
  [[nodiscard]] bool CountChangedUnlocked(std::uint64_t seen) const
      ABSL_SHARED_LOCKS_REQUIRED(mu_) {
    return notifications_ != seen;
  }

  absl::Mutex mu_;
  std::uint64_t notifications_ ABSL_GUARDED_BY(mu_) = 0;
};

/// \brief The scheduler's bounded FIFO of admission and control commands.
///
/// One consumer (the model thread) and any number of producers. Beyond
/// the reference's tokio channel this exposes the queued length and
/// capacity the scheduler's admission deferral needs, and every accepted
/// value (and closing) notifies a `Wakeup` so a batcher with a control
/// channel can block on both queues at once: construct the admission and
/// control queues with one shared `Wakeup`.
///
/// Values are move-only. Producers may run on any thread; exactly one
/// consumer may call the receive side at a time. Close the queue before
/// destroying it if producers may still run.
class CommandQueue {
 public:
  /// \brief Creates a queue with its own wake-up event.
  ///
  /// \param capacity The bound; must be positive.
  explicit CommandQueue(std::size_t capacity)
      : CommandQueue(capacity, std::make_shared<Wakeup>()) {}

  /// \brief Creates a queue sharing a wake-up event with its sibling
  /// queue.
  ///
  /// \param capacity The bound; must be positive.
  /// \param wakeup   The shared event both queues notify.
  CommandQueue(std::size_t capacity, std::shared_ptr<Wakeup> wakeup)
      : wakeup_(std::move(wakeup)) {
    CHECK_GT(capacity, std::size_t{0})
        << "CommandQueue capacity must be positive";
    state_ = std::make_shared<State>();
    state_->capacity = capacity;
  }

  CommandQueue(const CommandQueue&) = delete;
  CommandQueue& operator=(const CommandQueue&) = delete;
  CommandQueue(CommandQueue&&) = delete;
  CommandQueue& operator=(CommandQueue&&) = delete;

  /// \brief Suspends until there is room, then queues the command.
  ///
  /// Closing fails pending and future sends with `FailedPrecondition`.
  ///
  /// \param value The command to deliver.
  /// \return      OK, or the failure reason.
  [[nodiscard]] async_simple::coro::Lazy<absl::Status> Send(
      BatcherCommand value) {
    co_return co_await SendAwaiter(this, std::addressof(value));
  }

  /// \brief Queues the command without waiting.
  ///
  /// \param value The command to deliver.
  /// \return      OK; `ResourceExhausted` when full; and
  ///              `FailedPrecondition` when closed.
  absl::Status TrySend(BatcherCommand value) {
    {
      absl::MutexLock lock(state_->mu);
      if (state_->closed) {
        return ClosedError();
      }
      if (state_->queued.size() >= state_->capacity) {
        return absl::ResourceExhaustedError("queue is full");
      }
      state_->queued.push_back(std::move(value));
    }
    wakeup_->Notify();
    return absl::OkStatus();
  }

  /// \brief Blocks until a command arrives, or the queue closes and
  /// drains.
  ///
  /// \return The oldest command, or nullopt once closed and empty.
  [[nodiscard]] std::optional<BatcherCommand> Recv() {
    SendWaiter* resume = nullptr;
    std::optional<BatcherCommand> value;
    {
      absl::MutexLock lock(state_->mu);
      state_->mu.Await(
          absl::Condition(this, &CommandQueue::HasValueOrClosedLocked));
      value = TakeLocked(&resume);
    }
    if (resume != nullptr) {
      base::internal::ResumeOn(resume->executor, resume->handle);
    }
    return value;
  }

  /// \brief Takes the oldest command if one is queued.
  ///
  /// \return The command, or nullopt when none is available.
  [[nodiscard]] std::optional<BatcherCommand> TryRecv() {
    SendWaiter* resume = nullptr;
    std::optional<BatcherCommand> value;
    {
      absl::MutexLock lock(state_->mu);
      value = TakeLocked(&resume);
    }
    if (resume != nullptr) {
      base::internal::ResumeOn(resume->executor, resume->handle);
    }
    return value;
  }

  /// \brief Rejects new sends, fails suspended ones and wakes the
  /// consumer.
  ///
  /// Already accepted values stay receivable. Suspended `Send`
  /// coroutines resume with `FailedPrecondition`.
  void Close() {
    std::vector<SendWaiter*> woken;
    {
      absl::MutexLock lock(state_->mu);
      if (state_->closed) {
        return;
      }
      state_->closed = true;
      while (!state_->senders.empty()) {
        SendWaiter* waiter = state_->senders.front();
        state_->senders.pop_front();
        waiter->detached = true;
        woken.push_back(waiter);
      }
    }
    wakeup_->Notify();
    for (SendWaiter* waiter : woken) {
      base::internal::ResumeOn(waiter->executor, waiter->handle);
    }
  }

  /// \brief Reports whether the queue rejects sends.
  [[nodiscard]] bool IsClosed() const {
    absl::MutexLock lock(state_->mu);
    return state_->closed;
  }

  /// \brief Returns the number of accepted, unreceived commands.
  [[nodiscard]] std::size_t Len() const {
    absl::MutexLock lock(state_->mu);
    return state_->queued.size();
  }

  /// \brief Returns the queue's bound.
  [[nodiscard]] std::size_t Capacity() const { return state_->capacity; }

  /// \brief Returns the wake-up event this queue notifies.
  [[nodiscard]] const std::shared_ptr<Wakeup>& wakeup() const {
    return wakeup_;
  }

 private:
  // One suspended `Send` coroutine parked for capacity. The waiter lives
  // in the awaiter, which lives in the suspended coroutine's frame; the
  // queue tracks it by pointer until it is detached. The value is
  // optional so the waiter can default-construct before the send parks.
  struct SendWaiter {
    std::optional<BatcherCommand> value;
    std::coroutine_handle<> handle;
    async_simple::Executor* executor = nullptr;
    // True once the value was accepted into the queue.
    bool delivered = false;
    // True once the queue stopped tracking this waiter.
    bool detached = false;
  };

  struct State {
    absl::Mutex mu;
    std::deque<BatcherCommand> queued ABSL_GUARDED_BY(mu);
    std::deque<SendWaiter*> senders ABSL_GUARDED_BY(mu);
    std::size_t capacity = 0;
    bool closed ABSL_GUARDED_BY(mu) = false;
  };

  static absl::Status ClosedError() {
    return absl::FailedPreconditionError("queue is closed");
  }

  bool HasValueOrClosedLocked() const ABSL_SHARED_LOCKS_REQUIRED(state_->mu) {
    return state_->closed || !state_->queued.empty();
  }

  // Takes the oldest command. When a suspended sender waits, its value
  // takes the freed slot immediately (the FIFO of senders is ahead of
  // future TrySends); `resume` then names its waiter so the caller can
  // continue the coroutine after releasing the state mutex: with no
  // executor, resuming inline under the mutex could re-enter the queue
  // from the resumed continuation.
  std::optional<BatcherCommand> TakeLocked(SendWaiter** resume)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(state_->mu) {
    *resume = nullptr;
    if (state_->queued.empty()) {
      return std::nullopt;
    }
    BatcherCommand value = std::move(state_->queued.front());
    state_->queued.pop_front();
    if (!state_->senders.empty()) {
      SendWaiter* waiter = state_->senders.front();
      state_->senders.pop_front();
      waiter->delivered = true;
      waiter->detached = true;
      state_->queued.push_back(std::move(*waiter->value));
      // Notify the model thread for the value that just moved in. The
      // wakeup's mutex is a leaf: holding the state mutex first is the
      // only order both sides ever take.
      wakeup_->Notify();
      *resume = waiter;
    }
    return value;
  }

  struct SendAwaiter {
    SendAwaiter(CommandQueue* owner, BatcherCommand* payload)
        : queue(owner), value(payload) {}

    SendAwaiter(SendAwaiter&&) = default;
    SendAwaiter(const SendAwaiter&) = delete;
    SendAwaiter& operator=(const SendAwaiter&) = delete;
    SendAwaiter& operator=(SendAwaiter&&) = delete;

    ~SendAwaiter() {
      if (waiter.handle != nullptr && !waiter.detached) {
        // The coroutine was destroyed while parked for capacity: unlink
        // the waiter so the queue never resumes a dead frame.
        absl::MutexLock lock(queue->state_->mu);
        std::erase(queue->state_->senders, &waiter);
      }
    }

    CommandQueue* queue;
    BatcherCommand* value;  // Owned by the Send coroutine frame.
    async_simple::Executor* executor = nullptr;
    SendWaiter waiter;

    SendAwaiter&& coAwait(async_simple::Executor* ex) && {
      executor = ex;
      return std::move(*this);
    }

    [[nodiscard]] bool await_ready() const noexcept { return false; }

    bool await_suspend(std::coroutine_handle<> handle) {
      {
        absl::MutexLock lock(queue->state_->mu);
        if (queue->state_->closed) {
          waiter.detached = true;
          return false;
        }
        if (queue->state_->queued.size() < queue->state_->capacity) {
          queue->state_->queued.push_back(std::move(*value));
          queue->wakeup_->Notify();
          waiter.delivered = true;
          waiter.detached = true;
          return false;
        }
        waiter.value = std::move(*value);
        waiter.handle = handle;
        waiter.executor = executor;
        queue->state_->senders.push_back(&waiter);
      }
      return true;  // Suspended until capacity frees or the queue closes.
    }

    absl::Status await_resume() {
      if (waiter.delivered) {
        return absl::OkStatus();
      }
      return ClosedError();
    }
  };

  std::shared_ptr<State> state_;
  std::shared_ptr<Wakeup> wakeup_;
};

}  // namespace openinfer::scheduler

#endif  // OPENINFER_SCHEDULER_COMMAND_QUEUE_H_
