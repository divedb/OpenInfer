#ifndef OPENINFER_BASE_BOUNDED_QUEUE_H_
#define OPENINFER_BASE_BOUNDED_QUEUE_H_

#include <asio/any_io_executor.hpp>
#include <asio/error_code.hpp>
#include <asio/experimental/concurrent_channel.hpp>
#include <asio/system_executor.hpp>
#include <cstddef>
#include <memory>
#include <optional>
#include <utility>

#include "absl/base/thread_annotations.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "async_simple/Executor.h"
#include "async_simple/coro/Lazy.h"
#include "openinfer/base/internal/coroutine_resume.h"

namespace openinfer::base {

/// \brief A bounded FIFO for coroutine producers and a blocking consumer.
///
/// Keep the queue alive until all calls have finished. Close it before
/// joining the producers and consumer so blocked operations can finish.
template <typename T>
class BoundedQueue {
 public:
  explicit BoundedQueue(std::size_t capacity)
      : BoundedQueue(capacity, asio::system_executor()) {}

  /// Run this executor while senders are waiting for capacity.
  BoundedQueue(std::size_t capacity, asio::any_io_executor executor)
      : channel_(std::move(executor), capacity) {
    CHECK_GT(capacity, 0U) << "BoundedQueue capacity must be positive";
  }

  BoundedQueue(const BoundedQueue&) = delete;
  BoundedQueue& operator=(const BoundedQueue&) = delete;
  BoundedQueue(BoundedQueue&&) = delete;
  BoundedQueue& operator=(BoundedQueue&&) = delete;
  ~BoundedQueue() { Close(); }

  /// Suspends until there is room. Closing fails pending sends with
  /// FailedPrecondition.
  [[nodiscard]] async_simple::coro::Lazy<absl::Status> Send(T value) {
    co_return co_await SendAwaiter(this, std::addressof(value));
  }

  /// Returns ResourceExhausted when full or FailedPrecondition when closed.
  absl::Status TrySend(T value) {
    const absl::MutexLock lock(mu_);
    if (closed_) {
      return ClosedError();
    }
    if (!channel_.try_send(asio::error_code{}, std::move(value))) {
      return absl::ResourceExhaustedError("queue is full");
    }
    return absl::OkStatus();
  }

  /// Blocks until a value arrives or the queue is closed and drained.
  [[nodiscard]] std::optional<T> Recv() {
    const absl::MutexLock lock(mu_,
                               absl::Condition(this, &BoundedQueue::Ready));
    return TryRecvLocked();
  }

  /// Returns nullopt immediately if no value is available.
  [[nodiscard]] std::optional<T> TryRecv() {
    const absl::MutexLock lock(mu_);
    return TryRecvLocked();
  }

  /// Rejects new sends, wakes waiters and preserves already accepted values.
  void Close() {
    const absl::MutexLock lock(mu_);
    if (!closed_) {
      closed_ = true;
      // Asio 1.24 close() hides the buffer. Cancel pending sends instead,
      // serializing cancellation with send registration to avoid lost wakeups.
      channel_.cancel();
    }
  }

  [[nodiscard]] bool IsClosed() const {
    const absl::MutexLock lock(mu_);
    return closed_;
  }

 private:
  using Channel =
      asio::experimental::concurrent_channel<void(asio::error_code, T)>;

  static absl::Status ClosedError() {
    return absl::FailedPreconditionError("queue is closed");
  }

  bool Ready() const ABSL_SHARED_LOCKS_REQUIRED(mu_) {
    return closed_ || channel_.ready();
  }

  std::optional<T> TryRecvLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    std::optional<T> out;
    channel_.try_receive(
        [&out](asio::error_code, T value) { out.emplace(std::move(value)); });
    return out;
  }

  struct SendAwaiter {
    SendAwaiter(BoundedQueue* owner, T* payload)
        : queue(owner), value(payload) {}

    BoundedQueue* queue;
    T* value;  // Owned by the Send coroutine frame.
    async_simple::Executor* executor = nullptr;
    asio::error_code ec;

    SendAwaiter&& coAwait(async_simple::Executor* ex) && {
      executor = ex;
      return std::move(*this);
    }

    [[nodiscard]] bool await_ready() const noexcept { return false; }

    bool await_suspend(std::coroutine_handle<> handle) {
      const absl::MutexLock lock(queue->mu_);
      if (queue->closed_) {
        ec = asio::experimental::error::channel_closed;
        return false;
      }
      // try_send only moves the payload when it accepts the message.
      if (queue->channel_.try_send(asio::error_code{}, std::move(*value))) {
        return false;
      }
      queue->channel_.async_send(asio::error_code{}, std::move(*value),
                                 [this, handle](asio::error_code error) {
                                   ec = error;
                                   internal::ResumeOn(executor, handle);
                                 });
      return true;
    }

    absl::Status await_resume() const {
      if (!ec) {
        return absl::OkStatus();
      }
      if (ec == asio::experimental::error::channel_closed ||
          ec == asio::experimental::error::channel_cancelled) {
        return ClosedError();
      }
      return absl::InternalError(absl::StrCat("send failed: ", ec.message()));
    }
  };

  mutable absl::Mutex mu_;
  Channel channel_ ABSL_GUARDED_BY(mu_);
  bool closed_ ABSL_GUARDED_BY(mu_) = false;
};

}  // namespace openinfer::base

#endif  // OPENINFER_BASE_BOUNDED_QUEUE_H_
