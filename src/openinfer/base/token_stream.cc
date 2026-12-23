#include "openinfer/base/token_stream.h"

#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <utility>

#include "absl/base/thread_annotations.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/synchronization/mutex.h"
#include "async_simple/Executor.h"
#include "openinfer/base/internal/coroutine_resume.h"

namespace openinfer::base {

// One mutex guards the queue, both closure flags and the single pending
// consumer. A wake-up removes the pending consumer under the mutex and
// resumes it after releasing the mutex.
class TokenStream::State {
 public:
  absl::Status Push(std::uint32_t token) {
    NextAwaiter* resume = nullptr;
    {
      const absl::MutexLock lock(mu_);
      if (ConsumerClosed()) {
        return absl::UnavailableError("token stream closed by the consumer");
      }
      tokens_.push_back(token);
      resume = std::exchange(pending_, nullptr);
    }
    Resume(resume);
    return absl::OkStatus();
  }

  void CloseProducer() {
    NextAwaiter* resume = nullptr;
    {
      const absl::MutexLock lock(mu_);
      producer_closed_ = true;
      resume = std::exchange(pending_, nullptr);
    }
    Resume(resume);
  }

  void CloseConsumer() {
    NextAwaiter* resume = nullptr;
    {
      const absl::MutexLock lock(mu_);
      consumer_closed_.store(true, std::memory_order_relaxed);
      tokens_.clear();
      resume = std::exchange(pending_, nullptr);
    }
    Resume(resume);
  }

  [[nodiscard]] bool ConsumerClosed() const {
    return consumer_closed_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] bool Closed() const {
    const absl::MutexLock lock(mu_);
    return producer_closed_ || ConsumerClosed();
  }

  [[nodiscard]] bool Finished() const {
    const absl::MutexLock lock(mu_);
    return FinishedLocked();
  }

  std::optional<std::uint32_t> TryNext() {
    const absl::MutexLock lock(mu_);
    if (tokens_.empty()) {
      return std::nullopt;
    }
    const std::uint32_t token = tokens_.front();
    tokens_.pop_front();
    return token;
  }

  // Returns true when the consumer must suspend.
  bool Suspend(NextAwaiter& awaiter) {
    const absl::MutexLock lock(mu_);
    if (!tokens_.empty() || FinishedLocked()) {
      return false;
    }
    CHECK(pending_ == nullptr)
        << "a token stream has one consumer: Next() is already pending";
    pending_ = &awaiter;
    return true;
  }

 private:
  [[nodiscard]] bool FinishedLocked() const ABSL_SHARED_LOCKS_REQUIRED(mu_) {
    return tokens_.empty() && (producer_closed_ || ConsumerClosed());
  }

  static void Resume(NextAwaiter* awaiter) {
    if (awaiter != nullptr) {
      // Copy out first: resuming may destroy the awaiter.
      const std::coroutine_handle<> handle = awaiter->handle_;
      internal::ResumeOn(awaiter->executor_, handle);
    }
  }

  mutable absl::Mutex mu_;
  std::deque<std::uint32_t> tokens_ ABSL_GUARDED_BY(mu_);
  bool producer_closed_ ABSL_GUARDED_BY(mu_) = false;
  // The scheduler checks this flag on every token. It publishes no data.
  // Close still takes mu_ to serialize with Push and pending consumers.
  std::atomic<bool> consumer_closed_{false};
  NextAwaiter* pending_ ABSL_GUARDED_BY(mu_) = nullptr;
};

std::pair<TokenStream::Sender, TokenStream::Receiver> TokenStream::Create() {
  auto state = std::make_shared<State>();
  return {Sender(state), Receiver(state)};
}

TokenStream::Sender& TokenStream::Sender::operator=(Sender&& other) noexcept {
  if (this != &other) {
    Close();
    state_ = std::move(other.state_);
  }
  return *this;
}

TokenStream::Sender::~Sender() { Close(); }

absl::Status TokenStream::Sender::Push(std::uint32_t token) {
  CHECK(state_ != nullptr) << "push on a moved-from token stream sender";
  return state_->Push(token);
}

void TokenStream::Sender::Close() {
  if (state_ != nullptr) {
    std::exchange(state_, nullptr)->CloseProducer();
  }
}

bool TokenStream::Sender::IsClosed() const {
  return state_ == nullptr || state_->ConsumerClosed();
}

bool TokenStream::NextAwaiter::await_suspend(std::coroutine_handle<> handle) {
  handle_ = handle;
  return state_->Suspend(*this);
}

std::optional<std::uint32_t> TokenStream::NextAwaiter::await_resume() {
  return state_->TryNext();
}

TokenStream::Receiver& TokenStream::Receiver::operator=(
    Receiver&& other) noexcept {
  if (this != &other) {
    Close();
    state_ = std::move(other.state_);
  }
  return *this;
}

TokenStream::Receiver::~Receiver() { Close(); }

std::optional<std::uint32_t> TokenStream::Receiver::TryNext() {
  return state_ == nullptr ? std::nullopt : state_->TryNext();
}

bool TokenStream::Receiver::IsClosed() const {
  return state_ == nullptr || state_->Closed();
}

bool TokenStream::Receiver::IsFinished() const {
  return state_ == nullptr || state_->Finished();
}

void TokenStream::Receiver::Close() {
  if (state_ != nullptr) {
    std::exchange(state_, nullptr)->CloseConsumer();
  }
}

}  // namespace openinfer::base
