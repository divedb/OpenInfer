// A bounded multi-producer, single-consumer channel with the semantics of
// tokio's `mpsc::channel`: the admission queue between HTTP handlers and the
// model thread.

#ifndef OPENINFER_BASE_BOUNDED_QUEUE_H_
#define OPENINFER_BASE_BOUNDED_QUEUE_H_

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "async_simple/Executor.h"
#include "openinfer/base/internal/coroutine_resume.h"

namespace openinfer::base {

/// \brief A bounded FIFO channel from many senders to one receiver.
///
/// `Create(capacity)` returns the two ends. `Sender` is copyable, one copy
/// per producer; `Receiver` is move-only. A value occupies one of the
/// `capacity` slots from the moment a send reserves it until the receiver
/// takes it out.
///
/// Semantics (those of tokio 1.46 `mpsc::channel`):
///
/// | Situation | Send side | Receive side |
/// |---|---|---|
/// | Slot free | `TrySend` and reservations succeed | — |
/// | All slots taken | `TrySend` fails `ResourceExhausted`; `Reserve` and
/// `BlockingReserve` wait in FIFO order | — | | Values queued | — | `TryRecv`
/// and `Recv` return the oldest | | Empty, a sender or permit alive | — |
/// `TryRecv` returns `nullopt`; `Recv` waits | | Empty, no sender and no permit
/// left (disconnected) | — | `TryRecv` and `Recv` return `nullopt`;
/// `IsDisconnected()` is true | | `Receiver::Close()` called | every send and
/// reservation fails `Unavailable`, waiters included; issued permits still
/// deliver | queued and permitted values can still be received, then
/// disconnected | | `Receiver` destroyed | as after `Close()`; values sent
/// through permits are dropped | — |
///
/// The slot storage is allocated once; sending and receiving never allocate.
/// All operations are thread-safe. Values are destroyed outside the lock.
///
/// \tparam T The value type; must be move-constructible.
template <typename T>
class BoundedQueue {
  class State;

 public:
  class Permit;
  class Sender;
  class Receiver;
  class ReserveAwaiter;

  /// \brief Creates a channel.
  ///
  /// \param capacity The number of slots; must be positive.
  /// \return         The sending and the receiving end.
  static std::pair<Sender, Receiver> Create(std::size_t capacity) {
    CHECK_GT(capacity, 0U) << "a bounded queue needs at least one slot";
    auto state = std::make_shared<State>(capacity);
    return {Sender(state), Receiver(state)};
  }

  /// \brief One reserved slot: sending through it cannot fail or wait.
  ///
  /// Move-only. Destroying an unused permit returns the slot. While a permit
  /// is alive the receiver is not disconnected.
  class Permit {
   public:
    Permit(Permit&&) noexcept = default;
    Permit& operator=(Permit&& other) noexcept {
      if (this != &other) {
        Release();
        state_ = std::move(other.state_);
      }
      return *this;
    }
    Permit(const Permit&) = delete;
    Permit& operator=(const Permit&) = delete;
    ~Permit() { Release(); }

    /// \brief Sends `value` into the reserved slot and consumes the permit.
    ///
    /// Delivered even after `Receiver::Close()`; dropped if the receiver was
    /// destroyed.
    ///
    /// \param value The value to send.
    void Send(T value) && {
      CHECK(state_ != nullptr) << "permit already used";
      std::exchange(state_, nullptr)->SendWithPermit(std::move(value));
    }

   private:
    friend class BoundedQueue;
    explicit Permit(std::shared_ptr<State> state) : state_(std::move(state)) {}

    void Release() {
      if (state_ != nullptr) {
        std::exchange(state_, nullptr)->ReleasePermit();
      }
    }

    std::shared_ptr<State> state_;
  };

  /// \brief Waits for a slot inside a coroutine; the result of
  /// `co_await sender.Reserve()`.
  ///
  /// Awaited from an async_simple `Lazy`, the coroutine is resumed on its
  /// executor; awaited from another coroutine type, it is resumed on the
  /// thread that freed the slot. The awaiting coroutine must not be destroyed
  /// while suspended here: it is resumed when a slot frees up or the
  /// receiver closes.
  class ReserveAwaiter {
   public:
    ReserveAwaiter(ReserveAwaiter&&) noexcept = default;
    ReserveAwaiter(const ReserveAwaiter&) = delete;
    ReserveAwaiter& operator=(const ReserveAwaiter&) = delete;
    ReserveAwaiter& operator=(ReserveAwaiter&&) = delete;
    ~ReserveAwaiter() = default;

    /// \brief The async_simple hook: remembers the awaiting executor.
    ///
    /// \param executor The executor of the awaiting `Lazy`.
    /// \return         This awaiter.
    ReserveAwaiter&& coAwait(async_simple::Executor* executor) && {
      waiter_.executor = executor;
      return std::move(*this);
    }

    /// \brief Always suspends into `await_suspend`, which may decline.
    // A member, not static: the awaiter protocol calls it on the object.
    // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
    [[nodiscard]] bool await_ready() const noexcept { return false; }

    /// \brief Takes a free slot or queues the coroutine.
    ///
    /// \param handle The awaiting coroutine.
    /// \return       False when the result is already known.
    bool await_suspend(std::coroutine_handle<> handle) {
      waiter_.handle = handle;
      return state_->Enqueue(waiter_);
    }

    /// \brief Returns the permit, or `Unavailable` when the receiver closed.
    ///
    /// \return The reservation outcome.
    absl::StatusOr<Permit> await_resume() { return state_->Outcome(waiter_); }

   private:
    friend class Sender;
    explicit ReserveAwaiter(std::shared_ptr<State> state)
        : state_(std::move(state)) {}

    std::shared_ptr<State> state_;
    typename State::Waiter waiter_;
  };

  /// \brief The sending end. Copy it once per producer.
  ///
  /// The receiver sees a disconnect once every copy (and every permit) is
  /// gone. Each copy may be used from any thread.
  class Sender {
   public:
    Sender(const Sender& other) : state_(other.state_) { state_->AddSender(); }
    Sender& operator=(const Sender& other) {
      if (this != &other) {
        Sender copy(other);
        *this = std::move(copy);
      }
      return *this;
    }
    Sender(Sender&&) noexcept = default;
    Sender& operator=(Sender&& other) noexcept {
      if (this != &other) {
        Drop();
        state_ = std::move(other.state_);
      }
      return *this;
    }
    ~Sender() { Drop(); }

    /// \brief Sends without waiting.
    ///
    /// \param value The value; dropped when the send fails.
    /// \return      OK, `ResourceExhausted` when every slot is taken, or
    ///              `Unavailable` when the receiver closed.
    absl::Status TrySend(T value) { return state_->TrySend(std::move(value)); }

    /// \brief Waits on the calling thread for a slot, then sends.
    ///
    /// \param value The value; dropped when the send fails.
    /// \return      OK, or `Unavailable` when the receiver closed.
    absl::Status BlockingSend(T value) {
      absl::StatusOr<Permit> permit = BlockingReserve();
      if (!permit.ok()) {
        return permit.status();
      }
      std::move(*permit).Send(std::move(value));
      return absl::OkStatus();
    }

    /// \brief Waits on the calling thread for a slot.
    ///
    /// \return The permit, or `Unavailable` when the receiver closed (also
    ///         while waiting).
    absl::StatusOr<Permit> BlockingReserve() {
      return state_->BlockingReserve();
    }

    /// \brief Waits in a coroutine for a slot: `co_await sender.Reserve()`.
    ///
    /// \return An awaiter producing `absl::StatusOr<Permit>`: the permit, or
    ///         `Unavailable` when the receiver closed (also while waiting).
    [[nodiscard]] ReserveAwaiter Reserve() const {
      return ReserveAwaiter(state_);
    }

    /// \brief Reports whether the receiver closed or was destroyed.
    ///
    /// \return True once no send can succeed.
    [[nodiscard]] bool IsClosed() const { return state_->IsClosed(); }

    /// \brief Returns the number of slots.
    ///
    /// \return The capacity given to `Create`.
    [[nodiscard]] std::size_t MaxCapacity() const { return state_->capacity(); }

   private:
    friend class BoundedQueue;
    explicit Sender(std::shared_ptr<State> state) : state_(std::move(state)) {
      state_->AddSender();
    }

    void Drop() {
      if (state_ != nullptr) {
        std::exchange(state_, nullptr)->RemoveSender();
      }
    }

    std::shared_ptr<State> state_;
  };

  /// \brief The receiving end; one consumer thread.
  ///
  /// Destroying it closes the channel and drops the queued values.
  class Receiver {
   public:
    Receiver(Receiver&&) noexcept = default;
    Receiver& operator=(Receiver&& other) noexcept {
      if (this != &other) {
        Drop();
        state_ = std::move(other.state_);
      }
      return *this;
    }
    Receiver(const Receiver&) = delete;
    Receiver& operator=(const Receiver&) = delete;
    ~Receiver() { Drop(); }

    /// \brief Takes the oldest value without waiting.
    ///
    /// \return The value, or `nullopt` when none is queued. Tell an idle
    ///         channel from a finished one with `IsDisconnected()`.
    std::optional<T> TryRecv() { return state_->TryRecv(); }

    /// \brief Waits on the calling thread for the oldest value.
    ///
    /// \return The value, or `nullopt` once the channel is disconnected and
    ///         drained.
    std::optional<T> Recv() { return state_->Recv(); }

    /// \brief Reports whether no value can ever arrive again.
    ///
    /// True when nothing is queued and either every sender and permit is
    /// gone, or the receiver closed and every issued permit was used or
    /// dropped. Checked after `TryRecv` returned `nullopt` it is free of
    /// races: a value sent in between makes it false.
    ///
    /// \return True when the channel is disconnected and drained.
    [[nodiscard]] bool IsDisconnected() const {
      return state_->IsDisconnected();
    }

    /// \brief Stops accepting values.
    ///
    /// Waiting and later sends fail with `Unavailable`; values already
    /// queued or covered by issued permits can still be received.
    /// Idempotent.
    void Close() { state_->Close(/*receiver_gone=*/false); }

    /// \brief Returns the number of slots.
    ///
    /// \return The capacity given to `Create`.
    [[nodiscard]] std::size_t MaxCapacity() const { return state_->capacity(); }

   private:
    friend class BoundedQueue;
    explicit Receiver(std::shared_ptr<State> state)
        : state_(std::move(state)) {}

    void Drop() {
      if (state_ != nullptr) {
        std::exchange(state_, nullptr)->Close(/*receiver_gone=*/true);
      }
    }

    std::shared_ptr<State> state_;
  };

 private:
  // The shared channel. One mutex guards everything; slots are handed over
  // in FIFO order and every wake-up happens after the mutex is released.
  //
  // Slot accounting: capacity == available_ + permits_ + size_, where
  // available_ is zero whenever a reservation is waiting (a freed slot goes
  // straight to the oldest waiter).
  class State : public std::enable_shared_from_this<State> {
   public:
    // A queued reservation. Lives in the waiting coroutine frame or on the
    // blocked thread's stack; the state only links it.
    struct Waiter {
      Waiter* next = nullptr;
      bool done = false;
      bool granted = false;
      std::coroutine_handle<> handle;
      async_simple::Executor* executor = nullptr;
    };

    explicit State(std::size_t capacity)
        : capacity_(capacity), ring_(capacity), available_(capacity) {}

    [[nodiscard]] std::size_t capacity() const { return capacity_; }

    void AddSender() {
      const absl::MutexLock lock(mu_);
      ++senders_;
    }

    void RemoveSender() {
      const absl::MutexLock lock(mu_);
      --senders_;
    }

    [[nodiscard]] bool IsClosed() const {
      const absl::MutexLock lock(mu_);
      return closed_;
    }

    [[nodiscard]] bool IsDisconnected() const {
      const absl::MutexLock lock(mu_);
      return Disconnected();
    }

    absl::Status TrySend(T value) {
      const absl::MutexLock lock(mu_);
      if (closed_) {
        return absl::UnavailableError("bounded queue closed by the receiver");
      }
      if (available_ == 0) {
        return absl::ResourceExhaustedError("bounded queue is full");
      }
      --available_;
      PushLocked(std::move(value));
      return absl::OkStatus();
    }

    absl::StatusOr<Permit> BlockingReserve() {
      Waiter waiter;
      {
        const absl::MutexLock lock(mu_);
        if (!TryGrantLocked(waiter)) {
          Append(waiter);
          mu_.Await(absl::Condition(&waiter.done));
        }
      }
      return Outcome(waiter);
    }

    // Returns true when the coroutine must suspend: the waiter is queued and
    // whoever frees a slot or closes the queue resumes it.
    bool Enqueue(Waiter& waiter) {
      const absl::MutexLock lock(mu_);
      if (TryGrantLocked(waiter)) {
        return false;
      }
      Append(waiter);
      return true;
    }

    // The outcome of a finished wait. A grant already counts as a permit.
    absl::StatusOr<Permit> Outcome(const Waiter& waiter) {
      if (!waiter.granted) {
        return absl::UnavailableError("bounded queue closed by the receiver");
      }
      return Permit(this->shared_from_this());
    }

    void SendWithPermit(T value) {
      std::optional<T> dropped;
      const absl::MutexLock lock(mu_);
      --permits_;
      if (receiver_gone_) {
        dropped.emplace(std::move(value));
        ++available_;
        return;
      }
      PushLocked(std::move(value));
    }

    void ReleasePermit() {
      Waiter* resume = nullptr;
      {
        const absl::MutexLock lock(mu_);
        --permits_;
        resume = FreeSlotLocked();
      }
      Resume(resume);
    }

    std::optional<T> TryRecv() {
      std::optional<T> value;
      Waiter* resume = nullptr;
      {
        const absl::MutexLock lock(mu_);
        if (size_ == 0) {
          return std::nullopt;
        }
        value = PopLocked();
        resume = FreeSlotLocked();
      }
      Resume(resume);
      return value;
    }

    std::optional<T> Recv() {
      std::optional<T> value;
      Waiter* resume = nullptr;
      {
        const absl::MutexLock lock(mu_,
                                   absl::Condition(this, &State::Receivable));
        if (size_ > 0) {
          value = PopLocked();
          resume = FreeSlotLocked();
        }
      }
      Resume(resume);
      return value;
    }

    void Close(bool receiver_gone) {
      absl::InlinedVector<Waiter*, 4> resume;
      std::vector<std::optional<T>> dropped;
      {
        const absl::MutexLock lock(mu_);
        closed_ = true;
        while (head_waiter_ != nullptr) {
          Waiter* waiter = PopWaiter();
          waiter->done = true;
          if (waiter->handle) {
            resume.push_back(waiter);
          }
        }
        if (receiver_gone) {
          receiver_gone_ = true;
          available_ += size_;
          while (size_ > 0) {
            dropped.push_back(PopLocked());
          }
        }
      }
      for (Waiter* waiter : resume) {
        Resume(waiter);
      }
    }

   private:
    [[nodiscard]] bool Disconnected() const ABSL_SHARED_LOCKS_REQUIRED(mu_) {
      return size_ == 0 && permits_ == 0 && (senders_ == 0 || closed_);
    }

    [[nodiscard]] bool Receivable() const ABSL_SHARED_LOCKS_REQUIRED(mu_) {
      return size_ > 0 || Disconnected();
    }

    // Takes a slot for `waiter` if one is free and nobody waits before it,
    // or settles it as failed when the queue is closed. Returns true when the
    // waiter is settled.
    bool TryGrantLocked(Waiter& waiter) ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
      if (closed_) {
        waiter.done = true;
        return true;
      }
      if (available_ > 0) {
        --available_;
        ++permits_;
        waiter.done = true;
        waiter.granted = true;
        return true;
      }
      return false;
    }

    // A slot became free: hand it to the oldest waiter, or keep it. Returns
    // a coroutine waiter to resume after unlocking (blocked threads notice
    // their `done` flag by themselves).
    Waiter* FreeSlotLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
      if (head_waiter_ == nullptr) {
        ++available_;
        return nullptr;
      }
      Waiter* waiter = PopWaiter();
      ++permits_;
      waiter->granted = true;
      waiter->done = true;
      return waiter->handle ? waiter : nullptr;
    }

    static void Resume(Waiter* waiter) {
      if (waiter != nullptr) {
        // Copy out first: resuming may destroy the waiter.
        const std::coroutine_handle<> handle = waiter->handle;
        internal::ResumeOn(waiter->executor, handle);
      }
    }

    void Append(Waiter& waiter) ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
      if (tail_waiter_ == nullptr) {
        head_waiter_ = &waiter;
      } else {
        tail_waiter_->next = &waiter;
      }
      tail_waiter_ = &waiter;
    }

    Waiter* PopWaiter() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
      Waiter* waiter = head_waiter_;
      head_waiter_ = waiter->next;
      if (head_waiter_ == nullptr) {
        tail_waiter_ = nullptr;
      }
      waiter->next = nullptr;
      return waiter;
    }

    void PushLocked(T value) ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
      ring_[(head_ + size_) % capacity_].emplace(std::move(value));
      ++size_;
    }

    std::optional<T> PopLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
      std::optional<T> value = std::move(ring_[head_]);
      ring_[head_].reset();
      head_ = (head_ + 1) % capacity_;
      --size_;
      return value;
    }

    std::size_t capacity_;
    mutable absl::Mutex mu_;
    std::vector<std::optional<T>> ring_ ABSL_GUARDED_BY(mu_);
    std::size_t head_ ABSL_GUARDED_BY(mu_) = 0;
    std::size_t size_ ABSL_GUARDED_BY(mu_) = 0;
    std::size_t available_ ABSL_GUARDED_BY(mu_) = 0;
    std::size_t permits_ ABSL_GUARDED_BY(mu_) = 0;
    std::size_t senders_ ABSL_GUARDED_BY(mu_) = 0;
    bool closed_ ABSL_GUARDED_BY(mu_) = false;
    bool receiver_gone_ ABSL_GUARDED_BY(mu_) = false;
    Waiter* head_waiter_ ABSL_GUARDED_BY(mu_) = nullptr;
    Waiter* tail_waiter_ ABSL_GUARDED_BY(mu_) = nullptr;
  };
};

}  // namespace openinfer::base

#endif  // OPENINFER_BASE_BOUNDED_QUEUE_H_
