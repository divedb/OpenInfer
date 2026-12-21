#ifndef OPENINFER_BASE_TOKEN_STREAM_H_
#define OPENINFER_BASE_TOKEN_STREAM_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

#include "absl/status/status.h"
#include "async_simple/Executor.h"
#include "openinfer/base/internal/coroutine_resume.h"

namespace openinfer::base {

/// \brief An unbounded stream of token ids from one producer to one consumer.
///
/// `Create()` returns the two ends, both move-only. The producer (the model
/// thread) never waits: `Push` always succeeds while the consumer is
/// present, however far behind it is. The consumer (an HTTP handler
/// coroutine) awaits tokens with `co_await receiver.Next()` and is resumed
/// on its own executor, never on the producer's thread.
///
/// Each end observes the other closing:
///
/// | Situation | Producer | Consumer |
/// |---|---|---|
/// | Tokens queued | — | `Next`/`TryNext` return the oldest |
/// | Empty, producer open | — | `Next` suspends; `TryNext` returns `nullopt` |
/// | Producer closed or destroyed | — | the queued tokens, then `nullopt`;
/// `IsFinished()` once drained | | Consumer closed or destroyed | `Push` fails
/// `Unavailable`; `IsClosed()` is true | queued tokens are dropped |
///
/// Thread-safe. The consumer side is single: at most one `Next` may be
/// pending at a time.
class TokenStream {
  class State;

 public:
  class Sender;
  class Receiver;
  class NextAwaiter;

  /// \brief Creates a stream.
  ///
  /// \return The producing and the consuming end.
  static std::pair<Sender, Receiver> Create();

  /// \brief The producing end. Destroying it closes the stream.
  class Sender {
   public:
    Sender(Sender&&) noexcept = default;
    Sender& operator=(Sender&& other) noexcept;
    Sender(const Sender&) = delete;
    Sender& operator=(const Sender&) = delete;
    ~Sender();

    /// \brief Appends a token; never waits.
    ///
    /// \param token The token id.
    /// \return      OK, or `Unavailable` when the consumer is gone (the
    ///              token is dropped; the reference ignores this result).
    absl::Status Push(std::uint32_t token);

    /// \brief Ends the stream: the consumer drains the queued tokens, then
    /// sees the end. Idempotent.
    void Close();

    /// \brief Reports whether the consumer closed or was destroyed, so the
    /// request can be abandoned.
    ///
    /// \return True once no pushed token can be received.
    [[nodiscard]] bool IsClosed() const;

   private:
    friend class TokenStream;
    explicit Sender(std::shared_ptr<State> state) : state_(std::move(state)) {}

    std::shared_ptr<State> state_;
  };

  /// \brief Awaits the next token: the result of `co_await receiver.Next()`.
  ///
  /// Awaited from an async_simple `Lazy`, the coroutine is resumed on its
  /// executor; from another coroutine type, on the thread that pushed or
  /// closed. The awaiting coroutine must not be destroyed while suspended.
  class NextAwaiter {
   public:
    NextAwaiter(NextAwaiter&&) noexcept = default;
    NextAwaiter(const NextAwaiter&) = delete;
    NextAwaiter& operator=(const NextAwaiter&) = delete;
    NextAwaiter& operator=(NextAwaiter&&) = delete;
    ~NextAwaiter() = default;

    /// \brief The async_simple hook: remembers the awaiting executor.
    ///
    /// \param executor The executor of the awaiting `Lazy`.
    /// \return         This awaiter.
    NextAwaiter&& coAwait(async_simple::Executor* executor) && {
      executor_ = executor;
      return std::move(*this);
    }

    /// \brief Always suspends into `await_suspend`, which may decline.
    // A member, not static: the awaiter protocol calls it on the object.
    // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
    [[nodiscard]] bool await_ready() const noexcept { return false; }

    /// \brief Suspends unless a token or the end is already there.
    ///
    /// \param handle The awaiting coroutine.
    /// \return       False when the result is already available.
    bool await_suspend(std::coroutine_handle<> handle);

    /// \brief Returns the oldest token, or `nullopt` at the end of the
    /// stream.
    ///
    /// \return The token or the end.
    std::optional<std::uint32_t> await_resume();

   private:
    friend class Receiver;
    friend class TokenStream;
    explicit NextAwaiter(std::shared_ptr<State> state)
        : state_(std::move(state)) {}

    std::shared_ptr<State> state_;
    std::coroutine_handle<> handle_;
    async_simple::Executor* executor_ = nullptr;
  };

  /// \brief The consuming end. Destroying it closes the stream.
  class Receiver {
   public:
    Receiver(Receiver&&) noexcept = default;
    Receiver& operator=(Receiver&& other) noexcept;
    Receiver(const Receiver&) = delete;
    Receiver& operator=(const Receiver&) = delete;
    ~Receiver();

    /// \brief Awaits the next token in a coroutine.
    ///
    /// \return An awaiter producing the oldest token, or `nullopt` once the
    ///         producer closed and every token was received.
    [[nodiscard]] NextAwaiter Next() const { return NextAwaiter(state_); }

    /// \brief Takes the oldest token without waiting.
    ///
    /// \return The token, or `nullopt` when none is queued; tell an idle
    ///         stream from a finished one with `IsFinished()`.
    std::optional<std::uint32_t> TryNext();

    /// \brief Reports whether no more tokens can be sent.
    ///
    /// Queued tokens remain readable until IsFinished() becomes true.
    [[nodiscard]] bool IsClosed() const;

    /// \brief Reports whether the stream ended and was drained.
    ///
    /// Checked after `TryNext` returned `nullopt` it is free of races: a
    /// token pushed in between makes it false.
    ///
    /// \return True when no token can arrive any more.
    [[nodiscard]] bool IsFinished() const;

    /// \brief Abandons the stream: queued tokens are dropped and later
    /// pushes fail. Idempotent.
    void Close();

   private:
    friend class TokenStream;
    explicit Receiver(std::shared_ptr<State> state)
        : state_(std::move(state)) {}

    std::shared_ptr<State> state_;
  };
};

}  // namespace openinfer::base

#endif  // OPENINFER_BASE_TOKEN_STREAM_H_
