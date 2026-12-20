// TokenStream: ordering, both closure directions, executor-posted and inline
// wake-ups of the awaiting consumer, the single-consumer contract, and a
// producer/consumer stress run for TSAN.

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/synchronization/notification.h"
#include "async_simple/Try.h"
#include "async_simple/coro/Lazy.h"
#include "openinfer/base/token_stream.h"
#include "test_executors.h"

namespace openinfer::base {
namespace {

using testing_support::ManualExecutor;
using testing_support::ThreadExecutor;

// Collects tokens until the end of the stream.
struct Collected {
  std::vector<std::uint32_t> tokens;
  bool finished = false;
  // Notified as the coroutine's last action, after it stopped using the
  // receiver; the stream itself reports the end before that.
  absl::Notification done;
};

// Coroutine parameters are pointers: the test keeps both alive until `done`.
async_simple::coro::Lazy<void> Collect(TokenStream::Receiver* receiver,
                                       Collected* out) {
  while (const std::optional<std::uint32_t> token = co_await receiver->Next()) {
    out->tokens.push_back(*token);
  }
  out->finished = true;
  out->done.Notify();
}

void StartOn(async_simple::Executor* executor,
             async_simple::coro::Lazy<void> lazy) {
  if (executor == nullptr) {
    std::move(lazy).start([](async_simple::Try<void>) {});
  } else {
    std::move(lazy).via(executor).start([](async_simple::Try<void>) {});
  }
}

TEST(TokenStreamTest, TryNextReturnsTokensInOrder) {
  auto [sender, receiver] = TokenStream::Create();

  ASSERT_TRUE(sender.Push(10).ok());
  ASSERT_TRUE(sender.Push(11).ok());

  EXPECT_EQ(receiver.TryNext(), 10U);
  EXPECT_EQ(receiver.TryNext(), 11U);
  EXPECT_EQ(receiver.TryNext(), std::nullopt);
  EXPECT_FALSE(receiver.IsFinished());
}

TEST(TokenStreamTest, IsUnbounded) {
  auto [sender, receiver] = TokenStream::Create();

  for (std::uint32_t i = 0; i < 100'000; ++i) {
    ASSERT_TRUE(sender.Push(i).ok());
  }

  for (std::uint32_t i = 0; i < 100'000; ++i) {
    ASSERT_EQ(receiver.TryNext(), i);
  }
}

TEST(TokenStreamTest, ProducerCloseEndsAfterDrain) {
  auto [sender, receiver] = TokenStream::Create();
  ASSERT_TRUE(sender.Push(1).ok());

  sender.Close();

  EXPECT_FALSE(receiver.IsFinished());
  EXPECT_EQ(receiver.TryNext(), 1U);
  EXPECT_TRUE(receiver.IsFinished());
}

TEST(TokenStreamTest, DestroyingSenderClosesTheStream) {
  auto [sender, receiver] = TokenStream::Create();

  { [[maybe_unused]] const auto gone = std::move(sender); }

  EXPECT_TRUE(receiver.IsFinished());
}

TEST(TokenStreamTest, ConsumerCloseRejectsPushes) {
  auto [sender, receiver] = TokenStream::Create();
  ASSERT_TRUE(sender.Push(1).ok());
  EXPECT_FALSE(sender.IsClosed());

  receiver.Close();

  EXPECT_TRUE(sender.IsClosed());
  EXPECT_EQ(sender.Push(2).code(), absl::StatusCode::kUnavailable);
  EXPECT_EQ(receiver.TryNext(), std::nullopt);
  EXPECT_TRUE(receiver.IsFinished());
}

TEST(TokenStreamTest, DestroyingReceiverIsObservedByTheProducer) {
  auto [sender, receiver] = TokenStream::Create();

  { [[maybe_unused]] const auto gone = std::move(receiver); }

  EXPECT_TRUE(sender.IsClosed());
  EXPECT_EQ(sender.Push(1).code(), absl::StatusCode::kUnavailable);
}

TEST(TokenStreamTest, MoveAssignmentClosesTheReplacedEnd) {
  auto [first_sender, first_receiver] = TokenStream::Create();
  auto [second_sender, second_receiver] = TokenStream::Create();

  first_sender = std::move(second_sender);

  EXPECT_TRUE(first_receiver.IsFinished());
  EXPECT_FALSE(second_receiver.IsFinished());
  ASSERT_TRUE(first_sender.Push(3).ok());
  EXPECT_EQ(second_receiver.TryNext(), 3U);
}

TEST(TokenStreamCoroutineTest, NextReturnsQueuedTokensWithoutSuspending) {
  ManualExecutor executor;
  auto [sender, receiver] = TokenStream::Create();
  ASSERT_TRUE(sender.Push(1).ok());
  ASSERT_TRUE(sender.Push(2).ok());
  sender.Close();
  Collected collected;

  StartOn(&executor, Collect(&receiver, &collected));
  executor.RunPending();

  EXPECT_TRUE(collected.finished);
  EXPECT_EQ(collected.tokens, (std::vector<std::uint32_t>{1, 2}));
}

TEST(TokenStreamCoroutineTest, PushPostsTheWakeUpToTheExecutor) {
  ManualExecutor executor;
  auto [sender, receiver] = TokenStream::Create();
  Collected collected;
  StartOn(&executor, Collect(&receiver, &collected));
  executor.RunPending();
  ASSERT_EQ(executor.Pending(), 0U);

  ASSERT_TRUE(sender.Push(7).ok());

  EXPECT_TRUE(collected.tokens.empty());  // not resumed on the producer
  EXPECT_EQ(executor.Pending(), 1U);
  executor.RunPending();
  EXPECT_EQ(collected.tokens, (std::vector<std::uint32_t>{7}));
  EXPECT_FALSE(collected.finished);

  sender.Close();
  executor.RunPending();
  EXPECT_TRUE(collected.finished);
}

TEST(TokenStreamCoroutineTest, WithoutExecutorResumesInline) {
  auto [sender, receiver] = TokenStream::Create();
  Collected collected;
  StartOn(nullptr, Collect(&receiver, &collected));

  ASSERT_TRUE(sender.Push(5).ok());
  EXPECT_EQ(collected.tokens, (std::vector<std::uint32_t>{5}));

  sender.Close();
  EXPECT_TRUE(collected.finished);
}

TEST(TokenStreamCoroutineTest, ConsumerCloseFromElsewhereEndsAPendingNext) {
  ManualExecutor executor;
  auto [sender, receiver] = TokenStream::Create();
  Collected collected;
  StartOn(&executor, Collect(&receiver, &collected));
  executor.RunPending();

  receiver.Close();
  executor.RunPending();

  EXPECT_TRUE(collected.finished);
  EXPECT_TRUE(sender.IsClosed());
}

// Starts two consumers on one receiver; the second Next() must fail.
void AwaitTwice() {
  ManualExecutor executor;
  auto [sender, receiver] = TokenStream::Create();
  Collected first;
  Collected second;
  StartOn(&executor, Collect(&receiver, &first));
  StartOn(&executor, Collect(&receiver, &second));
  executor.RunPending();
}

TEST(TokenStreamDeathTest, RejectsASecondPendingNext) {
  EXPECT_DEATH(AwaitTwice(), "one consumer");
}

TEST(TokenStreamStressTest, ProducerThreadToConsumerCoroutine) {
  constexpr std::uint32_t kTokens = 50'000;
  Collected collected;
  {
    ThreadExecutor executor;
    auto [sender, receiver] = TokenStream::Create();
    StartOn(&executor, Collect(&receiver, &collected));
    std::thread producer([moved = std::move(sender)]() mutable {
      for (std::uint32_t i = 0; i < kTokens; ++i) {
        ASSERT_TRUE(moved.Push(i).ok());
      }
    });
    producer.join();
    collected.done.WaitForNotification();
  }

  ASSERT_TRUE(collected.finished);
  ASSERT_EQ(collected.tokens.size(), kTokens);
  for (std::uint32_t i = 0; i < kTokens; ++i) {
    ASSERT_EQ(collected.tokens[i], i);
  }
}

TEST(TokenStreamStressTest, ConsumerDropWhileProducing) {
  for (int round = 0; round < 20; ++round) {
    auto [sender, receiver] = TokenStream::Create();
    std::atomic<bool> saw_closed = false;
    std::thread producer([&saw_closed, moved = std::move(sender)]() mutable {
      for (std::uint32_t i = 0;; ++i) {
        if (!moved.Push(i).ok()) {
          saw_closed = moved.IsClosed();
          return;
        }
      }
    });
    for (int i = 0; i < round * 10;) {
      if (receiver.TryNext().has_value()) {
        ++i;
      }
    }

    { [[maybe_unused]] const auto gone = std::move(receiver); }
    producer.join();

    ASSERT_TRUE(saw_closed) << "round " << round;
  }
}

}  // namespace
}  // namespace openinfer::base
