// BoundedQueue: every row of the semantics table (full, empty, disconnected,
// closed, receiver gone), permits, blocking and coroutine reservations with
// executor-posted wake-ups, and multi-threaded stress for TSAN.

#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/notification.h"
#include "async_simple/Try.h"
#include "async_simple/coro/Lazy.h"
#include "openinfer/base/bounded_queue.h"
#include "test_executors.h"

namespace openinfer::base {
namespace {

using testing_support::ManualExecutor;
using testing_support::ThreadExecutor;
using IntQueue = BoundedQueue<int>;

// Counts destructions of live (not moved-from) instances.
class Tracked {
 public:
  explicit Tracked(std::shared_ptr<std::atomic<int>> destroyed)
      : destroyed_(std::move(destroyed)) {}
  Tracked(Tracked&&) noexcept = default;
  Tracked& operator=(Tracked&&) noexcept = default;
  Tracked(const Tracked&) = delete;
  Tracked& operator=(const Tracked&) = delete;
  ~Tracked() {
    if (destroyed_ != nullptr) {
      ++*destroyed_;
    }
  }

 private:
  std::shared_ptr<std::atomic<int>> destroyed_;
};

// Reserves a slot in a coroutine and records the outcome.
struct ReserveResult {
  bool finished = false;
  absl::Status status;
  std::optional<IntQueue::Permit> permit;
};

// Coroutine parameters are pointers: the test keeps both alive until the
// coroutine finished.
async_simple::coro::Lazy<void> ReserveInto(const IntQueue::Sender* sender,
                                           ReserveResult* result) {
  absl::StatusOr<IntQueue::Permit> permit = co_await sender->Reserve();
  result->status = permit.status();
  if (permit.ok()) {
    result->permit.emplace(std::move(*permit));
  }
  result->finished = true;
}

void StartOn(async_simple::Executor* executor,
             async_simple::coro::Lazy<void> lazy) {
  if (executor == nullptr) {
    std::move(lazy).start([](async_simple::Try<void>) {});
  } else {
    std::move(lazy).via(executor).start([](async_simple::Try<void>) {});
  }
}

TEST(BoundedQueueTest, DeliversInFifoOrder) {
  auto [sender, receiver] = IntQueue::Create(4);

  ASSERT_TRUE(sender.TrySend(1).ok());
  ASSERT_TRUE(sender.TrySend(2).ok());
  ASSERT_TRUE(sender.TrySend(3).ok());

  EXPECT_EQ(receiver.TryRecv(), 1);
  EXPECT_EQ(receiver.TryRecv(), 2);
  EXPECT_EQ(receiver.TryRecv(), 3);
}

TEST(BoundedQueueTest, TrySendFailsWhenFull) {
  auto [sender, receiver] = IntQueue::Create(2);
  ASSERT_TRUE(sender.TrySend(1).ok());
  ASSERT_TRUE(sender.TrySend(2).ok());

  const absl::Status full = sender.TrySend(3);

  EXPECT_EQ(full.code(), absl::StatusCode::kResourceExhausted) << full;
  EXPECT_EQ(receiver.TryRecv(), 1);
  EXPECT_TRUE(sender.TrySend(3).ok());
}

TEST(BoundedQueueTest, RingWrapsAroundManyTimes) {
  auto [sender, receiver] = IntQueue::Create(3);

  for (int i = 0; i < 100; ++i) {
    ASSERT_TRUE(sender.TrySend(i).ok());
    ASSERT_EQ(receiver.TryRecv(), i);
  }
}

TEST(BoundedQueueTest, EmptyButConnectedIsNotDisconnected) {
  auto [sender, receiver] = IntQueue::Create(2);

  EXPECT_EQ(receiver.TryRecv(), std::nullopt);
  EXPECT_FALSE(receiver.IsDisconnected());
}

TEST(BoundedQueueTest, DisconnectsAfterLastSenderAndDrain) {
  auto [sender, receiver] = IntQueue::Create(2);
  auto copy = sender;
  ASSERT_TRUE(copy.TrySend(7).ok());

  { [[maybe_unused]] const auto gone = std::move(sender); }
  EXPECT_FALSE(receiver.IsDisconnected());
  { [[maybe_unused]] const auto gone = std::move(copy); }

  EXPECT_FALSE(receiver.IsDisconnected());  // a value is still queued
  EXPECT_EQ(receiver.Recv(), 7);
  EXPECT_TRUE(receiver.IsDisconnected());
  EXPECT_EQ(receiver.Recv(), std::nullopt);
  EXPECT_EQ(receiver.TryRecv(), std::nullopt);
}

TEST(BoundedQueueTest, PermitKeepsChannelConnected) {
  auto [sender, receiver] = IntQueue::Create(1);
  auto permit = sender.BlockingReserve();
  ASSERT_TRUE(permit.ok()) << permit.status();

  { [[maybe_unused]] const auto gone = std::move(sender); }

  EXPECT_FALSE(receiver.IsDisconnected());
  std::move(*permit).Send(5);
  EXPECT_EQ(receiver.Recv(), 5);
  EXPECT_TRUE(receiver.IsDisconnected());
}

TEST(BoundedQueueTest, PermitHoldsASlotUntilUsedOrDropped) {
  auto [sender, receiver] = IntQueue::Create(1);
  std::optional<absl::StatusOr<IntQueue::Permit>> permit =
      sender.BlockingReserve();
  ASSERT_TRUE(permit->ok());

  EXPECT_EQ(sender.TrySend(1).code(), absl::StatusCode::kResourceExhausted);
  permit.reset();

  EXPECT_TRUE(sender.TrySend(1).ok());
}

TEST(BoundedQueueTest, CloseRejectsSendsButDrainsQueuedValues) {
  auto [sender, receiver] = IntQueue::Create(3);
  ASSERT_TRUE(sender.TrySend(1).ok());
  auto permit = sender.BlockingReserve();
  ASSERT_TRUE(permit.ok());

  receiver.Close();

  EXPECT_TRUE(sender.IsClosed());
  EXPECT_EQ(sender.TrySend(2).code(), absl::StatusCode::kUnavailable);
  EXPECT_EQ(sender.BlockingSend(2).code(), absl::StatusCode::kUnavailable);
  EXPECT_EQ(sender.BlockingReserve().status().code(),
            absl::StatusCode::kUnavailable);
  EXPECT_EQ(receiver.TryRecv(), 1);
  EXPECT_FALSE(receiver.IsDisconnected());  // the permit can still deliver
  std::move(*permit).Send(3);
  EXPECT_EQ(receiver.TryRecv(), 3);
  EXPECT_TRUE(receiver.IsDisconnected());
  EXPECT_EQ(receiver.Recv(), std::nullopt);
}

TEST(BoundedQueueTest, ClosedWithLiveSendersStillEndsAfterDrain) {
  auto [sender, receiver] = IntQueue::Create(2);
  ASSERT_TRUE(sender.TrySend(1).ok());

  receiver.Close();

  EXPECT_EQ(receiver.Recv(), 1);
  EXPECT_EQ(receiver.Recv(), std::nullopt);
}

TEST(BoundedQueueTest, DestroyingReceiverDropsQueuedValues) {
  auto destroyed = std::make_shared<std::atomic<int>>(0);
  auto [sender, receiver] = BoundedQueue<Tracked>::Create(3);
  ASSERT_TRUE(sender.TrySend(Tracked(destroyed)).ok());
  ASSERT_TRUE(sender.TrySend(Tracked(destroyed)).ok());
  auto permit = sender.BlockingReserve();
  ASSERT_TRUE(permit.ok());

  { [[maybe_unused]] const auto gone = std::move(receiver); }

  EXPECT_EQ(*destroyed, 2);
  EXPECT_TRUE(sender.IsClosed());
  EXPECT_EQ(sender.TrySend(Tracked(destroyed)).code(),
            absl::StatusCode::kUnavailable);
  EXPECT_EQ(*destroyed, 3);
  std::move(*permit).Send(Tracked(destroyed));  // dropped, not stored
  EXPECT_EQ(*destroyed, 4);
}

TEST(BoundedQueueTest, CarriesMoveOnlyValues) {
  auto [sender, receiver] = BoundedQueue<std::unique_ptr<int>>::Create(1);

  ASSERT_TRUE(sender.TrySend(std::make_unique<int>(9)).ok());
  const std::optional<std::unique_ptr<int>> value = receiver.TryRecv();

  ASSERT_TRUE(value.has_value() && *value != nullptr);
  if (value.has_value()) {
    EXPECT_EQ(**value, 9);
  }
}

TEST(BoundedQueueTest, ReportsMaxCapacity) {
  auto [sender, receiver] = IntQueue::Create(256);

  EXPECT_EQ(sender.MaxCapacity(), 256U);
  EXPECT_EQ(receiver.MaxCapacity(), 256U);
}

TEST(BoundedQueueTest, BlockingSendWaitsForAFreeSlot) {
  auto [sender, receiver] = IntQueue::Create(1);
  ASSERT_TRUE(sender.TrySend(1).ok());
  absl::Notification sent;

  std::thread producer([&sender, &sent] {
    EXPECT_TRUE(sender.BlockingSend(2).ok());
    sent.Notify();
  });
  EXPECT_FALSE(sent.WaitForNotificationWithTimeout(absl::Milliseconds(50)));
  EXPECT_EQ(receiver.Recv(), 1);
  producer.join();

  EXPECT_TRUE(sent.HasBeenNotified());
  EXPECT_EQ(receiver.Recv(), 2);
}

TEST(BoundedQueueTest, CloseWakesBlockedSender) {
  auto [sender, receiver] = IntQueue::Create(1);
  ASSERT_TRUE(sender.TrySend(1).ok());
  absl::Status result;

  std::thread producer([&sender, &result] { result = sender.BlockingSend(2); });
  absl::SleepFor(absl::Milliseconds(20));
  receiver.Close();
  producer.join();

  EXPECT_EQ(result.code(), absl::StatusCode::kUnavailable);
}

TEST(BoundedQueueTest, RecvWaitsForAValue) {
  auto [sender, receiver] = IntQueue::Create(1);

  std::thread producer([&sender] {
    absl::SleepFor(absl::Milliseconds(20));
    EXPECT_TRUE(sender.TrySend(4).ok());
  });

  EXPECT_EQ(receiver.Recv(), 4);
  producer.join();
}

TEST(BoundedQueueTest, RecvWakesOnDisconnect) {
  auto [sender, receiver] = IntQueue::Create(1);

  std::thread producer([moved = std::move(sender)]() mutable {
    absl::SleepFor(absl::Milliseconds(20));
    [[maybe_unused]] const auto gone = std::move(moved);
  });

  EXPECT_EQ(receiver.Recv(), std::nullopt);
  producer.join();
}

TEST(BoundedQueueCoroutineTest, ReserveCompletesImmediatelyWhenFree) {
  ManualExecutor executor;
  auto [sender, receiver] = IntQueue::Create(1);
  ReserveResult result;

  StartOn(&executor, ReserveInto(&sender, &result));
  executor.RunPending();

  ASSERT_TRUE(result.finished);
  ASSERT_TRUE(result.status.ok()) << result.status;
  ASSERT_TRUE(result.permit.has_value());
  if (result.permit.has_value()) {
    std::move(*result.permit).Send(1);
  }
  EXPECT_EQ(receiver.TryRecv(), 1);
}

TEST(BoundedQueueCoroutineTest, WakeUpIsPostedToTheExecutor) {
  ManualExecutor executor;
  auto [sender, receiver] = IntQueue::Create(1);
  ASSERT_TRUE(sender.TrySend(1).ok());
  ReserveResult result;
  StartOn(&executor, ReserveInto(&sender, &result));
  executor.RunPending();
  ASSERT_FALSE(result.finished);

  EXPECT_EQ(receiver.TryRecv(), 1);

  EXPECT_FALSE(result.finished);  // not resumed on the receiving thread
  EXPECT_EQ(executor.Pending(), 1U);
  executor.RunPending();
  ASSERT_TRUE(result.finished);
  EXPECT_TRUE(result.status.ok()) << result.status;
}

TEST(BoundedQueueCoroutineTest, WithoutExecutorResumesInline) {
  auto [sender, receiver] = IntQueue::Create(1);
  ASSERT_TRUE(sender.TrySend(1).ok());
  ReserveResult result;
  StartOn(nullptr, ReserveInto(&sender, &result));
  ASSERT_FALSE(result.finished);

  EXPECT_EQ(receiver.TryRecv(), 1);

  EXPECT_TRUE(result.finished);
  EXPECT_TRUE(result.status.ok()) << result.status;
}

TEST(BoundedQueueCoroutineTest, WaitersAreServedInFifoOrder) {
  ManualExecutor executor;
  auto [sender, receiver] = IntQueue::Create(1);
  ASSERT_TRUE(sender.TrySend(0).ok());
  ReserveResult first;
  ReserveResult second;
  StartOn(&executor, ReserveInto(&sender, &first));
  executor.RunPending();
  StartOn(&executor, ReserveInto(&sender, &second));
  executor.RunPending();

  EXPECT_EQ(receiver.TryRecv(), 0);
  executor.RunPending();

  EXPECT_TRUE(first.finished);
  EXPECT_FALSE(second.finished);
  // A queued waiter is not overtaken by TrySend.
  EXPECT_EQ(sender.TrySend(9).code(), absl::StatusCode::kResourceExhausted);
  first.permit.reset();
  executor.RunPending();
  EXPECT_TRUE(second.finished);
}

TEST(BoundedQueueCoroutineTest, CloseWakesWaitersWithUnavailable) {
  ManualExecutor executor;
  auto [sender, receiver] = IntQueue::Create(1);
  ASSERT_TRUE(sender.TrySend(0).ok());
  ReserveResult result;
  StartOn(&executor, ReserveInto(&sender, &result));
  executor.RunPending();

  receiver.Close();
  executor.RunPending();

  ASSERT_TRUE(result.finished);
  EXPECT_EQ(result.status.code(), absl::StatusCode::kUnavailable);
}

TEST(BoundedQueueDeathTest, RejectsZeroCapacity) {
  EXPECT_DEATH(IntQueue::Create(0), "at least one slot");
}

TEST(BoundedQueueDeathTest, RejectsSecondSendThroughOnePermit) {
  auto [sender, receiver] = IntQueue::Create(2);
  auto permit = sender.BlockingReserve();
  ASSERT_TRUE(permit.ok());
  IntQueue::Permit used = std::move(*permit);
  std::move(used).Send(1);

  // NOLINTNEXTLINE(bugprone-use-after-move): the misuse under test
  EXPECT_DEATH(std::move(used).Send(2), "permit already used");
}

void JoinAll(std::vector<std::thread>& threads) {
  for (auto& thread : threads) {
    thread.join();
  }
}

int CountUntilDisconnected(IntQueue::Receiver& receiver) {
  int received = 0;
  while (receiver.Recv().has_value()) {
    ++received;
  }
  return received;
}

using PairQueue = BoundedQueue<std::pair<int, int>>;

void SendSequence(PairQueue::Sender sender, int producer, int count) {
  for (int i = 0; i < count; ++i) {
    ASSERT_TRUE(sender.BlockingSend({producer, i}).ok());
  }
}

// Receives until disconnected, checking that each producer's sequence
// numbers arrive in order. Returns the number of values.
int ReceiveInProducerOrder(PairQueue::Receiver& receiver, int producers) {
  std::vector<int> next(static_cast<std::size_t>(producers), 0);
  int received = 0;
  while (auto value = receiver.Recv()) {
    int& expected = next.at(static_cast<std::size_t>(value->first));
    EXPECT_EQ(value->second, expected) << "producer " << value->first;
    expected = value->second + 1;
    ++received;
  }
  return received;
}

// Producers send (producer, sequence) pairs; each producer's values must
// arrive in order and none may be lost.
TEST(BoundedQueueStressTest, ManyBlockingProducersDeliverEverything) {
  constexpr int kProducers = 8;
  constexpr int kPerProducer = 2000;
  auto [sender, receiver] = PairQueue::Create(16);
  std::vector<std::thread> producers;
  producers.reserve(kProducers);
  for (int p = 0; p < kProducers; ++p) {
    producers.emplace_back(SendSequence, sender, p, kPerProducer);
  }
  { [[maybe_unused]] const auto gone = std::move(sender); }

  const int received = ReceiveInProducerOrder(receiver, kProducers);
  JoinAll(producers);

  EXPECT_EQ(received, kProducers * kPerProducer);
}

void SendBlocking(IntQueue::Sender sender, int count) {
  for (int i = 0; i < count; ++i) {
    ASSERT_TRUE(sender.BlockingSend(1).ok());
  }
}

void SendTrying(IntQueue::Sender sender, int count) {
  for (int sent = 0; sent < count;) {
    if (sender.TrySend(1).ok()) {
      ++sent;
    }
  }
}

// Reserves `count` slots and sends through every second permit.
void ReserveAndSendHalf(IntQueue::Sender sender, int count) {
  for (int i = 0; i < count; ++i) {
    auto permit = sender.BlockingReserve();
    ASSERT_TRUE(permit.ok());
    if (i % 2 == 0) {
      std::move(*permit).Send(1);
    }
  }
}

TEST(BoundedQueueStressTest, MixedTryAndBlockingSendersWithPermits) {
  constexpr int kPerProducer = 3000;
  auto [sender, receiver] = IntQueue::Create(4);
  std::vector<std::thread> producers;
  producers.emplace_back(SendBlocking, sender, kPerProducer);
  producers.emplace_back(SendTrying, sender, kPerProducer);
  producers.emplace_back(ReserveAndSendHalf, sender, kPerProducer);
  { [[maybe_unused]] const auto gone = std::move(sender); }

  const int received = CountUntilDisconnected(receiver);
  JoinAll(producers);

  EXPECT_EQ(received, 2 * kPerProducer + kPerProducer / 2);
}

TEST(BoundedQueueStressTest, CloseRacesWithSendersAndConsumer) {
  for (int round = 0; round < 50; ++round) {
    auto [sender, receiver] = IntQueue::Create(2);
    std::atomic<int> accepted = 0;
    std::vector<std::thread> producers;
    producers.reserve(4);
    for (int p = 0; p < 4; ++p) {
      producers.emplace_back([&accepted, copy = sender]() mutable {
        while (copy.BlockingSend(1).ok()) {
          ++accepted;
        }
      });
    }
    { [[maybe_unused]] const auto gone = std::move(sender); }
    int received = 0;
    for (int i = 0; i < round; ++i) {
      if (receiver.Recv().has_value()) {
        ++received;
      }
    }

    receiver.Close();
    while (receiver.Recv().has_value()) {
      ++received;
    }
    for (auto& producer : producers) {
      producer.join();
    }

    ASSERT_EQ(received, accepted.load()) << "round " << round;
  }
}

TEST(BoundedQueueStressTest, ReceiverDestroyedWhileProducing) {
  auto [sender, receiver] = IntQueue::Create(4);
  std::vector<std::thread> producers;
  producers.reserve(4);
  for (int p = 0; p < 4; ++p) {
    producers.emplace_back([copy = sender]() mutable {
      while (copy.BlockingSend(1).ok()) {
      }
      EXPECT_TRUE(copy.IsClosed());
    });
  }
  for (int i = 0; i < 100; ++i) {
    ASSERT_TRUE(receiver.Recv().has_value());
  }

  { [[maybe_unused]] const auto gone = std::move(receiver); }

  for (auto& producer : producers) {
    producer.join();
  }
}

// Coroutine producers on an executor thread against a blocking consumer.
async_simple::coro::Lazy<void> ProduceWithReserve(IntQueue::Sender sender,
                                                  int count,
                                                  std::atomic<int>* done) {
  for (int i = 0; i < count; ++i) {
    absl::StatusOr<IntQueue::Permit> permit = co_await sender.Reserve();
    if (!permit.ok()) {
      break;
    }
    std::move(*permit).Send(i);
  }
  ++*done;
}

TEST(BoundedQueueStressTest, CoroutineProducersOnExecutorThreads) {
  constexpr int kProducers = 4;
  constexpr int kPerProducer = 2000;
  std::atomic<int> done = 0;
  int received = 0;
  {
    ThreadExecutor first;
    ThreadExecutor second;
    auto [sender, receiver] = IntQueue::Create(8);
    for (int p = 0; p < kProducers; ++p) {
      StartOn(p % 2 == 0 ? &first : &second,
              ProduceWithReserve(sender, kPerProducer, &done));
    }
    { [[maybe_unused]] const auto gone = std::move(sender); }

    while (receiver.Recv().has_value()) {
      ++received;
    }
  }

  EXPECT_EQ(done.load(), kProducers);
  EXPECT_EQ(received, kProducers * kPerProducer);
}

}  // namespace
}  // namespace openinfer::base
