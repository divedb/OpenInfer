#include "openinfer/base/bounded_queue.h"

#include <gtest/gtest.h>

#include <array>
#include <asio/io_context.hpp>
#include <asio/thread_pool.hpp>
#include <atomic>
#include <cstddef>
#include <future>
#include <memory>
#include <optional>
#include <thread>
#include <utility>

#include "absl/status/status.h"
#include "async_simple/Try.h"
#include "async_simple/coro/Lazy.h"
#include "async_simple/coro/SyncAwait.h"
#include "test_executors.h"

namespace openinfer::base {
namespace {

using async_simple::coro::syncAwait;
using IntQueue = BoundedQueue<int>;
using Result = std::optional<absl::StatusCode>;

auto Record(Result& result) {
  return [&result](async_simple::Try<absl::Status> status) {
    result = status.value().code();
  };
}

TEST(BoundedQueueDeathTest, RejectsZeroCapacity) {
  // The default Asio executor can still have workers on repeated runs.
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  asio::io_context io;
  EXPECT_DEATH(
      { const IntQueue queue(0, io.get_executor()); },
      "capacity must be positive");
}

TEST(BoundedQueueTest, FullQueuePreservesFifoOrderAndReusesCapacity) {
  IntQueue queue(2);
  EXPECT_FALSE(queue.IsClosed());
  EXPECT_EQ(queue.TryRecv(), std::nullopt);
  ASSERT_TRUE(queue.TrySend(1).ok());
  ASSERT_TRUE(queue.TrySend(2).ok());
  EXPECT_EQ(queue.TrySend(3).code(), absl::StatusCode::kResourceExhausted);

  EXPECT_EQ(queue.TryRecv(), 1);
  ASSERT_TRUE(queue.TrySend(4).ok());
  EXPECT_EQ(queue.Recv(), 2);
  EXPECT_EQ(queue.TryRecv(), 4);
  EXPECT_EQ(queue.TryRecv(), std::nullopt);
}

TEST(BoundedQueueTest, CloseRejectsBothKindsOfSendAndDrainsAcceptedValues) {
  IntQueue queue(3);
  ASSERT_TRUE(queue.TrySend(1).ok());
  ASSERT_TRUE(syncAwait(queue.Send(2)).ok());

  queue.Close();
  queue.Close();

  EXPECT_TRUE(queue.IsClosed());
  EXPECT_EQ(queue.TrySend(3).code(), absl::StatusCode::kFailedPrecondition);
  EXPECT_EQ(syncAwait(queue.Send(4)).code(),
            absl::StatusCode::kFailedPrecondition);
  EXPECT_EQ(queue.TryRecv(), 1);
  EXPECT_EQ(queue.Recv(), 2);
  EXPECT_EQ(queue.Recv(), std::nullopt);
  EXPECT_EQ(queue.TryRecv(), std::nullopt);
}

TEST(BoundedQueueTest, RecvWakesOnSend) {
  IntQueue queue(1);
  auto received = std::async(std::launch::async, [&] { return queue.Recv(); });
  EXPECT_TRUE(queue.TrySend(42).ok());
  EXPECT_EQ(received.get(), 42);
}

TEST(BoundedQueueTest, RecvWakesOnClose) {
  IntQueue queue(1);
  auto received = std::async(std::launch::async, [&] { return queue.Recv(); });
  queue.Close();
  EXPECT_EQ(received.get(), std::nullopt);
}

TEST(BoundedQueueTest, ReleasesUndeliveredPayloadAtDestruction) {
  auto payload = std::make_shared<int>(1);
  const std::weak_ptr<int> observer = payload;
  {
    BoundedQueue<std::shared_ptr<int>> queue(1);
    ASSERT_TRUE(queue.TrySend(std::move(payload)).ok());
    EXPECT_FALSE(observer.expired());
  }
  EXPECT_TRUE(observer.expired());
}

void ExpectPayload(const std::optional<std::unique_ptr<int>>& received,
                   int expected) {
  if (received && *received) {
    EXPECT_EQ(**received, expected);
  } else {
    ADD_FAILURE() << "missing payload " << expected;
  }
}

TEST(BoundedQueueTest, MoveOnlyValuesSurviveBothSendPaths) {
  asio::io_context io;
  BoundedQueue<std::unique_ptr<int>> queue(1, io.get_executor());
  Result first;
  Result second;
  queue.Send(std::make_unique<int>(1)).start(Record(first));
  ASSERT_EQ(first, absl::StatusCode::kOk);
  queue.Send(std::make_unique<int>(2)).start(Record(second));
  EXPECT_FALSE(second.has_value());

  ExpectPayload(queue.TryRecv(), 1);
  io.poll();
  EXPECT_EQ(second, absl::StatusCode::kOk);
  ExpectPayload(queue.TryRecv(), 2);
  ASSERT_TRUE(queue.TrySend(std::make_unique<int>(3)).ok());
  ExpectPayload(queue.Recv(), 3);
}

TEST(BoundedQueueTest, FullQueueResumesOneSenderPerSlotInOrder) {
  asio::io_context io;
  IntQueue queue(1, io.get_executor());
  ASSERT_TRUE(queue.TrySend(1).ok());
  Result second;
  Result third;
  queue.Send(2).start(Record(second));
  queue.Send(3).start(Record(third));
  EXPECT_EQ(io.poll(), 0U);
  EXPECT_FALSE(second.has_value());
  EXPECT_FALSE(third.has_value());

  EXPECT_EQ(queue.TryRecv(), 1);
  EXPECT_EQ(queue.TrySend(4).code(), absl::StatusCode::kResourceExhausted);
  io.poll();
  EXPECT_EQ(second, absl::StatusCode::kOk);
  EXPECT_FALSE(third.has_value());

  EXPECT_EQ(queue.TryRecv(), 2);
  io.poll();
  EXPECT_EQ(third, absl::StatusCode::kOk);
  EXPECT_EQ(queue.TryRecv(), 3);
}

TEST(BoundedQueueTest, SuspendedSendResumesOnTheCallingExecutor) {
  asio::io_context io;
  testing_support::ManualExecutor executor;
  IntQueue queue(1, io.get_executor());
  ASSERT_TRUE(queue.TrySend(1).ok());
  Result result;
  queue.Send(2).via(&executor).start(Record(result));
  executor.RunPending();
  EXPECT_FALSE(result.has_value());

  EXPECT_EQ(queue.TryRecv(), 1);
  io.poll();
  EXPECT_FALSE(result.has_value());
  EXPECT_EQ(executor.Pending(), 1U);
  executor.RunPending();
  EXPECT_EQ(result, absl::StatusCode::kOk);
  EXPECT_EQ(queue.TryRecv(), 2);
}

TEST(BoundedQueueTest, CloseFailsAllPendingSendsWithoutDroppingBufferedData) {
  asio::io_context io;
  IntQueue queue(1, io.get_executor());
  ASSERT_TRUE(queue.TrySend(1).ok());
  Result second;
  Result third;
  queue.Send(2).start(Record(second));
  queue.Send(3).start(Record(third));

  queue.Close();
  io.poll();

  EXPECT_EQ(second, absl::StatusCode::kFailedPrecondition);
  EXPECT_EQ(third, absl::StatusCode::kFailedPrecondition);
  EXPECT_EQ(queue.Recv(), 1);
  EXPECT_EQ(queue.Recv(), std::nullopt);
}

TEST(BoundedQueueTest, ClosePreservesSendAcceptedBeforeCompletionRuns) {
  asio::io_context io;
  IntQueue queue(1, io.get_executor());
  ASSERT_TRUE(queue.TrySend(1).ok());
  Result second;
  queue.Send(2).start(Record(second));
  EXPECT_EQ(queue.TryRecv(), 1);
  queue.Close();
  io.poll();
  EXPECT_EQ(second, absl::StatusCode::kOk);
  EXPECT_EQ(queue.Recv(), 2);
  EXPECT_EQ(queue.Recv(), std::nullopt);
}

async_simple::coro::Lazy<absl::Status> SendSequence(IntQueue* queue, int start,
                                                    int count) {
  for (int i = 0; i < count; ++i) {
    const auto status = co_await queue->Send(start + i);
    if (!status.ok()) {
      co_return status;
    }
  }
  co_return absl::OkStatus();
}

TEST(BoundedQueueTest, ConcurrentProducersPreservePerProducerOrder) {
  constexpr int kProducers = 4;
  constexpr int kMessages = 500;
  asio::thread_pool pool(2);
  IntQueue queue(4, pool.get_executor());
  std::atomic<int> remaining = kProducers;
  std::array<testing_support::ThreadExecutor, kProducers> producers;
  int start = 0;
  for (auto& producer : producers) {
    SendSequence(&queue, start, kMessages)
        .via(&producer)
        .start([&](async_simple::Try<absl::Status> result) {
          EXPECT_TRUE(result.value().ok()) << result.value();
          if (--remaining == 0) {
            queue.Close();
          }
        });
    start += kMessages;
  }

  std::array<int, kProducers> next{};
  while (auto value = queue.Recv()) {
    const auto id = static_cast<std::size_t>(*value / kMessages);
    EXPECT_EQ(*value % kMessages, next.at(id)++);
  }
  std::array<int, kProducers> expected{};
  expected.fill(kMessages);
  EXPECT_EQ(next, expected);
}

void RaceCloseWithReceive() {
  asio::io_context io;
  IntQueue queue(1, io.get_executor());
  ASSERT_TRUE(queue.TrySend(1).ok());
  Result second;
  queue.Send(2).start(Record(second));

  std::thread closer([&] { queue.Close(); });
  EXPECT_EQ(queue.Recv(), 1);
  closer.join();
  io.poll();

  const auto last = queue.Recv();
  EXPECT_EQ(second, last ? absl::StatusCode::kOk
                         : absl::StatusCode::kFailedPrecondition);
  EXPECT_TRUE(!last || *last == 2);
  EXPECT_EQ(queue.Recv(), std::nullopt);
}

TEST(BoundedQueueTest, CloseRacingWithReceiveNeverLosesAnAcceptedValue) {
  for (int round = 0; round < 50; ++round) {
    RaceCloseWithReceive();
  }
}

}  // namespace
}  // namespace openinfer::base
