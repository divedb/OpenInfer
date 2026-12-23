// The scheduler's ported batcher tests: 45 cases mirroring the
// reference's batcher.rs test module (24 standalone and 21 PD).

#include "openinfer/scheduler/batcher.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/numeric/bits.h"
#include "absl/status/status.h"
#include "async_simple/coro/SyncAwait.h"
#include "openinfer/base/token_stream.h"
#include "openinfer/disagg/kv_transfer.h"
#include "openinfer/disagg/layout.h"
#include "openinfer/disagg/protocol.h"
#include "openinfer/engine/batch_instruction.h"
#include "openinfer/engine/kv_page_manager.h"
#include "openinfer/engine/testing/mock_executor.h"
#include "openinfer/engine/tokens_per_page.h"
#include "openinfer/scheduler/command_queue.h"
#include "openinfer/scheduler/testing/batcher_access.h"
#include "openinfer/scheduler/transfer_manager.h"
#include "support/required.h"

namespace openinfer::scheduler {
namespace {

using ::openinfer::testing::Required;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using BatcherAccess = testing::BatcherAccess;
using engine::kTokensPerPage;
using engine::testing::GeneratedToken;
using engine::testing::MockExecutor;
using engine::testing::MockTrace;
using ReceiptReceiver = ReplyReceiver<disagg::TransferReceipt>;
using ReceiptSender = ReplySender<disagg::TransferReceipt>;

// The outcome of one token-channel try_recv.
enum class TryState : std::uint8_t { kValue, kEmpty, kDisconnected };

struct TokenTry {
  TryState state = TryState::kEmpty;
  std::uint32_t token = 0;
};

TEST(ReplyReceiverTest, FinalPollRejectsLateReservationsOrTakesPendingReply) {
  auto [late, abandoned] = MakeReply<int>();
  EXPECT_EQ(abandoned.TryRecv(true).kind, ReplyReceiver<int>::Try::kEmpty);
  EXPECT_TRUE(late.IsClosed());
  EXPECT_FALSE(late.Send(1));

  auto [ready, delivered] = MakeReply<int>();
  ASSERT_TRUE(ready.Send(2));
  auto result = delivered.TryRecv(true);
  ASSERT_TRUE(result.value.ok());
  EXPECT_EQ(*result.value, 2);
}

TokenTry TryRecv(base::TokenStream::Receiver& receiver) {
  if (std::optional<std::uint32_t> token = receiver.TryNext()) {
    return TokenTry{TryState::kValue, *token};
  }
  return TokenTry{
      receiver.IsFinished() ? TryState::kDisconnected : TryState::kEmpty, 0};
}

std::vector<std::uint32_t> ReceiveAvailable(
    base::TokenStream::Receiver& receiver) {
  std::vector<std::uint32_t> tokens;
  for (TokenTry result = TryRecv(receiver); result.state == TryState::kValue;
       result = TryRecv(receiver)) {
    tokens.push_back(result.token);
  }
  return tokens;
}

// Task receivers that stay open for the task's lifetime, as the
// reference's mem::forget does.
base::TokenStream::Sender LeakedSender() {
  auto stream = base::TokenStream::Create();
  static std::vector<base::TokenStream::Receiver> leaked;
  leaked.push_back(std::move(stream.second));
  return std::move(stream.first);
}

InferenceTask Task(std::uint32_t token, std::size_t prompt_len) {
  InferenceTask task{
      .prompt = std::vector<std::uint32_t>(prompt_len, token),
      .temperature = 0.0F,
      .top_k = std::numeric_limits<std::uint32_t>::max(),
      .top_p = 1.0F,
      .presence_penalty = std::nullopt,
      .repetition_penalty = std::nullopt,
      .frequency_penalty = std::nullopt,
      .seed = 0,
      .response = LeakedSender(),
      .max_tokens = 1,
      .ignore_eos = false,
  };
  return task;
}

std::pair<InferenceTask, base::TokenStream::Receiver> RequestWithReceiver(
    std::uint32_t prompt_token, std::size_t max_tokens) {
  InferenceTask request = Task(prompt_token, 1);
  auto stream = base::TokenStream::Create();
  request.response = std::move(stream.first);
  request.max_tokens = max_tokens;
  request.ignore_eos = true;
  return {std::move(request), std::move(stream.second)};
}

// One mock executor wrapped in a batcher, with the mock kept reachable.
struct TestBatcher {
  std::unique_ptr<Batcher> batcher;
  MockExecutor* executor = nullptr;
  MockTrace trace;
};

// The receipt the control tests use to probe an unprepared decode.
disagg::TransferReceipt NotPreparedReceipt(const std::string& request_id) {
  disagg::TransferReceipt receipt;
  receipt.version = 1;
  receipt.request_id = request_id;
  receipt.status = "completed";
  receipt.transferred_tokens = 1;
  receipt.transferred_bytes = 1;
  receipt.first_token = 9;
  receipt.finished = false;
  return receipt;
}

TestBatcher FinishMock(std::unique_ptr<MockExecutor> executor, MockTrace trace,
                       BatcherOptions options,
                       std::optional<DisaggConfig> disagg = std::nullopt) {
  TestBatcher result;
  result.executor = executor.get();
  result.trace = std::move(trace);
  if (disagg.has_value()) {
    result.batcher = std::make_unique<Batcher>(std::move(executor), options,
                                               std::move(*disagg));
  } else {
    result.batcher = std::make_unique<Batcher>(std::move(executor), options);
  }
  return result;
}

disagg::CacheLayout TestCacheLayout() {
  disagg::CacheLayout layout;
  layout.protocol_version = 1;
  layout.layout_version = 1;
  layout.architecture = "kimi_k2";
  layout.cache_dtype = disagg::CacheDtype::kFp8E4m3;
  layout.tokens_per_page = static_cast<std::uint32_t>(kTokensPerPage);
  layout.layer_count = 1;
  layout.row_width = 1;
  layout.row_bytes = 1;
  layout.page_bytes = 64;
  layout.tensor_parallel_size = 8;
  layout.pipeline_parallel_size = 1;
  return layout;
}

DisaggConfig TestDisaggConfig() {
  DisaggConfig config;
  config.cache_layout = TestCacheLayout();
  config.transfer_manager = std::make_unique<DisconnectedTransferManager>();
  config.prefer_short_direct = false;
  return config;
}

TestBatcher MockBatcher(std::optional<std::uint32_t> sample_token) {
  auto mock = MockExecutor::Create(2, sample_token);
  return FinishMock(std::move(mock.first), mock.second, BatcherOptions{});
}

TestBatcher PdBatcherFrom(std::unique_ptr<MockExecutor> executor,
                          MockTrace trace, bool separate_prefill_jobs) {
  return FinishMock(
      std::move(executor), std::move(trace),
      BatcherOptions{.separate_prefill_jobs = separate_prefill_jobs},
      TestDisaggConfig());
}

TestBatcher PdMockBatcher(std::optional<std::uint32_t> sample_token) {
  auto mock = MockExecutor::Create(2, sample_token);
  return PdBatcherFrom(std::move(mock.first), mock.second, false);
}

void QueuePrefill(TestBatcher& batcher, const std::string& request_id,
                  InferenceTask task, ReceiptSender reply) {
  std::optional<engine::KvCacheSlot> slot = batcher.executor->ReserveSlot();
  ASSERT_TRUE(slot.has_value());
  auto admitted = BatcherAccess::AdmitPrefill(
      *batcher.batcher, request_id, std::move(task), std::move(reply),
      std::move(Required(slot)), batcher.executor->MaxTaskTokens());
  ASSERT_TRUE(admitted.ok());
  ASSERT_TRUE(admitted->has_value());
  BatcherAccess::PrefillTasks(*batcher.batcher)
      .push_back(std::move(Required(*admitted)));
}

void AttachTestDestination(TestBatcher& batcher,
                           const std::string& request_id) {
  ReceiptSender reply;
  {
    // The dropped receiver leaves this destination's reply closed, as in
    // the reference's helper.
    auto channel = MakeReply<disagg::TransferReceipt>();
    reply = std::move(channel.first);
  }
  internal::PendingDestination pending;
  pending.destination.version = 1;
  pending.destination.destination.prompt_token_count = 1;
  pending.destination.destination.prefill_token_count = 1;
  pending.destination.destination.prompt_token_digest = std::string();
  pending.destination.destination.layout = TestCacheLayout();
  pending.reply = std::move(reply);
  pending.expires_at =
      std::chrono::steady_clock::now() + std::chrono::seconds(300);
  Required(BatcherAccess::Disagg(*batcher.batcher))
      .pending_destinations.emplace(request_id, std::move(pending));
}

TEST(StandaloneWithoutMooncakeTest, RejectsPdRequestsAndStillGenerates) {
  auto mock = MockExecutor::Create(1, 42);
  TestBatcher batcher =
      FinishMock(std::move(mock.first), mock.second,
                 BatcherOptions{.separate_prefill_jobs = true});
  ASSERT_FALSE(BatcherAccess::Disagg(*batcher.batcher).has_value());

  {
    std::optional<engine::KvCacheSlot> slot = batcher.executor->ReserveSlot();
    ASSERT_TRUE(slot.has_value());
    auto channel = MakeReply<disagg::TransferReceipt>();
    auto admitted = BatcherAccess::AdmitPrefill(
        *batcher.batcher, "prefill", Task(7, 1), std::move(channel.first),
        std::move(Required(slot)), batcher.executor->MaxTaskTokens());
    EXPECT_FALSE(admitted->has_value());
    auto result = channel.second.TryRecv();
    ASSERT_EQ(result.kind, ReceiptReceiver::Try::kValue);
    EXPECT_EQ(result.value.status().message(),
              "Mooncake transfer manager is not configured");
  }

  {
    std::optional<engine::KvCacheSlot> slot = batcher.executor->ReserveSlot();
    ASSERT_TRUE(slot.has_value());
    auto prepared = BatcherAccess::PrepareDecode(
        *batcher.batcher, "decode", Task(7, 1), std::move(Required(slot)));
    ASSERT_FALSE(prepared.ok());
    EXPECT_EQ(prepared.status().message(),
              "Kimi FP8 cache layout is not configured");
  }

  auto request = RequestWithReceiver(7, 1);
  CommandQueue queue(2);
  ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(request.first)}).ok());
  ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(8, 1)}).ok());
  base::TokenStream::Receiver& output = request.second;
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  EXPECT_EQ(TryRecv(output).token, 42);
}

TEST(DisaggregatedPrefillTest, ProcessesFullPromptAndSamplesFirstToken) {
  auto mock = MockExecutor::Create(1, std::nullopt);
  TestBatcher batcher =
      PdBatcherFrom(std::move(mock.first), mock.second, false);
  CommandQueue queue(1);
  auto channel = MakeReply<disagg::TransferReceipt>();
  InferenceTask request = Task(7, kTokensPerPage + 1);
  request.max_tokens = 8;
  QueuePrefill(batcher, "request-1", std::move(request),
               std::move(channel.first));

  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());

  EXPECT_EQ(channel.second.TryRecv().kind, ReceiptReceiver::Try::kEmpty);
  const internal::DecodeTask& pending =
      BatcherAccess::Pipe(*batcher.batcher)[0].decode_tasks.at(0);
  EXPECT_EQ(pending.params.processed_tokens,
            (std::vector<std::uint32_t>(kTokensPerPage + 1, 7)));
  EXPECT_EQ(pending.params.page_map.size(), 2);
  ASSERT_FALSE(batcher.trace.submission_sizes->empty());
  EXPECT_EQ(batcher.trace.submission_sizes->back(), 1);
  ASSERT_FALSE(batcher.trace.submitted_samples->empty());
  EXPECT_EQ(batcher.trace.submitted_samples->back().size(), 1);
}

TEST(OneTokenDisaggregatedPrefillTest, WritesOneRowAndSamples) {
  auto mock = MockExecutor::Create(1, std::nullopt);
  TestBatcher batcher =
      PdBatcherFrom(std::move(mock.first), mock.second, false);
  CommandQueue queue(1);
  auto channel = MakeReply<disagg::TransferReceipt>();
  InferenceTask request = Task(7, 1);
  request.max_tokens = 8;
  QueuePrefill(batcher, "request-1", std::move(request),
               std::move(channel.first));

  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());

  EXPECT_EQ(channel.second.TryRecv().kind, ReceiptReceiver::Try::kEmpty);
  const internal::DecodeTask& pending =
      BatcherAccess::Pipe(*batcher.batcher)[0].decode_tasks.at(0);
  EXPECT_EQ(pending.params.processed_tokens, (std::vector<std::uint32_t>{7}));
  EXPECT_EQ(pending.params.page_map.size(), 1);
  ASSERT_FALSE(batcher.trace.submission_sizes->empty());
  EXPECT_EQ(batcher.trace.submission_sizes->back(), 1);
  ASSERT_FALSE(batcher.trace.submitted_samples->empty());
  EXPECT_EQ(batcher.trace.submitted_samples->back().size(), 1);
}

TEST(Pp2ExportTest, WaitsForOwnedFirstSampleWithClosedTokenChannel) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  TestBatcher batcher =
      PdBatcherFrom(std::move(mock.first), mock.second, false);
  CommandQueue queue(1);
  auto channel = MakeReply<disagg::TransferReceipt>();
  QueuePrefill(batcher, "export", Task(7, 1), std::move(channel.first));
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  EXPECT_EQ(channel.second.TryRecv().kind, ReceiptReceiver::Try::kEmpty);
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());

  const internal::ExportedPrefill& exported =
      Required(BatcherAccess::Disagg(*batcher.batcher))
          .exported_prefills.at("export");
  EXPECT_EQ(exported.first_token, GeneratedToken(0, 0));
  EXPECT_EQ(exported.params.page_map.size(), 1);
  EXPECT_EQ(exported.params.processed_tokens, (std::vector<std::uint32_t>{7}));
  EXPECT_EQ(channel.second.TryRecv().kind, ReceiptReceiver::Try::kEmpty);
}

TEST(Pp2FencesTest, BatchedExportsOnceBeforePublishingPages) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  TestBatcher batcher =
      PdBatcherFrom(std::move(mock.first), mock.second, false);
  CommandQueue queue(1);
  auto first = MakeReply<disagg::TransferReceipt>();
  auto second = MakeReply<disagg::TransferReceipt>();
  QueuePrefill(batcher, "first", Task(7, 1), std::move(first.first));
  QueuePrefill(batcher, "second", Task(8, 1), std::move(second.first));

  for (int step = 0; step < 3; ++step) {
    ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  }

  EXPECT_EQ(batcher.trace.submission_sizes->at(0), 2);
  EXPECT_EQ(*batcher.trace.cache_fences, 1);
  EXPECT_EQ(Required(BatcherAccess::Disagg(*batcher.batcher))
                .exported_prefills.size(),
            2);
  EXPECT_EQ(Required(BatcherAccess::Disagg(*batcher.batcher))
                .exported_prefills.at("first")
                .first_token,
            GeneratedToken(0, 0));
  EXPECT_EQ(Required(BatcherAccess::Disagg(*batcher.batcher))
                .exported_prefills.at("second")
                .first_token,
            GeneratedToken(0, 1));
  BatcherAccess::CollectExportedPrefills(*batcher.batcher);
  EXPECT_EQ(*batcher.trace.cache_fences, 1);
  EXPECT_EQ(first.second.TryRecv().kind, ReceiptReceiver::Try::kEmpty);
  EXPECT_EQ(second.second.TryRecv().kind, ReceiptReceiver::Try::kEmpty);
}

TEST(Pp2CobatchesTest, DisaggPrefillsAndPreservesEachExportedSample) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  TestBatcher batcher = PdBatcherFrom(std::move(mock.first), mock.second, true);
  CommandQueue queue(1);
  auto first = MakeReply<disagg::TransferReceipt>();
  auto second = MakeReply<disagg::TransferReceipt>();
  QueuePrefill(batcher, "first", Task(7, kTokensPerPage / 2),
               std::move(first.first));
  QueuePrefill(batcher, "second", Task(8, kTokensPerPage / 2),
               std::move(second.first));

  for (int step = 0; step < 3; ++step) {
    ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  }

  EXPECT_EQ(batcher.trace.submission_sizes->at(0), kTokensPerPage);
  EXPECT_EQ(*batcher.trace.cache_fences, 1);
  const internal::DisaggState& disagg =
      Required(BatcherAccess::Disagg(*batcher.batcher));
  EXPECT_EQ(disagg.exported_prefills.size(), 2);
  EXPECT_EQ(disagg.exported_prefills.at("first").first_token,
            GeneratedToken(0, 0));
  EXPECT_EQ(disagg.exported_prefills.at("second").first_token,
            GeneratedToken(0, kTokensPerPage / 2));
  EXPECT_EQ(disagg.exported_prefills.at("first").params.processed_tokens,
            (std::vector<std::uint32_t>(kTokensPerPage / 2, 7)));
  EXPECT_EQ(disagg.exported_prefills.at("second").params.processed_tokens,
            (std::vector<std::uint32_t>(kTokensPerPage / 2, 8)));
}

TEST(Pp2ShortFp8Test, ExportsKeepDirectAttentionSlotsSeparate) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  TestBatcher batcher = PdBatcherFrom(std::move(mock.first), mock.second, true);
  Required(BatcherAccess::Disagg(*batcher.batcher)).prefer_short_direct = true;
  CommandQueue queue(1);
  auto first = MakeReply<disagg::TransferReceipt>();
  auto second = MakeReply<disagg::TransferReceipt>();
  QueuePrefill(batcher, "first", Task(7, kTokensPerPage / 2),
               std::move(first.first));
  QueuePrefill(batcher, "second", Task(8, kTokensPerPage / 2),
               std::move(second.first));

  for (int step = 0; step < 4; ++step) {
    ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  }

  const std::vector<std::vector<std::uint16_t>>& batches =
      *batcher.trace.batches;
  ASSERT_GE(batches.size(), 2U);
  EXPECT_EQ(batches[0], (std::vector<std::uint16_t>(kTokensPerPage / 2, 0)));
  EXPECT_EQ(batches[1], (std::vector<std::uint16_t>(kTokensPerPage / 2, 1)));
  const internal::DisaggState& disagg =
      Required(BatcherAccess::Disagg(*batcher.batcher));
  EXPECT_EQ(disagg.exported_prefills.size(), 2);
  EXPECT_EQ(disagg.exported_prefills.at("first").first_token,
            GeneratedToken(0, 0));
  EXPECT_EQ(disagg.exported_prefills.at("second").first_token,
            GeneratedToken(1, 0));
}

TEST(PdDirectBatchingTest, UsesFullPromptLengthAcrossChunks) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  TestBatcher batcher = PdBatcherFrom(std::move(mock.first), mock.second, true);
  const std::size_t short_edge = internal::kFp8Fa3MinContext - 1;
  const std::size_t long_edge = internal::kFp8Fa3MinContext;
  const std::array<std::pair<std::string, std::size_t>, 3> requests = {
      {{"workload", 5'448},
       {"short_edge", short_edge},
       {"long_edge", long_edge}}};
  for (const auto& [request_id, prompt_len] : requests) {
    auto channel = MakeReply<disagg::TransferReceipt>();
    QueuePrefill(batcher, request_id, Task(7, prompt_len),
                 std::move(channel.first));
  }
  auto& prefill_tasks = BatcherAccess::PrefillTasks(*batcher.batcher);
  EXPECT_TRUE(prefill_tasks[0].ShortDirectExport());
  EXPECT_TRUE(prefill_tasks[1].ShortDirectExport());
  EXPECT_FALSE(prefill_tasks[2].ShortDirectExport());

  internal::PrefillTask& continuing = prefill_tasks[1];
  continuing.params.pos += static_cast<std::uint32_t>(kTokensPerPage);
  continuing.consumed += kTokensPerPage;
  EXPECT_TRUE(continuing.ShortDirectExport());
}

TEST(FailedProducerFenceTest, RejectsEntireBatchedExport) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  *mock.second.fail_cache_fence = true;
  TestBatcher batcher =
      PdBatcherFrom(std::move(mock.first), mock.second, false);
  CommandQueue queue(1);
  auto first = MakeReply<disagg::TransferReceipt>();
  auto second = MakeReply<disagg::TransferReceipt>();
  QueuePrefill(batcher, "first", Task(7, 1), std::move(first.first));
  QueuePrefill(batcher, "second", Task(8, 1), std::move(second.first));
  AttachTestDestination(batcher, "first");

  for (int step = 0; step < 3; ++step) {
    ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  }

  EXPECT_EQ(*batcher.trace.cache_fences, 1);
  const internal::DisaggState& disagg =
      Required(BatcherAccess::Disagg(*batcher.batcher));
  EXPECT_TRUE(disagg.exported_prefills.empty());
  EXPECT_EQ(disagg.pending_destinations.count("first"), 0);
  auto first_result = first.second.TryRecv();
  ASSERT_EQ(first_result.kind, ReceiptReceiver::Try::kValue);
  EXPECT_THAT(first_result.value.status().message(),
              HasSubstr("mock producer fence failed"));
  auto second_result = second.second.TryRecv();
  ASSERT_EQ(second_result.kind, ReceiptReceiver::Try::kValue);
  EXPECT_THAT(second_result.value.status().message(),
              HasSubstr("mock producer fence failed"));
}

TEST(Pp2AdmitsTest, NextPrefillBeforeDestinationIsAttached) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  TestBatcher batcher = PdBatcherFrom(std::move(mock.first), mock.second, true);
  auto first = MakeReply<disagg::TransferReceipt>();
  QueuePrefill(batcher, "first", Task(7, 1), std::move(first.first));
  CommandQueue queue(1);
  auto second = MakeReply<disagg::TransferReceipt>();
  {
    AdmitPrefillCommand command{
        .request_id = "second",
        .task = Task(8, 1),
        .reply = std::move(second.first),
    };
    ASSERT_TRUE(queue.TrySend(std::move(command)).ok());
  }

  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());

  const auto find_task = [&batcher](const std::string& request_id) {
    for (const internal::Pipe& stage : BatcherAccess::Pipe(*batcher.batcher)) {
      for (const internal::DecodeTask& task : stage.decode_tasks) {
        if (task.pending_kv_export.has_value() &&
            task.pending_kv_export->request_id == request_id) {
          return &task;
        }
      }
    }
    return static_cast<const internal::DecodeTask*>(nullptr);
  };
  const internal::DecodeTask* first_task = find_task("first");
  ASSERT_NE(first_task, nullptr);
  EXPECT_EQ(first_task->params.processed_tokens,
            (std::vector<std::uint32_t>{7}));
  const internal::DecodeTask* second_task = find_task("second");
  ASSERT_NE(second_task, nullptr);
  EXPECT_EQ(second_task->params.processed_tokens,
            (std::vector<std::uint32_t>{8}));
  EXPECT_NE(first_task->params.cache_slot.slot(),
            second_task->params.cache_slot.slot());
  EXPECT_TRUE(Required(BatcherAccess::Disagg(*batcher.batcher))
                  .pending_destinations.empty());
  EXPECT_EQ(first.second.TryRecv().kind, ReceiptReceiver::Try::kEmpty);
  EXPECT_EQ(second.second.TryRecv().kind, ReceiptReceiver::Try::kEmpty);
}

TEST(AbandonedExportTest, ReleasesPagesUnlessTransferIsRunning) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  TestBatcher batcher =
      PdBatcherFrom(std::move(mock.first), mock.second, false);
  CommandQueue queue(1);
  {
    auto channel = MakeReply<disagg::TransferReceipt>();
    QueuePrefill(batcher, "abandoned", Task(7, 1), std::move(channel.first));
    for (int step = 0; step < 3; ++step) {
      ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
    }
  }
  EXPECT_EQ(Required(BatcherAccess::Disagg(*batcher.batcher))
                .exported_prefills.count("abandoned"),
            1);
  BatcherAccess::CollectAbandonedPrefills(*batcher.batcher);
  EXPECT_EQ(Required(BatcherAccess::Disagg(*batcher.batcher))
                .exported_prefills.count("abandoned"),
            0);
  {
    std::optional<engine::KvCachePage> page = batcher.executor->ReservePage(0);
    ASSERT_TRUE(page.has_value());
    EXPECT_EQ(Required(page).page(), 0);
  }

  {
    auto channel = MakeReply<disagg::TransferReceipt>();
    QueuePrefill(batcher, "transferring", Task(8, 1), std::move(channel.first));
    for (int step = 0; step < 3; ++step) {
      ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
    }
  }
  internal::ExportedPrefill& exported =
      Required(BatcherAccess::Disagg(*batcher.batcher))
          .exported_prefills.at("transferring");
  exported.transfer_started = true;
  exported.expires_at =
      std::chrono::steady_clock::now() - std::chrono::seconds(1);
  BatcherAccess::CollectAbandonedPrefills(*batcher.batcher);
  EXPECT_EQ(Required(BatcherAccess::Disagg(*batcher.batcher))
                .exported_prefills.count("transferring"),
            1);
  {
    std::optional<engine::KvCachePage> page = batcher.executor->ReservePage(0);
    ASSERT_TRUE(page.has_value());
    EXPECT_NE(Required(page).page(), 0);
  }
  BatcherAccess::FinishKvTransfer(
      *batcher.batcher, "transferring",
      absl::StatusOr<disagg::TransferReceipt>(
          absl::FailedPreconditionError("transfer failed")));
  EXPECT_EQ(Required(BatcherAccess::Disagg(*batcher.batcher))
                .exported_prefills.count("transferring"),
            0);
  {
    std::optional<engine::KvCachePage> page = batcher.executor->ReservePage(0);
    ASSERT_TRUE(page.has_value());
    EXPECT_EQ(Required(page).page(), 0);
  }
}

TEST(IdleDestinationAndExportTest, ExpireWithErrorsAndReleasePages) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  TestBatcher batcher =
      PdBatcherFrom(std::move(mock.first), mock.second, false);
  CommandQueue queue(1);

  AttachTestDestination(batcher, "orphan-destination");
  {
    auto live = MakeReply<disagg::TransferReceipt>();
    internal::PendingDestination& pending =
        Required(BatcherAccess::Disagg(*batcher.batcher))
            .pending_destinations.at("orphan-destination");
    pending.reply = std::move(live.first);
    pending.expires_at =
        std::chrono::steady_clock::now() - std::chrono::seconds(1);
    BatcherAccess::CollectAbandonedPrefills(*batcher.batcher);
    auto result = live.second.TryRecv();
    ASSERT_EQ(result.kind, ReceiptReceiver::Try::kValue);
    EXPECT_EQ(result.value.status().message(), "prefill destination expired");
  }
  EXPECT_EQ(Required(BatcherAccess::Disagg(*batcher.batcher))
                .pending_destinations.count("orphan-destination"),
            0);

  auto admission = MakeReply<disagg::TransferReceipt>();
  QueuePrefill(batcher, "orphan-export", Task(7, 1),
               std::move(admission.first));
  for (int step = 0; step < 3; ++step) {
    ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  }
  Required(BatcherAccess::Disagg(*batcher.batcher))
      .exported_prefills.at("orphan-export")
      .expires_at = std::chrono::steady_clock::now() - std::chrono::seconds(1);
  AttachTestDestination(batcher, "late-template");
  disagg::AttachDestinationRequest destination;
  {
    auto node = Required(BatcherAccess::Disagg(*batcher.batcher))
                    .pending_destinations.extract("late-template");
    ASSERT_FALSE(node.empty());
    destination = std::move(node.mapped().destination);
  }
  auto late = MakeReply<disagg::TransferReceipt>();
  BatcherAccess::AttachPrefillDestination(*batcher.batcher, "orphan-export",
                                          std::move(destination),
                                          std::move(late.first));
  {
    auto result = late.second.TryRecv();
    ASSERT_EQ(result.kind, ReceiptReceiver::Try::kValue);
    EXPECT_EQ(result.value.status().message(), "prefill export expired");
  }
  BatcherAccess::CollectAbandonedPrefills(*batcher.batcher);
  {
    auto result = admission.second.TryRecv();
    ASSERT_EQ(result.kind, ReceiptReceiver::Try::kValue);
    EXPECT_EQ(result.value.status().message(), "prefill export expired");
  }
  EXPECT_EQ(Required(BatcherAccess::Disagg(*batcher.batcher))
                .exported_prefills.count("orphan-export"),
            0);
  {
    std::optional<engine::KvCachePage> page = batcher.executor->ReservePage(0);
    ASSERT_TRUE(page.has_value());
    EXPECT_EQ(Required(page).page(), 0);
  }
}

TEST(DuplicatePrefillIdTest, RejectedWhileFirstSampleIsPending) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  TestBatcher batcher =
      PdBatcherFrom(std::move(mock.first), mock.second, false);
  CommandQueue queue(1);
  auto first = MakeReply<disagg::TransferReceipt>();
  auto duplicate = MakeReply<disagg::TransferReceipt>();
  QueuePrefill(batcher, "same-id", Task(7, 1), std::move(first.first));
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  std::optional<engine::KvCacheSlot> slot = batcher.executor->ReserveSlot();
  ASSERT_TRUE(slot.has_value());
  auto admitted = BatcherAccess::AdmitPrefill(
      *batcher.batcher, "same-id", Task(8, 1), std::move(duplicate.first),
      std::move(Required(slot)), batcher.executor->MaxTaskTokens());
  EXPECT_FALSE(admitted->has_value());
  EXPECT_EQ(BatcherAccess::Pipe(*batcher.batcher)[0].decode_tasks.size(), 1);
  EXPECT_EQ(first.second.TryRecv().kind, ReceiptReceiver::Try::kEmpty);
  auto result = duplicate.second.TryRecv();
  ASSERT_EQ(result.kind, ReceiptReceiver::Try::kValue);
  EXPECT_EQ(result.value.status().message(), "duplicate prefill request_id");
}

TEST(ImportedFirstTokenTest, UsesExplicitTokenStep) {
  TestBatcher batcher = PdMockBatcher(std::nullopt);
  std::optional<engine::KvCacheSlot> cache_slot =
      batcher.executor->ReserveSlot();
  ASSERT_TRUE(cache_slot.has_value());
  std::optional<engine::KvCachePage> page = batcher.executor->ReservePage(0);
  ASSERT_TRUE(page.has_value());
  auto stream = base::TokenStream::Create();
  internal::TaskParams params{
      .response = std::move(stream.first),
      .rng = base::ChaCha20Rng::SeedFromU64(0),
      .temperature = 0.0F,
      .presence_penalty = std::nullopt,
      .repetition_penalty = std::nullopt,
      .frequency_penalty = std::nullopt,
      .top_k = std::numeric_limits<std::uint32_t>::max(),
      .top_p = 1.0F,
      .tokens_left = 4,
      .ignore_eos = false,
      .pos = 2,
      .cache_slot = std::move(Required(cache_slot)),
      .page_map = {},
      .page_reservation = std::nullopt,
      .processed_tokens = {7, 8},
      .replay_tokens_left = 0,
  };
  params.page_map.push_back(std::move(Required(page)));
  Required(BatcherAccess::Disagg(*batcher.batcher))
      .decode_sessions.emplace("request-1", std::move(params));

  disagg::TransferReceipt receipt;
  receipt.version = 1;
  receipt.request_id = "request-1";
  receipt.status = "completed";
  receipt.transferred_tokens = 2;
  receipt.transferred_bytes = 1;
  receipt.first_token = 9;
  receipt.finished = false;
  ASSERT_TRUE(
      BatcherAccess::StartDecode(*batcher.batcher, "request-1", receipt).ok());

  EXPECT_EQ(TryRecv(stream.second).token, 9);
  const internal::PrefillTask& task =
      BatcherAccess::PrefillTasks(*batcher.batcher).front();
  EXPECT_EQ(task.prompt, (std::vector<std::uint32_t>{9}));
  EXPECT_EQ(task.params.pos, 2);
  EXPECT_EQ(task.params.processed_tokens, (std::vector<std::uint32_t>{7, 8}));
  for (const internal::Pipe& stage : BatcherAccess::Pipe(*batcher.batcher)) {
    EXPECT_TRUE(stage.decode_tasks.empty());
  }
}

TEST(ControlMessagesTest, PassWaitingAdmissionsWhenAllCacheSlotsAreHeld) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  TestBatcher batcher =
      FinishMock(std::move(mock.first), mock.second, BatcherOptions{});
  auto wakeup = std::make_shared<Wakeup>();
  CommandQueue control(2, wakeup);
  CommandQueue queue(2, wakeup);
  batcher.batcher->WithControlChannel(control);
  std::vector<engine::KvCacheSlot> held_slots;
  while (auto slot = batcher.executor->ReserveSlot()) {
    held_slots.push_back(std::move(Required(slot)));
  }
  ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(7, 1)}).ok());
  auto reply = MakeReply<UnitReply>();
  {
    StartDecodeCommand command{
        .request_id = "not-prepared",
        .receipt = NotPreparedReceipt("not-prepared"),
        .reply = std::move(reply.first),
    };
    ASSERT_TRUE(control.TrySend(std::move(command)).ok());
  }

  BatcherAccess::DrainControl(*batcher.batcher);
  {
    auto result = reply.second.TryRecv();
    ASSERT_EQ(result.kind, ReplyReceiver<UnitReply>::Try::kValue);
    EXPECT_EQ(result.value.status().message(),
              "decode request is not prepared");
  }
  held_slots.clear();
  auto admitted = BatcherAccess::AcceptTask(*batcher.batcher, queue);
  ASSERT_TRUE(admitted.ok());
  ASSERT_TRUE(admitted->has_value());
  EXPECT_EQ(Required(*admitted).prompt, (std::vector<std::uint32_t>{7}));
}

TEST(FullCacheSlotsTest, LeaveStandaloneRequestsInBoundedChannel) {
  TestBatcher batcher = MockBatcher(std::nullopt);
  std::vector<engine::KvCacheSlot> held_slots;
  while (auto slot = batcher.executor->ReserveSlot()) {
    held_slots.push_back(std::move(Required(slot)));
  }
  CommandQueue queue(1);
  ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(7, 1)}).ok());

  auto admitted = BatcherAccess::AcceptTask(*batcher.batcher, queue);
  ASSERT_TRUE(admitted.ok());
  EXPECT_FALSE(admitted->has_value());
  EXPECT_EQ(queue.TrySend(GenerateCommand{Task(8, 1)}).code(),
            absl::StatusCode::kResourceExhausted);

  held_slots.clear();
  auto next = BatcherAccess::AcceptTask(*batcher.batcher, queue);
  ASSERT_TRUE(next.ok());
  ASSERT_TRUE(next->has_value());
  EXPECT_EQ(Required(*next).prompt, (std::vector<std::uint32_t>{7}));
}

TEST(DeferredAdmissionsTest, KeepSenderBackpressureAndControlCapacity) {
  TestBatcher batcher = PdMockBatcher(std::nullopt);
  {
    auto running = MakeReply<disagg::TransferReceipt>();
    QueuePrefill(batcher, "running", Task(1, 1), std::move(running.first));
  }
  std::vector<engine::KvCacheSlot> held_slots;
  while (auto slot = batcher.executor->ReserveSlot()) {
    held_slots.push_back(std::move(Required(slot)));
  }
  auto wakeup = std::make_shared<Wakeup>();
  CommandQueue queue(2, wakeup);
  for (const std::uint32_t token : {10U, 11U}) {
    ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(token, 1)}).ok());
  }
  {
    auto admitted = BatcherAccess::AcceptTask(*batcher.batcher, queue);
    ASSERT_TRUE(admitted.ok());
    EXPECT_FALSE(admitted->has_value());
  }
  for (const std::uint32_t token : {12U, 13U}) {
    ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(token, 1)}).ok());
  }
  {
    auto admitted = BatcherAccess::AcceptTask(*batcher.batcher, queue);
    ASSERT_TRUE(admitted.ok());
    EXPECT_FALSE(admitted->has_value());
  }
  EXPECT_EQ(BatcherAccess::DeferredAdmissions(*batcher.batcher).size(),
            queue.Capacity());
  EXPECT_EQ(queue.TrySend(GenerateCommand{Task(14, 1)}).code(),
            absl::StatusCode::kResourceExhausted);

  CommandQueue control(1, wakeup);
  batcher.batcher->WithControlChannel(control);
  auto reply = MakeReply<UnitReply>();
  {
    StartDecodeCommand command{
        .request_id = "not-prepared",
        .receipt = NotPreparedReceipt("not-prepared"),
        .reply = std::move(reply.first),
    };
    ASSERT_TRUE(control.TrySend(std::move(command)).ok());
  }
  BatcherAccess::DrainControl(*batcher.batcher);
  {
    auto result = reply.second.TryRecv();
    ASSERT_EQ(result.kind, ReplyReceiver<UnitReply>::Try::kValue);
    EXPECT_EQ(result.value.status().message(),
              "decode request is not prepared");
  }
  EXPECT_EQ(queue.Len(), queue.Capacity());
  held_slots.clear();
  auto first = BatcherAccess::AcceptTask(*batcher.batcher, queue);
  ASSERT_TRUE(first.ok());
  ASSERT_TRUE(first->has_value());
  EXPECT_EQ(Required(*first).prompt, (std::vector<std::uint32_t>{10}));
}

TEST(CommandQueueTest, AsyncSendAndCloseWakeAnIdleBatcher) {
  auto wakeup = std::make_shared<Wakeup>();
  CommandQueue admissions(1, wakeup);
  CommandQueue control(1, wakeup);
  const auto before_send = wakeup->Count();
  auto request = RequestWithReceiver(7, 1);
  ASSERT_TRUE(async_simple::coro::syncAwait(
                  admissions.Send(GenerateCommand{std::move(request.first)}))
                  .ok());
  EXPECT_TRUE(
      wakeup->WaitForChange(before_send, std::chrono::nanoseconds::zero()));
  EXPECT_TRUE(admissions.TryRecv().has_value());

  const auto before_close = wakeup->Count();
  control.Close();
  EXPECT_TRUE(
      wakeup->WaitForChange(before_close, std::chrono::nanoseconds::zero()));
}

TEST(PageBudgetTest, ReservationCannotWrapPastCapacity) {
  const auto limit = std::numeric_limits<std::size_t>::max();
  PageBudget budget(limit);
  auto lease = budget.Reserve(limit);
  ASSERT_TRUE(lease.has_value());
  EXPECT_FALSE(
      budget.Reserve(PageBudget::kPrefillPageHeadroom + 1).has_value());
  EXPECT_EQ(budget.reserved(), budget.capacity());
}

TEST(IdleBatcherWakesTest, ForControlBeforeNextAdmission) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  TestBatcher batcher =
      FinishMock(std::move(mock.first), mock.second, BatcherOptions{});
  auto wakeup = std::make_shared<Wakeup>();
  CommandQueue control(1, wakeup);
  CommandQueue admissions(1, wakeup);
  batcher.batcher->WithControlChannel(control);
  auto reply = MakeReply<UnitReply>();

  StartDecodeCommand command{
      .request_id = "not-prepared",
      .receipt = NotPreparedReceipt("not-prepared"),
      .reply = std::move(reply.first),
  };

  std::atomic<bool> handled{false};
  std::thread producer([&command, &reply, &admissions, &control, &handled]() {
    ASSERT_TRUE(control.TrySend(std::move(command)).ok());
    const std::chrono::steady_clock::time_point deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < deadline) {
      auto result = reply.second.TryRecv();
      if (result.kind == ReplyReceiver<UnitReply>::Try::kValue) {
        handled =
            result.value.status().message() == "decode request is not prepared";
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(admissions.TrySend(GenerateCommand{Task(7, 1)}).ok());
  });
  auto admitted = BatcherAccess::AcceptTask(*batcher.batcher, admissions);
  ASSERT_TRUE(admitted.ok());
  ASSERT_TRUE(admitted->has_value());
  EXPECT_EQ(Required(*admitted).prompt, (std::vector<std::uint32_t>{7}));
  producer.join();
  EXPECT_TRUE(handled.load());
}

TEST(DecodePageBudgetTest, DefersAdmissionButAcceptsCancellation) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  TestBatcher batcher =
      PdBatcherFrom(std::move(mock.first), mock.second, false);
  auto wakeup = std::make_shared<Wakeup>();
  CommandQueue control(2, wakeup);
  CommandQueue queue(2, wakeup);
  std::optional<engine::KvCacheSlot> held = batcher.executor->ReserveSlot();
  ASSERT_TRUE(held.has_value());
  ASSERT_TRUE(Required(held).ReserveCapacity(batcher.executor->TotalPages()));
  auto running = MakeReply<disagg::TransferReceipt>();
  {
    auto admitted = BatcherAccess::AdmitPrefill(
        *batcher.batcher, "running", Task(9, 1), std::move(running.first),
        std::move(Required(held)), batcher.executor->MaxTaskTokens());
    ASSERT_TRUE(admitted.ok());
    ASSERT_TRUE(admitted->has_value());
    BatcherAccess::PrefillTasks(*batcher.batcher)
        .push_back(std::move(Required(*admitted)));
  }
  batcher.batcher->WithControlChannel(control);
  auto admission = MakeReply<disagg::Destination>();
  {
    PrepareDecodeCommand command{
        .request_id = "cancelled",
        .task = Task(7, 1),
        .reply = std::move(admission.first),
    };
    ASSERT_TRUE(queue.TrySend(std::move(command)).ok());
  }
  {
    auto accepted = BatcherAccess::AcceptTask(*batcher.batcher, queue);
    ASSERT_TRUE(accepted.ok());
    EXPECT_FALSE(accepted->has_value());
  }
  {
    CancelDecodeCommand command;
    command.request_id = "cancelled";
    ASSERT_TRUE(control.TrySend(std::move(command)).ok());
  }

  BatcherAccess::DrainControl(*batcher.batcher);
  EXPECT_TRUE(BatcherAccess::DeferredAdmissions(*batcher.batcher).empty());
  EXPECT_EQ(admission.second.TryRecv().kind,
            ReplyReceiver<disagg::Destination>::Try::kClosed);
  BatcherAccess::PrefillTasks(*batcher.batcher).clear();
  std::optional<engine::KvCacheSlot> next = batcher.executor->ReserveSlot();
  ASSERT_TRUE(next.has_value());
  EXPECT_TRUE(Required(next).ReserveCapacity(batcher.executor->TotalPages()));
}

TEST(PrefillPageBudgetTest, WaitsForRunningRequestToReleasePages) {
  TestBatcher batcher = PdMockBatcher(std::nullopt);
  CommandQueue queue(2);
  const std::size_t prompt_len = 600 * kTokensPerPage;
  std::optional<engine::KvCacheSlot> slot = batcher.executor->ReserveSlot();
  ASSERT_TRUE(slot.has_value());
  ASSERT_TRUE(Required(slot).ReserveCapacity(600 + 16));
  {
    auto first = MakeReply<disagg::TransferReceipt>();
    auto admitted = BatcherAccess::AdmitPrefill(
        *batcher.batcher, "first", Task(7, prompt_len), std::move(first.first),
        std::move(Required(slot)), batcher.executor->MaxTaskTokens());
    ASSERT_TRUE(admitted.ok());
    ASSERT_TRUE(admitted->has_value());
    BatcherAccess::PrefillTasks(*batcher.batcher)
        .push_back(std::move(Required(*admitted)));
  }
  AttachTestDestination(batcher, "second");

  auto second = MakeReply<disagg::TransferReceipt>();
  {
    AdmitPrefillCommand command{
        .request_id = "second",
        .task = Task(8, prompt_len),
        .reply = std::move(second.first),
    };
    ASSERT_TRUE(queue.TrySend(std::move(command)).ok());
  }
  {
    auto accepted = BatcherAccess::AcceptTask(*batcher.batcher, queue);
    ASSERT_TRUE(accepted.ok());
    EXPECT_FALSE(accepted->has_value());
  }
  EXPECT_EQ(second.second.TryRecv().kind, ReceiptReceiver::Try::kEmpty);

  BatcherAccess::PrefillTasks(*batcher.batcher).clear();
  auto admitted = BatcherAccess::AcceptTask(*batcher.batcher, queue);
  ASSERT_TRUE(admitted.ok());
  ASSERT_TRUE(admitted->has_value());
  EXPECT_EQ(Required(*admitted).prompt.size(), prompt_len);
}

TEST(PrefillOnlyReservesTest, PromptKvNotDecodeContinuation) {
  TestBatcher batcher = PdMockBatcher(std::nullopt);
  const std::size_t prompt_len = 128 * kTokensPerPage;
  InferenceTask request = Task(7, prompt_len);
  request.max_tokens = (1024 - 128) * kTokensPerPage;
  AttachTestDestination(batcher, "long-output");
  CommandQueue queue(1);
  auto reply = MakeReply<disagg::TransferReceipt>();
  {
    AdmitPrefillCommand command{
        .request_id = "long-output",
        .task = std::move(request),
        .reply = std::move(reply.first),
    };
    ASSERT_TRUE(queue.TrySend(std::move(command)).ok());
  }

  auto admitted = BatcherAccess::AcceptTask(*batcher.batcher, queue);
  ASSERT_TRUE(admitted.ok());
  ASSERT_TRUE(admitted->has_value());
  EXPECT_EQ(Required(*admitted).prompt.size(), prompt_len);
}

TEST(ChunkedPrefillTest, KeepsDecodePageFloorUntilContinuationFinishes) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  mock.first->SetPages(engine::KvPageManager(16, 18));
  TestBatcher batcher =
      FinishMock(std::move(mock.first), mock.second, BatcherOptions{});
  CommandQueue queue(1);
  ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(7, 2 * kTokensPerPage)}).ok());

  auto accepted = BatcherAccess::AcceptTask(*batcher.batcher, queue);
  ASSERT_TRUE(accepted.ok());
  ASSERT_TRUE(accepted->has_value());
  auto appended = BatcherAccess::AppendPrefillTokens(
      *batcher.batcher, std::move(Required(*accepted)), 0, kTokensPerPage, 0);
  ASSERT_TRUE(appended.ok());
  ASSERT_TRUE(appended->has_value());
  EXPECT_EQ(Required(*appended).params.pos, kTokensPerPage);
  BatcherAccess::Batch(*batcher.batcher).clear();

  std::optional<engine::KvCachePage> held_page =
      batcher.executor->ReservePage(0);
  ASSERT_TRUE(held_page.has_value());
  EXPECT_EQ(batcher.executor->AvailablePages(), 16);
  BatcherAccess::PrefillTasks(*batcher.batcher)
      .push_back(std::move(Required(*appended)));
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  {
    const internal::PrefillTask& waiting =
        BatcherAccess::PrefillTasks(*batcher.batcher).front();
    EXPECT_EQ(waiting.params.pos, kTokensPerPage);
    EXPECT_EQ(waiting.RemainingPrompt().size(), kTokensPerPage);
  }

  held_page.reset();
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  EXPECT_TRUE(BatcherAccess::PrefillTasks(*batcher.batcher).empty());
}

TEST(ReservedPdContinuationTest, UsesItsPageBudgetBelowSpareFloor) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  mock.first->SetPages(engine::KvPageManager(16, 18));
  TestBatcher batcher =
      FinishMock(std::move(mock.first), mock.second, BatcherOptions{});
  CommandQueue queue(1);
  ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(7, 2 * kTokensPerPage)}).ok());

  auto accepted = BatcherAccess::AcceptTask(*batcher.batcher, queue);
  ASSERT_TRUE(accepted.ok());
  ASSERT_TRUE(accepted->has_value());
  ASSERT_TRUE(Required(*accepted).params.cache_slot.ReserveCapacity(2));
  auto appended = BatcherAccess::AppendPrefillTokens(
      *batcher.batcher, std::move(Required(*accepted)), 0, kTokensPerPage, 0);
  ASSERT_TRUE(appended.ok());
  BatcherAccess::Batch(*batcher.batcher).clear();

  const std::optional<engine::KvCachePage> held_page =
      batcher.executor->ReservePage(0);
  ASSERT_TRUE(held_page.has_value());
  EXPECT_EQ(batcher.executor->AvailablePages(), 16);
  BatcherAccess::PrefillTasks(*batcher.batcher)
      .push_back(std::move(Required(*appended)));
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  EXPECT_TRUE(BatcherAccess::PrefillTasks(*batcher.batcher).empty());
}

TEST(KvAdmissionTest, PreservesFifoAndReservationThroughReplay) {
  auto mock = MockExecutor::Create(1, std::nullopt);
  mock.first->SetPages(engine::KvPageManager(16, 24));
  TestBatcher batcher = FinishMock(std::move(mock.first), mock.second,
                                   BatcherOptions{.kv_admission = true});
  CommandQueue queue(4);
  const std::array<std::tuple<std::uint32_t, std::size_t, std::size_t>, 3>
      requests = {{{11, 128, 128}, {22, 64, 128}, {33, 64, 64}}};
  for (const auto& [token, prompt_len, max_tokens] : requests) {
    InferenceTask request = Task(token, prompt_len);
    request.max_tokens = max_tokens;
    ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(request)}).ok());
  }

  auto first = BatcherAccess::AcceptTask(*batcher.batcher, queue);
  auto second = BatcherAccess::AcceptTask(*batcher.batcher, queue);
  ASSERT_TRUE(first.ok());
  ASSERT_TRUE(second.ok());
  ASSERT_TRUE(first->has_value());
  ASSERT_TRUE(second->has_value());
  EXPECT_EQ(Required(BatcherAccess::PageBudgetOf(*batcher.batcher)).reserved(),
            7);
  {
    auto third = BatcherAccess::AcceptTask(*batcher.batcher, queue);
    ASSERT_TRUE(third.ok());
    EXPECT_FALSE(third->has_value());
  }
  ASSERT_TRUE(BatcherAccess::DeferredTask(*batcher.batcher).has_value());
  EXPECT_EQ(
      Required(BatcherAccess::DeferredTask(*batcher.batcher)).prompt.front(),
      33);
  ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(44, 1)}).ok());

  auto replayed = BatcherAccess::AppendPrefillTokens(
      *batcher.batcher, std::move(Required(*first)), 0, kTokensPerPage, 0);
  ASSERT_TRUE(replayed.ok());
  ASSERT_TRUE(replayed->has_value());
  Required(*replayed).ResetForReplay();
  EXPECT_EQ(Required(*replayed).params.replay_tokens_left, kTokensPerPage);
  EXPECT_EQ(Required(BatcherAccess::PageBudgetOf(*batcher.batcher)).reserved(),
            7);
  replayed->reset();
  EXPECT_EQ(Required(BatcherAccess::PageBudgetOf(*batcher.batcher)).reserved(),
            3);
  EXPECT_EQ(batcher.executor->AvailablePages(), 24);

  auto third = BatcherAccess::AcceptTask(*batcher.batcher, queue);
  ASSERT_TRUE(third.ok());
  ASSERT_TRUE(third->has_value());
  EXPECT_EQ(Required(*third).prompt.front(), 33)
      << "a deferred FIFO head cannot be bypassed";
  EXPECT_EQ(Required(BatcherAccess::PageBudgetOf(*batcher.batcher)).reserved(),
            5);
  {
    auto fourth = BatcherAccess::AcceptTask(*batcher.batcher, queue);
    ASSERT_TRUE(fourth.ok());
    ASSERT_TRUE(fourth->has_value());
    EXPECT_EQ(Required(*fourth).prompt.front(), 44);
  }
  second->reset();
  third->reset();
  EXPECT_EQ(Required(BatcherAccess::PageBudgetOf(*batcher.batcher)).reserved(),
            0);
}

TEST(KvAdmissionTest, ReleasesCanceledWorkAndSkipsCanceledFifoHead) {
  auto mock = MockExecutor::Create(1, std::nullopt);
  mock.first->SetPages(engine::KvPageManager(16, 24));
  TestBatcher batcher = FinishMock(std::move(mock.first), mock.second,
                                   BatcherOptions{.kv_admission = true});
  CommandQueue queue(4);
  auto first = RequestWithReceiver(11, 512);
  auto canceled = RequestWithReceiver(22, 512);
  auto live = RequestWithReceiver(33, 128);
  ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(first.first)}).ok());
  ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(canceled.first)}).ok());
  ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(live.first)}).ok());

  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  EXPECT_EQ(Required(BatcherAccess::PageBudgetOf(*batcher.batcher)).reserved(),
            8);
  ASSERT_TRUE(BatcherAccess::DeferredTask(*batcher.batcher).has_value());
  EXPECT_EQ(
      Required(BatcherAccess::DeferredTask(*batcher.batcher)).prompt.front(),
      22);
  canceled.second.Close();
  first.second.Close();
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  EXPECT_EQ(BatcherAccess::Total(*batcher.batcher), 1);
  EXPECT_FALSE(BatcherAccess::DeferredTask(*batcher.batcher).has_value());
  EXPECT_EQ(Required(BatcherAccess::PageBudgetOf(*batcher.batcher)).reserved(),
            2);
  EXPECT_EQ(BatcherAccess::Pipe(*batcher.batcher)[0]
                .decode_tasks.at(0)
                .params.processed_tokens.at(0),
            33);
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  EXPECT_EQ(TryRecv(live.second).token, GeneratedToken(1, 0));
}

TEST(KvAdmissionTest, CompletesMixedLengthsWithExactPpLineage) {
  for (const std::uint32_t depth : {1U, 2U, 4U}) {
    auto mock = MockExecutor::Create(depth, std::nullopt);
    mock.first->SetPages(engine::KvPageManager(16, 24));
    mock.first->SetSupportsExplicitContinuationState(true);
    TestBatcher batcher =
        FinishMock(std::move(mock.first), mock.second,
                   BatcherOptions{.kv_admission = true, .diagnostics = true});
    BatcherAccess::Diagnostics(*batcher.batcher).emplace();
    CommandQueue queue(8);
    constexpr std::array<std::size_t, 4> lengths = {63, 65, 128, 193};
    std::vector<base::TokenStream::Receiver> responses;
    for (std::size_t index = 0; index < std::size(lengths); ++index) {
      auto request = RequestWithReceiver(static_cast<std::uint32_t>(10 + index),
                                         lengths.at(index));
      ASSERT_TRUE(
          queue.TrySend(GenerateCommand{std::move(request.first)}).ok());
      responses.push_back(std::move(request.second));
    }
    // A final live request prevents blocking_recv after the tested cohort
    // has retired. Its lease also verifies whole-batcher drop.
    auto sentinel = RequestWithReceiver(99, 4096);
    ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(sentinel.first)}).ok());
    std::vector<std::vector<std::uint32_t>> actual(std::size(lengths));
    // The generic mock retires after `depth` submissions and visits each
    // cohort every `depth` calls. Budget for fully serialized request
    // lengths at that 2*depth cadence, including final removal.
    const std::size_t budget =
        (63 + 65 + 128 + 193 + 2) * std::size_t{2} * depth;
    for (std::size_t step = 0; step < budget; ++step) {
      ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
      ASSERT_LE(
          Required(BatcherAccess::PageBudgetOf(*batcher.batcher)).reserved(),
          8);
      for (std::size_t index = 0; index < actual.size(); ++index) {
        for (TokenTry result = TryRecv(responses[index]);
             result.state == TryState::kValue;
             result = TryRecv(responses[index])) {
          actual[index].push_back(result.token);
        }
      }
      if (BatcherAccess::Total(*batcher.batcher) == std::size(lengths)) {
        break;
      }
    }
    EXPECT_EQ(BatcherAccess::Total(*batcher.batcher), std::size(lengths))
        << "PP" << depth << " failed to drain";
    const BatcherCounters& counters =
        Required(BatcherAccess::Diagnostics(*batcher.batcher)).counters();
    EXPECT_EQ(counters.evictions, 0);
    EXPECT_EQ(counters.replay_tokens, 0);
    EXPECT_GT(counters.admission_deferrals, 0);

    // Reconstruct ownership from every submitted Token/cache-slot and
    // complete host Continue state, then compare all returned tokens.
    // Generation-encoded samples expose stale, cross-request and FIFO
    // errors even when requests retire and reuse cache slots.
    const std::vector<std::vector<std::uint16_t>>& batches =
        *batcher.trace.batches;
    const std::vector<std::size_t>& sizes = *batcher.trace.submission_sizes;
    const std::vector<std::vector<engine::ContinuationState>>& states =
        *batcher.trace.continuation_states;
    const std::vector<std::vector<std::pair<std::size_t, std::uint32_t>>>&
        samples = *batcher.trace.submitted_samples;
    std::vector<std::size_t> owner_by_slot(
        16, std::numeric_limits<std::size_t>::max());
    std::size_t next_owner = 0;
    std::vector<std::vector<std::uint32_t>> expected(std::size(lengths) + 1);
    for (std::size_t generation = 0; generation < sizes.size(); ++generation) {
      std::vector<std::size_t> row_owner(
          sizes[generation], std::numeric_limits<std::size_t>::max());
      for (const engine::ContinuationState& state : states[generation]) {
        const std::size_t owner = owner_by_slot[state.cache_slot];
        ASSERT_NE(owner, std::numeric_limits<std::size_t>::max());
        ASSERT_EQ(expected[owner].back(), state.latest_token);
        row_owner[state.submitted_batch_row] = owner;
      }
      const std::size_t first_token_row =
          sizes[generation] - batches[generation].size();
      for (std::size_t index = 0; index < batches[generation].size(); ++index) {
        const std::uint16_t slot = batches[generation][index];
        owner_by_slot[slot] = next_owner;
        row_owner[first_token_row + index] = next_owner;
        ++next_owner;
      }
      for (const auto& [row, token] : samples[generation]) {
        expected[row_owner[row]].push_back(token);
      }
    }
    for (std::size_t index = 0; index < std::size(lengths); ++index) {
      EXPECT_EQ(actual[index].size(), lengths.at(index))
          << "request " << index << ", PP" << depth;
      EXPECT_EQ(actual[index], expected[index])
          << "request " << index << ", PP" << depth;
    }
    // The shared lease counter outlives the batcher: dropping it must
    // release every remaining reservation.
    auto budget_state =
        Required(BatcherAccess::PageBudgetOf(*batcher.batcher)).state();
    batcher.batcher.reset();
    EXPECT_EQ(budget_state->reserved, 0)
        << "all task leases release on Batcher drop";
  }
}

TEST(PromptChunkingTest, RecordsEachConsumedTokenOnce) {
  TestBatcher batcher = MockBatcher(std::nullopt);
  std::vector<std::uint32_t> prompt(2 * kTokensPerPage);
  for (std::size_t index = 0; index < prompt.size(); ++index) {
    prompt[index] = static_cast<std::uint32_t>(index);
  }
  InferenceTask request = Task(0, 0);
  request.prompt = prompt;
  CommandQueue queue(1);
  ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(request)}).ok());
  auto accepted = BatcherAccess::AcceptTask(*batcher.batcher, queue);
  ASSERT_TRUE(accepted.ok());
  ASSERT_TRUE(accepted->has_value());

  auto appended = BatcherAccess::AppendPrefillTokens(
      *batcher.batcher, std::move(Required(*accepted)), 0, kTokensPerPage, 0);
  ASSERT_TRUE(appended.ok());
  ASSERT_TRUE(appended->has_value());
  EXPECT_EQ(Required(*appended).params.pos, kTokensPerPage);
  EXPECT_EQ(Required(*appended).params.processed_tokens,
            (std::vector<std::uint32_t>(prompt.begin(),
                                        prompt.begin() + kTokensPerPage)));

  BatcherAccess::Batch(*batcher.batcher).clear();
  {
    auto finished = BatcherAccess::AppendPrefillTokens(
        *batcher.batcher, std::move(Required(*appended)), 0, kTokensPerPage, 0);
    ASSERT_TRUE(finished.ok());
    EXPECT_FALSE(finished->has_value());
  }
  EXPECT_EQ(BatcherAccess::Pipe(*batcher.batcher)[0]
                .decode_tasks.at(0)
                .params.processed_tokens,
            prompt);
}

TEST(PartialPrefillAndDecodeSwapsTest, ResetBeforeExactReplay) {
  TestBatcher batcher = MockBatcher(std::nullopt);
  const std::uint32_t first_token = 10;
  std::vector<std::uint32_t> prompt(2 * kTokensPerPage);
  for (std::size_t index = 0; index < prompt.size(); ++index) {
    prompt[index] = first_token + static_cast<std::uint32_t>(index);
  }
  InferenceTask request = Task(0, 0);
  request.prompt = prompt;
  CommandQueue queue(1);
  ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(request)}).ok());
  auto accepted = BatcherAccess::AcceptTask(*batcher.batcher, queue);
  ASSERT_TRUE(accepted.ok());
  ASSERT_TRUE(accepted->has_value());
  auto appended = BatcherAccess::AppendPrefillTokens(
      *batcher.batcher, std::move(Required(*accepted)), 0, kTokensPerPage, 0);
  ASSERT_TRUE(appended.ok());
  ASSERT_TRUE(appended->has_value());
  BatcherAccess::PrefillTasks(*batcher.batcher)
      .push_back(std::move(Required(*appended)));

  BatcherAccess::SwapOneTask(*batcher.batcher);
  {
    const internal::PrefillTask& reset =
        BatcherAccess::PrefillTasks(*batcher.batcher).front();
    EXPECT_EQ(reset.params.pos, 0);
    EXPECT_TRUE(reset.params.processed_tokens.empty());
    EXPECT_EQ(
        std::vector<std::uint32_t>(reset.prompt.begin(), reset.prompt.end()),
        prompt);
  }

  std::optional<internal::PrefillTask> replay;
  {
    auto task =
        std::move(BatcherAccess::PrefillTasks(*batcher.batcher).front());
    BatcherAccess::PrefillTasks(*batcher.batcher).pop_front();
    replay.emplace(std::move(task));
  }
  while (!Required(replay).RemainingPrompt().empty()) {
    BatcherAccess::Batch(*batcher.batcher).clear();
    auto next = BatcherAccess::AppendPrefillTokens(
        *batcher.batcher, std::move(Required(replay)), 0, kTokensPerPage, 0);
    ASSERT_TRUE(next.ok());
    if (!next->has_value()) {
      replay.reset();
      break;
    }
    replay.emplace(std::move(Required(*next)));
  }
  internal::DecodeTask& decode =
      BatcherAccess::Pipe(*batcher.batcher)[0].decode_tasks.back();
  EXPECT_EQ(decode.params.processed_tokens, prompt);

  // The request uses seed zero. A partial prefill reset must leave it at
  // the same draw as uninterrupted prefill or a PD handoff.
  auto uninterrupted = internal::RngAfterPrefill(0, prompt.size());
  EXPECT_EQ(decode.params.rng, uninterrupted);

  const std::uint32_t sampled = 777;
  decode.pending_sample.reset();
  decode.params.processed_tokens.push_back(sampled);
  std::vector<std::uint32_t> complete_history = prompt;
  complete_history.push_back(sampled);
  BatcherAccess::SwapOneTask(*batcher.batcher);

  {
    const internal::PrefillTask& reset =
        BatcherAccess::PrefillTasks(*batcher.batcher).back();
    EXPECT_TRUE(reset.params.processed_tokens.empty());
    EXPECT_EQ(
        std::vector<std::uint32_t>(reset.prompt.begin(), reset.prompt.end()),
        complete_history);
  }

  replay.reset();
  {
    auto task = std::move(BatcherAccess::PrefillTasks(*batcher.batcher).back());
    BatcherAccess::PrefillTasks(*batcher.batcher).pop_back();
    replay.emplace(std::move(task));
  }
  for (;;) {
    BatcherAccess::Batch(*batcher.batcher).clear();
    auto next = BatcherAccess::AppendPrefillTokens(
        *batcher.batcher, std::move(Required(replay)), 0, kTokensPerPage, 0);
    ASSERT_TRUE(next.ok());
    if (!next->has_value()) {
      replay.reset();
      break;
    }
    replay.emplace(std::move(Required(*next)));
  }
  EXPECT_EQ(BatcherAccess::Pipe(*batcher.batcher)[0]
                .decode_tasks.back()
                .params.processed_tokens,
            complete_history);
  // Replaying the full history consumes the first sampled token as input
  // once. It must not charge the original prompt twice.
  (void)uninterrupted.NextU32();
  EXPECT_EQ(
      BatcherAccess::Pipe(*batcher.batcher)[0].decode_tasks.back().params.rng,
      uninterrupted);
}

void QueueMixedLifetimes(CommandQueue& queue,
                         std::vector<base::TokenStream::Receiver>& responses) {
  for (std::uint32_t i = 0; i < 4; ++i) {
    auto [request, receiver] = RequestWithReceiver(i, i == 0 || i == 3 ? 3 : 1);
    responses.push_back(std::move(receiver));
    ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(request)}).ok());
  }
}

void CheckMixedLifetimes(std::vector<base::TokenStream::Receiver>& responses) {
  for (std::size_t i = 0; i < responses.size(); ++i) {
    EXPECT_EQ(TryRecv(responses[i]).token, GeneratedToken(0, i));
    EXPECT_EQ(responses[i].IsFinished(), i == 1 || i == 2);
  }
}

TEST(BatcherRetirementTest, AdjacentFinishesPreserveBothLiveNeighbors) {
  auto mock = MockExecutor::Create(1);
  auto batcher =
      FinishMock(std::move(mock.first), mock.second, BatcherOptions{});
  CommandQueue queue(4);
  std::vector<base::TokenStream::Receiver> responses;
  ASSERT_NO_FATAL_FAILURE(QueueMixedLifetimes(queue, responses));
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  EXPECT_EQ(BatcherAccess::Total(*batcher.batcher), 2U);
  CheckMixedLifetimes(responses);
  const auto& tasks = BatcherAccess::Pipe(*batcher.batcher)[0].decode_tasks;
  ASSERT_EQ(tasks.size(), 2U);
  EXPECT_EQ(tasks[0].params.processed_tokens.front(), 0U);
  EXPECT_EQ(tasks[1].params.processed_tokens.front(), 3U);
}

TEST(BatcherDropsTest, EmptyAndZeroTokenRequestsBeforePrefill) {
  TestBatcher batcher = MockBatcher(std::nullopt);
  CommandQueue queue(3);

  auto empty_stream = base::TokenStream::Create();
  auto zero_stream = base::TokenStream::Create();
  {
    InferenceTask empty = Task(1, 0);
    empty.prompt.clear();
    empty.response = std::move(empty_stream.first);
    ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(empty)}).ok());
  }

  {
    InferenceTask zero = Task(2, 1);
    zero.max_tokens = 0;
    zero.response = std::move(zero_stream.first);
    ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(zero)}).ok());
  }

  ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(3, 1)}).ok());
  auto accepted = BatcherAccess::AcceptTask(*batcher.batcher, queue);
  ASSERT_TRUE(accepted.ok());
  ASSERT_TRUE(accepted->has_value());
  EXPECT_EQ(Required(*accepted).prompt, (std::vector<std::uint32_t>{3}));
  EXPECT_EQ(TryRecv(empty_stream.second).state, TryState::kDisconnected);
  EXPECT_EQ(TryRecv(zero_stream.second).state, TryState::kDisconnected);

  internal::PrefillTask bypassed = std::move(Required(*accepted));
  bypassed.prompt.clear();
  {
    auto result = BatcherAccess::AppendPrefillTokens(
        *batcher.batcher, std::move(bypassed), 0, kTokensPerPage, 0);
    ASSERT_TRUE(result.ok());
    EXPECT_FALSE(result->has_value());
  }
  EXPECT_TRUE(BatcherAccess::PrefillTasks(*batcher.batcher).empty());
  EXPECT_TRUE(BatcherAccess::Pipe(*batcher.batcher)[0].decode_tasks.empty());
}

TEST(BatcherDropsTest, DisconnectedPrefillBeforeProcessingMoreTokens) {
  TestBatcher batcher = MockBatcher(std::nullopt);
  CommandQueue queue(2);
  {
    auto closed = Task(11, 128);
    auto stream = base::TokenStream::Create();
    closed.response = std::move(stream.first);
    // `stream`'s receiver is dropped below: the consumer is gone.
    ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(closed)}).ok());
  }
  auto live = RequestWithReceiver(22, 1);
  ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(live.first)}).ok());

  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());

  EXPECT_TRUE(BatcherAccess::PrefillTasks(*batcher.batcher).empty());
  EXPECT_EQ(BatcherAccess::Pipe(*batcher.batcher)[0].decode_tasks.size(), 1);
  EXPECT_EQ(BatcherAccess::Pipe(*batcher.batcher)[0]
                .decode_tasks.at(0)
                .params.processed_tokens.at(0),
            22);
}

void GenerationAssociationRegression(std::size_t pipeline_depth) {
  auto mock = MockExecutor::Create(pipeline_depth, std::nullopt);
  TestBatcher batcher =
      FinishMock(std::move(mock.first), mock.second, BatcherOptions{});
  CommandQueue queue(8);

  auto long_request = RequestWithReceiver(11, 3);
  ASSERT_TRUE(
      queue.TrySend(GenerateCommand{std::move(long_request.first)}).ok());
  // Submit the long request and retire only the executor's initialized
  // empty pipeline entries.
  for (std::size_t step = 0; step < pipeline_depth; ++step) {
    ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  }
  EXPECT_EQ(TryRecv(long_request.second).state, TryState::kEmpty);

  auto short_a = RequestWithReceiver(21, 1);
  auto short_b = RequestWithReceiver(22, 1);
  ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(short_a.first)}).ok());
  ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(short_b.first)}).ok());

  // This call admits the shorts into a new generation while returning the
  // long request's older generation. Only the long request may consume it.
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  EXPECT_EQ(TryRecv(long_request.second).token, GeneratedToken(0, 0));
  EXPECT_EQ(TryRecv(long_request.second).state, TryState::kEmpty);
  EXPECT_EQ(TryRecv(short_a.second).state, TryState::kEmpty);
  EXPECT_EQ(TryRecv(short_b.second).state, TryState::kEmpty);

  // Retire the short generation. The active long request submits its next
  // continuation on the last call (the PP2 equivalent of the executor's
  // dependent-pipeline drain), but must not consume either short token.
  for (std::size_t step = 0; step < pipeline_depth; ++step) {
    ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  }
  EXPECT_EQ(TryRecv(short_a.second).token,
            GeneratedToken(static_cast<std::uint32_t>(pipeline_depth), 0));
  EXPECT_EQ(TryRecv(short_b.second).token,
            GeneratedToken(static_cast<std::uint32_t>(pipeline_depth), 1));
  EXPECT_EQ(TryRecv(long_request.second).state, TryState::kEmpty);

  const auto find_task = [&batcher](std::uint32_t prompt) {
    for (const internal::Pipe& stage : BatcherAccess::Pipe(*batcher.batcher)) {
      for (const internal::DecodeTask& task : stage.decode_tasks) {
        if (task.params.processed_tokens.at(0) == prompt) {
          return &task;
        }
      }
    }
    return static_cast<const internal::DecodeTask*>(nullptr);
  };
  const internal::DecodeTask* long_task = find_task(11);
  ASSERT_NE(long_task, nullptr);
  EXPECT_EQ(long_task->params.processed_tokens,
            (std::vector<std::uint32_t>{11, GeneratedToken(0, 0)}));
  for (const auto& [prompt, token] :
       std::vector<std::pair<std::uint32_t, std::uint32_t>>{
           {21, GeneratedToken(static_cast<std::uint32_t>(pipeline_depth), 0)},
           {22,
            GeneratedToken(static_cast<std::uint32_t>(pipeline_depth), 1)}}) {
    const internal::DecodeTask* short_task = find_task(prompt);
    ASSERT_NE(short_task, nullptr);
    EXPECT_EQ(short_task->params.processed_tokens,
              (std::vector<std::uint32_t>{prompt, token}));
  }

  // The long continuation is still delayed by exactly the configured depth
  // and retains its own generation/slot association.
  for (std::size_t step = 0; step < pipeline_depth; ++step) {
    ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  }
  EXPECT_EQ(TryRecv(long_request.second).token,
            GeneratedToken(static_cast<std::uint32_t>(pipeline_depth) * 2, 0));
  EXPECT_EQ(TryRecv(long_request.second).state, TryState::kEmpty);

  // Submit and retire the final max_tokens-bounded continuation.
  for (std::size_t step = 0; step < pipeline_depth * 2; ++step) {
    ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  }
  EXPECT_EQ(TryRecv(long_request.second).token,
            GeneratedToken(4 * static_cast<std::uint32_t>(pipeline_depth), 0));
  EXPECT_EQ(TryRecv(long_request.second).state, TryState::kEmpty);
  long_task = find_task(11);
  ASSERT_NE(long_task, nullptr);
  EXPECT_EQ(long_task->params.tokens_left, 0);
  EXPECT_FALSE(long_task->pending_sample.has_value());
  EXPECT_EQ(*batcher.trace.retirement_hook_calls, 0);
  EXPECT_EQ(*batcher.trace.direct_retirements, 0);
}

TEST(Pp1PreRetirementTest, SustainsOneRealBatchAndTokenPerOuterForward) {
  constexpr std::size_t kSteadyForwards = 6;

  auto mock = MockExecutor::Create(1, std::nullopt);
  TestBatcher batcher =
      FinishMock(std::move(mock.first), mock.second, BatcherOptions{});
  CommandQueue queue(1);
  auto request = RequestWithReceiver(11, kSteadyForwards + 2);
  ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(request.first)}).ok());

  // Startup pre-retires the initialized empty slot without submitting it,
  // then launches exactly one real prefill. That real generation remains
  // delayed until the next outer call.
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  EXPECT_EQ(TryRecv(request.second).state, TryState::kEmpty);
  EXPECT_THAT(*batcher.trace.submission_sizes, ElementsAre(1));
  EXPECT_EQ(*batcher.trace.direct_retirements, 1);

  const auto real_before = static_cast<std::size_t>(
      std::count_if(batcher.trace.submission_sizes->begin(),
                    batcher.trace.submission_sizes->end(),
                    [](std::size_t size) { return size > 0; }));
  std::vector<std::uint32_t> emitted;
  for (std::size_t step = 0; step < kSteadyForwards; ++step) {
    ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
    const TokenTry token = TryRecv(request.second);
    ASSERT_EQ(token.state, TryState::kValue);
    emitted.push_back(token.token);
    EXPECT_EQ(TryRecv(request.second).state, TryState::kEmpty);
    EXPECT_EQ(emitted[step],
              GeneratedToken(static_cast<std::uint32_t>(step), 0))
        << "one prior real generation must retire on steady outer forward "
        << step;
  }

  const std::vector<std::size_t>& submission_sizes =
      *batcher.trace.submission_sizes;
  const auto real_after = static_cast<std::size_t>(
      std::count_if(submission_sizes.begin(), submission_sizes.end(),
                    [](std::size_t size) { return size > 0; }));
  // This is the cadence contract: N steady outer forwards launch N real
  // batches and emit N prior generations, rather than ceil(N / 2).
  EXPECT_EQ(real_after - real_before, kSteadyForwards);
  EXPECT_EQ(emitted.size(), kSteadyForwards);
  EXPECT_EQ(submission_sizes.size(), kSteadyForwards + 1);
  for (const std::size_t size : submission_sizes) {
    EXPECT_EQ(size, 1);
  }
  EXPECT_EQ(*batcher.trace.direct_retirements, kSteadyForwards + 1);
}

TEST(Pp1WithoutPreRetirementTest, KeepsNormalDelayedCadence) {
  auto mock = MockExecutor::CreateWithPreRetirement(1, std::nullopt, false);
  TestBatcher batcher =
      FinishMock(std::move(mock.first), mock.second, BatcherOptions{});
  CommandQueue queue(1);
  auto request = RequestWithReceiver(11, 3);
  ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(request.first)}).ok());

  // A default-None executor gets exactly one normal submission per outer
  // forward. It retains the generic delayed cadence (and its natural empty
  // actual batches) rather than receiving a batcher-internal placeholder.
  for (std::size_t outer = 1; outer <= 4; ++outer) {
    ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
    EXPECT_EQ(batcher.trace.submission_sizes->size(), outer);
  }
  EXPECT_THAT(*batcher.trace.submission_sizes, ElementsAre(1, 0, 1, 0));
  EXPECT_EQ(*batcher.trace.direct_retirements, 0);
  EXPECT_EQ(TryRecv(request.second).token, GeneratedToken(0, 0));
  EXPECT_EQ(TryRecv(request.second).token, GeneratedToken(2, 0));
  EXPECT_EQ(TryRecv(request.second).state, TryState::kEmpty);
}

TEST(Pp1ConcurrentAdmissionsTest, ShareEachRealGeneration) {
  auto mock = MockExecutor::Create(1, std::nullopt);
  TestBatcher batcher =
      FinishMock(std::move(mock.first), mock.second, BatcherOptions{});
  CommandQueue queue(4);
  std::vector<base::TokenStream::Receiver> responses;
  for (std::uint32_t prompt = 20; prompt < 24; ++prompt) {
    auto request = RequestWithReceiver(prompt, 4);
    ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(request.first)}).ok());
    responses.push_back(std::move(request.second));
  }

  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  EXPECT_THAT(*batcher.trace.submission_sizes, ElementsAre(4));
  EXPECT_EQ(batcher.trace.submitted_samples->at(0).size(), 4);
  {
    std::vector<internal::DecodeTask>& tasks =
        BatcherAccess::Pipe(*batcher.batcher)[0].decode_tasks;
    ASSERT_FALSE(tasks.empty());
    const std::uint64_t generation =
        Required(tasks.front().pending_sample).generation;
    for (const internal::DecodeTask& task : tasks) {
      if (!task.pending_sample) {
        FAIL() << "missing pending sample";
      }
      EXPECT_EQ(task.pending_sample->generation, generation);
    }
  }

  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  for (std::size_t slot = 0; slot < responses.size(); ++slot) {
    EXPECT_EQ(TryRecv(responses[slot]).token, GeneratedToken(0, slot));
    EXPECT_EQ(TryRecv(responses[slot]).state, TryState::kEmpty);
  }
  EXPECT_THAT(*batcher.trace.submission_sizes, ElementsAre(4, 4));
}

TEST(Pp1ActiveLongAndNewShortsTest, JoinAndRemainGenerationSafe) {
  auto mock = MockExecutor::Create(1, std::nullopt);
  TestBatcher batcher =
      FinishMock(std::move(mock.first), mock.second, BatcherOptions{});
  CommandQueue queue(4);

  auto long_request = RequestWithReceiver(11, 8);
  ASSERT_TRUE(
      queue.TrySend(GenerateCommand{std::move(long_request.first)}).ok());
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());

  auto short_a = RequestWithReceiver(21, 4);
  auto short_b = RequestWithReceiver(22, 4);
  ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(short_a.first)}).ok());
  ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(short_b.first)}).ok());

  // Pre-retirement delivers only the long generation. The unblocked long
  // and both new shorts then converge into the same next real batch.
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  EXPECT_EQ(TryRecv(long_request.second).token, GeneratedToken(0, 0));
  EXPECT_EQ(TryRecv(long_request.second).state, TryState::kEmpty);
  EXPECT_EQ(TryRecv(short_a.second).state, TryState::kEmpty);
  EXPECT_EQ(TryRecv(short_b.second).state, TryState::kEmpty);
  EXPECT_THAT(*batcher.trace.submission_sizes, ElementsAre(1, 3));
  EXPECT_THAT(
      batcher.trace.submitted_samples->at(1),
      ElementsAre(
          std::pair<std::size_t, std::uint32_t>{0, GeneratedToken(1, 0)},
          std::pair<std::size_t, std::uint32_t>{1, GeneratedToken(1, 1)},
          std::pair<std::size_t, std::uint32_t>{2, GeneratedToken(1, 2)}));
  {
    std::vector<internal::DecodeTask>& tasks =
        BatcherAccess::Pipe(*batcher.batcher)[0].decode_tasks;
    ASSERT_FALSE(tasks.empty());
    const std::uint64_t joined =
        Required(tasks.front().pending_sample).generation;
    for (const internal::DecodeTask& task : tasks) {
      if (!task.pending_sample) {
        FAIL() << "missing pending sample";
      }
      EXPECT_EQ(task.pending_sample->generation, joined);
    }
  }

  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  EXPECT_EQ(TryRecv(long_request.second).token, GeneratedToken(1, 0));
  EXPECT_EQ(TryRecv(short_a.second).token, GeneratedToken(1, 1));
  EXPECT_EQ(TryRecv(short_b.second).token, GeneratedToken(1, 2));

  // Decode-task ordering may change after prefill insertion. Capture each
  // task's generation-safe row and prove the next lockstep result still
  // returns to its owner rather than following vector order.
  const auto expected = [&batcher](std::uint32_t prompt) {
    for (const internal::DecodeTask& task :
         BatcherAccess::Pipe(*batcher.batcher)[0].decode_tasks) {
      if (task.params.processed_tokens.at(0) == prompt) {
        return GeneratedToken(2, task.pending_sample->slot);
      }
    }
    ADD_FAILURE() << "missing task for prompt " << prompt;
    return 0U;
  };
  const std::uint32_t expected_long = expected(11);
  const std::uint32_t expected_short_a = expected(21);
  const std::uint32_t expected_short_b = expected(22);

  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  EXPECT_EQ(TryRecv(long_request.second).token, expected_long);
  EXPECT_EQ(TryRecv(short_a.second).token, expected_short_a);
  EXPECT_EQ(TryRecv(short_b.second).token, expected_short_b);
  EXPECT_EQ(TryRecv(long_request.second).state, TryState::kEmpty);
  EXPECT_EQ(TryRecv(short_a.second).state, TryState::kEmpty);
  EXPECT_EQ(TryRecv(short_b.second).state, TryState::kEmpty);
}

TEST(Pp1MaxTokensAndEosTest, LifecyclesSurvivePreRetirement) {
  {
    // Keep one request active so the batcher does not intentionally block
    // for admission after removing the max_tokens-bounded peer.
    auto mock = MockExecutor::Create(1, std::nullopt);
    TestBatcher batcher =
        FinishMock(std::move(mock.first), mock.second, BatcherOptions{});
    CommandQueue queue(2);
    auto bounded = RequestWithReceiver(31, 2);
    auto keeper = RequestWithReceiver(32, 8);
    ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(bounded.first)}).ok());
    ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(keeper.first)}).ok());

    ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
    ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
    ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
    const std::uint32_t first = TryRecv(bounded.second).token;
    const std::uint32_t second = TryRecv(bounded.second).token;
    EXPECT_EQ((first - 1'000'000) / 10'000, 0);
    EXPECT_EQ((second - 1'000'000) / 10'000, 1);
    EXPECT_EQ(TryRecv(bounded.second).state, TryState::kDisconnected);
    bool found = false;
    for (const internal::DecodeTask& task :
         BatcherAccess::Pipe(*batcher.batcher)[0].decode_tasks) {
      found |= task.params.processed_tokens.at(0) == 31;
    }
    EXPECT_FALSE(found);
  }

  {
    // EOS is consumed at pre-retirement before scheduling: the EOS task is
    // removed without a client token, while an ignore_eos peer receives it
    // and keeps the outer call non-blocking.
    auto mock = MockExecutor::Create(1, 42);
    TestBatcher batcher =
        FinishMock(std::move(mock.first), mock.second, BatcherOptions{});
    CommandQueue queue(2);
    auto eos = RequestWithReceiver(41, 8);
    eos.first.ignore_eos = false;
    auto ignore = RequestWithReceiver(42, 8);
    ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(eos.first)}).ok());
    ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(ignore.first)}).ok());

    ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
    ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
    EXPECT_EQ(TryRecv(eos.second).state, TryState::kDisconnected);
    EXPECT_EQ(TryRecv(ignore.second).token, 42);
    EXPECT_EQ(TryRecv(ignore.second).state, TryState::kEmpty);
    bool found = false;
    for (const internal::DecodeTask& task :
         BatcherAccess::Pipe(*batcher.batcher)[0].decode_tasks) {
      found |= task.params.processed_tokens.at(0) == 41;
    }
    EXPECT_FALSE(found);
  }
}

TEST(Pp2ExplicitLineageTest, SurvivesInterleavedCohortsEmptyDrainsAndRemoval) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  TestBatcher batcher =
      FinishMock(std::move(mock.first), mock.second, BatcherOptions{});
  const std::size_t reserved_capacity =
      BatcherAccess::ContinuationStates(*batcher.batcher).capacity();
  EXPECT_EQ(reserved_capacity, kTokensPerPage);
  CommandQueue queue(8);

  auto cohort_a = RequestWithReceiver(101, 4);
  cohort_a.first.prompt.assign(kTokensPerPage, 101);
  cohort_a.first.temperature = 0.25F;
  cohort_a.first.top_k = 11;
  cohort_a.first.top_p = 0.71F;
  cohort_a.first.presence_penalty = 0.4F;
  cohort_a.first.frequency_penalty = 0.6F;
  ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(cohort_a.first)}).ok());
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());

  auto cohort_b = RequestWithReceiver(202, 4);
  cohort_b.first.prompt.assign(kTokensPerPage, 202);
  cohort_b.first.temperature = 1.5F;
  cohort_b.first.top_k = 29;
  cohort_b.first.top_p = 0.83F;
  cohort_b.first.repetition_penalty = 1.2F;
  ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(cohort_b.first)}).ok());
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());

  // Empty submissions retire the two distinct prefill cohorts without
  // manufacturing continuation state for either pending task.
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  EXPECT_EQ(TryRecv(cohort_a.second).token, GeneratedToken(0, 0));
  EXPECT_EQ(TryRecv(cohort_b.second).token, GeneratedToken(1, 0));

  // The next pipe-0 submission mixes A's first Continue with one live
  // Token row. The closed request is removed before prefill starts.
  auto mixed = RequestWithReceiver(303, 2);
  mixed.first.temperature = 0.75F;
  mixed.first.top_k = 7;
  mixed.first.top_p = 0.61F;
  auto removed = RequestWithReceiver(404, 2);
  removed.second.Close();  // The consumer is gone before admission.
  ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(mixed.first)}).ok());
  ASSERT_TRUE(queue.TrySend(GenerateCommand{std::move(removed.first)}).ok());

  // Calls 4..15 alternate the two PP cohorts. Their real Continue
  // submissions are separated by empty public drains, matching the
  // delayed FIFO contract that Cuda preserves around its internal drains.
  for (std::size_t step = 4; step <= 15; ++step) {
    ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  }

  EXPECT_EQ(
      ReceiveAvailable(cohort_a.second),
      (std::vector<std::uint32_t>{GeneratedToken(4, 0), GeneratedToken(8, 0),
                                  GeneratedToken(12, 0)}));
  EXPECT_EQ(
      ReceiveAvailable(cohort_b.second),
      (std::vector<std::uint32_t>{GeneratedToken(5, 0), GeneratedToken(9, 0),
                                  GeneratedToken(13, 0)}));
  EXPECT_EQ(
      ReceiveAvailable(mixed.second),
      (std::vector<std::uint32_t>{GeneratedToken(4, 1), GeneratedToken(8, 1)}));

  const std::vector<std::vector<engine::ContinuationState>>& states =
      *batcher.trace.continuation_states;
  const std::vector<std::vector<std::tuple<std::size_t, std::uint32_t,
                                           std::optional<std::size_t>>>>& rows =
      *batcher.trace.continuation_rows;
  const std::vector<std::size_t>& sizes = *batcher.trace.submission_sizes;
  ASSERT_EQ(states.size(), sizes.size());
  ASSERT_EQ(rows.size(), sizes.size());
  EXPECT_EQ(sizes[4], 2) << "Continue + one live Token row";
  EXPECT_EQ(states[4].size(), 1);
  EXPECT_EQ(rows[4].size(), 1);
  EXPECT_TRUE(states[2].empty() && states[3].empty());
  EXPECT_TRUE(states[6].empty() && states[7].empty());

  const auto find_task = [&batcher](std::size_t pipe_index,
                                    std::uint32_t prompt) {
    for (const internal::DecodeTask& task :
         BatcherAccess::Pipe(*batcher.batcher)[pipe_index].decode_tasks) {
      if (task.params.processed_tokens.at(0) == prompt) {
        return &task;
      }
    }
    ADD_FAILURE() << "missing task for prompt " << prompt;
    return static_cast<const internal::DecodeTask*>(nullptr);
  };
  const internal::DecodeTask* cohort_a_task = find_task(0, 101);
  const internal::DecodeTask* cohort_b_task = find_task(1, 202);
  ASSERT_NE(cohort_a_task, nullptr);
  ASSERT_NE(cohort_b_task, nullptr);
  const std::uint16_t cohort_a_slot = cohort_a_task->params.cache_slot.slot();
  const std::uint16_t cohort_b_slot = cohort_b_task->params.cache_slot.slot();

  const auto assert_state =
      [](const engine::ContinuationState& state, std::size_t row,
         std::uint32_t token, std::uint32_t position, std::uint16_t cache_slot,
         float temperature, std::uint32_t top_k, float top_p, float presence,
         float repetition, float frequency, bool use_penalties) {
        EXPECT_EQ(state.submitted_batch_row, row);
        EXPECT_EQ(state.latest_token, token);
        EXPECT_EQ(state.position, position);
        EXPECT_EQ(state.cache_slot, cache_slot);
        EXPECT_EQ(absl::bit_cast<std::uint32_t>(state.temperature),
                  absl::bit_cast<std::uint32_t>(temperature));
        EXPECT_EQ(state.top_k, top_k);
        EXPECT_EQ(absl::bit_cast<std::uint32_t>(state.top_p),
                  absl::bit_cast<std::uint32_t>(top_p));
        EXPECT_EQ(absl::bit_cast<std::uint32_t>(state.presence_penalty),
                  absl::bit_cast<std::uint32_t>(presence));
        EXPECT_EQ(absl::bit_cast<std::uint32_t>(state.repetition_penalty),
                  absl::bit_cast<std::uint32_t>(repetition));
        EXPECT_EQ(absl::bit_cast<std::uint32_t>(state.frequency_penalty),
                  absl::bit_cast<std::uint32_t>(frequency));
        EXPECT_EQ(state.use_penalties, use_penalties);
      };

  for (const auto& [call, latest_token, position] :
       std::vector<std::tuple<std::size_t, std::uint32_t, std::uint32_t>>{
           {4, GeneratedToken(0, 0), 64},
           {8, GeneratedToken(4, 0), 65},
           {12, GeneratedToken(8, 0), 66}}) {
    assert_state(states[call][0], 0, latest_token, position, cohort_a_slot,
                 0.25F, 11, 0.71F, 0.4F, 1.0F, 0.6F, true);
  }
  for (const auto& [call, latest_token, position] :
       std::vector<std::tuple<std::size_t, std::uint32_t, std::uint32_t>>{
           {5, GeneratedToken(1, 0), 64},
           {9, GeneratedToken(5, 0), 65},
           {13, GeneratedToken(9, 0), 66}}) {
    assert_state(states[call][0], 0, latest_token, position, cohort_b_slot,
                 1.5F, 29, 0.83F, 0.0F, 1.2F, 0.0F, true);
  }
  assert_state(states[8][1], 1, GeneratedToken(4, 1), 1,
               states[8][1].cache_slot, 0.75F, 7, 0.61F, 0.0F, 1.0F, 0.0F,
               false);

  // Each 64-token prefill allocated page 0 of its task; the first exact
  // position-64 Continue allocated page 1, and later rows reused it.
  EXPECT_EQ(cohort_a_task->params.page_map.size(), 2);
  EXPECT_EQ(cohort_b_task->params.page_map.size(), 2);
  EXPECT_NE(cohort_a_task->params.page_map.at(0).page(),
            cohort_a_task->params.page_map.at(1).page());
  EXPECT_NE(cohort_b_task->params.page_map.at(0).page(),
            cohort_b_task->params.page_map.at(1).page());
  EXPECT_EQ(
      rows[4],
      (std::vector<
          std::tuple<std::size_t, std::uint32_t, std::optional<std::size_t>>>{
          {0, 64, cohort_a_task->params.page_map.at(1).page()}}));
  EXPECT_EQ(
      rows[5],
      (std::vector<
          std::tuple<std::size_t, std::uint32_t, std::optional<std::size_t>>>{
          {0, 64, cohort_b_task->params.page_map.at(1).page()}}));
  EXPECT_EQ(rows[8].at(0),
            (std::tuple<std::size_t, std::uint32_t, std::optional<std::size_t>>{
                0, 65, std::nullopt}));
  EXPECT_EQ(rows[9].at(0),
            (std::tuple<std::size_t, std::uint32_t, std::optional<std::size_t>>{
                0, 65, std::nullopt}));

  for (const internal::DecodeTask& task :
       BatcherAccess::Pipe(*batcher.batcher)[0].decode_tasks) {
    EXPECT_NE(task.params.processed_tokens.at(0), 303);
    EXPECT_NE(task.params.processed_tokens.at(0), 404)
        << "mixed completed and closed-channel tasks must be removed";
  }
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  for (const internal::DecodeTask& task :
       BatcherAccess::Pipe(*batcher.batcher)[0].decode_tasks) {
    EXPECT_NE(task.params.processed_tokens.at(0), 101)
        << "completed cohort A task must be removed without affecting B";
  }
  {
    bool cohort_b_present = false;
    for (const internal::DecodeTask& task :
         BatcherAccess::Pipe(*batcher.batcher)[1].decode_tasks) {
      cohort_b_present |= task.params.processed_tokens.at(0) == 202;
    }
    EXPECT_TRUE(cohort_b_present);
  }
  EXPECT_EQ(BatcherAccess::ContinuationStates(*batcher.batcher).capacity(),
            reserved_capacity);
}

TEST(Pp2DelayedResultsTest, DoNotLeakDuringActiveLongAndShortAdmission) {
  GenerationAssociationRegression(2);
}

TEST(ClosedSenderRemovalTest, CannotTransferARetiringSample) {
  for (const std::uint32_t pipeline_depth : {1U, 2U}) {
    auto mock = MockExecutor::Create(pipeline_depth, std::nullopt);
    TestBatcher batcher =
        FinishMock(std::move(mock.first), mock.second, BatcherOptions{});
    CommandQueue queue(4);

    auto abandoned = RequestWithReceiver(31, 1);
    ASSERT_TRUE(
        queue.TrySend(GenerateCommand{std::move(abandoned.first)}).ok());
    for (std::size_t step = 0; step < pipeline_depth; ++step) {
      ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
    }
    abandoned.second.Close();

    auto replacement = RequestWithReceiver(32, 2);
    ASSERT_TRUE(
        queue.TrySend(GenerateCommand{std::move(replacement.first)}).ok());
    ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
    EXPECT_EQ(TryRecv(replacement.second).state, TryState::kEmpty);
    for (std::size_t step = 0; step < pipeline_depth; ++step) {
      ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
    }
    const std::uint32_t replacement_generation = pipeline_depth == 1 ? 1 : 2;
    EXPECT_EQ(
        TryRecv(replacement.second).token,
        GeneratedToken(static_cast<std::uint32_t>(replacement_generation), 0));
    EXPECT_EQ(TryRecv(replacement.second).state, TryState::kEmpty);
  }
}

TEST(SampleExtentTest, AndPendingSlotMismatchesFailClosed) {
  TestBatcher batcher = MockBatcher(std::nullopt);
  {
    const absl::Status status = BatcherAccess::RetireSubmission(
        *batcher.batcher, BatcherAccess::InitialEmpty(), 0);
    EXPECT_TRUE(status.ok());
  }
  {
    const absl::Status status = BatcherAccess::RetireSubmission(
        *batcher.batcher, BatcherAccess::InitialEmpty(), 1);
    EXPECT_FALSE(status.ok());
  }
  {
    const absl::Status status = BatcherAccess::RetireSubmission(
        *batcher.batcher, BatcherAccess::Real(3, 1), 0);
    EXPECT_FALSE(status.ok());
  }

  CommandQueue queue(1);
  ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(7, 1)}).ok());
  auto accepted = BatcherAccess::AcceptTask(*batcher.batcher, queue);
  ASSERT_TRUE(accepted.ok());
  ASSERT_TRUE(accepted->has_value());
  {
    auto result = BatcherAccess::AppendPrefillTokens(
        *batcher.batcher, std::move(Required(*accepted)), 0, kTokensPerPage, 7);
    ASSERT_TRUE(result.ok());
    EXPECT_FALSE(result->has_value());
  }
  internal::DecodeTask& task =
      BatcherAccess::Pipe(*batcher.batcher)[0].decode_tasks.at(0);
  ASSERT_TRUE(task.pending_sample.has_value());
  Required(task.pending_sample).slot = 1;
  {
    const absl::Status status = BatcherAccess::RetireSubmission(
        *batcher.batcher, BatcherAccess::Real(7, 1), 1);
    EXPECT_FALSE(status.ok());
  }
}

TEST(PpPrefillJobsTest, UseSeparateMicrobatches) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  TestBatcher batcher =
      FinishMock(std::move(mock.first), mock.second,
                 BatcherOptions{.separate_prefill_jobs = true});
  CommandQueue queue(4);
  ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(1, 2 * kTokensPerPage)}).ok());
  ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(2, 2 * kTokensPerPage)}).ok());

  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());

  const std::vector<std::vector<std::uint16_t>>& batches =
      *batcher.trace.batches;
  ASSERT_EQ(batches.size(), 2);
  EXPECT_EQ(batches[0].size(), kTokensPerPage);
  EXPECT_EQ(batches[1].size(), kTokensPerPage);
  for (const std::uint16_t slot : batches[0]) {
    EXPECT_EQ(slot, 0);
  }
  for (const std::uint16_t slot : batches[1]) {
    EXPECT_EQ(slot, 1);
  }
}

TEST(InterleavedPrefillChunksTest, FillThePipelineAndReleasePages) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  TestBatcher batcher =
      FinishMock(std::move(mock.first), mock.second,
                 BatcherOptions{.separate_prefill_jobs = true});
  CommandQueue queue(4);
  ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(1, 2 * kTokensPerPage)}).ok());
  ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(2, 2 * kTokensPerPage)}).ok());

  for (int step = 0; step < 4; ++step) {
    ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  }
  {
    const std::vector<std::vector<std::uint16_t>>& batches =
        *batcher.trace.batches;
    ASSERT_EQ(batches.size(), 4);
    constexpr std::array<std::uint16_t, 4> expected_slots = {0, 1, 0, 1};
    for (std::size_t index = 0; index < batches.size(); ++index) {
      EXPECT_EQ(batches[index].size(), kTokensPerPage);
      for (const std::uint16_t slot : batches[index]) {
        EXPECT_EQ(slot, expected_slots.at(index));
      }
    }
  }
  // No empty submission was needed between the chunks or the requests.
  EXPECT_THAT(*batcher.trace.submission_sizes,
              ElementsAre(kTokensPerPage, kTokensPerPage, kTokensPerPage,
                          kTokensPerPage));
  // Keep ingress live while the finite cohort retires: the service waits
  // for fresh work when idle and treats a closed sender as shutdown.
  ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(99, 4096)}).ok());
  for (int step = 0; step < 8; ++step) {
    ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
    if (BatcherAccess::Total(*batcher.batcher) == 2) {
      break;
    }
  }
  EXPECT_EQ(BatcherAccess::Total(*batcher.batcher), 2);
  for (const internal::Pipe& stage : BatcherAccess::Pipe(*batcher.batcher)) {
    EXPECT_TRUE(stage.decode_tasks.empty());
  }
  EXPECT_EQ(BatcherAccess::PrefillTasks(*batcher.batcher).size(), 1);
  const internal::PrefillTask& sentinel =
      BatcherAccess::PrefillTasks(*batcher.batcher).front();
  EXPECT_EQ(sentinel.params.processed_tokens.at(0), 99);
  // The completed prompts released every page; only the live sentinel
  // owns pages now. Dropping the batcher releases that final task too.
  EXPECT_EQ(
      batcher.executor->AvailablePages() + sentinel.params.page_map.size(),
      batcher.executor->TotalPages());
}

TEST(ShortPrefillJobsTest, UseAdjacentMicrobatches) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  TestBatcher batcher =
      FinishMock(std::move(mock.first), mock.second,
                 BatcherOptions{.separate_prefill_jobs = true});
  CommandQueue queue(4);
  ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(1, kTokensPerPage / 2)}).ok());
  ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(2, kTokensPerPage / 2)}).ok());
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  const std::vector<std::vector<std::uint16_t>>& batches =
      *batcher.trace.batches;
  ASSERT_EQ(batches.size(), 2);
  constexpr std::array<std::uint16_t, 2> expected_slots = {0, 1};
  for (std::size_t index = 0; index < batches.size(); ++index) {
    EXPECT_EQ(batches[index].size(), kTokensPerPage / 2);
    for (const std::uint16_t slot : batches[index]) {
      EXPECT_EQ(slot, expected_slots.at(index));
    }
  }
}

TEST(IgnoreEosTest, ControlsTaskCompletion) {
  const auto run = [](bool ignore_eos) -> bool {
    auto mock = MockExecutor::Create(2, 42);
    TestBatcher batcher =
        FinishMock(std::move(mock.first), mock.second, BatcherOptions{});
    CommandQueue queue(1);
    auto request = RequestWithReceiver(1, 1);
    request.first.ignore_eos = ignore_eos;
    if (!queue.TrySend(GenerateCommand{std::move(request.first)}).ok()) {
      return false;
    }

    for (int step = 0; step < 3; ++step) {
      if (!BatcherAccess::Forward(*batcher.batcher, queue).ok()) {
        return false;
      }
    }
    return BatcherAccess::Pipe(*batcher.batcher)[0]
        .decode_tasks.at(0)
        .eos_reached;
  };

  EXPECT_TRUE(run(false));
  EXPECT_FALSE(run(true));
}

TEST(SeparatePrefillJobsTest, DoNotMergeWithActiveDecode) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  TestBatcher batcher =
      FinishMock(std::move(mock.first), mock.second,
                 BatcherOptions{.separate_prefill_jobs = true});
  CommandQueue queue(4);
  ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(1, 1)}).ok());
  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());
  ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(2, kTokensPerPage / 2)}).ok());
  ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(3, kTokensPerPage / 2)}).ok());

  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());

  const std::vector<std::vector<std::uint16_t>>& batches =
      *batcher.trace.batches;
  ASSERT_EQ(batches.size(), 2);
  EXPECT_EQ(batches[1].size(), kTokensPerPage / 2);
  for (const std::uint16_t slot : batches[1]) {
    EXPECT_EQ(slot, 1);
  }
}

TEST(NonPrefillProfileTest, CanMergeJobs) {
  auto mock = MockExecutor::Create(2, std::nullopt);
  TestBatcher batcher =
      FinishMock(std::move(mock.first), mock.second, BatcherOptions{});
  CommandQueue queue(4);
  ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(1, kTokensPerPage / 2)}).ok());
  ASSERT_TRUE(queue.TrySend(GenerateCommand{Task(2, kTokensPerPage / 2)}).ok());

  ASSERT_TRUE(BatcherAccess::Forward(*batcher.batcher, queue).ok());

  const std::vector<std::vector<std::uint16_t>>& batches =
      *batcher.trace.batches;
  ASSERT_EQ(batches.size(), 1);
  EXPECT_EQ(batches[0].size(), kTokensPerPage);
  EXPECT_EQ(static_cast<std::size_t>(
                std::count(batches[0].begin(), batches[0].end(), 0)),
            kTokensPerPage / 2);
  EXPECT_EQ(static_cast<std::size_t>(
                std::count(batches[0].begin(), batches[0].end(), 1)),
            kTokensPerPage / 2);
}

}  // namespace
}  // namespace openinfer::scheduler
