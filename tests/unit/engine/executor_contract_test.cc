#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/engine/batch_instruction.h"
#include "openinfer/engine/model_executor.h"
#include "openinfer/engine/testing/fake_executor.h"
#include "openinfer/engine/testing/mock_executor.h"

namespace openinfer::engine::testing {
namespace {

// One contract run: a fresh executor behind the interface plus the token
// its n-th submission produces for a given row, so delay assertions can
// identify a submission's output without knowing the double's scheme.
// The fake's tokens depend on per-slot draw counts, not submissions; its
// constant 100 (the first draw of the default first token) matches every
// check here because each checked row is its slot's first draw.
struct ContractSubject {
  std::shared_ptr<ModelExecutor> executor;
  std::function<std::uint32_t(std::size_t submission, std::size_t row)>
      token_for;
  std::string name;
};

ContractSubject MockSubject(std::size_t depth) {
  auto [executor, trace] = MockExecutor::Create(depth);
  std::ignore = trace;
  ContractSubject subject;
  subject.executor = std::move(executor);
  subject.token_for = [](std::size_t submission, std::size_t row) {
    return GeneratedToken(static_cast<std::uint32_t>(submission), row);
  };
  subject.name = "MockExecutorDepth" + std::to_string(depth);
  return subject;
}

ContractSubject FakeSubject(std::size_t depth) {
  FakeExecutorOptions options;
  options.pipeline_depth = depth;
  ContractSubject subject;
  subject.executor = std::make_shared<FakeExecutor>(options);
  subject.token_for = [](std::size_t, std::size_t) { return 100U; };
  subject.name = "FakeExecutorDepth" + std::to_string(depth);
  return subject;
}

std::vector<ContractSubject> Subjects() {
  return {MockSubject(2), MockSubject(1), FakeSubject(2), FakeSubject(1)};
}

TokenRow Token(std::uint16_t cache_slot, bool prefill) {
  TokenRow row;
  row.token = 7;
  row.prefill = prefill;
  row.top_k = 1;
  row.top_p = 1;
  row.cache_slot = cache_slot;
  return row;
}

ContinueRow Continue(std::uint32_t slot, std::uint32_t position) {
  ContinueRow row;
  row.slot = slot;
  row.position = position;
  return row;
}

ContinuationState State(std::size_t submitted_batch_row,
                        std::uint32_t position) {
  ContinuationState state;
  state.submitted_batch_row = submitted_batch_row;
  state.position = position;
  return state;
}

// Submits and CHECKs success; value-returning helpers cannot assert.
std::size_t ForwardOk(ModelExecutor& executor,
                      std::span<const BatchInstruction> batch,
                      std::span<std::uint32_t> prev_result) {
  const absl::StatusOr<std::size_t> extent =
      executor.Forward(batch, prev_result);
  CHECK_OK(extent.status());
  return *extent;
}

// Seeds the side channel the way a supporting executor requires: one state
// per ContinueRow, positions matching the rows.
void SeedContinuationState(ModelExecutor& executor,
                           std::span<const BatchInstruction> batch) {
  std::vector<ContinuationState> states;
  for (std::size_t row = 0; row < batch.size(); ++row) {
    if (const auto* continue_row = std::get_if<ContinueRow>(&batch[row])) {
      states.push_back(State(row, continue_row->position));
    }
  }
  CHECK_OK(executor.SetContinuationState(states));
}

class ExecutorContractTest : public ::testing::TestWithParam<ContractSubject> {
};

INSTANTIATE_TEST_SUITE_P(Executors, ExecutorContractTest,
                         ::testing::ValuesIn(Subjects()),
                         [](const auto& param) { return param.param.name; });

// The result FIFO starts seeded with empty submissions, so a submission
// retires exactly PipelineDepth() calls later.
TEST_P(ExecutorContractTest, ResultsAreDelayedByPipelineDepth) {
  const ContractSubject& subject = GetParam();
  ModelExecutor& executor = *subject.executor;
  const std::size_t depth = executor.PipelineDepth();
  const std::vector<BatchInstruction> empty;
  const std::vector<BatchInstruction> batch{Token(0, false)};

  std::vector<std::uint32_t> prev(4, 0xA5A5A5A5);
  SeedContinuationState(executor, batch);
  EXPECT_EQ(ForwardOk(executor, batch, prev), 0U);
  for (std::size_t call = 1; call < depth; ++call) {
    SeedContinuationState(executor, empty);
    EXPECT_EQ(ForwardOk(executor, empty, prev), 0U);
  }

  // The depth-th call retires the first submission.
  std::fill(prev.begin(), prev.end(), 0xA5A5A5A5);
  SeedContinuationState(executor, empty);
  ASSERT_EQ(ForwardOk(executor, empty, prev), 1U);
  EXPECT_EQ(prev[0], subject.token_for(0, 0));
}

// The extent covers rows up to and including the last sampled one; rows
// below it may be unsampled and are left untouched.
TEST_P(ExecutorContractTest, ExtentIsExclusiveAndSparse) {
  const ContractSubject& subject = GetParam();
  ModelExecutor& executor = *subject.executor;
  const std::size_t depth = executor.PipelineDepth();
  const std::vector<BatchInstruction> empty;

  // Sampled rows 1 and 4; the retiring extent is 5 and rows 0, 2, 3 keep
  // their previous contents.
  const std::vector<BatchInstruction> mixed{Token(0, true), Token(0, false),
                                            Token(1, true), Token(2, true),
                                            Token(1, false)};

  std::vector<std::uint32_t> prev(8, 0xA5A5A5A5);
  for (std::size_t call = 0; call < depth; ++call) {
    SeedContinuationState(executor, mixed);
    ForwardOk(executor, mixed, prev);
  }

  std::fill(prev.begin(), prev.end(), 0xA5A5A5A5);
  SeedContinuationState(executor, empty);
  ASSERT_EQ(ForwardOk(executor, empty, prev), 5U);
  EXPECT_EQ(prev[0], 0xA5A5A5A5U);
  EXPECT_EQ(prev[1], subject.token_for(0, 1));
  EXPECT_EQ(prev[2], 0xA5A5A5A5U);
  EXPECT_EQ(prev[3], 0xA5A5A5A5U);
  EXPECT_EQ(prev[4], subject.token_for(0, 4));
}

TEST_P(ExecutorContractTest, ZeroExtentWhenNothingSampled) {
  const ContractSubject& subject = GetParam();
  ModelExecutor& executor = *subject.executor;
  const std::size_t depth = executor.PipelineDepth();
  const std::vector<BatchInstruction> prefill_only{Token(0, true),
                                                   Token(1, true)};

  std::vector<std::uint32_t> prev(8, 0xA5A5A5A5);
  for (std::size_t call = 0; call <= depth; ++call) {
    SeedContinuationState(executor, prefill_only);
    EXPECT_EQ(ForwardOk(executor, prefill_only, prev), 0U);
  }
  EXPECT_EQ(prev[0], 0xA5A5A5A5U);
}

// PP1 pre-retirement: the hook returns the sole pending result, and the
// next Forward must not return that retirement again. Larger depths get
// the opt-out, which leaves state untouched.
TEST_P(ExecutorContractTest, Pp1PreRetirementReturnsPendingResultOnce) {
  const ContractSubject& subject = GetParam();
  ModelExecutor& executor = *subject.executor;
  const std::size_t depth = executor.PipelineDepth();
  const std::vector<BatchInstruction> batch{Token(0, false)};

  std::vector<std::uint32_t> prev(8, 0);
  SeedContinuationState(executor, batch);
  ASSERT_EQ(ForwardOk(executor, batch, prev), 0U);

  std::vector<std::uint32_t> dst(8, 0xA5A5A5A5);
  const absl::StatusOr<std::optional<std::size_t>> retired =
      executor.RetirePendingResult(dst);
  ASSERT_TRUE(retired.ok());
  if (depth != 1) {
    EXPECT_EQ(*retired, std::nullopt);
    EXPECT_EQ(dst[0], 0xA5A5A5A5U);
    return;
  }

  ASSERT_NE(*retired, std::nullopt);
  EXPECT_EQ(retired->value_or(0), 1U);
  EXPECT_EQ(dst[0], subject.token_for(0, 0));

  // The next submission must not return the consumed retirement again.
  SeedContinuationState(executor, batch);
  std::fill(dst.begin(), dst.end(), 0xA5A5A5A5);
  EXPECT_EQ(ForwardOk(executor, batch, dst), 0U);
  EXPECT_EQ(dst[0], 0xA5A5A5A5U);
}

// Token-only submissions accept an empty side channel; Continue rows
// without state fail closed, and so do mismatched, misaligned, stale and
// out-of-range states.
TEST_P(ExecutorContractTest, ContinuationSideChannelFailsClosed) {
  const ContractSubject& subject = GetParam();
  ModelExecutor& executor = *subject.executor;
  const std::vector<BatchInstruction> token_only{Token(0, false)};
  const std::vector<BatchInstruction> continue_only{Continue(0, 5)};
  std::vector<std::uint32_t> prev(8, 0);

  ASSERT_TRUE(
      executor.SetContinuationState(std::vector<ContinuationState>{}).ok());
  ASSERT_TRUE(executor.Forward(token_only, prev).ok());

  if (!executor.SupportsExplicitContinuationState()) {
    EXPECT_TRUE(executor.Forward(continue_only, prev).ok());
    return;
  }

  EXPECT_FALSE(executor.Forward(token_only, prev).ok());
  EXPECT_FALSE(executor.Forward({}, prev).ok());
  EXPECT_EQ(executor.Forward(continue_only, prev).status().code(),
            absl::StatusCode::kInvalidArgument);

  ASSERT_TRUE(
      executor.SetContinuationState(std::vector<ContinuationState>{}).ok());
  EXPECT_EQ(executor.Forward(continue_only, prev).status().code(),
            absl::StatusCode::kInvalidArgument);

  ASSERT_TRUE(executor.SetContinuationState(std::vector{State(0, 4)}).ok());
  EXPECT_EQ(executor.Forward(continue_only, prev).status().code(),
            absl::StatusCode::kInvalidArgument);

  ASSERT_TRUE(executor.SetContinuationState(std::vector{State(1, 5)}).ok());
  EXPECT_EQ(executor.Forward(continue_only, prev).status().code(),
            absl::StatusCode::kInvalidArgument);

  // A second SetContinuationState without a Forward between fails, and
  // the still-pending first state is the one consumed next.
  ASSERT_TRUE(executor.SetContinuationState(std::vector{State(0, 5)}).ok());
  EXPECT_FALSE(executor.SetContinuationState(std::vector{State(0, 5)}).ok());
  EXPECT_TRUE(executor.Forward(continue_only, prev).ok());
}

TEST_P(ExecutorContractTest, CapacityAndPageHooks) {
  const ContractSubject& subject = GetParam();
  ModelExecutor& executor = *subject.executor;

  EXPECT_GT(executor.MaxTaskPages(), 0U);
  EXPECT_GT(executor.MaxTaskTokens(), 0U);
  EXPECT_GT(executor.MaxBatchSize(), 0U);
  EXPECT_GE(executor.PipelineDepth(), 1U);
  EXPECT_GT(executor.TotalPages(), 0U);

  // Pages required for a prompt tail follows 64-token pages.
  EXPECT_EQ(executor.PagesRequired(0, 1), 1U);
  EXPECT_EQ(executor.PagesRequired(0, 64), 1U);
  EXPECT_EQ(executor.PagesRequired(0, 65), 2U);
  EXPECT_EQ(executor.PagesRequired(128, 1), 1U);

  const std::size_t before = executor.AvailablePages();
  {
    auto slot = executor.ReserveSlot();
    auto page = executor.ReservePage(0);
    ASSERT_TRUE(slot.has_value());
    ASSERT_TRUE(page.has_value());
    EXPECT_EQ(executor.AvailablePages(), before - 1);
  }
  EXPECT_EQ(executor.AvailablePages(), before);
}

// Hooks without a mock override keep the default fail-closed errors; the
// page-install override is mock-specific and checked below.
TEST_P(ExecutorContractTest, TransferHooksFailClosed) {
  const ContractSubject& subject = GetParam();
  const ModelExecutor& executor = *subject.executor;

  EXPECT_EQ(executor.CacheArenas().status().code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(executor.ValidateCacheImportVisibility().code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(ExecutorContractMockTest, FenceHookCountsAndFails) {
  auto [executor, trace] = MockExecutor::Create(2);
  ModelExecutor& interface = *executor;

  EXPECT_TRUE(interface.SynchronizeCacheWrites().ok());
  EXPECT_TRUE(interface.SynchronizeCacheWrites().ok());
  EXPECT_EQ(*trace.cache_fences, 2U);

  *trace.fail_cache_fence = true;
  EXPECT_EQ(interface.SynchronizeCacheWrites().code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(*trace.cache_fences, 3U);

  // The mock accepts imported pages, as the reference's double does.
  EXPECT_TRUE(interface.InstallCachePages(0, {}).ok());
}

TEST(ExecutorContractFakeTest, TokensAreDeterministicPerSlot) {
  FakeExecutorOptions options;
  options.tokens_per_slot = 3;
  options.first_token = 50;
  options.eos_token = 9;
  FakeExecutor executor(options);

  std::vector<std::uint32_t> prev(4, 0);
  std::vector<BatchInstruction> batch{Token(3, false)};
  // One seeding submission, then one per draw; each call retires the
  // previous draw of slot 3: 50, 51, then the per-slot limit's EOS.
  std::vector<std::uint32_t> stream;
  for (std::size_t step = 0; step < 4; ++step) {
    SeedContinuationState(executor, batch);
    const auto count = ForwardOk(executor, batch, prev);
    batch[0] = Continue(0, 1);
    if (count == 1) {
      stream.push_back(prev[0]);
    }
    EXPECT_EQ(count, step == 0 ? 0U : 1U);
  }
  EXPECT_EQ(stream, (std::vector<std::uint32_t>{50, 51, 9}));
  EXPECT_TRUE(executor.IsEos(9));
  EXPECT_FALSE(executor.IsEos(50));
}

TEST(ExecutorContractFakeTest, BatchRowsFollowTheTaskAcrossCompaction) {
  FakeExecutor executor;
  std::vector<std::uint32_t> out(4);
  ForwardOk(executor,
            std::vector<BatchInstruction>{Token(0, true), Token(3, false)},
            out);
  ForwardOk(executor,
            std::vector<BatchInstruction>{Continue(1, 1), Token(1, false)},
            out);
  ForwardOk(executor,
            std::vector<BatchInstruction>{Continue(1, 1), Continue(0, 2)}, out);
  EXPECT_EQ(out[0], 101U);
  EXPECT_EQ(out[1], 100U);
  ForwardOk(executor, {}, out);
  EXPECT_EQ(out[0], 101U);
  EXPECT_EQ(out[1], 102U);
}

TEST(ExecutorContractFakeTest, ReusedSlotRestartsItsStream) {
  FakeExecutor executor;
  std::vector<std::uint32_t> prev(1);
  for (int attempt = 0; attempt < 2; ++attempt) {
    auto slot = executor.ReserveSlot();
    if (!slot) {
      FAIL() << "slot allocation failed";
    }
    const std::vector<BatchInstruction> batch{Token(slot->slot(), false)};
    ForwardOk(executor, batch, prev);
    ASSERT_EQ(ForwardOk(executor, {}, prev), 1U);
    EXPECT_EQ(prev.front(), 100U);
  }
}

TEST(ExecutorContractMockTest, TraceRecordsSubmissions) {
  auto [executor, trace] = MockExecutor::Create(2, 42);
  ModelExecutor& interface = *executor;
  std::vector<std::uint32_t> prev(4, 0);
  const std::vector<BatchInstruction> batch{Token(5, true), Continue(1, 7)};
  CHECK_OK(interface.SetContinuationState(std::vector{State(1, 7)}));
  ASSERT_EQ(ForwardOk(interface, batch, prev), 0U);

  EXPECT_EQ(*trace.submission_sizes, (std::vector<std::size_t>{2}));
  EXPECT_EQ(*trace.batches, (std::vector<std::vector<std::uint16_t>>{{5}}));
  EXPECT_EQ(trace.continuation_rows->size(), 1U);
  EXPECT_EQ(std::get<0>((*trace.continuation_rows)[0][0]), 1U);
  EXPECT_EQ(std::get<1>((*trace.continuation_rows)[0][0]), 7U);
  // Only the Continue row samples; prefill rows do not.
  EXPECT_EQ((*trace.submitted_samples)[0],
            (std::vector<std::pair<std::size_t, std::uint32_t>>{{1, 42}}));
  EXPECT_TRUE(interface.IsEos(42));
  EXPECT_FALSE(interface.IsEos(GeneratedToken(0, 1)));
}

}  // namespace
}  // namespace openinfer::engine::testing
