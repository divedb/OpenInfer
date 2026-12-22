#include "openinfer/runtime/cuda_context.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/cuda/memory.h"
#include "openinfer/runtime/work_stream_set.h"
#include "unit/cuda/test_support.h"

namespace openinfer::runtime {
namespace {

class WorkStreamSetTest : public ::testing::Test {
 protected:
  void SetUp() override {
    OPENINFER_REQUIRE_GPU();
    device_ = cuda::Device::Get(0).value();
  }

  cuda::Device device_;
};

TEST_F(WorkStreamSetTest, NewCreatesFourStreamsAndASyncEvent) {
  const auto set = WorkStreamSet::New(device_).value();
  EXPECT_NE(set[0].handle(), nullptr);
  EXPECT_NE(set[1].handle(), nullptr);
  EXPECT_NE(set[3].handle(), nullptr);
  EXPECT_TRUE(set[0].Sync().ok());
}

TEST_F(WorkStreamSetTest, NewWithBorrowedKeepsTheMainStream) {
  const auto main = device_.NewStream().value();
  const auto set = WorkStreamSet::NewWithBorrowed(device_, main).value();
  EXPECT_EQ(set[0].handle(), main.handle());
  EXPECT_NE(set[1].handle(), main.handle());
  EXPECT_TRUE(set[0].Sync().ok());
}

TEST_F(WorkStreamSetTest, SyncOrdersTwoStreamsThroughTheEvent) {
  const auto set = WorkStreamSet::New(device_).value();

  const auto box = set[1].Calloc<std::uint32_t>(4).value();
  const std::vector<std::uint32_t> input = {1, 2, 3, 4};
  ASSERT_TRUE(set[1].Memwrite<std::uint32_t>(box.device_ptr(), input).ok());

  ASSERT_TRUE(set.Sync(0, 1).ok());
  ASSERT_TRUE(set[0].Sync().ok());

  std::vector<std::uint32_t> output(4, 0);
  ASSERT_TRUE(set[0].Memread<std::uint32_t>(box.device_ptr(), output).ok());
  ASSERT_TRUE(set[0].Sync().ok());
  EXPECT_EQ(output, input);
}

TEST_F(WorkStreamSetTest, SplitPartitionsTheStreams) {
  const auto set = WorkStreamSet::New(device_).value();

  auto [left, right] = set.Split();
  EXPECT_EQ(left[0].handle(), set[0].handle());
  EXPECT_EQ(left[1].handle(), set[1].handle());
  EXPECT_EQ(right[0].handle(), set[2].handle());
  EXPECT_EQ(right[1].handle(), set[3].handle());

  // The children address the parent's streams; the empty slots fail the
  // slot contract loudly.
  ASSERT_DEATH((void)left[2], "stream slot 2 is empty");

  // One set's main stream can wait on the other's.
  ASSERT_TRUE(left.SyncOnOtherSet(right).ok());
  ASSERT_TRUE(left[0].Sync().ok());
}

TEST_F(WorkStreamSetTest, SplitChildrenOrderWorkAcrossPairs) {
  const auto set = WorkStreamSet::New(device_).value();
  auto [left, right] = set.Split();

  // Chain a producer and consumer through both pairs without a host fence.
  const auto box = right[1].Calloc<std::uint32_t>(2).value();
  const std::vector<std::uint32_t> input = {5, 6};
  ASSERT_TRUE(right[1].Memwrite<std::uint32_t>(box.device_ptr(), input).ok());
  ASSERT_TRUE(right.Sync(0, 1).ok());
  ASSERT_TRUE(left.SyncOnOtherSet(right).ok());
  ASSERT_TRUE(left.Sync(1, 0).ok());

  std::vector<std::uint32_t> output(2, 0);
  ASSERT_TRUE(left[1].Memread<std::uint32_t>(box.device_ptr(), output).ok());
  ASSERT_TRUE(left[1].Sync().ok());
  EXPECT_EQ(output, input);
}

class CudaContextTest : public ::testing::Test {
 protected:
  void SetUp() override {
    OPENINFER_REQUIRE_GPU();
    device_ = cuda::Device::Get(0).value();
  }

  cuda::Device device_;
};

TEST_F(CudaContextTest, CoreCreatesStreamsAndEvents) {
  auto core = CudaContextCore::New(0).value();

  EXPECT_EQ(core.ordinal(), 0);
  EXPECT_EQ(core.device().attributes().name, device_.attributes().name);

  EXPECT_NE(core.main_stream().handle(), nullptr);
  EXPECT_NE(core.param_stream().handle(), nullptr);
  EXPECT_NE(core.output_stream().handle(), nullptr);
  EXPECT_NE(core.hs_stream().handle(), nullptr);

  EXPECT_NE(core.ready_for_params().handle(), nullptr);
  EXPECT_NE(core.params_ready().handle(), nullptr);
  EXPECT_NE(core.ready_for_output().handle(), nullptr);
  EXPECT_NE(core.output_ready().handle(), nullptr);
  EXPECT_NE(core.ready_for_hs_in().handle(), nullptr);
  EXPECT_NE(core.hs_in_ready().handle(), nullptr);
  EXPECT_NE(core.hs_out_ready().handle(), nullptr);
  EXPECT_NE(core.ready_for_hs_out().handle(), nullptr);
  EXPECT_NE(core.expert_route_ready().handle(), nullptr);

  ASSERT_TRUE(core.SetCurrent().ok());
  ASSERT_TRUE(core.Sync().ok());
}

TEST_F(CudaContextTest, SetCurrentBindsTheDevice) {
  auto core = CudaContextCore::New(0).value();
  ASSERT_TRUE(core.SetCurrent().ok());
  CUdevice current = 0;
  ASSERT_EQ(cuCtxGetDevice(&current), CUDA_SUCCESS);
  EXPECT_EQ(static_cast<int>(current), 0);
}

TEST_F(CudaContextTest, EmptyContextIsEmpty) {
  const CudaContextCore core;
  EXPECT_TRUE(core.Sync().ok());
}

TEST_F(CudaContextTest, TypedContextAttachesPayloads) {
  struct Tensors {
    int value = 7;
  };
  struct Kernels {
    int kernels = 9;
  };

  auto core = CudaContextCore::New(0).value();
  const CudaContext<Tensors, Kernels> context(std::move(core), Tensors{},
                                              Kernels{});

  EXPECT_EQ(context.tensors().value, 7);
  EXPECT_EQ(context.kernels().kernels, 9);
  EXPECT_EQ(context.core().ordinal(), 0);
  ASSERT_TRUE(context.SetCurrent().ok());
}

TEST_F(CudaContextTest, SingleRankSetHoldsOneContext) {
  auto core = CudaContextCore::New(0).value();

  using Empty = CudaContext<std::monostate, std::monostate>;
  std::vector<Empty> contexts;
  contexts.emplace_back(std::move(core), std::monostate{}, std::monostate{});

  const auto set =
      CudaContextSet<std::monostate, std::monostate>::New(std::move(contexts))
          .value();

  EXPECT_EQ(set.size(), 1);
  EXPECT_FALSE(set.empty());
  EXPECT_FALSE(set.peers());
  EXPECT_EQ(set[0].core().ordinal(), 0);
#ifdef OPENINFER_HAVE_NCCL
  EXPECT_FALSE(set.ncclcomms().has_value());
#endif
}

TEST_F(CudaContextTest, TryParMapRunsTheSingleRankInline) {
  auto core = CudaContextCore::New(0).value();
  using Empty = CudaContext<std::monostate, std::monostate>;
  std::vector<Empty> contexts;
  contexts.emplace_back(std::move(core), std::monostate{}, std::monostate{});
  const auto set =
      CudaContextSet<std::monostate, std::monostate>::New(std::move(contexts))
          .value();

  const auto values = set.TryParMap([](std::size_t rank, const Empty&) {
    return absl::StatusOr<std::unique_ptr<std::size_t>>(
        std::make_unique<std::size_t>(rank + 41));
  });
  ASSERT_TRUE(values.ok()) << values.status();
  ASSERT_EQ(values->size(), 1);
  EXPECT_EQ(*(*values)[0], 41);
}

TEST_F(CudaContextTest, TryParMapPropagatesTheFirstFailure) {
  auto core = CudaContextCore::New(0).value();
  using Empty = CudaContext<std::monostate, std::monostate>;
  std::vector<Empty> contexts;
  contexts.emplace_back(std::move(core), std::monostate{}, std::monostate{});
  const auto set =
      CudaContextSet<std::monostate, std::monostate>::New(std::move(contexts))
          .value();

  const auto values = set.TryParMap([](std::size_t, const Empty&) {
    return absl::StatusOr<std::uint32_t>(absl::InternalError("rank failure"));
  });
  ASSERT_FALSE(values.ok());
  EXPECT_EQ(values.status().code(), absl::StatusCode::kInternal);
  EXPECT_NE(values.status().message().find("rank failure"), std::string::npos);
}

#ifdef OPENINFER_HAVE_NCCL
TEST_F(CudaContextTest, ParallelSetBindsDevicesAndJoinsAllRanksOnError) {
  OPENINFER_REQUIRE_GPUS(2);
  using Empty = CudaContext<std::monostate, std::monostate>;
  std::vector<Empty> contexts;
  for (int ordinal : {1, 0}) {
    contexts.emplace_back(CudaContextCore::New(ordinal).value(),
                          std::monostate{}, std::monostate{});
  }
  const auto set =
      CudaContextSet<std::monostate, std::monostate>::New(std::move(contexts));
  ASSERT_TRUE(set.ok()) << set.status();
  ASSERT_EQ(set->size(), 2);
  ASSERT_TRUE(set->ncclcomms().has_value());
  ASSERT_EQ(set->ncclcomms()->size(), 2);

  // Reverse ordinals to distinguish rank order from device order.
  const auto devices = set->TryParMap(
      [](std::size_t,
         const Empty& context) -> absl::StatusOr<std::unique_ptr<int>> {
        CUdevice current = -1;
        if (cuCtxGetDevice(&current) != CUDA_SUCCESS ||
            current != context.core().ordinal()) {
          return absl::InternalError("incorrect current device");
        }
        return std::make_unique<int>(current);
      });
  ASSERT_TRUE(devices.ok()) << devices.status();
  ASSERT_EQ(devices->size(), 2);
  EXPECT_EQ(*(*devices)[0], 1);
  EXPECT_EQ(*(*devices)[1], 0);

  std::atomic<unsigned> completed{0};
  const auto failed = set->TryParMap(
      [&](std::size_t rank, const Empty&) -> absl::StatusOr<int> {
        ++completed;
        if (rank == 0) return absl::InternalError("rank zero failed");
        return 1;
      });
  EXPECT_EQ(failed.status().code(), absl::StatusCode::kInternal);
  EXPECT_EQ(failed.status().message(), "rank zero failed");
  EXPECT_EQ(completed.load(), 2);
}
#endif

TEST_F(CudaContextTest, WorkStreamsSyncThroughTheCore) {
  auto core = CudaContextCore::New(0).value();

  // The main stream and stream 1 order through the set's sync event.
  const auto box = core.work_streams()[1].Calloc<std::uint32_t>(2).value();
  const std::vector<std::uint32_t> input = {31, 32};
  ASSERT_TRUE(core.work_streams()[1]
                  .Memwrite<std::uint32_t>(box.device_ptr(), input)
                  .ok());
  ASSERT_TRUE(core.work_streams().Sync(0, 1).ok());

  std::vector<std::uint32_t> output(2, 0);
  ASSERT_TRUE(
      core.main_stream().Memread<std::uint32_t>(box.device_ptr(), output).ok());
  ASSERT_TRUE(core.main_stream().Sync().ok());
  EXPECT_EQ(output, input);
}

}  // namespace
}  // namespace openinfer::runtime
