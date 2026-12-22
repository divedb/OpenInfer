#include "openinfer/cuda/nccl.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "openinfer/base/bfloat16.h"
#include "openinfer/cuda/device.h"
#include "openinfer/cuda/event.h"
#include "openinfer/cuda/graph.h"
#include "openinfer/cuda/memory.h"
#include "openinfer/cuda/stream.h"
#include "test_support.h"

namespace openinfer::cuda {
namespace {

#if defined(OPENINFER_HAVE_NCCL)

// Single-rank collectives exercise the wrapper paths: every collective
// degenerates to a copy or a no-op over the one rank, which still
// validates the context binding, the group pairing and the buffer
// plumbing without a second GPU.
TEST(NcclTest, GatherCapacityAccountsForEveryRankWithoutOverflow) {
  EXPECT_TRUE(internal::ValidateGatherCapacity(3, 12, 4).ok());
  EXPECT_TRUE(internal::ValidateGatherCapacity(3, 13, 4).ok());
  EXPECT_TRUE(
      absl::IsInvalidArgument(internal::ValidateGatherCapacity(3, 9, 4)));
  const auto max = std::numeric_limits<std::size_t>::max();
  EXPECT_TRUE(absl::IsInvalidArgument(
      internal::ValidateGatherCapacity(max / 2 + 1, max, 2)));
  EXPECT_TRUE(
      absl::IsInvalidArgument(internal::ValidateGatherCapacity(0, 0, 0)));
}

TEST(NcclTest, InvalidGatherViewsLeaveTheDestinationUntouched) {
  OPENINFER_REQUIRE_GPU();
  const auto device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const auto stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();
  const auto comms = NcclComm::ForOrdinals(std::array<int, 1>{0});
  ASSERT_TRUE(comms.ok()) << comms.status();
  const auto& comm = comms->front();
  const std::array<std::uint32_t, 1> input{42};
  const auto src = stream->AllocFromSlice<std::uint32_t>(input);
  ASSERT_TRUE(src.ok()) << src.status();
  const auto dst = stream->Calloc<std::uint32_t>(1);
  ASSERT_TRUE(dst.ok()) << dst.status();
  const NcclBuffer send{src->device_ptr(), 1};
  NcclBuffer recv{dst->device_ptr(), 0};
  EXPECT_TRUE(absl::IsInvalidArgument(
      comm.AllGather<std::uint32_t>(send, recv, *stream)));
  EXPECT_TRUE(absl::IsInvalidArgument(
      comm.Gather<std::uint32_t>(send, recv, 0, *stream)));
  recv.count = 1;
  EXPECT_TRUE(absl::IsInvalidArgument(
      comm.Gather<std::uint32_t>(send, recv, -1, *stream)));
  std::array<std::uint32_t, 1> output{99};
  ASSERT_TRUE(stream->Memread<std::uint32_t>(recv.dptr, output).ok());
  ASSERT_TRUE(stream->Sync().ok());
  EXPECT_EQ(output.front(), 0);
  ASSERT_TRUE(comm.AllGather<std::uint32_t>(send, recv, *stream).ok());
  ASSERT_TRUE(stream->Memread<std::uint32_t>(recv.dptr, output).ok());
  ASSERT_TRUE(stream->Sync().ok());
  EXPECT_EQ(output, input);
}

TEST(NcclTest, ForOrdinalsCreatesACommunicator) {
  OPENINFER_REQUIRE_GPU();

  const std::vector<int> ordinals = {0};
  const absl::StatusOr<std::vector<NcclComm>> comms =
      NcclComm::ForOrdinals(ordinals);
  ASSERT_TRUE(comms.ok()) << comms.status();
  ASSERT_EQ(comms->size(), 1);
  EXPECT_NE((*comms)[0].handle(), nullptr);
}

TEST(NcclTest, SingleRankBroadcastIsIdentity) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  const std::vector<std::uint32_t> input = {1, 2, 3, 4};
  const absl::StatusOr<DevBox<std::uint32_t>> buffer =
      stream->AllocFromSlice<std::uint32_t>(input);
  ASSERT_TRUE(buffer.ok()) << buffer.status();
  ASSERT_TRUE(stream->Sync().ok());

  const std::vector<NcclComm> comms =
      NcclComm::ForOrdinals(std::vector<int>{0}).value();
  const NcclBuffer view{buffer->device_ptr(), buffer->len()};

  ASSERT_TRUE(NcclComm::GroupStart().ok());
  ASSERT_TRUE(comms[0].Broadcast<std::uint32_t>(view, 0, *stream).ok());
  ASSERT_TRUE(NcclComm::GroupEnd().ok());
  ASSERT_TRUE(stream->Sync().ok());

  std::vector<std::uint32_t> output(input.size(), 0);
  ASSERT_TRUE(
      stream->Memread<std::uint32_t>(buffer->device_ptr(), output).ok());
  ASSERT_TRUE(stream->Sync().ok());
  EXPECT_EQ(output, input);
}

TEST(NcclTest, SingleRankAllReduceSumIsIdentity) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  const std::vector<std::uint32_t> input = {7, 8, 9};
  const absl::StatusOr<DevBox<std::uint32_t>> buffer =
      stream->AllocFromSlice<std::uint32_t>(input);
  ASSERT_TRUE(buffer.ok()) << buffer.status();
  ASSERT_TRUE(stream->Sync().ok());

  const std::vector<NcclComm> comms =
      NcclComm::ForOrdinals(std::vector<int>{0}).value();
  const NcclBuffer view{buffer->device_ptr(), buffer->len()};

  const NcclRank ranks[] = {{&comms[0], view, &*stream}};
  ASSERT_TRUE(NcclComm::AllReduceSumInPlace<std::uint32_t>(ranks).ok());
  ASSERT_TRUE(stream->Sync().ok());

  std::vector<std::uint32_t> output(input.size(), 0);
  ASSERT_TRUE(
      stream->Memread<std::uint32_t>(buffer->device_ptr(), output).ok());
  ASSERT_TRUE(stream->Sync().ok());
  EXPECT_EQ(output, input);
}

TEST(NcclTest, ReduceSumBroadcastRejectsAnOutOfRangeRoot) {
  const absl::Status result = NcclComm::ReduceSumBroadcast<std::uint32_t>(
      std::span<const NcclRank>{}, 0);
  ASSERT_FALSE(result.ok());
  EXPECT_NE(result.message().find("out of range"), std::string::npos);
}

// Two-rank collectives: ports of the reference's two-device tests. One
// process drives both ranks; every collective of a group is issued for
// both ranks before the group closes.
class TwoRankNcclTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (testing::GpuCount() < 2) {
      GTEST_SKIP() << "needs 2 CUDA devices";
    }
    for (const int ordinal : {0, 1}) {
      absl::StatusOr<Device> device = Device::Get(ordinal);
      ASSERT_TRUE(device.ok()) << device.status();
      devices_.push_back(std::move(*device));
    }
    for (const Device& device : devices_) {
      absl::StatusOr<Stream> stream = device.NewStream();
      ASSERT_TRUE(stream.ok()) << stream.status();
      streams_.push_back(std::move(*stream));
    }
    absl::StatusOr<std::vector<NcclComm>> comms =
        NcclComm::ForDevices(devices_);
    ASSERT_TRUE(comms.ok()) << comms.status();
    comms_ = std::move(*comms);
  }

  DevBox<std::uint32_t> Upload(std::size_t rank,
                               const std::vector<std::uint32_t>& values) {
    absl::StatusOr<DevBox<std::uint32_t>> box =
        streams_[rank].AllocFromSlice<std::uint32_t>(values);
    CHECK(box.ok()) << box.status();
    CHECK(streams_[rank].Sync().ok());
    return std::move(*box);
  }

  DevBox<std::uint32_t> Zeros(std::size_t rank, std::size_t count) {
    absl::StatusOr<DevBox<std::uint32_t>> box =
        streams_[rank].Calloc<std::uint32_t>(count);
    CHECK(box.ok()) << box.status();
    CHECK(streams_[rank].Sync().ok());
    return std::move(*box);
  }

  std::vector<std::uint32_t> Download(std::size_t rank,
                                      const DevBox<std::uint32_t>& box) {
    std::vector<std::uint32_t> values(box.len(), 0);
    EXPECT_TRUE(
        streams_[rank].Memread<std::uint32_t>(box.device_ptr(), values).ok());
    EXPECT_TRUE(streams_[rank].Sync().ok());
    return values;
  }

  static NcclBuffer View(const DevBox<std::uint32_t>& box) {
    return {box.device_ptr(), box.len()};
  }

  std::vector<Device> devices_;
  std::vector<Stream> streams_;
  std::vector<NcclComm> comms_;
};

TEST_F(TwoRankNcclTest, BroadcastCopiesTheRootBuffer) {
  const std::vector<std::uint32_t> root = {1, 2, 3, 4};
  const DevBox<std::uint32_t> root_buffer = Upload(0, root);
  const DevBox<std::uint32_t> peer_buffer = Zeros(1, root.size());

  ASSERT_TRUE(NcclComm::GroupStart().ok());
  ASSERT_TRUE(comms_[0]
                  .Broadcast<std::uint32_t>(View(root_buffer), 0, streams_[0])
                  .ok());
  ASSERT_TRUE(comms_[1]
                  .Broadcast<std::uint32_t>(View(peer_buffer), 0, streams_[1])
                  .ok());
  ASSERT_TRUE(NcclComm::GroupEnd().ok());

  EXPECT_EQ(Download(0, root_buffer), root);
  EXPECT_EQ(Download(1, peer_buffer), root);
}

TEST_F(TwoRankNcclTest, AllGatherConcatenatesInRankOrder) {
  const DevBox<std::uint32_t> send0 = Upload(0, {1, 2});
  const DevBox<std::uint32_t> send1 = Upload(1, {3, 4});
  const DevBox<std::uint32_t> recv0 = Zeros(0, 4);
  const DevBox<std::uint32_t> recv1 = Zeros(1, 4);

  ASSERT_TRUE(NcclComm::GroupStart().ok());
  ASSERT_TRUE(
      comms_[0]
          .AllGather<std::uint32_t>(View(send0), View(recv0), streams_[0])
          .ok());
  ASSERT_TRUE(
      comms_[1]
          .AllGather<std::uint32_t>(View(send1), View(recv1), streams_[1])
          .ok());
  ASSERT_TRUE(NcclComm::GroupEnd().ok());

  const std::vector<std::uint32_t> expected = {1, 2, 3, 4};
  EXPECT_EQ(Download(0, recv0), expected);
  EXPECT_EQ(Download(1, recv1), expected);
}

TEST_F(TwoRankNcclTest, GatherFillsOnlyTheRoot) {
  const DevBox<std::uint32_t> send0 = Upload(0, {1, 2});
  const DevBox<std::uint32_t> send1 = Upload(1, {3, 4});
  const DevBox<std::uint32_t> recv0 = Zeros(0, 4);
  const DevBox<std::uint32_t> recv1 = Zeros(1, 4);

  ASSERT_TRUE(NcclComm::GroupStart().ok());
  ASSERT_TRUE(
      comms_[0]
          .Gather<std::uint32_t>(View(send0), View(recv0), 0, streams_[0])
          .ok());
  ASSERT_TRUE(
      comms_[1]
          .Gather<std::uint32_t>(View(send1), View(recv1), 0, streams_[1])
          .ok());
  ASSERT_TRUE(NcclComm::GroupEnd().ok());

  EXPECT_EQ(Download(0, recv0), (std::vector<std::uint32_t>{1, 2, 3, 4}));
  EXPECT_EQ(Download(1, recv1), (std::vector<std::uint32_t>{0, 0, 0, 0}));
}

TEST_F(TwoRankNcclTest, AllReduceAndReduceSum) {
  const DevBox<std::uint32_t> send0 = Upload(0, {1, 2, 3});
  const DevBox<std::uint32_t> send1 = Upload(1, {10, 20, 30});
  const DevBox<std::uint32_t> all0 = Zeros(0, 3);
  const DevBox<std::uint32_t> all1 = Zeros(1, 3);
  const DevBox<std::uint32_t> root0 = Zeros(0, 3);
  const DevBox<std::uint32_t> root1 = Zeros(1, 3);

  ASSERT_TRUE(NcclComm::GroupStart().ok());
  ASSERT_TRUE(
      comms_[0]
          .AllReduceSum<std::uint32_t>(View(send0), View(all0), streams_[0])
          .ok());
  ASSERT_TRUE(
      comms_[1]
          .AllReduceSum<std::uint32_t>(View(send1), View(all1), streams_[1])
          .ok());
  ASSERT_TRUE(NcclComm::GroupEnd().ok());

  ASSERT_TRUE(NcclComm::GroupStart().ok());
  ASSERT_TRUE(
      comms_[0]
          .ReduceSum<std::uint32_t>(View(send0), View(root0), 1, streams_[0])
          .ok());
  ASSERT_TRUE(
      comms_[1]
          .ReduceSum<std::uint32_t>(View(send1), View(root1), 1, streams_[1])
          .ok());
  ASSERT_TRUE(NcclComm::GroupEnd().ok());

  const std::vector<std::uint32_t> sum = {11, 22, 33};
  EXPECT_EQ(Download(0, all0), sum);
  EXPECT_EQ(Download(1, all1), sum);
  EXPECT_EQ(Download(1, root1), sum);
  EXPECT_EQ(Download(0, root0), (std::vector<std::uint32_t>{0, 0, 0}));
}

TEST_F(TwoRankNcclTest, GroupedInPlaceSumsForEveryRoot) {
  for (const int root : {0, 1}) {
    const DevBox<std::uint32_t> buffer0 = Upload(0, {1, 2, 3, 4});
    const DevBox<std::uint32_t> buffer1 = Upload(1, {10, 20, 30, 40});
    const NcclRank ranks[] = {{&comms_[0], View(buffer0), &streams_[0]},
                              {&comms_[1], View(buffer1), &streams_[1]}};

    ASSERT_TRUE(NcclComm::ReduceSumBroadcast<std::uint32_t>(ranks, root).ok());
    const std::vector<std::uint32_t> sum = {11, 22, 33, 44};
    EXPECT_EQ(Download(0, buffer0), sum) << "root " << root;
    EXPECT_EQ(Download(1, buffer1), sum) << "root " << root;

    ASSERT_TRUE(NcclComm::AllReduceSumInPlace<std::uint32_t>(ranks).ok());
    const std::vector<std::uint32_t> twice = {22, 44, 66, 88};
    EXPECT_EQ(Download(0, buffer0), twice) << "root " << root;
    EXPECT_EQ(Download(1, buffer1), twice) << "root " << root;
  }
}

TEST_F(TwoRankNcclTest, BFloat16AllReduceIsExactForDyadicValues) {
  std::vector<base::BFloat16> left;
  std::vector<base::BFloat16> right;
  for (int i = 0; i < 64; ++i) {
    left.push_back(base::BFloat16::FromFloat(static_cast<float>(i) / 64.0F));
    right.push_back(base::BFloat16::FromFloat(1.0F));
  }
  absl::StatusOr<DevBox<base::BFloat16>> buffer0 =
      streams_[0].AllocFromSlice<base::BFloat16>(left);
  ASSERT_TRUE(buffer0.ok()) << buffer0.status();
  absl::StatusOr<DevBox<base::BFloat16>> buffer1 =
      streams_[1].AllocFromSlice<base::BFloat16>(right);
  ASSERT_TRUE(buffer1.ok()) << buffer1.status();
  ASSERT_TRUE(streams_[0].Sync().ok());
  ASSERT_TRUE(streams_[1].Sync().ok());

  const NcclRank ranks[] = {
      {&comms_[0], {buffer0->device_ptr(), buffer0->len()}, &streams_[0]},
      {&comms_[1], {buffer1->device_ptr(), buffer1->len()}, &streams_[1]}};
  ASSERT_TRUE(NcclComm::AllReduceSumInPlace<base::BFloat16>(ranks).ok());

  for (std::size_t rank = 0; rank < 2; ++rank) {
    const DevBox<base::BFloat16>& box = rank == 0 ? *buffer0 : *buffer1;
    std::vector<base::BFloat16> values(box.len());
    ASSERT_TRUE(
        streams_[rank].Memread<base::BFloat16>(box.device_ptr(), values).ok());
    ASSERT_TRUE(streams_[rank].Sync().ok());
    for (std::size_t i = 0; i < 64; ++i) {
      EXPECT_EQ(values[i].ToFloat(), static_cast<float>(i) / 64.0F + 1.0F)
          << "rank " << rank << " element " << i;
    }
  }
}

// One capture spans both devices: the root stream begins the capture,
// forks rank 1 in through an event, issues the all-rank group and joins
// rank 1 back before the capture ends. Capturing each rank into its own
// graph is not supported by NCCL in a single process.
void CaptureAndReplaySum(const std::vector<Stream>& streams,
                         const std::vector<NcclComm>& comms,
                         const std::vector<Device>& devices, bool fixed_root) {
  absl::StatusOr<DevBox<std::uint32_t>> send0 =
      streams[0].AllocFromSlice<std::uint32_t>(
          std::vector<std::uint32_t>{1, 2, 3, 4});
  absl::StatusOr<DevBox<std::uint32_t>> send1 =
      streams[1].AllocFromSlice<std::uint32_t>(
          std::vector<std::uint32_t>{10, 20, 30, 40});
  ASSERT_TRUE(send0.ok() && send1.ok());
  absl::StatusOr<DevBox<std::uint32_t>> recv0 =
      fixed_root ? streams[0].AllocFromSlice<std::uint32_t>(
                       std::vector<std::uint32_t>{1, 2, 3, 4})
                 : streams[0].Calloc<std::uint32_t>(4);
  absl::StatusOr<DevBox<std::uint32_t>> recv1 =
      fixed_root ? streams[1].AllocFromSlice<std::uint32_t>(
                       std::vector<std::uint32_t>{10, 20, 30, 40})
                 : streams[1].Calloc<std::uint32_t>(4);
  ASSERT_TRUE(recv0.ok() && recv1.ok());
  const absl::StatusOr<Event> fork = devices[0].NewEvent();
  const absl::StatusOr<Event> join = devices[1].NewEvent();
  ASSERT_TRUE(fork.ok() && join.ok());
  ASSERT_TRUE(streams[0].Sync().ok());
  ASSERT_TRUE(streams[1].Sync().ok());

  const NcclBuffer s0{send0->device_ptr(), send0->len()};
  const NcclBuffer s1{send1->device_ptr(), send1->len()};
  const NcclBuffer r0{recv0->device_ptr(), recv0->len()};
  const NcclBuffer r1{recv1->device_ptr(), recv1->len()};

  ASSERT_TRUE(streams[0].BeginCapture().ok());
  ASSERT_TRUE(streams[0].RecordEvent(*fork).ok());
  ASSERT_TRUE(streams[1].WaitEvent(*fork).ok());
  if (fixed_root) {
    const NcclRank ranks[] = {{&comms[0], r0, &streams[0]},
                              {&comms[1], r1, &streams[1]}};
    ASSERT_TRUE(NcclComm::ReduceSumBroadcast<std::uint32_t>(ranks, 0).ok());
  } else {
    ASSERT_TRUE(NcclComm::GroupStart().ok());
    ASSERT_TRUE(comms[0].AllReduceSum<std::uint32_t>(s0, r0, streams[0]).ok());
    ASSERT_TRUE(comms[1].AllReduceSum<std::uint32_t>(s1, r1, streams[1]).ok());
    ASSERT_TRUE(NcclComm::GroupEnd().ok());
  }
  ASSERT_TRUE(streams[1].RecordEvent(*join).ok());
  ASSERT_TRUE(streams[0].WaitEvent(*join).ok());
  const absl::StatusOr<CapturedGraph> graph = streams[0].EndCapture();
  ASSERT_TRUE(graph.ok()) << graph.status();
  const absl::StatusOr<ExecutableGraph> executable = graph->Instantiate();
  ASSERT_TRUE(executable.ok()) << executable.status();

  ASSERT_TRUE(executable->Launch(streams[0]).ok());
  ASSERT_TRUE(streams[0].Sync().ok());
  ASSERT_TRUE(streams[1].Sync().ok());

  const std::vector<std::uint32_t> sum = {11, 22, 33, 44};
  for (std::size_t rank = 0; rank < 2; ++rank) {
    const DevBox<std::uint32_t>& box = rank == 0 ? *recv0 : *recv1;
    std::vector<std::uint32_t> values(box.len(), 0);
    ASSERT_TRUE(
        streams[rank].Memread<std::uint32_t>(box.device_ptr(), values).ok());
    ASSERT_TRUE(streams[rank].Sync().ok());
    EXPECT_EQ(values, sum) << "rank " << rank;
  }
}

TEST_F(TwoRankNcclTest, SingleGraphCaptureAllReduce) {
  CaptureAndReplaySum(streams_, comms_, devices_, false);
}

TEST_F(TwoRankNcclTest, SingleGraphCaptureReduceSumBroadcast) {
  CaptureAndReplaySum(streams_, comms_, devices_, true);
}

#else

TEST(NcclTest, SuiteSkipsWithoutNccl) {
  GTEST_SKIP() << "NCCL not found at configure time";
}

#endif  // OPENINFER_HAVE_NCCL

}  // namespace
}  // namespace openinfer::cuda
