#include "openinfer/cuda/nccl.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "openinfer/cuda/device.h"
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

#else

TEST(NcclTest, SuiteSkipsWithoutNccl) {
  GTEST_SKIP() << "NCCL not found at configure time";
}

#endif  // OPENINFER_HAVE_NCCL

}  // namespace
}  // namespace openinfer::cuda
