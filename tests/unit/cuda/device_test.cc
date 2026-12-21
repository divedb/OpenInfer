#include "openinfer/cuda/device.h"

#include <gtest/gtest.h>

#include <string>
#include <utility>

#include "absl/status/status.h"
#include "openinfer/cuda/event.h"
#include "test_support.h"

namespace openinfer::cuda {
namespace {

TEST(DeviceTest, CudaVersionIsAtLeastThirteen) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<std::pair<std::uint32_t, std::uint32_t>> version =
      Device::CudaVersion();
  ASSERT_TRUE(version.ok()) << version.status();
  EXPECT_GE(version->first, 13);
}

TEST(DeviceTest, CountReportsTheDevice) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<std::size_t> count = Device::Count();
  ASSERT_TRUE(count.ok()) << count.status();
  EXPECT_GE(*count, 1);
}

TEST(DeviceTest, GetFillsTheAttributes) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();

  const DeviceAttributes& attributes = device->attributes();
  EXPECT_FALSE(attributes.name.empty());
  EXPECT_GT(attributes.total_mem, 0);
  EXPECT_GE(attributes.max_threads_per_block, 32);
  EXPECT_GT(attributes.warp_size, 0);
  EXPECT_GT(attributes.sm_count, 0);
  EXPECT_GE(attributes.compute_capability, 8.0F);
  EXPECT_EQ(device->ordinal(), 0);
}

TEST(DeviceTest, GetRejectsAnInvalidOrdinal) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<std::size_t> count = Device::Count();
  ASSERT_TRUE(count.ok()) << count.status();
  const int invalid_ordinal = static_cast<int>(*count) + 1000;
  const absl::StatusOr<Device> device = Device::Get(invalid_ordinal);
  ASSERT_FALSE(device.ok());
  EXPECT_EQ(device.status().code(), absl::StatusCode::kInternal);
  EXPECT_NE(device.status().message().find("cuDeviceGet"), std::string::npos);
}

TEST(DeviceTest, NewStreamAndEventShareTheDevice) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();

  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();
  EXPECT_NE(stream->handle(), nullptr);

  const absl::StatusOr<Event> event = device->NewEvent();
  ASSERT_TRUE(event.ok()) << event.status();
  EXPECT_NE(event->handle(), nullptr);

  ASSERT_TRUE(stream->Sync().ok());
}

TEST(DeviceTest, GetMemReportsFreeAndTotal) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();

  const absl::StatusOr<std::pair<std::size_t, std::size_t>> mem =
      device->GetMem();
  ASSERT_TRUE(mem.ok()) << mem.status();
  EXPECT_GT(mem->first, 0);
  EXPECT_GT(mem->second, 0);
  EXPECT_LE(mem->first, mem->second);
  EXPECT_LE(mem->second, device->attributes().total_mem);
}

TEST(DeviceTest, SyncCompletes) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  ASSERT_TRUE(device->Sync().ok());
}

TEST(DeviceTest, PeerAttributesAgainstItself) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();

  // The driver rejects peer queries with the same device on both sides;
  // a second device would make the pair valid.
  const absl::StatusOr<PeerAccessAttributes> attributes =
      device->PeerAccessAttributesFor(*device);
  if (Device::Count().value_or(0) < 2) {
    ASSERT_FALSE(attributes.ok());
    EXPECT_NE(attributes.status().message().find("cuDeviceGetP2PAttribute"),
              std::string::npos);
    GTEST_SKIP() << "peer attributes need a second device";
  }
  ASSERT_TRUE(attributes.ok()) << attributes.status();
  EXPECT_TRUE(attributes->is_supported);
}

TEST(DeviceTest, DeviceKeepsUsableAcrossMoves) {
  OPENINFER_REQUIRE_GPU();

  absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  Device moved = std::move(*device);
  const absl::StatusOr<Stream> stream = moved.NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();
  ASSERT_TRUE(stream->Sync().ok());
}

}  // namespace
}  // namespace openinfer::cuda
