#include "openinfer/cuda/device.h"

#include <gtest/gtest.h>

#include <string>
#include <utility>

#include "absl/status/status.h"
#include "openinfer/cuda/event.h"
#include "test_support.h"

namespace openinfer::cuda {
namespace {

TEST(DeviceTest, ScopedContextRestoresPreviousBinding) {
  OPENINFER_REQUIRE_GPU();
  const auto device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  ASSERT_EQ(cuCtxSetCurrent(nullptr), CUDA_SUCCESS);
  CUcontext current = nullptr;
  {
    auto outer = device->PushContext();
    ASSERT_TRUE(outer.ok()) << outer.status();
    const ScopedContext moved = *std::move(outer);
    CUcontext expected = nullptr;
    ASSERT_EQ(cuCtxGetCurrent(&expected), CUDA_SUCCESS);
    ASSERT_NE(expected, nullptr);
    {
      const auto inner = device->PushContext();
      ASSERT_TRUE(inner.ok()) << inner.status();
    }
    ASSERT_EQ(cuCtxGetCurrent(&current), CUDA_SUCCESS);
    EXPECT_EQ(current, expected);
  }
  ASSERT_EQ(cuCtxGetCurrent(&current), CUDA_SUCCESS);
  EXPECT_EQ(current, nullptr);
}

TEST(DeviceTest, GpuDirectRdmaOrderingMatchesDriver) {
  OPENINFER_REQUIRE_GPU();
  const auto device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  int expected = 0;
  ASSERT_EQ(cuDeviceGetAttribute(
                &expected, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING,
                device->ordinal()),
            CUDA_SUCCESS);
  const auto ordering = device->GpuDirectRdmaWritesOrdering();
  ASSERT_TRUE(ordering.ok()) << ordering.status();
  EXPECT_EQ(static_cast<int>(*ordering), expected);
}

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

TEST(DeviceTest, PeerAttributesRejectTheSameDevice) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();

  // The driver rejects peer queries with the same device on both sides.
  const absl::StatusOr<PeerAccessAttributes> attributes =
      device->PeerAccessAttributesFor(*device);
  ASSERT_FALSE(attributes.ok());
  EXPECT_NE(attributes.status().message().find("cuDeviceGetP2PAttribute"),
            std::string::npos);
}

TEST(DeviceTest, PeerAttributesBetweenTwoDevices) {
  OPENINFER_REQUIRE_GPUS(2);

  const absl::StatusOr<Device> first = Device::Get(0);
  ASSERT_TRUE(first.ok()) << first.status();
  const absl::StatusOr<Device> second = Device::Get(1);
  ASSERT_TRUE(second.ok()) << second.status();

  const absl::StatusOr<bool> can_access = first->CanAccessPeer(*second);
  ASSERT_TRUE(can_access.ok()) << can_access.status();
  const absl::StatusOr<PeerAccessAttributes> attributes =
      first->PeerAccessAttributesFor(*second);
  ASSERT_TRUE(attributes.ok()) << attributes.status();
  EXPECT_EQ(attributes->is_supported, *can_access);
  if (!*can_access) {
    GTEST_SKIP() << "devices 0 and 1 cannot peer";
  }
  EXPECT_TRUE(first->EnablePeerAccess(*second).ok());
  EXPECT_TRUE(second->EnablePeerAccess(*first).ok());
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
