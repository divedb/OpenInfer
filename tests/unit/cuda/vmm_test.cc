#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "openinfer/cuda/device.h"
#include "openinfer/cuda/mappable.h"
#include "openinfer/cuda/stream.h"
#include "test_support.h"

namespace openinfer::cuda {
namespace {

TEST(MappedBoxTest, AllocMapsReadWrite) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  const absl::StatusOr<MappedBox<std::uint32_t>> box =
      stream->CallocMapped<std::uint32_t>(8);
  ASSERT_TRUE(box.ok()) << box.status();
  ASSERT_TRUE(stream->Sync().ok());

  std::vector<std::uint32_t> output(8, 1);
  ASSERT_TRUE(stream->Memread<std::uint32_t>(box->device_ptr(), output).ok());
  ASSERT_TRUE(stream->Sync().ok());
  for (std::uint32_t value : output) {
    EXPECT_EQ(value, 0);
  }
}

TEST(MappedBoxTest, AllocMappedFromSliceRoundTrips) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  const std::vector<std::uint32_t> input = {4, 5, 6, 7};
  const absl::StatusOr<MappedBox<std::uint32_t>> box =
      stream->AllocMappedFromSlice<std::uint32_t>(input);
  ASSERT_TRUE(box.ok()) << box.status();
  ASSERT_TRUE(stream->Sync().ok());

  std::vector<std::uint32_t> output(input.size(), 0);
  ASSERT_TRUE(stream->Memread<std::uint32_t>(box->device_ptr(), output).ok());
  ASSERT_TRUE(stream->Sync().ok());
  EXPECT_EQ(output, input);
}

TEST(MappedBoxTest, SetAccessChangesPermissions) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  const absl::StatusOr<MappedBox<std::uint32_t>> box =
      MappedBox<std::uint32_t>::Alloc(0, 4);
  ASSERT_TRUE(box.ok()) << box.status();

  ASSERT_TRUE(box->SetAccessForDevice(*device, Access::kReadWrite).ok());
  ASSERT_TRUE(box->SetAccessForDevice(*device, Access::kRead).ok());
  ASSERT_TRUE(box->SetAccessForDevice(*device, Access::kNone).ok());
  ASSERT_TRUE(box->SetAccessForDevice(*device, Access::kReadWrite).ok());
}

TEST(MappedBoxTest, BoxSatisfiesTheStreamCopyHelpers) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  const std::vector<std::uint32_t> input = {8, 9};
  const absl::StatusOr<MappedBox<std::uint32_t>> box =
      stream->AllocMappedFromSlice<std::uint32_t>(input);
  ASSERT_TRUE(box.ok()) << box.status();
  ASSERT_TRUE(stream->Sync().ok());

  const std::vector<std::uint32_t> replacement = {1, 2};
  const absl::StatusOr<std::size_t> written =
      stream->Write<std::uint32_t>(*box, replacement);
  ASSERT_TRUE(written.ok()) << written.status();
  EXPECT_EQ(*written, 2);
  ASSERT_TRUE(stream->Sync().ok());

  std::vector<std::uint32_t> output(2, 0);
  ASSERT_TRUE(stream->Memread<std::uint32_t>(box->device_ptr(), output).ok());
  ASSERT_TRUE(stream->Sync().ok());
  EXPECT_EQ(output, (std::vector<std::uint32_t>{1, 2}));
}

}  // namespace
}  // namespace openinfer::cuda
