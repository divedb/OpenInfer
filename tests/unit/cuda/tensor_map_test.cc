#include "openinfer/cuda/tensor_map.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "openinfer/base/bfloat16.h"
#include "openinfer/cuda/device.h"
#include "openinfer/cuda/memory.h"
#include "openinfer/cuda/stream.h"
#include "test_support.h"

namespace openinfer::cuda {
namespace {

// Tensor-map creation goes through a driver path that virtualised hosts
// (WSL among them) do not expose; the suite skips cleanly there.
bool TensorMapsSupported() {
  static const bool supported = [] {
    const absl::StatusOr<Device> device = Device::Get(0);
    if (!device.ok()) {
      return false;
    }
    const absl::StatusOr<Stream> stream = device->NewStream();
    if (!stream.ok()) {
      return false;
    }
    const absl::StatusOr<DevBox<float>> box = stream->Calloc<float>(32);
    if (!box.ok()) {
      return false;
    }
    const std::size_t shape[2] = {4, 8};
    const std::size_t tile[2] = {4, 8};
    const absl::StatusOr<TensorMap<float>> probe = TensorMap<float>::Tiled(
        box->device_ptr(), std::span<const std::size_t>(shape, 2),
        std::span<const std::size_t>(tile, 2), TensorMapSwizzle::kNone);
    return probe.ok();
  }();
  return supported;
}

TEST(TensorMapTest, TiledEncodesAContiguousTensor) {
  OPENINFER_REQUIRE_GPU();
  if (!TensorMapsSupported()) {
    GTEST_SKIP() << "tensor maps unsupported on this host";
  }

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  // 64 x 32 bf16 tensor with 64 x 8 boxes, unswizzled: the wgmma-less
  // encoding every consumer can read back.
  const absl::StatusOr<DevBox<base::BFloat16>> box =
      stream->Calloc<base::BFloat16>(64 * 32);
  ASSERT_TRUE(box.ok()) << box.status();
  ASSERT_TRUE(stream->Sync().ok());

  const std::size_t shape[2] = {64, 32};
  const std::size_t tile[2] = {64, 8};
  const absl::StatusOr<TensorMap<base::BFloat16>> map =
      TensorMap<base::BFloat16>::Tiled(
          box->device_ptr(), std::span<const std::size_t>(shape, 2),
          std::span<const std::size_t>(tile, 2), TensorMapSwizzle::kNone);
  ASSERT_TRUE(map.ok()) << map.status();
  EXPECT_NE(map->kernel_param(), nullptr);
}

TEST(TensorMapTest, TiledEncodesSwizzledMaps) {
  OPENINFER_REQUIRE_GPU();
  if (!TensorMapsSupported()) {
    GTEST_SKIP() << "tensor maps unsupported on this host";
  }

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  // A 128-byte swizzle needs a 128-byte box row: 64 fp32 elements.
  const absl::StatusOr<DevBox<float>> box = stream->Calloc<float>(64 * 8);
  ASSERT_TRUE(box.ok()) << box.status();
  ASSERT_TRUE(stream->Sync().ok());

  const std::size_t shape[2] = {64, 8};
  const std::size_t tile[2] = {64, 8};
  for (TensorMapSwizzle swizzle :
       {TensorMapSwizzle::kSwizzle128B, TensorMapSwizzle::kSwizzle64B,
        TensorMapSwizzle::kSwizzle32B}) {
    const absl::StatusOr<TensorMap<float>> map = TensorMap<float>::Tiled(
        box->device_ptr(), std::span<const std::size_t>(shape, 2),
        std::span<const std::size_t>(tile, 2), swizzle);
    ASSERT_TRUE(map.ok()) << static_cast<int>(swizzle) << ": " << map.status();
  }
}

TEST(TensorMapTest, TiledRejectsRankZero) {
  // Rank zero fails the rank contract before the driver is involved.
  ASSERT_DEATH(
      (void)TensorMap<float>::Tiled(0, {}, {}, TensorMapSwizzle::kNone),
      "tensor_shape\\.size\\(\\) > 0");
}

TEST(TensorMapTest, TiledStridedEncodesExplicitStrides) {
  OPENINFER_REQUIRE_GPU();
  if (!TensorMapsSupported()) {
    GTEST_SKIP() << "tensor maps unsupported on this host";
  }

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  // A padded row stride: 64 rows of 32 elements with a stride of 40.
  const absl::StatusOr<DevBox<float>> box = stream->Calloc<float>(64 * 40);
  ASSERT_TRUE(box.ok()) << box.status();
  ASSERT_TRUE(stream->Sync().ok());

  const std::size_t shape[2] = {64, 32};
  const std::size_t stride[2] = {40, 1};
  const std::size_t tile[2] = {8, 32};
  const absl::StatusOr<TensorMap<float>> map = TensorMap<float>::TiledStrided(
      box->device_ptr(), std::span<const std::size_t>(shape, 2),
      std::span<const std::size_t>(stride, 2),
      std::span<const std::size_t>(tile, 2), TensorMapSwizzle::kNone);
  ASSERT_TRUE(map.ok()) << map.status();
}

TEST(TensorMapTest, DriverRejectsInvalidStrides) {
  OPENINFER_REQUIRE_GPU();
  if (!TensorMapsSupported()) {
    GTEST_SKIP() << "tensor maps unsupported on this host";
  }

  // Byte strides must be multiples of 16; three fp32 columns give 12.
  const std::size_t shape[2] = {4, 8};
  const std::size_t stride[2] = {3, 1};
  const std::size_t tile[2] = {2, 8};
  const absl::StatusOr<TensorMap<float>> map = TensorMap<float>::TiledStrided(
      0, std::span<const std::size_t>(shape, 2),
      std::span<const std::size_t>(stride, 2),
      std::span<const std::size_t>(tile, 2), TensorMapSwizzle::kNone);
  ASSERT_FALSE(map.ok());
  EXPECT_EQ(map.status().code(), absl::StatusCode::kInternal);
  EXPECT_NE(map.status().message().find("cuTensorMapEncodeTiled"),
            std::string::npos);
}

}  // namespace
}  // namespace openinfer::cuda
