#include "openinfer/cuda/multicast.h"

#include <gtest/gtest.h>

#include <optional>
#include <vector>

#include "openinfer/cuda/device.h"
#include "test_support.h"

namespace openinfer::cuda {
namespace {

TEST(MulticastTest, NewReportsAvailability) {
  OPENINFER_REQUIRE_GPU();

  absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();

  std::vector<Device> devices;
  devices.reserve(1);
  devices.push_back(std::move(*device));
  const absl::StatusOr<std::optional<MulticastArena>> arena =
      MulticastArena::New(devices, 4096);
  ASSERT_TRUE(arena.ok()) << arena.status();

  if (!arena->has_value()) {
    // Consumer GPUs (and anything without NVLS fabric) report no
    // multicast support; the arena factory returns nullopt and the
    // caller falls back to unicast peer writes.
    GTEST_SKIP() << "multicast unsupported on this host";
  }

  EXPECT_NE((*arena)->mc_ptr(), 0);
  ASSERT_EQ((*arena)->local_ptrs().size(), 1);
  EXPECT_NE((*arena)->local_ptrs()[0], 0);
}

TEST(MulticastTest, NewRejectsAnEmptyTeam) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<std::optional<MulticastArena>> arena =
      MulticastArena::New({}, 4096);
  ASSERT_TRUE(arena.ok()) << arena.status();
  EXPECT_FALSE(arena->has_value());
}

}  // namespace
}  // namespace openinfer::cuda
