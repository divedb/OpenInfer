#include "openinfer/cuda/memory.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "openinfer/cuda/device.h"
#include "openinfer/cuda/host_alloc.h"
#include "openinfer/cuda/internal/size.h"
#include "openinfer/cuda/mappable.h"
#include "openinfer/cuda/stream.h"
#include "test_support.h"

namespace openinfer::cuda {
namespace {

constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();
constexpr std::size_t kOverflow = kMaxSize / sizeof(std::uint32_t) + 2;

TEST(MemoryTest, RejectsOverflowBeforeAllocation) {
  EXPECT_TRUE(absl::IsInvalidArgument(
      PageLockedBuffer<std::uint32_t>::Alloc(kOverflow).status()));
  EXPECT_TRUE(absl::IsInvalidArgument(
      ManagedBuffer<std::uint32_t>::Alloc(kOverflow).status()));
  EXPECT_TRUE(absl::IsInvalidArgument(
      MappedBox<std::uint32_t>::Alloc(0, kOverflow).status()));
  EXPECT_TRUE(
      absl::IsInvalidArgument(internal::RoundUpTo(kMaxSize, 4096).status()));
  EXPECT_TRUE(absl::IsInvalidArgument(internal::RoundUpTo(1, 0).status()));
  EXPECT_EQ(internal::RoundUpTo(kMaxSize, 1).value(), kMaxSize);
  EXPECT_EQ(internal::RoundUpTo(4097, 4096).value(), 8192);
}

TEST(MemoryTest, EmptyHostBuffersNeedNoContext) {
  const auto pinned = PageLockedBuffer<int>::Zeroed(0);
  ASSERT_TRUE(pinned.ok()) << pinned.status();
  EXPECT_TRUE(pinned->data().empty());
  const auto managed = ManagedBuffer<int>::Alloc(0);
  ASSERT_TRUE(managed.ok()) << managed.status();
  EXPECT_TRUE(managed->data().empty());
}

TEST(MemoryTest, StreamRejectsOverflowAndOutOfBoundsFills) {
  OPENINFER_REQUIRE_GPU();
  const auto device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const auto stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();
  EXPECT_TRUE(absl::IsInvalidArgument(
      stream->Calloc<std::uint32_t>(kOverflow).status()));
  EXPECT_TRUE(absl::IsInvalidArgument(
      stream->CallocDevice<std::uint32_t>(kOverflow).status()));
  EXPECT_TRUE(absl::IsInvalidArgument(
      stream->CallocMapped<std::uint32_t>(kOverflow).status()));
  auto box = stream->Calloc<std::uint32_t>(2);
  ASSERT_TRUE(box.ok()) << box.status();
  EXPECT_TRUE(
      absl::IsInvalidArgument(stream->Memset(*box, 1, kMaxSize, 1).status()));
  EXPECT_TRUE(
      absl::IsInvalidArgument(stream->Memset(*box, kMaxSize, 1, 1).status()));
  EXPECT_EQ(stream->Memset(*box, 2, 0, 1).value(), 0);
}

TEST(MemoryTest, PoolAllocationKeepsStreamAliveAndRestoresCurrentContext) {
  OPENINFER_REQUIRE_GPU();
  const auto device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  std::optional<DevBox<int>> allocation;
  CUstream raw = nullptr;
  {
    const auto stream = device->NewStream();
    ASSERT_TRUE(stream.ok()) << stream.status();
    raw = stream->handle();
    auto box = stream->Calloc<int>(16);
    ASSERT_TRUE(box.ok()) << box.status();
    allocation.emplace(*std::move(box));
  }
  unsigned int flags = 0;
  ASSERT_EQ(cuStreamGetFlags(raw, &flags), CUDA_SUCCESS);
  ASSERT_EQ(cuMemsetD8Async(allocation->device_ptr(), 1, sizeof(int), raw),
            CUDA_SUCCESS);
  ASSERT_EQ(cuCtxSetCurrent(nullptr), CUDA_SUCCESS);
  allocation.reset();
  CUcontext current = nullptr;
  ASSERT_EQ(cuCtxGetCurrent(&current), CUDA_SUCCESS);
  EXPECT_EQ(current, nullptr);
  EXPECT_TRUE(device->Sync().ok());
}

TEST(MemoryTest, DroppingABoxRightAfterAsyncWorkIsSafe) {
  OPENINFER_REQUIRE_GPU();

  // The free is queued behind the box's pending fill on its allocating
  // stream; freeing on an unrelated stream would let the pool reuse the
  // memory under the running memset. A large box keeps the fill in flight.
  // Keep the primary context and pool alive across iterations so a later
  // allocation can reuse a freed block. Releasing the context each time
  // also races driver-internal file descriptor teardown on WSL under TSan.
  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  for (int iteration = 0; iteration < 20; ++iteration) {
    const absl::StatusOr<Stream> stream = device->NewStream();
    ASSERT_TRUE(stream.ok()) << stream.status();
    {
      const absl::StatusOr<DevBox<std::uint8_t>> box =
          stream->Calloc<std::uint8_t>(std::size_t{256} << 20);
      ASSERT_TRUE(box.ok()) << box.status();
    }
    ASSERT_TRUE(stream->Sync().ok()) << "iteration " << iteration;
    ASSERT_TRUE(device->Sync().ok()) << "iteration " << iteration;
  }
}

TEST(MemoryTest, AllocFromSliceRoundTrips) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  const std::vector<std::uint32_t> input = {10, 20, 30, 40};
  const absl::StatusOr<DevBox<std::uint32_t>> box =
      stream->AllocFromSlice<std::uint32_t>(input);
  ASSERT_TRUE(box.ok()) << box.status();
  ASSERT_TRUE(stream->Sync().ok());
  EXPECT_EQ(box->len(), input.size());

  const absl::StatusOr<std::vector<std::uint8_t>> bytes =
      box->ToHostBytes(*stream);
  ASSERT_TRUE(bytes.ok()) << bytes.status();
  ASSERT_EQ(bytes->size(), input.size() * sizeof(std::uint32_t));
  std::vector<std::uint32_t> output(input.size());
  std::memcpy(output.data(), bytes->data(), bytes->size());
  EXPECT_EQ(output, input);
}

TEST(MemoryTest, CallocZeroes) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  const absl::StatusOr<DevBox<float>> box = stream->Calloc<float>(32);
  ASSERT_TRUE(box.ok()) << box.status();
  ASSERT_TRUE(stream->Sync().ok());

  std::vector<float> output(32, 1.0F);
  ASSERT_TRUE(stream->Memread<float>(box->device_ptr(), output).ok());
  ASSERT_TRUE(stream->Sync().ok());
  for (float value : output) {
    EXPECT_EQ(value, 0.0F);
  }
}

TEST(MemoryTest, CallocDeviceUsesPlainAllocation) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  const absl::StatusOr<DevBox<std::uint64_t>> box =
      stream->CallocDevice<std::uint64_t>(8);
  ASSERT_TRUE(box.ok()) << box.status();
  ASSERT_TRUE(stream->Sync().ok());

  std::vector<std::uint64_t> output(8, 1);
  ASSERT_TRUE(stream->Memread<std::uint64_t>(box->device_ptr(), output).ok());
  ASSERT_TRUE(stream->Sync().ok());
  for (std::uint64_t value : output) {
    EXPECT_EQ(value, 0);
  }
}

TEST(MemoryTest, WriteClipsToBoxLength) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  const absl::StatusOr<DevBox<std::uint32_t>> box =
      stream->Calloc<std::uint32_t>(4);
  ASSERT_TRUE(box.ok()) << box.status();

  const std::vector<std::uint32_t> input = {1, 2, 3, 4, 5, 6};
  const absl::StatusOr<std::size_t> written =
      stream->Write<std::uint32_t>(*box, input);
  ASSERT_TRUE(written.ok()) << written.status();
  EXPECT_EQ(*written, 4);
  ASSERT_TRUE(stream->Sync().ok());

  const std::vector<std::uint32_t> tail = {7, 8};
  const absl::StatusOr<std::size_t> offset_written =
      stream->Write<std::uint32_t>(*box, tail, 2);
  ASSERT_TRUE(offset_written.ok()) << offset_written.status();
  EXPECT_EQ(*offset_written, 2);
  ASSERT_TRUE(stream->Sync().ok());

  std::vector<std::uint32_t> output(4, 0);
  ASSERT_TRUE(stream->Memread<std::uint32_t>(box->device_ptr(), output).ok());
  ASSERT_TRUE(stream->Sync().ok());
  EXPECT_EQ(output, (std::vector<std::uint32_t>{1, 2, 7, 8}));
}

TEST(MemoryTest, MemsetFillsARange) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  absl::StatusOr<DevBox<std::uint32_t>> box = stream->Calloc<std::uint32_t>(8);
  ASSERT_TRUE(box.ok()) << box.status();

  const absl::StatusOr<std::size_t> filled =
      stream->Memset<std::uint32_t>(*box, 2, 4, 0xFF);
  ASSERT_TRUE(filled.ok()) << filled.status();
  EXPECT_EQ(*filled, 4);
  ASSERT_TRUE(stream->Sync().ok());

  std::vector<std::uint32_t> output(8, 0);
  ASSERT_TRUE(stream->Memread<std::uint32_t>(box->device_ptr(), output).ok());
  ASSERT_TRUE(stream->Sync().ok());
  EXPECT_EQ(output,
            (std::vector<std::uint32_t>{0, 0, 0xFFFFFFFFU, 0xFFFFFFFFU,
                                        0xFFFFFFFFU, 0xFFFFFFFFU, 0, 0}));
}

TEST(MemoryTest, SliceReadsARange) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  const std::vector<std::uint32_t> input = {0, 1, 2, 3, 4, 5};
  const absl::StatusOr<DevBox<std::uint32_t>> box =
      stream->AllocFromSlice<std::uint32_t>(input);
  ASSERT_TRUE(box.ok()) << box.status();
  ASSERT_TRUE(stream->Sync().ok());

  const DevSlice<std::uint32_t> slice = box->Slice(2, 5);
  EXPECT_EQ(slice.len(), 3);
  std::vector<std::uint32_t> output(3, 0);
  ASSERT_TRUE(stream->Memread<std::uint32_t>(slice.device_ptr(), output).ok());
  ASSERT_TRUE(stream->Sync().ok());
  EXPECT_EQ(output, (std::vector<std::uint32_t>{2, 3, 4}));
}

TEST(MemoryTest, MemcpyCopiesBetweenBoxes) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  const std::vector<std::uint32_t> input = {9, 8, 7};
  const absl::StatusOr<DevBox<std::uint32_t>> src =
      stream->AllocFromSlice<std::uint32_t>(input);
  ASSERT_TRUE(src.ok()) << src.status();
  const absl::StatusOr<DevBox<std::uint32_t>> dst =
      stream->Calloc<std::uint32_t>(3);
  ASSERT_TRUE(dst.ok()) << dst.status();

  ASSERT_TRUE(stream->Memcpy<std::uint32_t>(*src, *dst, std::nullopt).ok());
  ASSERT_TRUE(stream->Sync().ok());

  std::vector<std::uint32_t> output(3, 0);
  ASSERT_TRUE(stream->Memread<std::uint32_t>(dst->device_ptr(), output).ok());
  ASSERT_TRUE(stream->Sync().ok());
  EXPECT_EQ(output, input);
}

TEST(MemoryTest, ToPageLockedReturnsAStableBuffer) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  const std::vector<std::uint32_t> input = {11, 22, 33};
  const absl::StatusOr<DevBox<std::uint32_t>> box =
      stream->AllocFromSlice<std::uint32_t>(input);
  ASSERT_TRUE(box.ok()) << box.status();
  ASSERT_TRUE(stream->Sync().ok());

  const absl::StatusOr<PageLockedBuffer<std::uint32_t>> staging =
      box->ToPageLocked(*stream);
  ASSERT_TRUE(staging.ok()) << staging.status();
  EXPECT_EQ(staging->len(), input.size());
  EXPECT_EQ(std::vector<std::uint32_t>(staging->data().begin(),
                                       staging->data().end()),
            input);
}

TEST(MemoryTest, PageLockedZeroedAllocatesZeroes) {
  OPENINFER_REQUIRE_GPU();

  // Page-locked allocation needs a current context on the thread.
  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  ASSERT_TRUE(device->SetCurrent().ok());

  const absl::StatusOr<PageLockedBuffer<std::uint64_t>> buffer =
      PageLockedBuffer<std::uint64_t>::Zeroed(8);
  ASSERT_TRUE(buffer.ok()) << buffer.status();
  for (std::uint64_t value : buffer->data()) {
    EXPECT_EQ(value, 0);
  }
}

TEST(MemoryTest, PageLockGuardLocksAndUnlocksHostMemory) {
  OPENINFER_REQUIRE_GPU();

  // Registration needs a current context on the thread.
  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  ASSERT_TRUE(device->SetCurrent().ok());

  const std::vector<std::uint32_t> data = {1, 2, 3, 4};
  {
    const absl::StatusOr<PageLockGuard<std::uint32_t>> guard =
        PageLockGuard<std::uint32_t>::Lock(std::span<std::uint32_t>(
            const_cast<std::uint32_t*>(data.data()), data.size()));
    ASSERT_TRUE(guard.ok()) << guard.status();
    // A second registration of the same range must fail instead of
    // corrupting the first.
    const absl::StatusOr<PageLockGuard<std::uint32_t>> second =
        PageLockGuard<std::uint32_t>::Lock(std::span<std::uint32_t>(
            const_cast<std::uint32_t*>(data.data()), data.size()));
    ASSERT_FALSE(second.ok());
  }
  // After the release the range can be registered again.
  const absl::StatusOr<PageLockGuard<std::uint32_t>> again =
      PageLockGuard<std::uint32_t>::Lock(std::span<std::uint32_t>(
          const_cast<std::uint32_t*>(data.data()), data.size()));
  ASSERT_TRUE(again.ok()) << again.status();
}

TEST(MemoryTest, ManagedBufferAllocatesAndReadsOnHost) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  ASSERT_TRUE(device->SetCurrent().ok());

  absl::StatusOr<ManagedBuffer<std::uint32_t>> buffer =
      ManagedBuffer<std::uint32_t>::Alloc(4);
  ASSERT_TRUE(buffer.ok()) << buffer.status();
  for (std::uint32_t& value : buffer->data()) {
    value = 0;
  }
  buffer->data()[0] = 42;
  EXPECT_EQ(buffer->data()[0], 42);
}

}  // namespace
}  // namespace openinfer::cuda
