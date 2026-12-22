#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "openinfer/cuda/device.h"
#include "openinfer/cuda/event.h"
#include "openinfer/cuda/graph.h"
#include "openinfer/cuda/kernel_call.h"
#include "openinfer/cuda/mappable.h"
#include "openinfer/cuda/memory.h"
#include "openinfer/cuda/module.h"
#include "openinfer/cuda/program.h"
#include "openinfer/cuda/stream.h"
#include "test_support.h"

namespace openinfer::cuda {
namespace {

constexpr char kKernels[] =
    "extern \"C\" __global__ void add(unsigned *dst, unsigned const *a,\n"
    "                                 unsigned const *b) {\n"
    "  dst[threadIdx.x] = a[threadIdx.x] + b[threadIdx.x];\n"
    "}\n"
    "extern \"C\" __global__ void fill(unsigned *dst, unsigned base) {\n"
    "  dst[threadIdx.x] = base + threadIdx.x;\n"
    "}\n";

class MultiGpuTest : public ::testing::Test {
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
    for (std::size_t index = 0; index < 2; ++index) {
      const int ordinal = static_cast<int>(index);
      absl::StatusOr<Stream> stream = devices_[index].NewStream();
      ASSERT_TRUE(stream.ok()) << stream.status();
      streams_.push_back(std::move(*stream));
      const absl::StatusOr<Program> program =
          CompileProgram(kKernels, {}, testing::DeviceNvrtcArch(ordinal), {});
      ASSERT_TRUE(program.ok()) << program.status();
      absl::StatusOr<Module> module = devices_[index].LoadProgram(*program);
      ASSERT_TRUE(module.ok()) << module.status();
      modules_.push_back(std::move(*module));
    }
  }

  // Peer access may already be enabled by an earlier test in this process.
  bool EnablePeer(std::size_t from, std::size_t to) {
    const absl::StatusOr<bool> can_access =
        devices_[from].CanAccessPeer(devices_[to]);
    if (!can_access.ok() || !*can_access) {
      return false;
    }
    (void)devices_[from].EnablePeerAccess(devices_[to]);
    return true;
  }

  std::vector<std::uint32_t> Download(std::size_t ordinal, CUdeviceptr ptr,
                                      std::size_t count) {
    std::vector<std::uint32_t> values(count, 0);
    EXPECT_TRUE(streams_[ordinal].Memread<std::uint32_t>(ptr, values).ok());
    EXPECT_TRUE(streams_[ordinal].Sync().ok());
    return values;
  }

  std::vector<Device> devices_;
  std::vector<Stream> streams_;
  std::vector<Module> modules_;
};

TEST_F(MultiGpuTest, StreamHelpersBindTheirOwnContext) {
  // Interleave work on both devices without ever setting a context: each
  // helper binds its stream's context first.
  const std::vector<std::uint32_t> first = {1, 2, 3};
  const std::vector<std::uint32_t> second = {4, 5, 6};
  absl::StatusOr<DevBox<std::uint32_t>> box0 =
      streams_[0].AllocFromSlice<std::uint32_t>(first);
  ASSERT_TRUE(box0.ok()) << box0.status();
  absl::StatusOr<DevBox<std::uint32_t>> box1 =
      streams_[1].AllocFromSlice<std::uint32_t>(second);
  ASSERT_TRUE(box1.ok()) << box1.status();
  absl::StatusOr<DevBox<std::uint32_t>> zeros0 =
      streams_[0].Calloc<std::uint32_t>(3);
  ASSERT_TRUE(zeros0.ok()) << zeros0.status();
  ASSERT_TRUE(streams_[1].Write<std::uint32_t>(*box1, first).ok());
  ASSERT_TRUE(
      streams_[0].Memcpy<std::uint32_t>(*box0, *zeros0, std::nullopt).ok());

  EXPECT_EQ(Download(1, box1->device_ptr(), 3), first);
  EXPECT_EQ(Download(0, zeros0->device_ptr(), 3), first);
}

TEST_F(MultiGpuTest, KernelReadsPeerMemory) {
  if (!EnablePeer(0, 1)) {
    GTEST_SKIP() << "device 0 cannot access device 1";
  }
  absl::StatusOr<DevBox<std::uint32_t>> left =
      streams_[0].AllocFromSlice<std::uint32_t>(
          std::vector<std::uint32_t>{1, 2, 3, 4});
  ASSERT_TRUE(left.ok()) << left.status();
  absl::StatusOr<DevBox<std::uint32_t>> sum =
      streams_[0].Calloc<std::uint32_t>(4);
  ASSERT_TRUE(sum.ok()) << sum.status();
  // Peer kernels read sync-backed allocations: pool memory is not
  // peer-mapped by default.
  absl::StatusOr<DevBox<std::uint32_t>> right =
      streams_[1].CallocDevice<std::uint32_t>(4);
  ASSERT_TRUE(right.ok()) << right.status();
  ASSERT_TRUE(streams_[1]
                  .Write<std::uint32_t>(
                      *right, std::vector<std::uint32_t>{10, 20, 30, 40})
                  .ok());
  ASSERT_TRUE(streams_[1].Sync().ok());

  ASSERT_TRUE(Gpu(modules_[0], "add", *sum, *left, *right)
                  .BlockX(4)
                  .CallIn(streams_[0])
                  .ok());
  EXPECT_EQ(Download(0, sum->device_ptr(), 4),
            (std::vector<std::uint32_t>{11, 22, 33, 44}));
}

TEST_F(MultiGpuTest, MappedBoxGrantsAccessToAPeer) {
  absl::StatusOr<MappedBox<std::uint32_t>> box =
      MappedBox<std::uint32_t>::Alloc(1, 64);
  ASSERT_TRUE(box.ok()) << box.status();
  ASSERT_TRUE(box->SetAccessForDevice(devices_[0], Access::kReadWrite).ok());

  std::uint32_t base = 100;
  ASSERT_TRUE(
      Gpu(modules_[0], "fill", *box, base).BlockX(64).CallIn(streams_[0]).ok());
  ASSERT_TRUE(streams_[0].Sync().ok());

  const std::vector<std::uint32_t> values = Download(1, box->device_ptr(), 64);
  for (std::uint32_t i = 0; i < 64; ++i) {
    EXPECT_EQ(values[i], base + i);
  }
}

TEST_F(MultiGpuTest, OneCaptureForksAndJoinsAcrossDevices) {
  absl::StatusOr<DevBox<std::uint32_t>> out0 =
      streams_[0].Calloc<std::uint32_t>(32);
  ASSERT_TRUE(out0.ok()) << out0.status();
  absl::StatusOr<DevBox<std::uint32_t>> out1 =
      streams_[1].Calloc<std::uint32_t>(32);
  ASSERT_TRUE(out1.ok()) << out1.status();
  const absl::StatusOr<Event> fork = devices_[0].NewEvent();
  ASSERT_TRUE(fork.ok()) << fork.status();
  const absl::StatusOr<Event> join = devices_[1].NewEvent();
  ASSERT_TRUE(join.ok()) << join.status();
  ASSERT_TRUE(streams_[0].Sync().ok());
  ASSERT_TRUE(streams_[1].Sync().ok());

  std::uint32_t base0 = 1000;
  std::uint32_t base1 = 2000;
  ASSERT_TRUE(streams_[0].BeginCapture().ok());
  ASSERT_TRUE(streams_[0].RecordEvent(*fork).ok());
  ASSERT_TRUE(streams_[1].WaitEvent(*fork).ok());
  ASSERT_TRUE(Gpu(modules_[0], "fill", *out0, base0)
                  .BlockX(32)
                  .CallIn(streams_[0])
                  .ok());
  ASSERT_TRUE(Gpu(modules_[1], "fill", *out1, base1)
                  .BlockX(32)
                  .CallIn(streams_[1])
                  .ok());
  ASSERT_TRUE(streams_[1].RecordEvent(*join).ok());
  ASSERT_TRUE(streams_[0].WaitEvent(*join).ok());
  const absl::StatusOr<CapturedGraph> graph = streams_[0].EndCapture();
  ASSERT_TRUE(graph.ok()) << graph.status();
  const absl::StatusOr<ExecutableGraph> executable = graph->Instantiate();
  ASSERT_TRUE(executable.ok()) << executable.status();

  for (int replay = 0; replay < 3; ++replay) {
    ASSERT_TRUE(executable->Launch(streams_[0]).ok());
  }
  ASSERT_TRUE(streams_[0].Sync().ok());

  const std::vector<std::uint32_t> values0 =
      Download(0, out0->device_ptr(), 32);
  const std::vector<std::uint32_t> values1 =
      Download(1, out1->device_ptr(), 32);
  for (std::uint32_t i = 0; i < 32; ++i) {
    EXPECT_EQ(values0[i], base0 + i);
    EXPECT_EQ(values1[i], base1 + i);
  }
}

}  // namespace
}  // namespace openinfer::cuda
