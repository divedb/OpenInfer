#include "openinfer/cuda/multicast.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "openinfer/cuda/device.h"
#include "openinfer/cuda/kernel_call.h"
#include "openinfer/cuda/memory.h"
#include "openinfer/cuda/module.h"
#include "openinfer/cuda/program.h"
#include "openinfer/cuda/stream.h"
#include "test_support.h"

namespace openinfer::cuda {
namespace {

std::vector<Device> FirstDevices(int count) {
  std::vector<Device> devices;
  devices.reserve(static_cast<std::size_t>(count));
  for (int ordinal = 0; ordinal < count; ++ordinal) {
    absl::StatusOr<Device> device = Device::Get(ordinal);
    CHECK(device.ok()) << device.status();
    devices.push_back(std::move(*device));
  }
  return devices;
}

TEST(MulticastTest, NewRejectsAnEmptyTeam) {
  const absl::StatusOr<std::optional<MulticastArena>> arena =
      MulticastArena::New({}, 4096);
  ASSERT_TRUE(arena.ok()) << arena.status();
  EXPECT_FALSE(arena->has_value());
}

TEST(MulticastTest, NewRejectsASingleDeviceTeam) {
  OPENINFER_REQUIRE_GPU();

  const std::vector<Device> devices = FirstDevices(1);
  const absl::StatusOr<std::optional<MulticastArena>> arena =
      MulticastArena::New(devices, 4096);
  ASSERT_TRUE(arena.ok()) << arena.status();
  EXPECT_FALSE(arena->has_value());
}

TEST(MulticastTest, NewReportsAvailabilityForTwoDevices) {
  OPENINFER_REQUIRE_GPUS(2);

  const std::vector<Device> devices = FirstDevices(2);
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
  const auto locals = (*arena)->local_ptrs();
  ASSERT_EQ(locals.size(), 2);
  EXPECT_NE(locals[0], 0);
  EXPECT_NE(locals[1], 0);
}

constexpr char kNvlsKernels[] =
    "__global__ void write_local(float *out, float v, unsigned long n) {\n"
    "  unsigned long i = (unsigned long)blockIdx.x * blockDim.x + "
    "threadIdx.x;\n"
    "  if (i < n) out[i] = v;\n"
    "}\n"
    "__global__ void mc_read_reduce(float *out, const float *mc_in,\n"
    "                               unsigned long nvec) {\n"
    "  unsigned long i = (unsigned long)blockIdx.x * blockDim.x + "
    "threadIdx.x;\n"
    "  if (i < nvec) {\n"
    "    float4 v;\n"
    "    asm volatile(\"multimem.ld_reduce.relaxed.sys.global.add.v4.f32 "
    "{%0,%1,%2,%3}, [%4];\"\n"
    "                 : \"=f\"(v.x), \"=f\"(v.y), \"=f\"(v.z), \"=f\"(v.w)\n"
    "                 : \"l\"(mc_in + i * 4));\n"
    "    out[i * 4] = v.x; out[i * 4 + 1] = v.y;\n"
    "    out[i * 4 + 2] = v.z; out[i * 4 + 3] = v.w;\n"
    "  }\n"
    "}\n"
    "__global__ void mc_store(float *mc_out, const float *in,\n"
    "                         unsigned long nvec) {\n"
    "  unsigned long i = (unsigned long)blockIdx.x * blockDim.x + "
    "threadIdx.x;\n"
    "  if (i < nvec) {\n"
    "    const float4 *v = reinterpret_cast<const float4 *>(in + i * 4);\n"
    "    asm volatile(\"multimem.st.weak.v4.f32 [%4], {%0, %1, %2, %3};\"\n"
    "                 :: \"f\"(v->x), \"f\"(v->y), \"f\"(v->z), \"f\"(v->w),\n"
    "                    \"l\"(mc_out + i * 4));\n"
    "  }\n"
    "}\n";

std::size_t CountNotEqual(const std::vector<float>& values, float expected) {
  std::size_t mismatches = 0;
  for (const float value : values) {
    mismatches += value != expected ? 1 : 0;
  }
  return mismatches;
}

TEST(MulticastTest, LdReduceSumsReplicasAndMultimemStoreFansOut) {
  OPENINFER_REQUIRE_GPUS(2);
  if (testing::DeviceNvrtcArch(0) != NvrtcArch::kSm90a ||
      testing::DeviceNvrtcArch(1) != NvrtcArch::kSm90a) {
    GTEST_SKIP() << "multimem instructions are exercised on SM90a";
  }

  const std::vector<Device> devices = FirstDevices(2);
  std::uint64_t count = std::uint64_t{1} << 20;
  absl::StatusOr<std::optional<MulticastArena>> arena =
      MulticastArena::New(devices, count * sizeof(float));
  ASSERT_TRUE(arena.ok()) << arena.status();
  if (!arena->has_value()) {
    GTEST_SKIP() << "multicast unsupported on this host";
  }
  const MulticastArena& team = **arena;

  const std::vector<std::pair<std::string, std::string>> lowered = {
      {"write_local", "write_local"},
      {"mc_read_reduce", "mc_read_reduce"},
      {"mc_store", "mc_store"}};
  const absl::StatusOr<Program> program =
      CompileProgram(kNvlsKernels, {}, NvrtcArch::kSm90a, lowered);
  ASSERT_TRUE(program.ok()) << program.status();
  std::vector<Module> modules;
  std::vector<Stream> streams;
  for (const Device& device : devices) {
    absl::StatusOr<Module> module = device.LoadProgram(*program);
    ASSERT_TRUE(module.ok()) << module.status();
    modules.push_back(std::move(*module));
    absl::StatusOr<Stream> stream = device.NewStream();
    ASSERT_TRUE(stream.ok()) << stream.status();
    streams.push_back(std::move(*stream));
  }
  const std::size_t blocks = (count + 255) / 256;

  // Rank r writes r + 1 into its local replica.
  for (std::size_t rank = 0; rank < 2; ++rank) {
    CUdeviceptr local = team.local_ptrs()[rank];
    float value = static_cast<float>(rank + 1);
    ASSERT_TRUE(Gpu(modules[rank], "write_local", local, value, count)
                    .GridX(blocks)
                    .BlockX(256)
                    .CallIn(streams[rank])
                    .ok());
  }
  for (const Stream& stream : streams) {
    ASSERT_TRUE(stream.Sync().ok());
  }

  // ld_reduce through the multicast address sums the replicas: 1 + 2.
  CUdeviceptr mc_ptr = team.mc_ptr();
  std::uint64_t vectors = count / 4;
  const std::size_t vector_blocks = (vectors + 255) / 256;
  absl::StatusOr<DevBox<float>> sums = streams[0].Calloc<float>(count);
  ASSERT_TRUE(sums.ok()) << sums.status();
  ASSERT_TRUE(Gpu(modules[0], "mc_read_reduce", *sums, mc_ptr, vectors)
                  .GridX(vector_blocks)
                  .BlockX(256)
                  .CallIn(streams[0])
                  .ok());
  std::vector<float> read(count, 0.0F);
  ASSERT_TRUE(streams[0].Memread<float>(sums->device_ptr(), read).ok());
  ASSERT_TRUE(streams[0].Sync().ok());
  EXPECT_EQ(CountNotEqual(read, 3.0F), 0) << "first value " << read[0];

  // multimem.st from device 0 lands in both replicas; device 1's
  // ld_reduce then reads 0.5 + 0.5.
  const std::vector<float> halves(count, 0.5F);
  absl::StatusOr<DevBox<float>> input =
      streams[0].AllocFromSlice<float>(halves);
  ASSERT_TRUE(input.ok()) << input.status();
  ASSERT_TRUE(Gpu(modules[0], "mc_store", mc_ptr, *input, vectors)
                  .GridX(vector_blocks)
                  .BlockX(256)
                  .CallIn(streams[0])
                  .ok());
  ASSERT_TRUE(streams[0].Sync().ok());
  absl::StatusOr<DevBox<float>> stored = streams[1].Calloc<float>(count);
  ASSERT_TRUE(stored.ok()) << stored.status();
  ASSERT_TRUE(Gpu(modules[1], "mc_read_reduce", *stored, mc_ptr, vectors)
                  .GridX(vector_blocks)
                  .BlockX(256)
                  .CallIn(streams[1])
                  .ok());
  ASSERT_TRUE(streams[1].Memread<float>(stored->device_ptr(), read).ok());
  ASSERT_TRUE(streams[1].Sync().ok());
  EXPECT_EQ(CountNotEqual(read, 1.0F), 0) << "first value " << read[0];
}

}  // namespace
}  // namespace openinfer::cuda
