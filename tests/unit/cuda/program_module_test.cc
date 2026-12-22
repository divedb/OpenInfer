#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "openinfer/cuda/device.h"
#include "openinfer/cuda/host_alloc.h"
#include "openinfer/cuda/kernel_call.h"
#include "openinfer/cuda/memory.h"
#include "openinfer/cuda/module.h"
#include "openinfer/cuda/program.h"
#include "openinfer/cuda/stream.h"
#include "test_support.h"

namespace openinfer::cuda {
namespace {

constexpr char kInclude[] =
    "typedef float f32;\n"
    "typedef unsigned int u32;\n";

constexpr char kVecAdd[] =
    "#include \"basic_include.h\"\n"
    "\n"
    "extern \"C\" __global__ void vec_add(f32 *c, f32 const *a, f32 const *b, "
    "int n) "
    "{\n"
    "    size_t i = blockIdx.x * blockDim.x + threadIdx.x;\n"
    "    if (i < n) c[i] = a[i] + b[i];\n"
    "}\n";

constexpr char kTemplatedVecAdd[] =
    "#include \"basic_include.h\"\n"
    "\n"
    "template<typename T>\n"
    "__global__ void vec_add(T *c, T const *a, T const *b) {\n"
    "    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;\n"
    "    c[i] = a[i] + b[i];\n"
    "}\n";

const NvrtcHeader* kHeaders() {
  static const NvrtcHeader headers[] = {{"basic_include.h", kInclude}};
  return headers;
}

constexpr std::size_t kHeaderCount = 1;

TEST(ProgramModuleTest, CompileBasicProgram) {
  const absl::StatusOr<Program> program = CompileProgram(
      kVecAdd, std::span<const NvrtcHeader>(kHeaders(), kHeaderCount),
      NvrtcArch::kSm80, {});
  ASSERT_TRUE(program.ok()) << program.status();
  EXPECT_FALSE(program->cubin().empty());
  EXPECT_TRUE(program->log().empty()) << "log: " << program->log();
}

TEST(ProgramModuleTest, BuilderChainsSetters) {
  // The builder API beyond CompileProgram: arch, includes, defines and
  // lowered symbols chained by hand.
  absl::StatusOr<ProgBuilder> builder = ProgBuilder::FromCuda(
      kVecAdd, std::span<const NvrtcHeader>(kHeaders(), kHeaderCount));
  ASSERT_TRUE(builder.ok()) << builder.status();
  const absl::StatusOr<Program> program =
      std::move(*builder)
          .Arch(NvrtcArch::kSm80)
          .Include("/nonexistent-but-harmless")
          .Define("UNIT_TEST=1")
          .Compile();
  ASSERT_TRUE(program.ok()) << program.status();
}

TEST(ProgramModuleTest, CompileFailureCarriesTheBuildLog) {
  const absl::StatusOr<Program> program =
      CompileProgram("this is not CUDA", {}, NvrtcArch::kSm80, {});
  ASSERT_FALSE(program.ok());
  EXPECT_EQ(program.status().code(), absl::StatusCode::kInternal);
  EXPECT_NE(program.status().message().find("nvrtcCompileProgram"),
            std::string::npos);
}

TEST(ProgramModuleTest, ModuleLookupFailsForUnknownKernel) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Program> program = CompileProgram(
      kVecAdd, std::span<const NvrtcHeader>(kHeaders(), kHeaderCount),
      testing::DeviceNvrtcArch(), {});
  ASSERT_TRUE(program.ok()) << program.status();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Module> module = device->LoadProgram(*program);
  ASSERT_TRUE(module.ok()) << module.status();
  EXPECT_GE(module->function_count(), 1);

  const absl::StatusOr<const Function*> missing = module->Get("no_such");
  ASSERT_FALSE(missing.ok());
  EXPECT_EQ(missing.status().code(), absl::StatusCode::kNotFound);
  EXPECT_NE(missing.status().message().find("no_such"), std::string::npos);
}

TEST(ProgramModuleTest, LoweredSymbolsAreFiledUnderTheirAliases) {
  OPENINFER_REQUIRE_GPU();

  const std::vector<std::pair<std::string, std::string>> lowered = {
      {"vec_add<float>", "vec_add_f32"},
      {"vec_add<double>", "vec_add_f64"},
  };
  const absl::StatusOr<Program> program = CompileProgram(
      kTemplatedVecAdd, std::span<const NvrtcHeader>(kHeaders(), kHeaderCount),
      testing::DeviceNvrtcArch(), lowered);
  ASSERT_TRUE(program.ok()) << program.status();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Module> module = device->LoadProgram(*program);
  ASSERT_TRUE(module.ok()) << module.status();

  EXPECT_TRUE(module->Get("vec_add_f32").ok());
  EXPECT_TRUE(module->Get("vec_add_f64").ok());
}

TEST(ProgramModuleTest, LaunchesAVecAddKernel) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Program> program = CompileProgram(
      kVecAdd, std::span<const NvrtcHeader>(kHeaders(), kHeaderCount),
      testing::DeviceNvrtcArch(), {});
  ASSERT_TRUE(program.ok()) << program.status();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Module> module = device->LoadProgram(*program);
  ASSERT_TRUE(module.ok()) << module.status();
  const absl::StatusOr<const Function*> kernel = module->Get("vec_add");
  ASSERT_TRUE(kernel.ok()) << kernel.status();

  EXPECT_GE((**kernel).attributes().max_threads_per_block, 6);

  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  ASSERT_TRUE(device->SetCurrent().ok());
  absl::StatusOr<ManagedBuffer<float>> a = ManagedBuffer<float>::Alloc(6);
  ASSERT_TRUE(a.ok()) << a.status();
  absl::StatusOr<ManagedBuffer<float>> b = ManagedBuffer<float>::Alloc(6);
  ASSERT_TRUE(b.ok()) << b.status();
  absl::StatusOr<ManagedBuffer<float>> c = ManagedBuffer<float>::Alloc(6);
  ASSERT_TRUE(c.ok()) << c.status();
  const std::vector<float> left = {1, 2, 3, 4, 5, 6};
  const std::vector<float> right = {3, 4, 5, 6, 7, 8};
  for (std::size_t i = 0; i < a->len(); ++i) {
    a->data()[i] = left[i];
    b->data()[i] = right[i];
    c->data()[i] = 0.0F;
  }

  const int count = 6;
  const auto& input = *a;
  ASSERT_TRUE(Gpu(*module, "vec_add", *c, input, *b, count)
                  .BlockX(8)
                  .CallIn(*stream)
                  .ok());
  ASSERT_TRUE(stream->Sync().ok());

  const std::vector<float> expected = {4, 6, 8, 10, 12, 14};
  for (std::size_t i = 0; i < c->len(); ++i) {
    EXPECT_EQ(c->data()[i], expected[i]);
  }
}

TEST(ProgramModuleTest, LaunchesLoweredTemplatedKernel) {
  OPENINFER_REQUIRE_GPU();

  const std::vector<std::pair<std::string, std::string>> lowered = {
      {"vec_add<float>", "vec_add_f32"},
  };
  const absl::StatusOr<Program> program = CompileProgram(
      kTemplatedVecAdd, std::span<const NvrtcHeader>(kHeaders(), kHeaderCount),
      testing::DeviceNvrtcArch(), lowered);
  ASSERT_TRUE(program.ok()) << program.status();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Module> module = device->LoadProgram(*program);
  ASSERT_TRUE(module.ok()) << module.status();

  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  const std::vector<float> left = {1, 2, 3, 4, 5, 6};
  const std::vector<float> right = {3, 4, 5, 6, 7, 8};
  const absl::StatusOr<DevBox<float>> a = stream->AllocFromSlice<float>(left);
  ASSERT_TRUE(a.ok()) << a.status();
  const absl::StatusOr<DevBox<float>> b = stream->AllocFromSlice<float>(right);
  ASSERT_TRUE(b.ok()) << b.status();
  const absl::StatusOr<DevBox<float>> c = stream->Calloc<float>(6);
  ASSERT_TRUE(c.ok()) << c.status();
  ASSERT_TRUE(stream->Sync().ok());

  ASSERT_TRUE(
      Gpu(*module, "vec_add_f32", *c, *a, *b).BlockX(6).CallIn(*stream).ok());
  ASSERT_TRUE(stream->Sync().ok());

  const absl::StatusOr<PageLockedBuffer<float>> result =
      c->ToPageLocked(*stream);
  ASSERT_TRUE(result.ok()) << result.status();
  const std::vector<float> expected = {4, 6, 8, 10, 12, 14};
  EXPECT_EQ(std::vector<float>(result->data().begin(), result->data().end()),
            expected);
}

TEST(ProgramModuleTest, FunctionOccupancyReportsBlocks) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Program> program = CompileProgram(
      kVecAdd, std::span<const NvrtcHeader>(kHeaders(), kHeaderCount),
      testing::DeviceNvrtcArch(), {});
  ASSERT_TRUE(program.ok()) << program.status();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Module> module = device->LoadProgram(*program);
  ASSERT_TRUE(module.ok()) << module.status();
  const absl::StatusOr<const Function*> kernel = module->Get("vec_add");
  ASSERT_TRUE(kernel.ok()) << kernel.status();

  const absl::StatusOr<std::size_t> occupancy = (**kernel).Occupancy(256, 0);
  ASSERT_TRUE(occupancy.ok()) << occupancy.status();
  EXPECT_GE(*occupancy, 1);
}

TEST(ProgramModuleTest, CompileProgramAddsDefaultIncludes) {
  // The default include directories carry the toolkit's headers, so a
  // source including cuda_fp16.h compiles without explicit includes.
  const absl::StatusOr<Program> program = CompileProgram(
      "#include <cuda_fp16.h>\n"
      "extern \"C\" __global__ void noop() {}\n",
      {}, NvrtcArch::kSm80, {});
  ASSERT_TRUE(program.ok()) << program.status();
}

TEST(ProgramModuleTest, LaunchFailureReportsTheKernelName) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Program> program = CompileProgram(
      kVecAdd, std::span<const NvrtcHeader>(kHeaders(), kHeaderCount),
      testing::DeviceNvrtcArch(), {});
  ASSERT_TRUE(program.ok()) << program.status();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Module> module = device->LoadProgram(*program);
  ASSERT_TRUE(module.ok()) << module.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  // A block of 2048 threads exceeds the device's limit; the driver
  // rejects the launch with a named error.
  ASSERT_TRUE(device->SetCurrent().ok());
  absl::StatusOr<ManagedBuffer<float>> a = ManagedBuffer<float>::Alloc(6);
  ASSERT_TRUE(a.ok()) << a.status();
  absl::StatusOr<ManagedBuffer<float>> b = ManagedBuffer<float>::Alloc(6);
  ASSERT_TRUE(b.ok()) << b.status();
  absl::StatusOr<ManagedBuffer<float>> c = ManagedBuffer<float>::Alloc(6);
  ASSERT_TRUE(c.ok()) << c.status();

  const int count = 6;
  const absl::Status launch =
      Gpu(*module, "vec_add", *c, *a, *b, count).BlockX(2048).CallIn(*stream);
  ASSERT_FALSE(launch.ok());
  EXPECT_NE(launch.message().find("vec_add"), std::string::npos);
}

TEST(ProgramModuleTest, CompileOptionsMatchTheReferenceOrder) {
  // The reference builder's option list, in order: target, includes,
  // defines, then the fixed code-generation flags.
  absl::StatusOr<ProgBuilder> builder = ProgBuilder::FromCuda(
      kVecAdd, std::span<const NvrtcHeader>(kHeaders(), kHeaderCount));
  ASSERT_TRUE(builder.ok()) << builder.status();
  const std::vector<std::string> options = std::move(*builder)
                                               .Include("/inc/a:/inc/b")
                                               .Include("/inc/c")
                                               .Define("FOO=1")
                                               .Define("BAR")
                                               .CompileOptions();
  const std::vector<std::string> expected = {
      "-arch=sm_90a",         "-I=/inc/a",          "-I=/inc/b",  "-I=/inc/c",
      "--define-macro=FOO=1", "--define-macro=BAR", "-lineinfo",  "-minimal",
      "--use_fast_math",      "--split-compile=64", "--std=c++20"};
  EXPECT_EQ(options, expected);
}

TEST(ProgramModuleTest, CompileOptionsNameTheSelectedArch) {
  for (const auto& [arch, flag] :
       {std::pair{NvrtcArch::kSm80, "-arch=sm_80"},
        std::pair{NvrtcArch::kSm90a, "-arch=sm_90a"},
        std::pair{NvrtcArch::kSm100a, "-arch=sm_100a"}}) {
    absl::StatusOr<ProgBuilder> builder = ProgBuilder::FromCuda(kVecAdd, {});
    ASSERT_TRUE(builder.ok()) << builder.status();
    const std::vector<std::string> options =
        std::move(*builder).Arch(arch).CompileOptions();
    ASSERT_FALSE(options.empty());
    EXPECT_EQ(options.front(), flag);
  }
}

TEST(ProgramModuleTest, NvrtcArchForMapsSupportedCapabilities) {
  EXPECT_EQ(NvrtcArchFor(8, 0).value(), NvrtcArch::kSm80);
  EXPECT_EQ(NvrtcArchFor(8, 6).value(), NvrtcArch::kSm80);
  EXPECT_EQ(NvrtcArchFor(8, 9).value(), NvrtcArch::kSm80);
  EXPECT_EQ(NvrtcArchFor(9, 0).value(), NvrtcArch::kSm90a);
  EXPECT_EQ(NvrtcArchFor(10, 0).value(), NvrtcArch::kSm100a);
  for (const auto& [major, minor] :
       {std::pair{7, 5}, std::pair{10, 3}, std::pair{12, 0}}) {
    const absl::StatusOr<NvrtcArch> arch = NvrtcArchFor(major, minor);
    ASSERT_FALSE(arch.ok());
    EXPECT_EQ(arch.status().code(), absl::StatusCode::kUnimplemented);
  }
}

TEST(ProgramModuleTest, ClusterLaunchReportsBlockRanks) {
  OPENINFER_REQUIRE_GPU();
  if (testing::DeviceNvrtcArch() != NvrtcArch::kSm90a) {
    GTEST_SKIP() << "thread-block clusters are exercised on SM90a";
  }

  const absl::StatusOr<Program> program = CompileProgram(
      "#include <cooperative_groups.h>\n"
      "namespace cg = cooperative_groups;\n"
      "extern \"C\" __global__ void cluster_rank(unsigned *out) {\n"
      "  cg::cluster_group cluster = cg::this_cluster();\n"
      "  if (threadIdx.x == 0) {\n"
      "    out[2 * blockIdx.x] = cluster.block_rank();\n"
      "    out[2 * blockIdx.x + 1] = cluster.num_blocks();\n"
      "  }\n"
      "}\n",
      {}, NvrtcArch::kSm90a, {});
  ASSERT_TRUE(program.ok()) << program.status();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Module> module = device->LoadProgram(*program);
  ASSERT_TRUE(module.ok()) << module.status();
  const absl::StatusOr<const Function*> kernel = module->Get("cluster_rank");
  ASSERT_TRUE(kernel.ok()) << kernel.status();
  ASSERT_TRUE((**kernel).SetNonPortableClusterSize(true).ok());

  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();
  absl::StatusOr<DevBox<std::uint32_t>> out = stream->Calloc<std::uint32_t>(16);
  ASSERT_TRUE(out.ok()) << out.status();
  ASSERT_TRUE(Gpu(*module, "cluster_rank", *out)
                  .GridX(8)
                  .BlockX(32)
                  .ClusterX(2)
                  .CallIn(*stream)
                  .ok());

  std::vector<std::uint32_t> got(16, 0);
  ASSERT_TRUE(stream->Memread<std::uint32_t>(out->device_ptr(), got).ok());
  ASSERT_TRUE(stream->Sync().ok());
  for (std::uint32_t block = 0; block < 8; ++block) {
    EXPECT_EQ(got[2 * block], block % 2) << "block " << block;
    EXPECT_EQ(got[2 * block + 1], 2U) << "block " << block;
  }
}

}  // namespace
}  // namespace openinfer::cuda
