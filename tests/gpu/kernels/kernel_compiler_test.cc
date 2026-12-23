#include "openinfer/kernels/jit/kernel_compiler.h"

#include <gtest/gtest.h>

#include <fstream>
#include <optional>
#include <vector>

#include "absl/status/statusor.h"
#include "nlohmann/json.hpp"
#include "openinfer/cuda/device.h"
#include "openinfer/kernels/jit/embedded_sources.h"
#include "openinfer/kernels/jit/kernel_family.h"
#include "openinfer/runtime/cuda_context.h"
#include "openinfer/runtime/cuda_kernels.h"
#include "openinfer/runtime/kernel_launchers/gemv.h"
#include "openinfer/runtime/kernel_launchers/merge_params.h"
#include "openinfer/runtime/kernel_launchers/rmsnorm.h"
#include "openinfer/runtime/kernel_launchers/rope.h"
#include "openinfer/runtime/kernel_launchers/silu.h"
#include "unit/cuda/test_support.h"

namespace openinfer::kernels::jit {
namespace {

using openinfer::kernels::GemvDecodeLauncher;
using openinfer::kernels::MergeParamsLauncher;
using openinfer::kernels::RMSNormLauncher;
using openinfer::kernels::RopeLauncher;
using openinfer::kernels::SiluLauncher;
using openinfer::runtime::CudaContextCore;
using openinfer::runtime::CudaKernels;

std::vector<KernelSpec> Specs(std::initializer_list<KernelSpec> specs) {
  return specs;
}

TEST(KernelCompilerTest, RegistryCarriesTheManifestAndSources) {
  const std::optional<EmbeddedSource> manifest =
      FindEmbeddedSource("manifest.json");
  if (!manifest) {
    FAIL() << "missing manifest";
  }
  EXPECT_GT(manifest->size, 0U);

  for (std::string_view const name :
       {"sm80/entry.cu", "sm80/defs.cuh", "sm80/shared.cuh", "reduce.cuh",
        "inference.cu", "ptx.cuh", "fa3_exact.cuh"}) {
    const std::optional<EmbeddedSource> source = FindEmbeddedSource(name);
    if (!source) {
      FAIL() << name;
    }
    EXPECT_GT(source->size, 0U) << name;
  }
  EXPECT_FALSE(FindEmbeddedSource("no_such.cuh").has_value());
}

TEST(KernelCompilerTest, FamilyLoadsFromTheManifest) {
  const absl::StatusOr<KernelFamily> sm80 = KernelFamily::Load("sm80");
  ASSERT_TRUE(sm80.ok()) << sm80.status();
  EXPECT_EQ(sm80->entry(), "sm80/entry.cu");
  ASSERT_TRUE(sm80->arch().has_value());
  EXPECT_EQ(sm80->arch(), cuda::NvrtcArch::kSm80);

  const absl::StatusOr<KernelFamily> reference =
      KernelFamily::Load("reference");
  ASSERT_TRUE(reference.ok()) << reference.status();
  EXPECT_EQ(reference->entry(), "inference.cu");

  const absl::StatusOr<KernelFamily> missing =
      KernelFamily::Load("no_such_family");
  ASSERT_FALSE(missing.ok());
  EXPECT_EQ(missing.status().code(), absl::StatusCode::kNotFound);
}

TEST(KernelCompilerTest, SpecsSortAndDeduplicate) {
  const RMSNormLauncher a(4096, 1e-5F);
  const RMSNormLauncher b(4096, 1e-5F);
  const RMSNormLauncher c(5120, 1e-5F);

  const absl::StatusOr<KernelCompiler> compiler =
      KernelCompiler::Create("sm80", Specs({a.Spec(), b.Spec(), c.Spec()}));
  ASSERT_TRUE(compiler.ok()) << compiler.status();
  EXPECT_EQ(compiler->specs().size(), 2);
  EXPECT_EQ(compiler->specs()[0].name, "rmsnorm<1, 4096>");
  EXPECT_EQ(compiler->specs()[1].name, "rmsnorm<1, 5120>");
}

TEST(KernelCompilerTest, CompilesTheSm80Family) {
  // Instantiate templates offline even when the test GPU is Hopper.
  const std::vector<KernelSpec> specs{
      RMSNormLauncher(4096, 1e-5F).Spec(),
      MergeParamsLauncher(131072).Spec(),
      SiluLauncher(14336).Spec(),
      GemvDecodeLauncher().Spec(),
      RopeLauncher(4096, 128, kernels::RopeStyle::kRegular,
                   kernels::KqNormStyle{})
          .Spec(),
      {.name = "rmsnorm_reg<1,4096>"},
      {.name = "peer_reduce_rmsnorm<1,4096,1>"},
      {.name = "merge_params_prefill<2048>"},
      {.name = "gather_embeddings<bf16,4096,128256,true>"},
      {.name = "rope_scatter_fused<128,4096,1024,131072,false,bf16,"
               "AttentionLayerConfig{0,1024,1}>"},
      {.name = "paged_attention<32,8,128,131072,true,AttentionLayerConfig{0,"
               "1024,1}>"},
      {.name = "paged_attention<32,8,128,131072,false,AttentionLayerConfig{0,"
               "1024,1}>"},
      {.name = "sample<bf16,1,128256,128256>"},
      {.name = "scatter_sampled_tokens"}};
  const auto compiler = KernelCompiler::Create("sm80", specs);
  ASSERT_TRUE(compiler.ok()) << compiler.status();

  const absl::StatusOr<cuda::Program> program = compiler->Compile();
  ASSERT_TRUE(program.ok()) << program.status();
  EXPECT_FALSE(program->cubin().empty());
}

TEST(KernelCompilerTest, CompilesTheReferenceFamilyForSm90a) {
  // Offline compilation also runs on hosts without a Hopper device.
  const RMSNormLauncher launcher(4096, 1e-5F);
  const absl::StatusOr<KernelCompiler> compiler =
      KernelCompiler::Create("reference", Specs({launcher.Spec()}));
  ASSERT_TRUE(compiler.ok()) << compiler.status();

  const absl::StatusOr<cuda::Program> program = compiler->Compile();
  ASSERT_TRUE(program.ok()) << program.status();
  EXPECT_FALSE(program->cubin().empty());
}

TEST(KernelCompilerTest, LoadResolvesEveryRequestedName) {
  if (!cuda::testing::GpuAvailable()) {
    GTEST_SKIP() << "no CUDA device available";
  }

  const CudaContextCore core = CudaContextCore::New(0).value();
  const RMSNormLauncher rmsnorm(4096, 1e-5F);
  const SiluLauncher silu(14336);
  const RopeLauncher rope(4096, 128, kernels::RopeStyle::kRegular,
                          kernels::KqNormStyle{});
  const MergeParamsLauncher merge(8192);
  const GemvDecodeLauncher gemv;

  const absl::StatusOr<KernelCompiler> compiler = KernelCompiler::Create(
      "sm80", Specs({rmsnorm.Spec(), silu.Spec(), rope.Spec(), merge.Spec(),
                     gemv.Spec()}));
  ASSERT_TRUE(compiler.ok()) << compiler.status();

  const absl::StatusOr<CudaKernels> loaded =
      CudaKernels::Load(*compiler, core.device());
  ASSERT_TRUE(loaded.ok()) << loaded.status();
  for (const KernelSpec& spec : compiler->specs()) {
    EXPECT_TRUE(loaded->module().Get(spec.name).ok())
        << spec.name << " did not resolve";
  }
  EXPECT_EQ(loaded->prefill_batch(), 1);
}

TEST(KernelCompilerTest, RejectsUnsupportedTargets) {
  const auto compiler =
      KernelCompiler::Create("reference", {}, cuda::NvrtcArch::kSm80);
  ASSERT_TRUE(compiler.ok());
  EXPECT_EQ(compiler->Compile().status().code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(KernelCompilerTest, RejectsExplicitTargetDifferentFromDevice) {
  const auto compiler =
      KernelCompiler::Create("sm80", {}, cuda::NvrtcArch::kSm80);
  ASSERT_TRUE(compiler.ok());
  EXPECT_EQ(compiler->Compile(cuda::NvrtcArch::kSm90a).status().code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(KernelCompilerTest, LoadsLlamaDenseReferenceSymbols) {
  if (!cuda::testing::GpuAvailable()) {
    GTEST_SKIP() << "no CUDA device available";
  }
  if (cuda::testing::DeviceNvrtcArch() != cuda::NvrtcArch::kSm90a) {
    GTEST_SKIP() << "requires Hopper";
  }
  std::ifstream file(OPENINFER_GOLDEN_DIR "/kernel_launch/llama3_dense.json");
  ASSERT_TRUE(file);
  const auto fixture = nlohmann::json::parse(file);
  std::vector<KernelSpec> specs;
  for (const auto& launch : fixture.at("launches")) {
    KernelSpec spec;
    spec.name = launch.at("kernel").get<std::string>();
    if (!launch.at("smem").is_null()) {
      spec.smem = launch.at("smem").get<std::size_t>();
    }
    specs.push_back(spec);
  }
  ASSERT_EQ(specs.size(), 18U);
  const auto compiler = KernelCompiler::Create("reference", specs);
  ASSERT_TRUE(compiler.ok()) << compiler.status();
  const auto core = CudaContextCore::New(0).value();
  const auto loaded = CudaKernels::Load(*compiler, core.device());
  ASSERT_TRUE(loaded.ok()) << loaded.status();
  for (const auto& spec : specs) {
    EXPECT_TRUE(loaded->module().Get(spec.name).ok()) << spec.name;
  }
}

TEST(KernelCompilerTest, UnknownFamilyFailsLoudly) {
  const RMSNormLauncher launcher(4096, 1e-5F);
  const absl::StatusOr<KernelCompiler> compiler =
      KernelCompiler::Create("no_such_family", Specs({launcher.Spec()}));
  ASSERT_TRUE(compiler.ok()) << compiler.status();
  const absl::StatusOr<cuda::Program> program = compiler->Compile();
  ASSERT_FALSE(program.ok());
  EXPECT_EQ(program.status().code(), absl::StatusCode::kNotFound);
}

TEST(KernelCompilerTest, MissingKernelFailsAtCompile) {
  // A spec the SM80 family does not provide: NVRTC's name-expression
  // lookup rejects it at compile time, before any device sees it.
  const absl::StatusOr<KernelCompiler> compiler = KernelCompiler::Create(
      "sm80", Specs({KernelSpec{.name = "no_such_kernel<1>"}}));
  ASSERT_TRUE(compiler.ok()) << compiler.status();

  const absl::StatusOr<cuda::Program> program = compiler->Compile();
  ASSERT_FALSE(program.ok());
  EXPECT_NE(program.status().message().find("no_such_kernel"),
            std::string::npos);
}

}  // namespace
}  // namespace openinfer::kernels::jit
