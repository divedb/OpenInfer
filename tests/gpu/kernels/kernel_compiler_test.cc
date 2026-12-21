#include "openinfer/kernels/jit/kernel_compiler.h"

#include <gtest/gtest.h>

#include <optional>
#include <vector>

#include "absl/status/statusor.h"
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
  return std::vector<KernelSpec>(specs);
}

TEST(KernelCompilerTest, RegistryCarriesTheManifestAndSources) {
  const std::optional<EmbeddedSource> manifest =
      FindEmbeddedSource("manifest.json");
  ASSERT_TRUE(manifest.has_value());
  EXPECT_GT(manifest->size, 0u);

  for (std::string_view name :
       {"sm80/entry.cu", "sm80/defs.cuh", "sm80/shared.cuh", "reduce.cuh",
        "inference.cu", "ptx.cuh", "fa3_exact.cuh"}) {
    const std::optional<EmbeddedSource> source = FindEmbeddedSource(name);
    ASSERT_TRUE(source.has_value()) << name;
    EXPECT_GT(source->size, 0u) << name;
  }
  EXPECT_FALSE(FindEmbeddedSource("no_such.cuh").has_value());
}

TEST(KernelCompilerTest, FamilyLoadsFromTheManifest) {
  const absl::StatusOr<KernelFamily> sm80 = KernelFamily::Load("sm80");
  ASSERT_TRUE(sm80.ok()) << sm80.status();
  EXPECT_EQ(sm80->entry(), "sm80/entry.cu");
  ASSERT_TRUE(sm80->arch().has_value());
  EXPECT_EQ(*sm80->arch(), cuda::NvrtcArch::kSm80);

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
  OPENINFER_REQUIRE_GPU();

  const RMSNormLauncher launcher(4096, 1e-5F);
  const absl::StatusOr<KernelCompiler> compiler =
      KernelCompiler::Create("sm80", Specs({launcher.Spec()}));
  ASSERT_TRUE(compiler.ok()) << compiler.status();

  const absl::StatusOr<cuda::Program> program = compiler->Compile();
  ASSERT_TRUE(program.ok()) << program.status();
  EXPECT_FALSE(program->cubin().empty());
}

TEST(KernelCompilerTest, CompilesTheReferenceFamilyForSm90a) {
  // The reference family targets Hopper: this machine loads no sm_90a
  // cubin, but the compilation itself is the extraction check.
  const RMSNormLauncher launcher(4096, 1e-5F);
  const absl::StatusOr<KernelCompiler> compiler =
      KernelCompiler::Create("reference", Specs({launcher.Spec()}));
  ASSERT_TRUE(compiler.ok()) << compiler.status();

  const absl::StatusOr<cuda::Program> program = compiler->Compile();
  ASSERT_TRUE(program.ok()) << program.status();
  EXPECT_FALSE(program->cubin().empty());
}

TEST(KernelCompilerTest, LoadResolvesEveryRequestedName) {
  OPENINFER_REQUIRE_GPU();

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
