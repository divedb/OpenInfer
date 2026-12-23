#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#include "nlohmann/json.hpp"
#include "openinfer/base/env.h"
#include "openinfer/cuda/event.h"
#include "openinfer/cuda/graph.h"
#include "openinfer/kernels/device_abi.h"
#include "openinfer/kernels/jit/kernel_compiler.h"
#include "openinfer/runtime/cuda_context.h"
#include "openinfer/runtime/cuda_kernels.h"
#include "openinfer/runtime/kernel_launchers/hopper_dense.h"
#include "unit/cuda/test_support.h"

namespace openinfer::kernels {
namespace {
using base::BFloat16;
using cuda::TensorMapSwizzle;
using runtime::Shape;
using runtime::TensorView;
using Map = cuda::TensorMap<BFloat16>;
constexpr HopperDense kLlama{4096, 14336, 32, 8, 128, 131072, 1024, 128256};

LaunchPlan Plan(const std::string& name, unsigned batch) {
  if (name.starts_with("attention_")) {
    return kLlama.Attention(batch, name.starts_with("attention_prefill"));
  }
  if (name.starts_with("rmsnorm_")) {
    return kLlama.Rms(batch);
  }
  if (name.starts_with("silu_")) {
    return kLlama.Silu(batch);
  }
  if (name.starts_with("gather_embeddings_")) {
    return kLlama.Gather(batch);
  }
  if (name.starts_with("rope_scatter_fused_")) {
    return kLlama.Scatter(batch);
  }
  CHECK(name.starts_with("merge_params_"));
  return kLlama.Merge(batch, name.starts_with("merge_params_prefill"));
}

std::vector<KernelSpec> DenseSpecs() {
  std::ifstream file(OPENINFER_GOLDEN_DIR "/kernel_launch/llama3_dense.json");
  const auto data = nlohmann::json::parse(file);
  std::vector<KernelSpec> specs;
  for (const auto& row : data.at("launches")) {
    const auto name = row.at("name").get<std::string>();
    SCOPED_TRACE(name);
    const auto plan = Plan(name, row.at("batch").get<unsigned>());
    EXPECT_EQ(plan.spec.name, row.at("kernel").get<std::string>());
    EXPECT_EQ(nlohmann::json({plan.x, plan.y, plan.z}), row.at("grid"));
    EXPECT_EQ(nlohmann::json({plan.threads, 1, 1}), row.at("block"));
    EXPECT_EQ(plan.spec.smem.value_or(0),
              row.at("smem").is_null() ? 0U : row.at("smem").get<unsigned>());
    EXPECT_EQ(plan.spec.cluster_size.value_or(1),
              row.at("cluster_x").is_null()
                  ? 1U
                  : row.at("cluster_x").get<unsigned>());
    specs.push_back(plan.spec);
  }
  EXPECT_EQ(specs.size(), 18U);
  return specs;
}

TEST(HopperTest, LaunchTableAndLoweredNames) {
  auto specs = DenseSpecs();
  constexpr auto scatter_key =
      "scatter_key<128,1024,131072,true,false,AttentionLayerConfig{0,1024,1}>";
  for (const auto* name :
       {scatter_key,
        "scatter_value<bf16,1024,131072,AttentionLayerConfig{0,1024,1}>",
        "sample<bf16,8,128256,128256>", "test_sort<bf16,8,8192>",
        "test_prefix_sum<float,8,8192>", "scatter_sampled_tokens"}) {
    specs.push_back({.name = name});
  }
  auto compile = [&](const char* family) {
    return jit::KernelCompiler::Create(family, specs).value().Compile().value();
  };
  const auto frozen = compile("reference");
  const auto extracted = compile("sm90a");
  EXPECT_EQ(frozen.lowered_names(), extracted.lowered_names());
  EXPECT_GE(extracted.lowered_names().size(), 14U);
}

// Replay batches of identical launches to keep host submission overhead
// outside the timed interval. Alternate measurement order across trials.
template <class Launch>
void CompareTiming(const cuda::Device& device, const cuda::Stream& stream,
                   const std::string& name, Launch launch) {
  if (!base::Env::FromProcess()
           .Get("OPENINFER_TIME_HOPPER")
           .value()
           .has_value()) {
    return;
  }
  std::array<cuda::ExecutableGraph, 2> graphs;
  constexpr unsigned repeats = 128;
  for (unsigned i = 0; i < 2; ++i) {
    ASSERT_TRUE(stream.BeginCapture().ok());
    for (unsigned j = 0; j < repeats; ++j) {
      ASSERT_TRUE(launch(i).ok());
    }
    graphs.at(i) = stream.EndCapture().value().Instantiate().value();
    ASSERT_TRUE(graphs.at(i).Launch(stream).ok());
  }
  const auto start = device.NewEventWithTiming().value();
  const auto end = device.NewEventWithTiming().value();
  std::array<std::vector<double>, 2> times;
  for (unsigned r = 0; r < 31; ++r) {
    for (unsigned k = 0; k < 2; ++k) {
      const unsigned i = (k + r) % 2;
      ASSERT_TRUE(start.RecordOn(stream).ok());
      ASSERT_TRUE(graphs.at(i).Launch(stream).ok());
      ASSERT_TRUE(end.RecordOn(stream).ok());
      ASSERT_TRUE(end.Sync().ok());
      times.at(i).push_back(
          static_cast<double>(end.TimeSince(start).value().count()) / repeats);
    }
  }
  for (auto& t : times) {
    std::sort(t.begin(), t.end());
  }
  const double ratio = times[1][15] / times[0][15];
  std::cout << name << " reference_ns=" << times[0][15]
            << " extracted_ns=" << times[1][15] << " ratio=" << ratio << '\n';
  EXPECT_NEAR(ratio, 1.0, 0.02) << name;
}

TEST(HopperTest, DenseExecution) {
  if (!cuda::testing::GpuAvailable()) {
    GTEST_SKIP() << "no CUDA device available";
  }
  if (cuda::testing::DeviceNvrtcArch() != cuda::NvrtcArch::kSm90a) {
    GTEST_SKIP();
  }
  const auto core = runtime::CudaContextCore::New(0).value();
  const auto& stream = core.main_stream();
  auto specs = DenseSpecs();
  const LaunchPlan key_only{{.name = "scatter_key<128,1024,131072,true,false,"
                                     "AttentionLayerConfig{0,1024,1}>"},
                            512,
                            1,
                            64};
  const LaunchPlan value_only{
      {.name =
           "scatter_value<bf16,1024,131072,AttentionLayerConfig{0,1024,1}>"},
      1024,
      1,
      64};
  specs.push_back(key_only.spec);
  specs.push_back(value_only.spec);
  auto load = [&](const char* family) {
    return runtime::CudaKernels::Load(
               jit::KernelCompiler::Create(family, specs).value(),
               core.device())
        .value();
  };
  const auto frozen = load("reference");
  const auto extracted = load("sm90a");
  const std::array<const cuda::Module*, 2> modules = {&frozen.module(),
                                                      &extracted.module()};
  auto zeros = [&](std::size_t size) {
    return TensorView<BFloat16>::calloc(stream, Shape{size}).value();
  };
  auto fill = [&](std::size_t size, float v) {
    std::vector<BFloat16> data(size, BFloat16::FromFloat(v));
    return TensorView<BFloat16>::load(stream, data, Shape{size}).value();
  };
  constexpr std::size_t batch = 64;
  const auto q = fill(batch * 4096, 0.25F);
  const auto k = fill(batch * 1024, 0.5F);
  const auto v = fill(batch * 1024, 0.75F);
  const auto out = zeros(batch * 4096);
  const auto weights = fill(4096, 1);
  const auto gate = fill(batch * 14336, 1);
  const auto up = fill(batch * 14336, 1);
  const auto freq = TensorView<float>::calloc(stream, Shape{64}).value();
  const auto map =
      TensorView<unsigned>::calloc(stream, Shape{2048, 2048}).value();
  const auto params =
      TensorView<PromptParams>::calloc(stream, Shape{2048}).value();
  const auto prev =
      TensorView<PromptParams>::calloc(stream, Shape{2048}).value();
  std::vector<PromptParams> host(2048);
  std::vector<PrefillInstruction> instructions(batch);
  for (unsigned i = 0; i < 2048; ++i) {
    host[i].page = -1;
    host[i].new_prompt = true;
    host[i].position = i % batch;
    if (i < batch) {
      instructions[i] = {0, 0, i, i};
    }
  }
  const auto input =
      TensorView<PromptParams>::load(stream, host, Shape{2048}).value();
  const auto pre =
      TensorView<PrefillInstruction>::load(stream, instructions, Shape{batch})
          .value();
  const auto keys = zeros(1024UL * 64 * 1024);
  const auto values = zeros(1024UL * 64 * 1024);
  auto cache = [&](const auto& t, bool scatter) {
    return t
        .tile_reshape(
            scatter ? TensorMapSwizzle::kNone : TensorMapSwizzle::kSwizzle128B,
            Shape{1024, 1, 64, 8, 128},
            scatter ? Shape{1, 1, 1, 8, 128} : Shape{1, 1, 64, 1, 64})
        .value();
  };
  const auto sk = cache(keys, true);
  const auto sv = cache(values, true);
  const auto ak = cache(keys, false);
  const auto av = cache(values, false);
  std::array<Map, 16> outputs;
  for (unsigned i = 0; i < 16; ++i) {
    outputs.at(i) =
        out.tile_reshape(TensorMapSwizzle::kNone, Shape{batch, 32, 128},
                         Shape{i + 1, 4, 128})
            .value();
  }
  // Restore the input before each variant, including in-place SiLU.
  auto run = [&](LaunchPlan plan, const auto& dst, const auto&... args) {
    const auto before = dst.to_page_locked(stream).value();
    auto launch = [&](unsigned i) {
      return plan.Launch(*modules.at(i), stream, dst, args...);
    };
    ASSERT_TRUE(launch(0).ok());
    const auto ref = dst.to_page_locked(stream).value();
    ASSERT_TRUE(dst.write(stream, before.data()).ok());
    ASSERT_TRUE(launch(1).ok());
    const auto result = dst.to_page_locked(stream).value();
    ASSERT_EQ(std::memcmp(ref.data().data(), result.data().data(),
                          ref.data().size_bytes()),
              0)
        << plan.spec.name;
    CompareTiming(core.device(), stream,
                  plan.spec.name + " grid=" + std::to_string(plan.x) + "x" +
                      std::to_string(plan.y),
                  launch);
  };
  for (unsigned const n : {1U, 64U, 2048U}) {
    run(kLlama.Merge(n, false), params, prev, input, map, n, 2048U, 0U);
  }
  run(kLlama.Merge(batch, true), params, input, map,
      static_cast<unsigned>(batch), 2048U);
  for (unsigned const n : {1U, 4U, 64U}) {
    run(kLlama.Rms(n), out, q, weights, 1.e-5F, 4096U);
  }
  for (unsigned const n : {1U, 64U}) {
    run(kLlama.Gather(n), out, q, params, map);
    run(kLlama.Silu(n), gate, 14336U, up, 14336U);
    run(kLlama.Scatter(n), q, 4096U, k, 1024U, v, 1024U, freq, params, map,
        1.e-5F, 0U, sk, sv);
  }
  // Compare standalone K/V writes to the first physical page produced by
  // fused scatter. Other pages are deliberately left unmapped.
  std::vector<BFloat16> fk(batch * 1024);
  std::vector<BFloat16> fv(batch * 1024);
  ASSERT_TRUE(keys.read(stream, fk).ok());
  ASSERT_TRUE(values.read(stream, fv).ok());
  ASSERT_TRUE(stream.Sync().ok());
  ASSERT_TRUE(keys.clear(stream).ok());
  ASSERT_TRUE(values.clear(stream).ok());
  ASSERT_TRUE(key_only
                  .Launch(*modules[1], stream, sk, k, 1024U, freq, params, map,
                          1.e-5F, 0U)
                  .ok());
  ASSERT_TRUE(
      value_only.Launch(*modules[1], stream, sv, v, 1024U, params, map, 0U)
          .ok());
  std::vector<BFloat16> sk_out(fk.size());
  std::vector<BFloat16> sv_out(fv.size());
  ASSERT_TRUE(keys.read(stream, sk_out).ok());
  ASSERT_TRUE(values.read(stream, sv_out).ok());
  ASSERT_TRUE(stream.Sync().ok());
  EXPECT_EQ(sk_out, fk);
  EXPECT_EQ(sv_out, fv);
  for (unsigned j = 0; j < fk.size(); ++j) {
    ASSERT_EQ(fk[j].ToFloat(), 0.5F);
    ASSERT_EQ(fv[j].ToFloat(), 0.75F);
  }
  // Decode uses 1, 4 and 64 rows. Prefill uses 16 and 64.
  constexpr std::array<std::pair<bool, unsigned>, 5> cases{
      {{false, 1}, {false, 4}, {false, 64}, {true, 16}, {true, 64}}};
  for (const auto& [prefill, n] : cases) {
    ASSERT_TRUE(out.clear(stream).ok());
    const auto query =
        q.tile_reshape(TensorMapSwizzle::kSwizzle128B, Shape{batch, 32, 128},
                       Shape{prefill ? 16U : 1U, 4, 64})
            .value();
    const auto plan = kLlama.Attention(n, prefill);
    const auto ptr = prefill ? pre.device_ptr() : params.device_ptr();
    auto launch = [&](unsigned i) {
      return plan.Launch(*modules.at(i), stream, outputs, query, ak, av,
                         1.0F / std::sqrt(128.0F), ptr, map, 0U);
    };
    ASSERT_TRUE(launch(0).ok());
    const auto ref = out.to_page_locked(stream).value();
    ASSERT_TRUE(out.clear(stream).ok());
    ASSERT_TRUE(launch(1).ok());
    const auto result = out.to_page_locked(stream).value();
    for (unsigned j = 0; j < n * 4096; ++j) {
      ASSERT_EQ(result.data()[j].ToBits(), ref.data()[j].ToBits()) << j;
      ASSERT_NEAR(result.data()[j].ToFloat(), 0.75F, 0.01F) << j;
    }
    CompareTiming(core.device(), stream,
                  plan.spec.name + " batch=" + std::to_string(n), launch);
  }
}

TEST(HopperTest, ClusterSortPrefixAndSparseGreedy) {
  if (!cuda::testing::GpuAvailable()) {
    GTEST_SKIP() << "no CUDA device available";
  }
  if (cuda::testing::DeviceNvrtcArch() != cuda::NvrtcArch::kSm90a) {
    GTEST_SKIP();
  }
  const auto core = runtime::CudaContextCore::New(0).value();
  const auto& stream = core.main_stream();
  constexpr std::size_t size = 8192;
  constexpr std::size_t cluster = 8;
  constexpr std::size_t smem = (size * 6 + 65536UL * 4) / cluster;
  const LaunchPlan sort{
      {.name = "test_sort<bf16,8,8192>", .smem = smem}, 1024, cluster};
  const LaunchPlan scan{
      {.name = "test_prefix_sum<float,8,8192>", .smem = size * 4 / cluster},
      1024,
      cluster};
  const LaunchPlan sample{
      {.name = "sample<bf16,8,8192,8192>", .smem = smem}, 1024, cluster, 2};
  const std::vector<KernelSpec> specs{sort.spec, scan.spec, sample.spec};
  const auto loaded =
      runtime::CudaKernels::Load(
          jit::KernelCompiler::Create("sm90a", specs).value(), core.device())
          .value();
  const auto& mod = loaded.module();
  std::vector<BFloat16> input(size * 2);
  for (unsigned i = 0; i < size * 2; ++i) {
    input[i] = BFloat16::FromFloat(static_cast<float>(i % 127) - 64);
  }
  input[55] = input[7000] = BFloat16::FromFloat(101);
  auto scores =
      TensorView<BFloat16>::load(stream, input, Shape{2 * size}).value();
  auto indices = TensorView<unsigned>::calloc(stream, Shape{size}).value();
  std::vector<PromptParams> params(2);
  params[1].skip_sampling = true;
  params[1].token = 43;
  auto table = TensorView<PromptParams>::load(stream, params, Shape{2}).value();
  auto freq = TensorView<unsigned>::calloc(stream, Shape{size}).value();
  ASSERT_TRUE(sample.Launch(mod, stream, indices, scores, table, freq).ok());
  const auto tokens = table.to_page_locked(stream).value();
  EXPECT_EQ(tokens.data()[0].token, 55U);
  EXPECT_EQ(tokens.data()[1].token, 43U);
  ASSERT_TRUE(sort.Launch(mod, stream, scores, indices).ok());
  const auto sorted = scores.to_page_locked(stream).value();
  const auto ids = indices.to_page_locked(stream).value();
  std::vector<bool> seen(size);
  for (unsigned i = 0; i < size; ++i) {
    const auto id = ids.data()[i];
    ASSERT_LT(id, size);
    ASSERT_FALSE(seen[id]);
    seen[id] = true;
    ASSERT_EQ(sorted.data()[i], input[id]);
    if (i > 0) {
      ASSERT_GE(sorted.data()[i - 1].ToFloat(), sorted.data()[i].ToFloat());
    }
  }
  const std::vector<float> ones(size, 1);
  const auto sums = TensorView<float>::load(stream, ones, Shape{size}).value();
  ASSERT_TRUE(scan.Launch(mod, stream, sums).ok());
  const auto prefix = sums.to_page_locked(stream).value();
  for (unsigned i = 0; i < size; ++i) {
    ASSERT_EQ(prefix.data()[i], float(i + 1));
  }
}
}  // namespace
}  // namespace openinfer::kernels
