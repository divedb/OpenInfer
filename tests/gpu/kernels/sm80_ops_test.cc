#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <random>
#include <semaphore>
#include <span>
#include <vector>

#include "openinfer/base/bfloat16.h"
#include "openinfer/cuda/host_alloc.h"
#include "openinfer/cuda/kernel_call.h"
#include "openinfer/kernels/device_abi.h"
#include "openinfer/kernels/jit/kernel_compiler.h"
#include "openinfer/runtime/cuda_context.h"
#include "openinfer/runtime/cuda_kernels.h"
#include "openinfer/runtime/kernel_launchers/portable_dense.h"
#include "unit/cuda/test_support.h"

namespace openinfer::kernels {
namespace {

using base::BFloat16;
using runtime::Shape;
using runtime::TensorView;

class Sm80OpsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!cuda::testing::GpuAvailable()) {
      GTEST_SKIP() << "no CUDA device available";
    }
    core_ = runtime::CudaContextCore::New(0).value();
  }

  const cuda::Stream& stream() { return core_.main_stream(); }

  template <class T>
  TensorView<T> Upload(const std::vector<T>& v) {
    return TensorView<T>::load(stream(), v, Shape{v.size()}).value();
  }

  template <class T>
  TensorView<T> Zeros(std::size_t count) {
    return TensorView<T>::calloc(stream(), Shape{count}).value();
  }

  runtime::CudaKernels Load(std::initializer_list<LaunchPlan> plans) {
    std::vector<KernelSpec> specs;
    for (const auto& plan : plans) {
      specs.push_back(plan.spec);
    }
    return runtime::CudaKernels::Load(
               jit::KernelCompiler::Create("sm80", specs).value(),
               core_.device())
        .value();
  }

  [[nodiscard]] const cuda::Device& device() const { return core_.device(); }

 private:
  runtime::CudaContextCore core_;
};

TEST_F(Sm80OpsTest, SamplingAndSparseScatter) {
  constexpr std::size_t vocab = 2048;
  constexpr unsigned rows = 6;
  constexpr PortableSampling plan{vocab};
  const auto sample = plan.Sample(rows);
  const auto scatter = plan.Scatter(2);
  const auto kernels = Load({sample, scatter});
  std::vector<PromptParams> params(rows);
  std::vector<BFloat16> logits(rows * vocab, BFloat16::FromFloat(-10));
  for (unsigned i = 0; i < rows; ++i) {
    params[i].token = 17;
    params[i].top_k = 4;
    params[i].temperature = 1;
    params[i].top_p = 1;
    params[i].rand = 0.9F;
    for (unsigned const token : {9U, 47U, 1024U, 2047U}) {
      logits[i * vocab + token] = BFloat16::FromFloat(2);
    }
  }
  params[0].temperature = 0;
  params[1].skip_sampling = true;
  // Three equal logits cover top_p=0.6. A 0.9 draw selects the third.
  params[3].top_p = 0.6F;
  params[4].use_penalties = true;
  params[4].cache_slot = 1;
  params[4].frequency_penalty = 2;
  params[4].repetition_penalty = 2;
  params[4].presence_penalty = 1;
  params[4].top_k = 3;
  params[5].temperature = 0;
  params[5].use_penalties = true;
  params[5].cache_slot = 1;
  params[5].repetition_penalty = 2;
  std::vector<std::uint32_t> counts(2 * vocab);
  counts[vocab + 9] = 2;
  const auto freq = Upload(counts);
  const auto scores = Upload(logits);
  const auto table = Upload(params);
  const auto tokens = Zeros<std::uint32_t>(rows);
  const auto scratch =
      Zeros<std::uint32_t>(PortableSampling::ScratchElements(rows));
  ASSERT_TRUE(sample
                  .Launch(kernels.module(), stream(), tokens, scores, table,
                          freq, scratch)
                  .ok());
  const auto out = tokens.to_page_locked(stream()).value();
  const auto updated = table.to_page_locked(stream()).value();
  const auto penalized = scores.to_page_locked(stream()).value();
  EXPECT_EQ(penalized.data()[4 * vocab + 9].ToFloat(), -4);
  constexpr std::array<std::uint32_t, rows> expected{9,    0,    2047,
                                                     1024, 2047, 47};
  for (unsigned i = 0; i < rows; ++i) {
    EXPECT_EQ(out.data()[i], expected.at(i)) << i;
    EXPECT_EQ(updated.data()[i].token, i == 1 ? 17U : expected.at(i)) << i;
  }
  const auto slots = Upload(std::vector<std::uint32_t>{4, 0});
  const auto sampled = Upload(std::vector<std::uint32_t>{81, 82});
  ASSERT_TRUE(
      scatter
          .Launch(kernels.module(), stream(), table, tokens, sampled, slots, 2U)
          .ok());
  const auto final_tokens = tokens.to_page_locked(stream()).value();
  const auto final_params = table.to_page_locked(stream()).value();
  auto scattered = expected;
  scattered[4] = 81;
  scattered[0] = 82;
  for (unsigned i = 0; i < rows; ++i) {
    const auto token = scattered.at(i);
    EXPECT_EQ(final_tokens.data()[i], token);
    EXPECT_EQ(final_params.data()[i].token, i == 1 ? 17U : token);
  }
}

// Exercise PP2 ring reuse at the upload/scatter boundary. Hold the copy
// and the retiring scatter separately so that waiting on the entire stream
// would incorrectly delay the next batch's host-side staging.
TEST_F(Sm80OpsTest, Pp2SampleSlotUploadOrdersCircularReuse) {
  const auto scatter = PortableSampling{2048}.Scatter(3);
  const auto kernels = Load({scatter});
  const auto params = Zeros<PromptParams>(4);
  const auto tokens = Zeros<std::uint32_t>(4);
  const auto slots = Zeros<std::uint32_t>(4);
  const auto first = Upload(std::vector<std::uint32_t>{700, 702});
  const auto second = Upload(std::vector<std::uint32_t>{800, 801, 803});
  auto staging = cuda::PageLockedBuffer<std::uint32_t>::Alloc(4).value();
  const auto uploaded = device().NewEvent().value();
  ASSERT_TRUE(stream().Sync().ok());

  // Make callback completion visible to host race detectors as well as CUDA.
  struct UploadGate {
    std::binary_semaphore ready{0};
    std::binary_semaphore finished{0};
  };
  UploadGate copy_gate;
  UploadGate scatter_gate;
  auto wait = [](void* address) {
    auto* gate = static_cast<UploadGate*>(address);
    if (!gate->ready.try_acquire_for(std::chrono::seconds(10))) {
      ADD_FAILURE() << "PP2 upload or scatter timed out";
    }
    gate->finished.release();
  };
  // Keep both gates alive through stream completion, even on a failed check.
  staging.data()[0] = 0;
  staging.data()[1] = 2;
  const auto copy_status =
      cuLaunchHostFunc(stream().handle(), wait, &copy_gate);
  EXPECT_EQ(copy_status, CUDA_SUCCESS);
  EXPECT_TRUE(slots.write(stream(), staging.data().first(2)).ok());
  EXPECT_TRUE(uploaded.RecordOn(stream()).ok());
  EXPECT_EQ(cuEventQuery(uploaded.handle()), CUDA_ERROR_NOT_READY);
  copy_gate.ready.release();

  const auto scatter_status =
      cuLaunchHostFunc(stream().handle(), wait, &scatter_gate);
  EXPECT_EQ(scatter_status, CUDA_SUCCESS);
  EXPECT_TRUE(
      scatter
          .Launch(kernels.module(), stream(), params, tokens, first, slots, 2U)
          .ok());
  EXPECT_TRUE(uploaded.Sync().ok());
  EXPECT_EQ(cuStreamQuery(stream().handle()), CUDA_ERROR_NOT_READY);
  staging.data()[1] = 1;
  staging.data()[2] = 3;
  EXPECT_TRUE(slots.write(stream(), staging.data().first(3)).ok());
  EXPECT_TRUE(
      scatter
          .Launch(kernels.module(), stream(), params, tokens, second, slots, 3U)
          .ok());
  scatter_gate.ready.release();
  EXPECT_TRUE(stream().Sync().ok());
  if (copy_status == CUDA_SUCCESS) {
    EXPECT_TRUE(copy_gate.finished.try_acquire_for(std::chrono::seconds(10)));
  }
  if (scatter_status == CUDA_SUCCESS) {
    EXPECT_TRUE(
        scatter_gate.finished.try_acquire_for(std::chrono::seconds(10)));
  }

  const auto result = tokens.to_page_locked(stream()).value();
  const auto table = params.to_page_locked(stream()).value();
  constexpr std::array<std::uint32_t, 4> expected{800, 801, 702, 803};
  for (unsigned row = 0; row < 4; ++row) {
    EXPECT_EQ(result.data()[row], expected.at(row));
    EXPECT_EQ(table.data()[row].token, expected.at(row));
  }
}

TEST_F(Sm80OpsTest, FixedDrawsMatchSortedCpuDistribution) {
  constexpr std::size_t vocab = 2048;
  constexpr unsigned rows = 48;
  constexpr PortableSampling plan{vocab};
  const auto sample = plan.Sample(rows);
  const auto kernels = Load({sample});
  std::vector<PromptParams> params(rows);
  std::vector<BFloat16> logits(rows * vocab);
  std::vector<unsigned> expected(rows);
  // Fixed seed for reproducible CPU/GPU comparisons.
  // NOLINTNEXTLINE(cert-msc32-c,cert-msc51-cpp)
  std::mt19937 rng(19);
  std::uniform_real_distribution<float> dist(-6, 3);
  for (unsigned r = 0; r < rows; ++r) {
    auto& p = params[r];
    constexpr std::array<unsigned, 3> limits{2, 128, 4096};
    p.top_k = limits.at(r % limits.size());
    p.temperature = r % 2 == 0 ? 0.5F : 1.5F;
    p.top_p = r % 4 < 2 ? 0.8F : 1.0F;
    p.rand = (static_cast<float>(r) + 0.5F) / rows;
    auto scores = std::span(logits).subspan(r * vocab, vocab);
    std::vector<unsigned> order(vocab);
    for (unsigned j = 0; j < vocab; ++j) {
      scores[j] = BFloat16::FromFloat(dist(rng));
      order[j] = j;
    }
    std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
      return scores[a].ToFloat() > scores[b].ToFloat();
    });
    order.resize(std::min<std::size_t>(vocab, p.top_k));
    float total = 0;
    std::vector<float> cumulative;
    for (auto token : order) {
      total +=
          std::exp((scores[token].ToFloat() - scores[order.front()].ToFloat()) /
                   p.temperature);
      cumulative.push_back(total);
    }
    const auto last =
        std::lower_bound(cumulative.begin(), cumulative.end(), p.top_p * total);
    const auto draw =
        std::lower_bound(cumulative.begin(), last + 1, p.rand * *last);
    expected[r] = order[static_cast<std::size_t>(draw - cumulative.begin())];
  }
  const auto tokens = Zeros<std::uint32_t>(rows);
  const auto table = Upload(params);
  const auto scores = Upload(logits);
  const auto freq = Zeros<std::uint32_t>(vocab);
  const auto scratch =
      Zeros<std::uint32_t>(PortableSampling::ScratchElements(rows));
  for (int replay = 0; replay < 2; ++replay) {
    ASSERT_TRUE(tokens.clear(stream()).ok());
    ASSERT_TRUE(sample
                    .Launch(kernels.module(), stream(), tokens, scores, table,
                            freq, scratch)
                    .ok());
    const auto out = tokens.to_page_locked(stream()).value();
    const auto state = table.to_page_locked(stream()).value();
    for (unsigned r = 0; r < rows; ++r) {
      EXPECT_EQ(out.data()[r], expected[r]) << r;
      EXPECT_EQ(state.data()[r].token, expected[r]) << r;
    }
  }
}

TEST_F(Sm80OpsTest, TwoCandidateDistribution) {
  constexpr std::size_t rows = 1024;
  constexpr std::size_t vocab = 2048;
  const PortableSampling plan{vocab};
  const auto sample = plan.Sample(rows);
  const auto kernels = Load({sample});
  std::vector<PromptParams> params(rows);
  std::vector<BFloat16> logits(rows * vocab, BFloat16::FromFloat(-10));
  // Fixed seed for reproducible CPU/GPU comparisons.
  // NOLINTNEXTLINE(cert-msc32-c,cert-msc51-cpp)
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> random(0, 1);
  for (unsigned i = 0; i < rows; ++i) {
    params[i].temperature = 1;
    params[i].top_k = 2;
    params[i].top_p = 1;
    params[i].rand = random(rng);
    logits[i * vocab + 1] = BFloat16::FromFloat(1);
    logits[i * vocab + 2] = BFloat16::FromFloat(0);
  }
  const auto scores = Upload(logits);
  const auto table = Upload(params);
  const auto tokens = Zeros<unsigned>(rows);
  const auto scratch = Zeros<unsigned>(PortableSampling::ScratchElements(rows));
  const auto freq = Zeros<unsigned>(vocab);
  ASSERT_TRUE(sample
                  .Launch(kernels.module(), stream(), tokens, scores, table,
                          freq, scratch)
                  .ok());
  const auto result = tokens.to_page_locked(stream()).value();
  unsigned second = 0;
  const float p = 1.F / (1.F + std::numbers::e_v<float>);
  for (unsigned i = 0; i < rows; ++i) {
    ASSERT_EQ(result.data()[i], params[i].rand > 1 - p ? 2U : 1U);
    second += static_cast<unsigned int>(result.data()[i] == 2);
  }
  EXPECT_NEAR(float(second), rows * p, 5.F * std::sqrt(rows * p * (1 - p)));
}

void RotatePairs(std::span<const BFloat16> src, std::span<BFloat16> dst,
                 std::span<const float> freq, unsigned position) {
  const auto dim = freq.size() * 2;
  for (unsigned j = 0; j < src.size(); j += 2) {
    const float angle = freq[(j % dim) / 2] * static_cast<float>(position);
    const float x = src[j].ToFloat();
    const float y = src[j + 1].ToFloat();
    dst[j] = BFloat16::FromFloat(x * std::cos(angle) - y * std::sin(angle));
    dst[j + 1] = BFloat16::FromFloat(y * std::cos(angle) + x * std::sin(angle));
  }
}

// Independent two-pass softmax for GQA (two query heads per KV head).
template <class Offset>
void CheckPagedAttention(std::span<const PromptParams> params,
                         std::span<const BFloat16> q,
                         std::span<const BFloat16> keys,
                         std::span<const BFloat16> values,
                         std::span<const BFloat16> actual, const Offset& offset,
                         unsigned q_stride, unsigned dim, float scale) {
  for (unsigned r = 0; r < params.size(); ++r) {
    for (unsigned h = 0; h < 4; ++h) {
      const auto start = r * q_stride + h * dim;
      std::vector<float> scores(params[r].position + 1);
      for (unsigned t = 0; t < scores.size(); ++t) {
        const auto base = offset(params[r].cache_slot, t) + (h / 2) * dim;
        for (unsigned d = 0; d < dim; ++d) {
          scores[t] +=
              q[start + d].ToFloat() * keys[base + d].ToFloat() * scale;
        }
      }
      const float peak = *std::max_element(scores.begin(), scores.end());
      float sum = 0;
      std::vector<float> result(dim);
      for (unsigned t = 0; t < scores.size(); ++t) {
        const auto base = offset(params[r].cache_slot, t) + (h / 2) * dim;
        const float weight = std::exp(scores[t] - peak);
        sum += weight;
        for (unsigned d = 0; d < dim; ++d) {
          result[d] += weight * values[base + d].ToFloat();
        }
      }
      for (unsigned d = 0; d < dim; ++d) {
        ASSERT_NEAR(actual[start + d].ToFloat(), result[d] / sum, 0.002F)
            << "row " << r << ", head " << h << ", dim " << d;
      }
    }
    for (unsigned d = 256; d < q_stride; ++d) {
      EXPECT_EQ(actual[r * q_stride + d].ToBits(), 0);
    }
  }
}

TEST_F(Sm80OpsTest, FusedScatterAndMixedPagedAttention) {
  constexpr PagedAttention plan{4, 2, 64, 128, 4};
  const auto fused = plan.Scatter(4);
  const auto decode = plan.Attend(1, false);
  const auto prefill = plan.Attend(1, true, 2);
  const auto kernels = Load({fused, decode, prefill});
  // One decode row followed by a three-token prefill with a cached prefix.
  // Physical pages are permuted. Only layer 1 of each page may change.
  constexpr unsigned rows = 4;
  constexpr unsigned dim = 64;
  constexpr unsigned q_stride = 264;
  constexpr unsigned kv_stride = 136;
  constexpr unsigned kv = 128;
  constexpr unsigned layers = 2;
  constexpr unsigned layer = 1;
  const std::vector<std::uint32_t> pages{2, 0, 3, 1};
  const auto offset = [&](unsigned slot, unsigned pos) {
    return ((pages[slot * 2 + pos / 64] * layers + layer) * 64 + pos % 64) * kv;
  };
  std::vector<PromptParams> params(rows);
  params[0].cache_slot = 1;
  params[0].position = 3;
  for (unsigned i = 1; i < rows; ++i) {
    params[i].position = 62 + i;
  }
  const auto table = Upload(params);
  const auto instructions =
      Upload(std::vector<PrefillInstruction>{{0, EncodePrefillLen(3), 63, 1}});
  const auto map = Upload(pages);
  // Fixed seed for reproducible CPU/GPU comparisons.
  // NOLINTNEXTLINE(cert-msc32-c,cert-msc51-cpp)
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1, 1);
  const auto random = [&](unsigned n) {
    std::vector<BFloat16> values(n);
    for (auto& x : values) {
      x = BFloat16::FromFloat(dist(rng));
    }
    return values;
  };
  auto q = random(rows * q_stride);
  const auto k = random(rows * kv_stride);
  const auto v = random(rows * kv_stride);
  auto keys = random(4 * layers * 64 * kv);
  auto values = random(4 * layers * 64 * kv);
  const auto query = Upload(q);
  const auto key = Upload(k);
  const auto value = Upload(v);
  const auto key_cache = Upload(keys);
  const auto value_cache = Upload(values);
  const std::vector<float> freq(dim / 2, 0.03125F);
  const auto emb = Upload(freq);
  ASSERT_TRUE(fused
                  .Launch(kernels.module(), stream(), query, q_stride, key,
                          kv_stride, value, kv_stride, emb, table, map, 1e-5F,
                          layer, key_cache, value_cache, layers)
                  .ok());
  const auto output = Zeros<BFloat16>(std::size_t{rows} * q_stride);
  constexpr float scale = 0.125F;
  ASSERT_TRUE(decode
                  .Launch(kernels.module(), stream(), output, q_stride, query,
                          q_stride, key_cache, value_cache, scale, table, map,
                          layers, layer)
                  .ok());
  ASSERT_TRUE(prefill
                  .Launch(kernels.module(), stream(), output, q_stride, query,
                          q_stride, key_cache, value_cache, scale, instructions,
                          map, layers, layer)
                  .ok());
  const auto actual_q = query.to_page_locked(stream()).value();
  const auto actual_k = key_cache.to_page_locked(stream()).value();
  const auto actual_v = value_cache.to_page_locked(stream()).value();
  const auto actual = output.to_page_locked(stream()).value();

  for (unsigned r = 0; r < rows; ++r) {
    const auto base = offset(params[r].cache_slot, params[r].position);
    auto query_row = std::span(q).subspan(std::size_t{r} * q_stride, 256);
    RotatePairs(query_row, query_row, freq, params[r].position);
    const auto offset_in_row = std::size_t{r} * kv_stride;
    RotatePairs(std::span(k).subspan(offset_in_row, kv),
                std::span(keys).subspan(base, kv), freq, params[r].position);
    std::ranges::copy(std::span(v).subspan(offset_in_row, kv),
                      std::span(values).subspan(base, kv).begin());
  }
  for (std::size_t i = 0; i < keys.size(); ++i) {
    ASSERT_EQ(actual_v.data()[i].ToBits(), values[i].ToBits()) << i;
    ASSERT_NEAR(actual_k.data()[i].ToFloat(), keys[i].ToFloat(), 0.008F) << i;
  }
  for (std::size_t i = 0; i < q.size(); ++i) {
    ASSERT_NEAR(actual_q.data()[i].ToFloat(), q[i].ToFloat(), 0.008F) << i;
  }
  CheckPagedAttention(params, q, keys, values, actual.data(), offset, q_stride,
                      dim, scale);
}

}  // namespace
}  // namespace openinfer::kernels
