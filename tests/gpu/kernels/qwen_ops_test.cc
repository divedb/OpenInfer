#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <random>
#include <span>
#include <vector>

#include "nlohmann/json.hpp"
#include "openinfer/kernels/device_abi.h"
#include "openinfer/kernels/jit/kernel_compiler.h"
#include "openinfer/runtime/cuda_context.h"
#include "openinfer/runtime/cuda_kernels.h"
#include "openinfer/runtime/kernel_launchers/qwen.h"
#include "unit/cuda/test_support.h"

namespace openinfer::kernels {
namespace {
using B = base::BFloat16;
using runtime::Shape;
using runtime::TensorView;
using Vec = std::vector<B>;
float Round(float f) { return B::FromFloat(f).ToFloat(); }
float Sigmoid(float x) { return 1.F / (1.F + std::exp(-x)); }

class QwenTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!cuda::testing::GpuAvailable()) {
      GTEST_SKIP() << "no CUDA device available";
    }
    core = runtime::CudaContextCore::New(0).value();
  }
  const cuda::Stream& stream() { return core.main_stream(); }
  Vec Random(unsigned n) {
    Vec v(n);
    for (auto& x : v) {
      x = B::FromFloat(std::uniform_real_distribution<float>(-0.6F, 0.6F)(rng));
    }
    return v;
  }
  template <class T>
  auto Upload(const std::vector<T>& v) {
    return TensorView<T>::load(stream(), v, Shape{v.size()}).value();
  }
  template <class T>
  auto Read(const TensorView<T>& v) {
    const auto copy = v.to_page_locked(stream()).value();
    return std::vector<T>(copy.data().begin(), copy.data().end());
  }
  template <class T>
  auto Zero(unsigned n) {
    return TensorView<T>::calloc(stream(), Shape{n}).value();
  }
  runtime::CudaKernels Load(std::initializer_list<LaunchPlan> plans) {
    std::vector<KernelSpec> specs;
    for (const auto& p : plans) {
      specs.push_back(p.spec);
    }
    return runtime::CudaKernels::Load(
               jit::KernelCompiler::Create("qwen", specs).value(),
               core.device())
        .value();
  }

 private:
  runtime::CudaContextCore core;
  // Fixed seed for reproducible CPU/GPU comparisons.
  // NOLINTNEXTLINE(cert-msc32-c,cert-msc51-cpp)
  std::mt19937 rng{42};
};

TEST_F(QwenTest, Pinned35BHeadAndRouterShapes) {
  for (const auto* model : {"qwen3_5_35b_a3b", "qwen3_6_35b_a3b"}) {
    std::ifstream file(std::string(OPENINFER_QWEN_DIR) + "/" + model +
                       "/config.json");
    const auto cfg = nlohmann::json::parse(file).at("text_config");
    auto get = [&](const char* key) { return cfg.at(key).get<unsigned>(); };
    const unsigned dim = get("head_dim");
    const auto rotary = static_cast<unsigned>(
        dim *
        cfg.at("rope_parameters").at("partial_rotary_factor").get<double>());
    QwenAttention const a{get("num_attention_heads"),
                          get("num_key_value_heads"), dim, rotary,
                          get("max_position_embeddings")};
    QwenDelta const d{get("linear_num_key_heads"),
                      get("linear_num_value_heads"), get("linear_key_head_dim"),
                      get("linear_value_head_dim"),
                      get("linear_conv_kernel_dim")};
    QwenMoe const m{get("num_experts"), get("num_experts_per_tok"),
                    get("hidden_size"), get("moe_intermediate_size")};
    ASSERT_EQ(m.intermediate, get("shared_expert_intermediate_size"));
    const auto kernels = Load(
        {a.Prepare(1), a.Attend(1, true), a.Attend(1, false), a.Gate(1),
         d.Conv(1), d.Delta(1, true), d.Delta(1, false), m.Route(1), m.Group(),
         m.Gemm(1, true), m.Activate(1), m.Gemm(1, false), m.Combine(1)});
    // With one cached position, each output head is its group's value
    // times the sigmoid of its own gate. Exercise the real 256-wide heads.
    const auto& mod = kernels.module();
    const unsigned qn = a.heads * dim;
    const unsigned kn = a.kv_heads * dim;
    const auto qg = Random(2 * qn);
    const auto values = Random(kn);
    const auto q = Zero<B>(qn);
    const auto gate = Zero<B>(qn);
    const auto kc = Zero<B>(64 * kn);
    const auto vc = Zero<B>(64 * kn);
    const auto out = Zero<B>(qn);
    const auto query = Upload(qg);
    const auto key = Upload(Random(kn));
    const auto value = Upload(values);
    const auto qw = Upload(Random(dim));
    const auto kw = Upload(Random(dim));
    const auto freq = Zero<float>(rotary / 2);
    const auto params = Zero<PromptParams>(1);
    const auto pages = Zero<unsigned>((a.max_pos + 63) / 64);
    ASSERT_TRUE(a.Prepare(1)
                    .Launch(mod, stream(), q, gate, kc, vc, query, key, value,
                            qw, kw, freq, params, pages, 1U, 0U, 1.e-6F)
                    .ok());
    ASSERT_TRUE(a.Attend(1, false)
                    .Launch(mod, stream(), out, qn, q, qn, kc, vc,
                            1.F / std::sqrt(float(dim)), params, pages, 1U, 0U)
                    .ok());
    ASSERT_TRUE(a.Gate(1).Launch(mod, stream(), out, gate, qn).ok());
    const auto gated = Read(out);
    for (unsigned j = 0; j < qn; ++j) {
      const auto h = j / dim;
      const auto group = h / (a.heads / a.kv_heads);
      const auto expected = values[group * dim + j % dim].ToFloat() *
                            Sigmoid(qg[(2 * h + 1) * dim + j % dim].ToFloat());
      ASSERT_NEAR(gated[j].ToFloat(), Round(expected), 0.002F);
    }

    // Force a tie spanning all eight warps' worth of expert indices.
    const auto scores = Zero<B>(m.experts);
    const auto ids = Zero<unsigned>(m.top);
    const auto offsets = Zero<unsigned>(m.experts + 2);
    const auto inverse = Zero<unsigned>(m.top);
    const auto source = Zero<unsigned>(m.top + 1);
    const auto probs = Zero<float>(m.top);
    ASSERT_TRUE(m.Route(1).Launch(mod, stream(), ids, probs, scores).ok());
    ASSERT_TRUE(m.Group()
                    .Launch(mod, stream(), offsets, inverse, source, ids, 1U)
                    .ok());
    const auto routed = Read(ids);
    const auto starts = Read(offsets);
    const auto scale = Read(probs);
    for (unsigned j = 0; j < m.top; ++j) {
      ASSERT_EQ(routed[j], j);
      ASSERT_FLOAT_EQ(scale[j], 1.F / float(m.top));
    }
    for (unsigned j = 0; j <= m.experts; ++j) {
      ASSERT_EQ(starts[j], std::min(j, m.top));
    }
    ASSERT_EQ(starts.back(), m.top + 1);

    // The first token of each head uses a unit query and key, beta=1/2
    // and a distinct value. A reset must ignore every element of old state.
    Vec packed(d.Channels());
    for (std::size_t h = 0; h < d.kh; ++h) {
      packed[h * d.k] = packed[(d.kh + h) * d.k] = B::FromFloat(1);
    }
    for (std::size_t h = 0; h < d.vh; ++h) {
      packed[2UL * d.kh * d.k + h * d.v] =
          B::FromFloat(static_cast<float>(h + 1));
    }
    const auto qkv = Upload(packed);
    const auto ab = Zero<B>(d.vh);
    const auto z = Upload(Vec(std::size_t{d.vh} * d.v, B::FromFloat(1)));
    const auto zero = Zero<float>(d.vh);
    const auto norm = Upload(std::vector<float>(d.v, 1.F));
    const auto state =
        Upload(std::vector<float>(std::size_t{d.vh} * d.k * d.v, 13.F));
    const auto seq = Zero<PrefillInstruction>(1);
    const auto linear = Zero<B>(d.vh * d.v);
    ASSERT_TRUE(d.Delta(1, true)
                    .Launch(mod, stream(), linear, state, qkv, ab, ab, zero,
                            zero, z, norm, seq, 1.e-6F)
                    .ok());
    const auto actual = Read(state);
    const auto result = Read(linear);
    for (std::size_t h = 0; h < d.vh; ++h) {
      const float first =
          0.5F * static_cast<float>(h + 1) / std::sqrt(1.0F + 1.e-6F);
      ASSERT_NEAR(actual[h * d.k * d.v], first, 2.e-5F);
      for (unsigned j = 1; j < d.k * d.v; ++j) {
        ASSERT_EQ(actual[h * d.k * d.v + j], 0);
      }
      const float y =
          first / std::sqrt(static_cast<float>(d.k) * (1.0F + 1.e-6F));
      ASSERT_EQ(result[h * d.v].ToFloat(),
                Round(y * Sigmoid(1) / std::sqrt(y * y / float(d.v) + 1.e-6F)));
    }
  }
}

// One expert in the scalar oracle. Round at the same BF16 store boundaries
// as the two projections and the fused activation.
void AccumulateExpert(std::span<const B> input, const Vec& gu, const Vec& down,
                      unsigned expert, unsigned mid, float weight,
                      std::span<float> expected) {
  const auto h = input.size();
  std::vector<float> hidden(mid);
  for (unsigned j = 0; j < mid; ++j) {
    float u = 0;
    float v = 0;
    for (unsigned i = 0; i < h; ++i) {
      const auto idx = (expert * 2 * mid + j) * h + i;
      u += input[i].ToFloat() * gu[idx].ToFloat();
      v += input[i].ToFloat() * gu[idx + mid * h].ToFloat();
    }
    hidden[j] = Round(Round(u) * Sigmoid(Round(u)) * Round(v));
  }
  for (unsigned i = 0; i < h; ++i) {
    float dot = 0;
    for (unsigned j = 0; j < mid; ++j) {
      dot += hidden[j] * down[(expert * h + i) * mid + j].ToFloat();
    }
    expected[i] += weight * Round(dot);
  }
}

TEST_F(QwenTest, ExpertGroupsAndGatedSharedExpert) {
  constexpr unsigned e = 4;
  constexpr unsigned top = 2;
  constexpr unsigned h = 19;
  constexpr unsigned mid = 5;
  constexpr unsigned n = 3;
  constexpr QwenMoe m{e, top, h, mid};
  const auto kernels = Load({m.Route(n), m.Group(), m.Gemm(n, true),
                             m.Activate(n), m.Gemm(n, false), m.Combine(n)});
  const auto& mod = kernels.module();
  Vec logits;
  for (int const v : {2, 2, 0, -1, 1, 0, 3, -2, 2, 0, 2, -1}) {
    logits.push_back(B::FromFloat(static_cast<float>(v)));
  }
  const auto scores = Upload(logits);
  const auto ids = Zero<unsigned>(n * top);
  const auto offsets = Zero<unsigned>(e + 2);
  const auto inverse = Zero<unsigned>(n * top);
  const auto source = Zero<unsigned>(n * (top + 1));
  const auto scale = Zero<float>(n * top);
  ASSERT_TRUE(m.Route(n).Launch(mod, stream(), ids, scale, scores).ok());
  ASSERT_TRUE(
      m.Group().Launch(mod, stream(), offsets, inverse, source, ids, n).ok());
  const std::vector<unsigned> selected{0, 1, 2, 0, 0, 2};
  EXPECT_EQ(Read(ids), selected);
  EXPECT_EQ(Read(offsets), (std::vector<unsigned>{0, 3, 4, 6, 6, 9}));
  EXPECT_EQ(Read(source), (std::vector<unsigned>{0, 1, 2, 0, 1, 2, 0, 1, 2}));
  EXPECT_EQ(Read(inverse), (std::vector<unsigned>{0, 3, 4, 1, 2, 5}));
  const auto probs = Read(scale);
  const auto x = Random(n * h);
  const auto gu = Random((e + 1) * 2 * mid * h);
  const auto down = Random((e + 1) * h * mid);
  const auto g = Random(n);
  auto input = Upload(x);
  auto w1 = Upload(gu);
  auto w2 = Upload(down);
  auto gate = Upload(g);
  constexpr unsigned packed = n * (top + 1);
  auto a = Zero<B>(packed * 2 * mid);
  auto b = Zero<B>(packed * mid);
  auto y = Zero<B>(packed * h);
  auto out = Zero<B>(n * h);
  ASSERT_TRUE(m.Gemm(n, true)
                  .Launch(mod, stream(), a, input, w1, offsets, source)
                  .ok());
  ASSERT_TRUE(m.Activate(n).Launch(mod, stream(), b, a).ok());
  ASSERT_TRUE(
      m.Gemm(n, false).Launch(mod, stream(), y, b, w2, offsets, source).ok());
  ASSERT_TRUE(
      m.Combine(n).Launch(mod, stream(), out, y, inverse, scale, gate).ok());
  const auto result = Read(out);
  for (std::size_t r = 0; r < n; ++r) {
    const float p = Sigmoid(logits[r * e + selected[r * top]].ToFloat() -
                            logits[r * e + selected[r * top + 1]].ToFloat());
    ASSERT_NEAR(probs[r * top], p, 1e-6F);
    ASSERT_NEAR(probs[r * top + 1], 1 - p, 1e-6F);
    std::vector<float> expected(h);
    for (unsigned rank = 0; rank <= top; ++rank) {
      const auto expert = rank == top ? e : selected[r * top + rank];
      const float routed = rank == 0 ? p : 1 - p;
      const float weight = rank == top ? Sigmoid(g[r].ToFloat()) : routed;
      AccumulateExpert(std::span(x).subspan(r * h, h), gu, down, expert, mid,
                       weight, expected);
    }
    for (unsigned i = 0; i < h; ++i) {
      ASSERT_NEAR(result[r * h + i].ToFloat(), Round(expected[i]), 0.002F);
    }
  }
}

struct DeltaOracle {
  static constexpr std::size_t kh = 1;
  static constexpr std::size_t vh = 2;
  static constexpr std::size_t k = 128;
  static constexpr std::size_t v = 128;
  static constexpr std::size_t width = 4;
  static constexpr std::size_t rows = 15;
  static constexpr std::size_t slots = 2;
  static constexpr std::size_t c = 2 * kh * k + vh * v;
  static constexpr QwenDelta plan{kh, vh, k, v, width};

  std::span<const B> x;
  std::span<const B> weight;
  std::span<const B> a;
  std::span<const B> b;
  std::span<const B> z;
  std::span<const float> log_a;
  std::span<const float> bias;
  std::span<const float> norm;
  Vec history = Vec(slots * c * (width - 1), B::FromFloat(17));
  std::vector<float> state = std::vector<float>(slots * vh * k * v, 42);
  Vec expected = Vec(rows * vh * v);
  Vec conv = Vec(rows * c);

  // Use the original unfiltered sequence for the causal window.
  void Convolve(const PrefillInstruction& p, unsigned t) {
    const auto r = p.batch_position + t;
    for (unsigned j = 0; j < c; ++j) {
      float sum = 0;
      for (unsigned w = 0; w < width; ++w) {
        const unsigned lag = width - 1 - w;
        if (lag <= p.position + t) {
          sum +=
              x[(r - lag) * c + j].ToFloat() * weight[j * width + w].ToFloat();
        }
      }
      conv[r * c + j] = B::FromFloat(sum * Sigmoid(sum));
      auto hist =
          std::span(history).subspan((p.slot * c + j) * (width - 1), width - 1);
      for (unsigned w = 1; w < width - 1; ++w) {
        hist[w - 1] = hist[w];
      }
      hist[width - 2] = x[r * c + j];
    }
  }

  void Update(unsigned slot, unsigned r) {
    auto unit = [&](unsigned offset) {
      std::vector<float> u(k);
      float sum = 1.e-6F;
      for (unsigned j = 0; j < k; ++j) {
        u[j] = conv[r * c + offset + j].ToFloat();
        sum += u[j] * u[j];
      }
      for (auto& value : u) {
        value /= std::sqrt(sum);
      }
      return u;
    };
    const auto q = unit(0);
    const auto key = unit(k);
    for (unsigned head = 0; head < vh; ++head) {
      const auto i = r * vh + head;
      const auto decay =
          std::exp(-std::exp(log_a[head]) *
                   std::log1p(std::exp(a[i].ToFloat() + bias[head])));
      auto s = std::span(state).subspan((slot * vh + head) * k * v, k * v);
      std::array<float, v> y{};
      float sq = 0;
      for (unsigned col = 0; col < v; ++col) {
        float mem = 0;
        for (unsigned j = 0; j < k; ++j) {
          s[j * v + col] *= decay;
          mem += key[j] * s[j * v + col];
        }
        const float delta =
            (conv[r * c + 2 * k + head * v + col].ToFloat() - mem) *
            Sigmoid(b[i].ToFloat());
        for (unsigned j = 0; j < k; ++j) {
          s[j * v + col] += key[j] * delta;
          y.at(col) += q[j] * s[j * v + col] / std::sqrt(static_cast<float>(k));
        }
        sq += y.at(col) * y.at(col);
      }
      for (unsigned j = 0; j < v; ++j) {
        const float gate = z[i * v + j].ToFloat();
        expected[i * v + j] =
            B::FromFloat(y.at(j) / std::sqrt(sq / v + 1.e-6F) * norm[j] * gate *
                         Sigmoid(gate));
      }
    }
  }

  void Apply(const PrefillInstruction& p) {
    if (p.position == 0) {
      constexpr auto state_size = vh * k * v;
      constexpr auto history_size = c * (width - 1);
      std::ranges::fill(
          std::span(state).subspan(p.slot * state_size, state_size), 0.F);
      std::ranges::fill(
          std::span(history).subspan(p.slot * history_size, history_size), B{});
    }
    for (unsigned t = 0; t < DecodePrefillLen(p); ++t) {
      Convolve(p, t);
      Update(p.slot, p.batch_position + t);
    }
  }
};

TEST_F(QwenTest, ChunkedPrefillThenDecodeMatchesFullReplay) {
  constexpr auto plan = DeltaOracle::plan;
  constexpr auto rows = DeltaOracle::rows;
  constexpr auto vh = DeltaOracle::vh;
  constexpr auto v = DeltaOracle::v;
  constexpr auto c = DeltaOracle::c;
  constexpr auto width = DeltaOracle::width;
  const auto kernels =
      Load({plan.Conv(2), plan.Delta(2, false), plan.Delta(2, true)});
  const auto& mod = kernels.module();
  const auto x = Random(rows * c);
  const auto weight = Random(c * width);
  const auto a = Random(rows * vh);
  const auto b = Random(rows * vh);
  const auto z = Random(rows * vh * v);
  const std::vector<float> log_a{0.25F, -0.75F};
  const std::vector<float> bias{-0.25F, 0.125F};
  const std::vector<float> norm(v, 1.25F);
  const auto dx = Upload(x);
  const auto dw = Upload(weight);
  const auto da = Upload(a);
  const auto db = Upload(b);
  const auto dz = Upload(z);
  const auto dl = Upload(log_a);
  const auto dt = Upload(bias);
  const auto dn = Upload(norm);
  auto mixed = Zero<B>(rows * c);
  auto out = Zero<B>(rows * vh * v);
  DeltaOracle oracle{x, weight, a, b, z, log_a, bias, norm};
  const auto dh = Upload(oracle.history);
  const auto ds = Upload(oracle.state);
  auto check = [&](const std::vector<PrefillInstruction>& instructions,
                   bool decode) {
    const auto batch = Upload(instructions);
    const auto count = static_cast<unsigned>(instructions.size());
    ASSERT_TRUE(
        plan.Conv(count).Launch(mod, stream(), mixed, dh, dx, dw, batch).ok());
    ASSERT_TRUE(plan.Delta(count, decode)
                    .Launch(mod, stream(), out, ds, mixed, da, db, dl, dt, dz,
                            dn, batch, 1.e-6F)
                    .ok());
    for (const auto& instruction : instructions) {
      oracle.Apply(instruction);
    }
    EXPECT_EQ(Read(dh), oracle.history);
    EXPECT_EQ(Read(mixed), oracle.conv);
    const auto actual = Read(ds);
    for (unsigned j = 0; j < oracle.state.size(); ++j) {
      ASSERT_NEAR(actual[j], oracle.state[j], 2.e-6F) << j;
    }
    const auto output = Read(out);
    for (unsigned j = 0; j < oracle.expected.size(); ++j) {
      ASSERT_NEAR(output[j].ToFloat(), oracle.expected[j].ToFloat(), 0.002F)
          << j;
    }
  };
  check({{1, 9, 0, 0}, {0, 0, 0, 12}}, false);
  check({{0, 0, 1, 13}, {1, 0, 10, 10}}, false);
  check({{1, 0, 11, 11}, {0, 0, 2, 14}}, true);
  const auto chunked = Read(out);
  const auto final_state = Read(ds);
  ASSERT_TRUE(out.clear(stream()).ok());
  check({{0, 2, 0, 12}, {1, 11, 0, 0}}, false);
  const auto replay = Read(out);
  const auto replay_state = Read(ds);
  for (unsigned i = 0; i < chunked.size(); ++i) {
    EXPECT_NEAR(replay[i].ToFloat(), chunked[i].ToFloat(), 0.002F);
  }
  for (unsigned i = 0; i < oracle.state.size(); ++i) {
    EXPECT_NEAR(replay_state[i], final_state[i], 2.e-6F);
  }
  check({{0, 2, 0, 12}, {1, 11, 0, 0}}, false);
  EXPECT_EQ(Read(out), replay);
  EXPECT_EQ(Read(ds), replay_state);
}

std::vector<float> NormalizedRotary(std::span<const B> src, const Vec& w,
                                    const std::vector<float>& freq,
                                    unsigned pos) {
  const auto d = src.size();
  const auto rot = freq.size() * 2;
  float ss = 0;
  for (unsigned j = 0; j < d; ++j) {
    ss += src[j].ToFloat() * src[j].ToFloat();
  }
  std::vector<float> r(d);
  for (unsigned j = 0; j < d; ++j) {
    r[j] = src[j].ToFloat() * (1 + w[j].ToFloat()) /
           std::sqrt(ss / static_cast<float>(d) + 1.e-6F);
  }
  for (unsigned j = 0; j < rot / 2; ++j) {
    const float x = r[j];
    const float y = r[j + rot / 2];
    const float angle = freq[j] * static_cast<float>(pos);
    r[j] = x * std::cos(angle) - y * std::sin(angle);
    r[j + rot / 2] = x * std::sin(angle) + y * std::cos(angle);
  }
  for (auto& t : r) {
    t = Round(t);
  }
  return r;
}

TEST_F(QwenTest, GatedFullAttentionWithPartialRotary) {
  constexpr unsigned rows = 3;
  constexpr unsigned heads = 2;
  constexpr unsigned d = 64;
  constexpr unsigned rot = 16;
  constexpr QwenAttention plan{heads, 1, d, rot, 64};
  const auto kernels = Load({plan.Prepare(rows), plan.Attend(1, true),
                             plan.Attend(rows, false), plan.Gate(rows)});
  const auto& mod = kernels.module();
  const auto qg = Random(rows * heads * 2 * d);
  const auto k = Random(rows * d);
  const auto v = Random(rows * d);
  const auto qw = Random(d);
  const auto kw = Random(d);
  const auto dq = Upload(qg);
  const auto dk = Upload(k);
  const auto dv = Upload(v);
  const auto wq = Upload(qw);
  const auto wk = Upload(kw);
  std::vector<float> freq(rot / 2);
  for (unsigned j = 0; j < rot / 2; ++j) {
    freq[j] = 0.15F * static_cast<float>(j + 1);
  }
  const auto f = Upload(freq);
  std::vector<PromptParams> params(rows);
  for (unsigned i = 0; i < rows; ++i) {
    params[i].position = i;
  }
  const auto batch = Upload(params);
  const auto pre = Upload(std::vector<PrefillInstruction>{{0, 2, 0, 0}});
  const auto pages = Zero<unsigned>(1);
  auto q = Zero<B>(rows * heads * d);
  auto gate = Zero<B>(rows * heads * d);
  auto kc = Zero<B>(64 * d);
  auto vc = Zero<B>(64 * d);
  auto out = Zero<B>(rows * heads * d);
  ASSERT_TRUE(plan.Prepare(rows)
                  .Launch(mod, stream(), q, gate, kc, vc, dq, dk, dv, wq, wk, f,
                          batch, pages, 1U, 0U, 1.e-6F)
                  .ok());
  std::vector<float> expected(std::size_t{rows} * heads * d);
  for (unsigned r = 0; r < rows; ++r) {
    for (unsigned h = 0; h < heads; ++h) {
      const auto base = (std::size_t{r} * heads + h) * d;
      const auto query =
          NormalizedRotary(std::span(qg).subspan(2 * base, d), qw, freq, r);
      float sum = 0;
      std::array<float, d> acc{};
      for (unsigned t = 0; t <= r; ++t) {
        const auto key = NormalizedRotary(
            std::span(k).subspan(std::size_t{t} * d, d), kw, freq, t);
        float dot = 0;
        for (unsigned j = 0; j < d; ++j) {
          dot += query[j] * key[j];
        }
        const auto mass = std::exp(dot / 8);
        sum += mass;
        for (unsigned j = 0; j < d; ++j) {
          acc.at(j) += mass * v[t * d + j].ToFloat();
        }
      }
      for (unsigned j = 0; j < d; ++j) {
        const float ref = Round(Round(acc.at(j) / sum) *
                                Sigmoid(qg[2 * base + d + j].ToFloat()));
        expected[base + j] = ref;
      }
    }
  }
  for (bool const prefill : {true, false}) {
    const auto ptr = prefill ? pre.device_ptr() : batch.device_ptr();
    ASSERT_TRUE(plan.Attend(prefill ? 1 : rows, prefill)
                    .Launch(mod, stream(), out, heads * d, q, heads * d, kc, vc,
                            0.125F, ptr, pages, 1U, 0U)
                    .ok());
    ASSERT_TRUE(plan.Gate(rows)
                    .Launch(mod, stream(), out, gate, rows * heads * d)
                    .ok());
    const auto actual = Read(out);
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
      ASSERT_NEAR(actual[i].ToFloat(), expected[i], 0.002F) << i;
    }
  }
}
}  // namespace
}  // namespace openinfer::kernels
