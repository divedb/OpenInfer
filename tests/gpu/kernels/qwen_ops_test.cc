#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <random>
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
float Sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

class QwenTest : public ::testing::Test {
 protected:
  void SetUp() override {
    OPENINFER_REQUIRE_GPU();
    core = runtime::CudaContextCore::New(0).value();
  }
  const cuda::Stream& stream() { return core.main_stream(); }
  Vec Random(unsigned n) {
    Vec v(n);
    for (auto& x : v)
      x = B::FromFloat(std::uniform_real_distribution<float>(-0.6F, 0.6F)(rng));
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
    for (const auto& p : plans) specs.push_back(p.spec);
    return runtime::CudaKernels::Load(
               jit::KernelCompiler::Create("qwen", specs).value(),
               core.device())
        .value();
  }
  runtime::CudaContextCore core;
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
    QwenAttention a{get("num_attention_heads"), get("num_key_value_heads"), dim,
                    rotary, get("max_position_embeddings")};
    QwenDelta d{get("linear_num_key_heads"), get("linear_num_value_heads"),
                get("linear_key_head_dim"), get("linear_value_head_dim"),
                get("linear_conv_kernel_dim")};
    QwenMoe m{get("num_experts"), get("num_experts_per_tok"),
              get("hidden_size"), get("moe_intermediate_size")};
    ASSERT_EQ(m.intermediate, get("shared_expert_intermediate_size"));
    const auto kernels = Load(
        {a.Prepare(1), a.Attend(1, true), a.Attend(1, false), a.Gate(1),
         d.Conv(1), d.Delta(1, true), d.Delta(1, false), m.Route(1), m.Group(),
         m.Gemm(1, true), m.Activate(1), m.Gemm(1, false), m.Combine(1)});
    // With one cached position, each output head is its group's value
    // times the sigmoid of its own gate. Exercise the real 256-wide heads.
    const auto& mod = kernels.module();
    const unsigned qn = a.heads * dim, kn = a.kv_heads * dim;
    const auto qg = Random(2 * qn), values = Random(kn);
    const auto q = Zero<B>(qn), gate = Zero<B>(qn), kc = Zero<B>(64 * kn),
               vc = Zero<B>(64 * kn), out = Zero<B>(qn);
    const auto query = Upload(qg), key = Upload(Random(kn)),
               value = Upload(values);
    const auto qw = Upload(Random(dim)), kw = Upload(Random(dim));
    const auto freq = Zero<float>(rotary / 2);
    const auto params = Zero<PromptParams>(1);
    const auto pages = Zero<unsigned>((a.max_pos + 63) / 64);
    ASSERT_TRUE(a.Prepare(1)
                    .Launch(mod, stream(), q, gate, kc, vc, query, key, value,
                            qw, kw, freq, params, pages, 1u, 0u, 1.e-6F)
                    .ok());
    ASSERT_TRUE(a.Attend(1, false)
                    .Launch(mod, stream(), out, qn, q, qn, kc, vc,
                            1.f / std::sqrt(float(dim)), params, pages, 1u, 0u)
                    .ok());
    ASSERT_TRUE(a.Gate(1).Launch(mod, stream(), out, gate, qn).ok());
    const auto gated = Read(out);
    for (unsigned j = 0; j < qn; ++j) {
      const auto h = j / dim, group = h / (a.heads / a.kv_heads);
      const auto expected = values[group * dim + j % dim].ToFloat() *
                            Sigmoid(qg[(2 * h + 1) * dim + j % dim].ToFloat());
      ASSERT_NEAR(gated[j].ToFloat(), Round(expected), 0.002F);
    }

    // Force a tie spanning all eight warps' worth of expert indices.
    const auto scores = Zero<B>(m.experts);
    const auto ids = Zero<unsigned>(m.top),
               offsets = Zero<unsigned>(m.experts + 2),
               inverse = Zero<unsigned>(m.top),
               source = Zero<unsigned>(m.top + 1);
    const auto probs = Zero<float>(m.top);
    ASSERT_TRUE(m.Route(1).Launch(mod, stream(), ids, probs, scores).ok());
    ASSERT_TRUE(m.Group()
                    .Launch(mod, stream(), offsets, inverse, source, ids, 1u)
                    .ok());
    const auto routed = Read(ids), starts = Read(offsets);
    const auto scale = Read(probs);
    for (unsigned j = 0; j < m.top; ++j) {
      ASSERT_EQ(routed[j], j);
      ASSERT_FLOAT_EQ(scale[j], 1.f / float(m.top));
    }
    for (unsigned j = 0; j <= m.experts; ++j)
      ASSERT_EQ(starts[j], std::min(j, m.top));
    ASSERT_EQ(starts.back(), m.top + 1);

    // The first token of each head uses a unit query and key, beta=1/2
    // and a distinct value. A reset must ignore every element of old state.
    Vec packed(d.Channels());
    for (std::size_t h = 0; h < d.kh; ++h) {
      packed[h * d.k] = packed[(d.kh + h) * d.k] = B::FromFloat(1);
    }
    for (std::size_t h = 0; h < d.vh; ++h)
      packed[2UL * d.kh * d.k + h * d.v] = B::FromFloat(float(h + 1));
    const auto qkv = Upload(packed), ab = Zero<B>(d.vh),
               z = Upload(Vec(std::size_t{d.vh} * d.v, B::FromFloat(1)));
    const auto zero = Zero<float>(d.vh),
               norm = Upload(std::vector<float>(d.v, 1.f));
    const auto state =
        Upload(std::vector<float>(std::size_t{d.vh} * d.k * d.v, 13.f));
    const auto seq = Zero<PrefillInstruction>(1);
    const auto linear = Zero<B>(d.vh * d.v);
    ASSERT_TRUE(d.Delta(1, true)
                    .Launch(mod, stream(), linear, state, qkv, ab, ab, zero,
                            zero, z, norm, seq, 1.e-6F)
                    .ok());
    const auto actual = Read(state);
    const auto result = Read(linear);
    for (std::size_t h = 0; h < d.vh; ++h) {
      const float first = 0.5F * float(h + 1) / std::sqrt(1.0F + 1.e-6F);
      ASSERT_NEAR(actual[h * d.k * d.v], first, 2.e-5F);
      for (unsigned j = 1; j < d.k * d.v; ++j)
        ASSERT_EQ(actual[h * d.k * d.v + j], 0);
      const float y = first / std::sqrt(float(d.k) * (1.0F + 1.e-6F));
      ASSERT_EQ(result[h * d.v].ToFloat(),
                Round(y * Sigmoid(1) / std::sqrt(y * y / float(d.v) + 1.e-6F)));
    }
  }
}

TEST_F(QwenTest, ExpertGroupsAndGatedSharedExpert) {
  constexpr unsigned e = 4, top = 2, h = 19, mid = 5, n = 3;
  constexpr QwenMoe m{e, top, h, mid};
  const auto kernels = Load({m.Route(n), m.Group(), m.Gemm(n, true),
                             m.Activate(n), m.Gemm(n, false), m.Combine(n)});
  const auto& mod = kernels.module();
  Vec logits;
  for (int v : {2, 2, 0, -1, 1, 0, 3, -2, 2, 0, 2, -1})
    logits.push_back(B::FromFloat(static_cast<float>(v)));
  const auto scores = Upload(logits);
  const auto ids = Zero<unsigned>(n * top), offsets = Zero<unsigned>(e + 2),
             inverse = Zero<unsigned>(n * top),
             source = Zero<unsigned>(n * (top + 1));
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
  const auto x = Random(n * h), gu = Random((e + 1) * 2 * mid * h),
             down = Random((e + 1) * h * mid), g = Random(n);
  auto input = Upload(x), w1 = Upload(gu), w2 = Upload(down), gate = Upload(g);
  constexpr unsigned packed = n * (top + 1);
  auto a = Zero<B>(packed * 2 * mid), b = Zero<B>(packed * mid),
       y = Zero<B>(packed * h), out = Zero<B>(n * h);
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
      const float weight =
          rank == top ? Sigmoid(g[r].ToFloat()) : (rank == 0 ? p : 1 - p);
      std::vector<float> hidden(mid);
      for (unsigned j = 0; j < mid; ++j) {
        float u = 0, v = 0;
        for (unsigned i = 0; i < h; ++i) {
          const auto idx = (expert * 2 * mid + j) * h + i;
          u += x[r * h + i].ToFloat() * gu[idx].ToFloat();
          v += x[r * h + i].ToFloat() * gu[idx + mid * h].ToFloat();
        }
        hidden[j] = Round(Round(u) * Sigmoid(Round(u)) * Round(v));
      }
      for (unsigned i = 0; i < h; ++i) {
        float dot = 0;
        for (unsigned j = 0; j < mid; ++j)
          dot += hidden[j] * down[(expert * h + i) * mid + j].ToFloat();
        expected[i] += weight * Round(dot);
      }
    }
    for (unsigned i = 0; i < h; ++i)
      ASSERT_NEAR(result[r * h + i].ToFloat(), Round(expected[i]), 0.002F);
  }
}

TEST_F(QwenTest, ChunkedPrefillThenDecodeMatchesFullReplay) {
  constexpr std::size_t kh = 1, vh = 2, k = 128, v = 128, width = 4, rows = 15,
                        slots = 2;
  constexpr std::size_t c = 2 * kh * k + vh * v;
  constexpr QwenDelta plan{kh, vh, k, v, width};
  const auto kernels =
      Load({plan.Conv(2), plan.Delta(2, false), plan.Delta(2, true)});
  const auto& mod = kernels.module();
  const auto x = Random(rows * c), weight = Random(c * width),
             a = Random(rows * vh), b = Random(rows * vh),
             z = Random(rows * vh * v);
  const std::vector<float> log_a{0.25F, -0.75F}, bias{-0.25F, 0.125F},
      norm(v, 1.25F);
  const auto dx = Upload(x), dw = Upload(weight), da = Upload(a),
             db = Upload(b), dz = Upload(z);
  const auto dl = Upload(log_a), dt = Upload(bias), dn = Upload(norm);
  auto mixed = Zero<B>(rows * c), out = Zero<B>(rows * vh * v);
  Vec history(slots * c * (width - 1), B::FromFloat(17));
  std::vector<float> state(slots * vh * k * v, 42);
  const auto dh = Upload(history);
  const auto ds = Upload(state);
  Vec expected(rows * vh * v), conv(rows * c);
  // Scalar oracle uses the original unfiltered sequence for the causal window.
  auto check = [&](std::vector<PrefillInstruction> instructions, bool decode) {
    const auto batch = Upload(instructions);
    const auto count = static_cast<unsigned>(instructions.size());
    ASSERT_TRUE(
        plan.Conv(count).Launch(mod, stream(), mixed, dh, dx, dw, batch).ok());
    ASSERT_TRUE(plan.Delta(count, decode)
                    .Launch(mod, stream(), out, ds, mixed, da, db, dl, dt, dz,
                            dn, batch, 1.e-6F)
                    .ok());
    for (const auto& p : instructions) {
      if (p.position == 0) {
        std::fill_n(state.data() + p.slot * vh * k * v, vh * k * v, 0.f);
        std::fill_n(history.data() + p.slot * c * (width - 1), c * (width - 1),
                    B{});
      }
      for (unsigned t = 0; t < DecodePrefillLen(p); ++t) {
        const auto r = p.batch_position + t;
        for (unsigned j = 0; j < c; ++j) {
          float sum = 0;
          for (unsigned w = 0; w < width; ++w) {
            const unsigned lag = width - 1 - w;
            if (lag <= p.position + t)
              sum += x[(r - lag) * c + j].ToFloat() *
                     weight[j * width + w].ToFloat();
          }
          conv[r * c + j] = B::FromFloat(sum * Sigmoid(sum));
          auto* hist = history.data() + (p.slot * c + j) * (width - 1);
          for (unsigned w = 1; w < width - 1; ++w) hist[w - 1] = hist[w];
          hist[width - 2] = x[r * c + j];
        }
        auto unit = [&](unsigned offset) {
          std::vector<float> u(k);
          float sum = 1.e-6F;
          for (unsigned j = 0; j < k; ++j) {
            u[j] = conv[r * c + offset + j].ToFloat();
            sum += u[j] * u[j];
          }
          for (auto& value : u) value /= std::sqrt(sum);
          return u;
        };
        const auto q = unit(0), key = unit(k);
        for (unsigned head = 0; head < vh; ++head) {
          const auto i = r * vh + head;
          const auto decay =
              std::exp(-std::exp(log_a[head]) *
                       std::log1p(std::exp(a[i].ToFloat() + bias[head])));
          float* s = state.data() + (p.slot * vh + head) * k * v;
          float y[v] = {};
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
              y[col] += q[j] * s[j * v + col] / std::sqrt(float(k));
            }
            sq += y[col] * y[col];
          }
          for (unsigned j = 0; j < v; ++j) {
            const float gate = z[i * v + j].ToFloat();
            expected[i * v + j] =
                B::FromFloat(y[j] / std::sqrt(sq / v + 1.e-6F) * norm[j] *
                             gate * Sigmoid(gate));
          }
        }
      }
    }
    EXPECT_EQ(Read(dh), history);
    EXPECT_EQ(Read(mixed), conv);
    const auto actual = Read(ds);
    for (unsigned j = 0; j < state.size(); ++j)
      ASSERT_NEAR(actual[j], state[j], 2.e-6F) << j;
    const auto output = Read(out);
    for (unsigned j = 0; j < expected.size(); ++j)
      ASSERT_NEAR(output[j].ToFloat(), expected[j].ToFloat(), 0.002F) << j;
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
  for (unsigned i = 0; i < chunked.size(); ++i)
    EXPECT_NEAR(replay[i].ToFloat(), chunked[i].ToFloat(), 0.002F);
  for (unsigned i = 0; i < state.size(); ++i)
    EXPECT_NEAR(replay_state[i], final_state[i], 2.e-6F);
  check({{0, 2, 0, 12}, {1, 11, 0, 0}}, false);
  EXPECT_EQ(Read(out), replay);
  EXPECT_EQ(Read(ds), replay_state);
}

TEST_F(QwenTest, GatedFullAttentionWithPartialRotary) {
  constexpr unsigned rows = 3, heads = 2, d = 64, rot = 16;
  constexpr QwenAttention plan{heads, 1, d, rot, 64};
  const auto kernels = Load({plan.Prepare(rows), plan.Attend(1, true),
                             plan.Attend(rows, false), plan.Gate(rows)});
  const auto& mod = kernels.module();
  const auto qg = Random(rows * heads * 2 * d), k = Random(rows * d),
             v = Random(rows * d), qw = Random(d), kw = Random(d);
  const auto dq = Upload(qg), dk = Upload(k), dv = Upload(v), wq = Upload(qw),
             wk = Upload(kw);
  std::vector<float> freq(rot / 2);
  for (unsigned j = 0; j < rot / 2; ++j) freq[j] = 0.15F * float(j + 1);
  const auto f = Upload(freq);
  std::vector<PromptParams> params(rows);
  for (unsigned i = 0; i < rows; ++i) params[i].position = i;
  const auto batch = Upload(params);
  const auto pre = Upload(std::vector<PrefillInstruction>{{0, 2, 0, 0}});
  const auto pages = Zero<unsigned>(1);
  auto q = Zero<B>(rows * heads * d), gate = Zero<B>(rows * heads * d),
       kc = Zero<B>(64 * d), vc = Zero<B>(64 * d),
       out = Zero<B>(rows * heads * d);
  ASSERT_TRUE(plan.Prepare(rows)
                  .Launch(mod, stream(), q, gate, kc, vc, dq, dk, dv, wq, wk, f,
                          batch, pages, 1u, 0u, 1.e-6F)
                  .ok());
  auto rotate = [&](const B* src, const Vec& w, unsigned pos) {
    float ss = 0;
    for (unsigned j = 0; j < d; ++j) ss += src[j].ToFloat() * src[j].ToFloat();
    std::vector<float> r(d);
    for (unsigned j = 0; j < d; ++j)
      r[j] =
          src[j].ToFloat() * (1 + w[j].ToFloat()) / std::sqrt(ss / d + 1.e-6F);
    for (unsigned j = 0; j < rot / 2; ++j) {
      float x = r[j], y = r[j + rot / 2], angle = freq[j] * float(pos);
      r[j] = x * std::cos(angle) - y * std::sin(angle);
      r[j + rot / 2] = x * std::sin(angle) + y * std::cos(angle);
    }
    for (auto& t : r) t = Round(t);
    return r;
  };
  for (bool prefill : {true, false}) {
    const auto ptr = prefill ? pre.device_ptr() : batch.device_ptr();
    ASSERT_TRUE(plan.Attend(prefill ? 1 : rows, prefill)
                    .Launch(mod, stream(), out, heads * d, q, heads * d, kc, vc,
                            0.125F, ptr, pages, 1u, 0u)
                    .ok());
    ASSERT_TRUE(plan.Gate(rows)
                    .Launch(mod, stream(), out, gate, rows * heads * d)
                    .ok());
    const auto actual = Read(out);
    for (unsigned r = 0; r < rows; ++r)
      for (unsigned h = 0; h < heads; ++h) {
        const auto base = (std::size_t{r} * heads + h) * d;
        const auto query = rotate(qg.data() + 2 * base, qw, r);
        float sum = 0, acc[d] = {};
        for (unsigned t = 0; t <= r; ++t) {
          const auto key = rotate(k.data() + std::size_t{t} * d, kw, t);
          float dot = 0;
          for (unsigned j = 0; j < d; ++j) dot += query[j] * key[j];
          const auto mass = std::exp(dot / 8);
          sum += mass;
          for (unsigned j = 0; j < d; ++j)
            acc[j] += mass * v[t * d + j].ToFloat();
        }
        for (unsigned j = 0; j < d; ++j) {
          const float ref = Round(Round(acc[j] / sum) *
                                  Sigmoid(qg[2 * base + d + j].ToFloat()));
          ASSERT_NEAR(actual[base + j].ToFloat(), ref, 0.002F);
        }
      }
  }
}
}  // namespace
}  // namespace openinfer::kernels
