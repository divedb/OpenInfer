#ifndef OPENINFER_RUNTIME_KERNEL_LAUNCHERS_QWEN_H_
#define OPENINFER_RUNTIME_KERNEL_LAUNCHERS_QWEN_H_

#include "absl/strings/str_cat.h"
#include "openinfer/runtime/kernel_launchers/portable_dense.h"

namespace openinfer::kernels {

// All buffers are contiguous. Launch on the caller's stream in declaration
// order. Layers select their own state and weights before calling these plans.
struct QwenAttention {
  unsigned heads, kv_heads, dim, rotary, max_pos;
  LaunchPlan Prepare(unsigned rows) const {
    CHECK_GT(rotary, 0u);
    return {{.name = absl::StrCat("qwen_prepare<", heads, ",", kv_heads, ",",
                                  dim, ",", rotary, ",", max_pos, ">")},
            128,
            heads + kv_heads,
            rows};
  }
  LaunchPlan Attend(unsigned count, bool prefill) const {
    return PagedAttention{heads, kv_heads, dim, max_pos, 0}.Attend(count,
                                                                   prefill);
  }
  LaunchPlan Gate(unsigned rows) const {
    return {{.name = "qwen_gate"},
            256,
            (std::size_t(rows) * heads * dim + 255) / 256};
  }
};

struct QwenDelta {
  unsigned kh, vh, k, v, width;
  unsigned Channels() const { return 2 * kh * k + vh * v; }
  LaunchPlan Conv(unsigned sequences) const {
    return {{.name = absl::StrCat("qwen_conv<", Channels(), ",", width, ">")},
            256,
            (Channels() + 255) / 256,
            sequences};
  }
  // Decode accepts one encoded length-one instruction per distinct slot.
  LaunchPlan Delta(unsigned sequences, bool decode) const {
    return {{.name = absl::StrCat("qwen_delta<", kh, ",", vh, ",", k, ",", v,
                                  ",", decode ? "true" : "false", ">")},
            v,
            vh,
            sequences};
  }
};

struct QwenMoe {
  unsigned experts, top, hidden, intermediate;
  LaunchPlan Route(unsigned rows) const {
    return {{.name = absl::StrCat("qwen_route<", experts, ",", top, ">")},
            32,
            rows};
  }
  LaunchPlan Group() const {
    CHECK_LE(experts, 1024u);
    return {{.name = absl::StrCat("qwen_group<", experts, ",", top, ">")},
            experts};
  }
  // Weights include one extra shared expert. Gate/up and down have the
  // same packed row offsets, even when some routed groups are empty.
  LaunchPlan Gemm(unsigned rows, bool gate_up) const {
    const unsigned n = gate_up ? 2 * intermediate : hidden;
    const unsigned k = gate_up ? hidden : intermediate;
    const auto tiles = (std::size_t(rows) * (top + 1) + 15) / 16 + experts;
    return {{.name = absl::StrCat("qwen_grouped_gemm<", experts, ",", k, ",", n,
                                  ",", gate_up ? "true" : "false", ">")},
            256,
            (n + 15) / 16,
            tiles};
  }
  LaunchPlan Activate(unsigned rows) const {
    return {{.name = absl::StrCat("qwen_expert_silu<", intermediate, ">")},
            256,
            rows * (top + 1)};
  }
  LaunchPlan Combine(unsigned rows) const {
    return {{.name = absl::StrCat("qwen_combine<", hidden, ",", top, ">")},
            256,
            rows};
  }
};

}  // namespace openinfer::kernels
#endif
