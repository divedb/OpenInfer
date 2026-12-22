#ifndef OPENINFER_RUNTIME_KERNEL_LAUNCHERS_PORTABLE_DENSE_H_
#define OPENINFER_RUNTIME_KERNEL_LAUNCHERS_PORTABLE_DENSE_H_

#include <algorithm>

#include "absl/strings/str_cat.h"
#include "openinfer/runtime/kernel_launchers/launch_plan.h"

namespace openinfer::kernels {

// Raw-pointer kernels use [page,layer,token,head,channel] cache order on
// either device. Prefill grid.y counts instructions, decode grid.y counts rows.
struct PagedAttention {
  unsigned heads, kv_heads, dim, max_pos, pages;
  unsigned chunk = 0, alignment = 1;
  std::string Config() const {
    return absl::StrCat("AttentionLayerConfig{", chunk, ",", pages, ",",
                        alignment, "}");
  }
  LaunchPlan Scatter(unsigned rows, bool norm = false) const {
    return {{.name = absl::StrCat("rope_scatter_fused<", dim, ",", heads * dim,
                                  ",", kv_heads * dim, ",", max_pos, ",",
                                  norm ? "true" : "false", ",bf16,", Config(),
                                  ">")},
            std::min(1024u, heads * dim / 2),
            1,
            rows};
  }
  LaunchPlan Attend(unsigned count, bool prefill,
                    unsigned row_stride = 4) const {
    return {{.name = absl::StrCat(
                 "paged_attention<", heads, ",", kv_heads, ",", dim, ",",
                 max_pos, ",", prefill ? "true" : "false", ",", Config(), ">")},
            128,
            kv_heads,
            count,
            prefill ? row_stride : 1};
  }
};

// The stochastic sampler consumes one global u32 histogram per row.
// Frequencies are indexed by cache slot. Penalties update logits in-place.
struct PortableSampling {
  unsigned vocab;
  static constexpr std::size_t ScratchElements(unsigned rows) {
    return std::size_t{65536} * rows;
  }
  LaunchPlan Sample(unsigned rows) const {
    CHECK_GT(vocab, 0u);
    return {{.name = absl::StrCat("sample<bf16,1,", vocab, ",", vocab, ">")},
            1024,
            1,
            rows};
  }
  LaunchPlan Scatter(unsigned count) const {
    return {{.name = "scatter_sampled_tokens"}, 256, (count + 255) / 256};
  }
};
}  // namespace openinfer::kernels
#endif
