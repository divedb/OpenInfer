#ifndef OPENINFER_RUNTIME_KERNEL_LAUNCHERS_HOPPER_DENSE_H_
#define OPENINFER_RUNTIME_KERNEL_LAUNCHERS_HOPPER_DENSE_H_

#include <algorithm>

#include "absl/strings/str_cat.h"
#include "openinfer/runtime/kernel_launchers/launch_plan.h"

namespace openinfer::kernels {

// BF16 full-attention launch geometry for the Infire Llama dense path.
// One prefill instruction per grid.y, with at most 64 / group_size rows.
struct HopperDense {
  std::size_t hidden, intermediate, heads, kv_heads, dim, max_pos, pages, vocab;

  std::string Config() const {
    return absl::StrCat("AttentionLayerConfig{0, ", pages, ", 1}");
  }
  LaunchPlan Attention(std::size_t batch, bool prefill) const {
    const auto ratio = heads / kv_heads;
    CHECK_GT(ratio, 0u);
    CHECK_LE(ratio, 8u);
    CHECK_EQ(heads % kv_heads, 0u);
    CHECK_EQ(64 % ratio, 0u);
    CHECK_EQ(dim % 64, 0u);
    const unsigned bn = prefill ? 64 : 8, stages = prefill ? 2 : 3;
    const auto rows = prefill ? 64 / ratio : 1;
    const auto smem =
        (dim * bn + stages * 2 * dim * 64) * 2 + 3 * rows * ratio * 4;
    KernelSpec spec{
        .name = absl::StrCat("flash_attention<SharedMemoryTile<bf16, ", dim,
                             ", ", bn, ", Swizzle::None, Majority::MN>, ",
                             "StackedTile<SharedMemoryTile<bf16, 64, 1, "
                             "Swizzle::Swizzle128B, Majority::K>, ",
                             rows * ratio, ", true>, ",
                             "SharedMemoryTile<bf16, 64, 64, "
                             "Swizzle::Swizzle128B, Majority::K>, ",
                             "SharedMemoryTile<bf16, 64, 64, "
                             "Swizzle::Swizzle128B, Majority::MN>, ",
                             heads, ", ", kv_heads, ", ", dim, ", ", max_pos,
                             ", ", bn, ", ", stages, ", 64, 64, ",
                             prefill ? "true" : "false", ", ", Config(), ">"),
        .smem = smem};
    if (prefill) spec.prefill_batch = rows;
    return {spec, 384, kv_heads, batch};
  }
  LaunchPlan Rms(std::size_t batch) const {
    return {{.name = absl::StrCat(hidden <= 8192 ? "rmsnorm_reg" : "rmsnorm",
                                  "<1, ", hidden, ">")},
            256,
            batch};
  }
  LaunchPlan Gather(std::size_t batch, bool count = false) const {
    return {{.name = absl::StrCat("gather_embeddings<bf16,", hidden, ",", vocab,
                                  ",", count ? "true" : "false", ">")},
            std::min<std::size_t>(1024, hidden / 4),
            batch};
  }
  LaunchPlan Silu(std::size_t batch) const {
    return {{.name = absl::StrCat("silu<", intermediate, ">")},
            256,
            batch,
            (intermediate + 2047) / 2048};
  }
  LaunchPlan Scatter(std::size_t batch) const {
    return {{.name = absl::StrCat("rope_scatter_fused<", dim, ",", heads * dim,
                                  ",", kv_heads * dim, ",", max_pos,
                                  ",false,bf16,", Config(), ">")},
            std::min<std::size_t>(1024, heads * dim / 2),
            1,
            batch};
  }
  LaunchPlan Merge(std::size_t batch, bool prefill) const {
    const auto blocks = (batch + 1023) / 1024;
    CHECK_GT(blocks, 0u);
    KernelSpec spec{
        .name = absl::StrCat(prefill ? "merge_params_prefill" : "merge_params",
                             "<", (max_pos + 63) / 64, ">")};
    if (!prefill && blocks > 1) spec.cluster_size = blocks;
    return {spec, prefill ? 1024 : (batch + blocks - 1) / blocks, blocks};
  }
};
}  // namespace openinfer::kernels
#endif
