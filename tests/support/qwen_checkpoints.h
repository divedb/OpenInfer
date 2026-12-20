#ifndef OPENINFER_TESTS_SUPPORT_QWEN_CHECKPOINTS_H_
#define OPENINFER_TESTS_SUPPORT_QWEN_CHECKPOINTS_H_

#include <array>
#include <string_view>

namespace openinfer::testing {

// The pinned Qwen checkpoints with fixtures under tests/qwen, as listed in
// tools/diff_engines/checkpoints.json.
inline constexpr std::array<std::string_view, 9> kQwenCheckpoints = {
    "qwen3_5_35b_a3b", "qwen3_6_35b_a3b", "qwen3_5_122b_a10b",
    "qwen3_30b_a3b",   "qwen3_235b_a22b", "qwen3_4b",
    "qwen3_8b",        "qwen3_14b",       "qwen3_32b"};

}  // namespace openinfer::testing

#endif  // OPENINFER_TESTS_SUPPORT_QWEN_CHECKPOINTS_H_
