#include "openinfer/engine/testing/fake_cache.h"

namespace openinfer::engine::testing {

absl::Status FakeCache::Allocate(std::span<const QwenStageGeometry> stages,
                                 std::size_t tp, std::size_t pages,
                                 std::size_t slot_count) {
  constexpr std::size_t limit = 256U << 20;
  std::size_t offset = 4096;
  slots = slot_count;
  for (const auto& stage : stages) {
    if (stage.conv_bytes > limit || stage.recurrent_bytes > limit) {
      return absl::ResourceExhaustedError("fake state exceeds 256 MiB");
    }
    const auto kv = CheckedMul(stage.page_bytes, pages);
    const auto state =
        CheckedMul(stage.conv_bytes + stage.recurrent_bytes, slots);
    for (std::size_t rank = 0; rank < tp; ++rank) {
      if (!kv || !state || *kv > limit - offset ||
          *state > limit - offset - *kv) {
        return absl::ResourceExhaustedError(
            "fake cache exceeds 256 MiB; use a small test model");
      }
      arenas.push_back({arenas.size(), offset, *kv, stage.page_bytes,
                        *state ? offset + *kv : 0, *state});
      offset += *kv + *state;
    }
  }
  bytes.resize(offset);
  return absl::OkStatus();
}

absl::StatusOr<std::span<std::uint8_t>> FakeCache::Region(
    std::uint64_t address, std::uint64_t length) {
  if (!length || address < 4096 || address > bytes.size() ||
      length > bytes.size() - address) {
    return absl::InvalidArgumentError("invalid fake cache region");
  }
  return std::span(bytes).subspan(address, length);
}

}  // namespace openinfer::engine::testing
