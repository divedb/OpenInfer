#ifndef OPENINFER_ENGINE_TESTING_FAKE_CACHE_H_
#define OPENINFER_ENGINE_TESTING_FAKE_CACHE_H_

#include <cstdint>
#include <span>
#include <vector>

#include "absl/status/statusor.h"
#include "openinfer/engine/kv_cache_arena.h"
#include "openinfer/engine/kv_geometry.h"

namespace openinfer::engine::testing {

/// Small CPU cache for two FakeExecutors. Addresses on the wire are offsets,
/// never process pointers. Each fake region stores the sampling cursor.
struct FakeCache {
  std::vector<KvCacheArena> arenas;
  std::vector<std::uint8_t> bytes;
  std::size_t slots = 0;

  absl::Status Allocate(std::span<const QwenStageGeometry> stages,
                        std::size_t tp, std::size_t pages,
                        std::size_t slot_count);
  absl::StatusOr<std::span<std::uint8_t>> Region(std::uint64_t address,
                                                 std::uint64_t length);
};

}  // namespace openinfer::engine::testing
#endif  // OPENINFER_ENGINE_TESTING_FAKE_CACHE_H_
