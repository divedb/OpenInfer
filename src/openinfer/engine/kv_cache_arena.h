#ifndef OPENINFER_ENGINE_KV_CACHE_ARENA_H_
#define OPENINFER_ENGINE_KV_CACHE_ARENA_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace openinfer::engine {

// usize multiplication with overflow, as the reference's checked_mul.
constexpr std::optional<std::size_t> CheckedMul(std::size_t a, std::size_t b) {
  if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
    return std::nullopt;
  }
  return a * b;
}

/// \brief One GPU KV-cache allocation registered for disaggregated
/// transfers.
///
/// A plain value: trivially copyable. The export, synchronisation,
/// visibility and import hooks of `ModelExecutor` hand these between the
/// prefill and decode roles of the transfer protocol.
struct KvCacheArena {
  /// Owning tensor-parallel rank of the allocation.
  std::size_t rank = 0;
  /// Base device address.
  std::uint64_t address = 0;
  /// Allocation length in bytes.
  std::size_t length = 0;
  /// Stride of one page in bytes.
  std::size_t page_bytes = 0;

  /// Optional contiguous per-slot state allocation, local to this rank.
  std::uint64_t state_address = 0;
  std::size_t state_length = 0;

  /// Bounds-check a complete slot, including the end of the last region.
  [[nodiscard]] std::optional<std::uint64_t> StateAddress(
      std::size_t slot, std::size_t stride) const {
    if (state_address == 0 || stride == 0 || state_length % stride != 0 ||
        slot >= state_length / stride ||
        state_address >
            std::numeric_limits<std::uint64_t>::max() - state_length) {
      return std::nullopt;
    }
    return state_address + slot * stride;
  }

  /// \brief Returns the number of whole pages in the arena.
  ///
  /// \return `length / page_bytes`, zero when the stride is zero.
  [[nodiscard]] std::size_t PageCount() const {
    if (page_bytes == 0) {
      return 0;
    }
    return length / page_bytes;
  }

  /// \brief Returns the address of a physical page.
  ///
  /// \param physical_page A page index inside the arena.
  /// \return              The page address, or nullopt when the index is
  ///                      out of range or the address overflows.
  [[nodiscard]] std::optional<std::uint64_t> PageAddress(
      std::size_t physical_page) const {
    if (physical_page >= PageCount() || address == 0 ||
        address > std::numeric_limits<std::uint64_t>::max() - length) {
      return std::nullopt;
    }
    const std::optional<std::size_t> offset =
        CheckedMul(physical_page, page_bytes);
    if (!offset.has_value() ||
        *offset > std::numeric_limits<std::uint64_t>::max() - address) {
      return std::nullopt;
    }
    return address + static_cast<std::uint64_t>(*offset);
  }

  bool operator==(const KvCacheArena&) const = default;
};

}  // namespace openinfer::engine

#endif  // OPENINFER_ENGINE_KV_CACHE_ARENA_H_
