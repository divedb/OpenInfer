// A runtime-sized bitset for slot and page occupancy maps.

#ifndef OPENINFER_BASE_DYNAMIC_BITSET_H_
#define OPENINFER_BASE_DYNAMIC_BITSET_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace openinfer::base {

/// \brief A fixed-length sequence of bits whose length is chosen at runtime.
///
/// All bits start cleared. The length never changes after construction.
/// Ranges are half-open, `[begin, end)`. An index or range outside the set is
/// a programming error and fails a `CHECK`, as the reference's `fixedbitset`
/// panics on it.
///
/// A plain value type: copyable and movable. Not thread-safe; concurrent
/// `const` calls are safe, any mutation needs external synchronization.
class DynamicBitset {
 public:
  /// \brief Creates a set of `size` cleared bits.
  ///
  /// \param size The number of bits. Zero is allowed.
  explicit DynamicBitset(std::size_t size);

  /// \brief Returns the number of bits.
  ///
  /// \return The length given at construction.
  [[nodiscard]] std::size_t size() const { return size_; }

  /// \brief Reports whether a bit is set.
  ///
  /// \param index The bit to read; must be less than `size()`.
  /// \return      True if the bit is set.
  [[nodiscard]] bool Test(std::size_t index) const;

  /// \brief Sets or clears one bit.
  ///
  /// \param index The bit to write; must be less than `size()`.
  /// \param value True to set the bit, false to clear it.
  void Set(std::size_t index, bool value);

  /// \brief Sets or clears every bit in `[begin, end)`.
  ///
  /// An empty range is a no-op.
  ///
  /// \param begin The first bit; must not exceed `end`.
  /// \param end   One past the last bit; must not exceed `size()`.
  /// \param value True to set the bits, false to clear them.
  void SetRange(std::size_t begin, std::size_t end, bool value);

  /// \brief Finds the lowest cleared bit.
  ///
  /// \return The index of the lowest cleared bit, or `std::nullopt` when
  ///         every bit is set (always for an empty set).
  [[nodiscard]] std::optional<std::size_t> FindFirstZero() const;

  /// \brief Reports whether any bit in `[begin, end)` is set.
  ///
  /// \param begin The first bit; must not exceed `end`.
  /// \param end   One past the last bit; must not exceed `size()`.
  /// \return      True if at least one bit in the range is set; false for an
  ///              empty range.
  [[nodiscard]] bool AnyInRange(std::size_t begin, std::size_t end) const;

  /// \brief Counts the cleared bits.
  ///
  /// \return The number of cleared bits in the whole set.
  [[nodiscard]] std::size_t CountZeroes() const;

  /// \brief Reports whether every bit is set.
  ///
  /// \return True if no bit is cleared; true for an empty set.
  [[nodiscard]] bool IsFull() const;

  /// \brief Reports whether every bit is cleared.
  ///
  /// \return True if no bit is set; true for an empty set.
  [[nodiscard]] bool IsClear() const;

  friend bool operator==(const DynamicBitset&, const DynamicBitset&) = default;

 private:
  using Word = std::uint64_t;

  void CheckRange(std::size_t begin, std::size_t end) const;

  std::size_t size_;
  // Bit i lives in words_[i / 64] at position i % 64. Bits at and past
  // size_ in the last word are always zero.
  std::vector<Word> words_;
};

}  // namespace openinfer::base

#endif  // OPENINFER_BASE_DYNAMIC_BITSET_H_
