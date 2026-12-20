// Host bfloat16: the storage type of bf16 model tensors and logits, with
// conversions bit-identical to the Rust `half` crate the reference uses.

#ifndef OPENINFER_BASE_BFLOAT16_H_
#define OPENINFER_BASE_BFLOAT16_H_

#include <bit>
#include <compare>
#include <cstdint>
#include <type_traits>

namespace openinfer::base {

/// \brief A bfloat16 value: the upper half of an IEEE 754 binary32.
///
/// 1 sign bit, 8 exponent bits, 7 mantissa bits. The object is exactly the
/// 16-bit pattern, so device buffers of bf16 can be copied into arrays of
/// `BFloat16` byte for byte.
///
/// Conversions match `half::bf16` 2.6.0 bit for bit:
///   * `FromFloat` rounds to nearest, ties to even. Values past the largest
///     finite bf16 round to infinity. A NaN keeps its sign and the upper
///     mantissa bits and becomes quiet (mantissa bit 0x40 set).
///   * `ToFloat` is exact, except that a signalling NaN becomes quiet.
///
/// Comparisons follow IEEE 754, as `half` does: NaN is unordered and unequal
/// to everything including itself, and +0 equals -0. Arithmetic is not
/// provided; widen with `ToFloat`.
///
/// A trivially copyable value type; all operations are `constexpr` and
/// thread-safe.
class BFloat16 {
 public:
  /// \brief Creates +0.
  constexpr BFloat16() = default;

  /// \brief Reinterprets a 16-bit pattern as a bfloat16.
  ///
  /// \param bits The raw bits: sign, exponent, mantissa from most to least
  ///             significant.
  /// \return     The value with exactly those bits.
  static constexpr BFloat16 FromBits(std::uint16_t bits) {
    BFloat16 value;
    value.bits_ = bits;
    return value;
  }

  /// \brief Rounds a float to the nearest bfloat16, ties to even.
  ///
  /// \param value Any float, including infinities and NaNs.
  /// \return      The rounded value; a NaN input gives a quiet NaN.
  static constexpr BFloat16 FromFloat(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    if ((bits & 0x7fff'ffffU) > 0x7f80'0000U) {
      return FromBits(static_cast<std::uint16_t>((bits >> 16) | 0x0040U));
    }
    // Round up when the discarded half is above the tie, or at the tie with
    // an odd result. A carry into the exponent is the correct next value, up
    // to infinity.
    const std::uint32_t round_bit = 0x0000'8000U;
    const bool round_up =
        (bits & round_bit) != 0 && (bits & ((3 * round_bit) - 1)) != 0;
    return FromBits(
        static_cast<std::uint16_t>((bits >> 16) + (round_up ? 1U : 0U)));
  }

  /// \brief Returns the raw bit pattern.
  ///
  /// \return The 16 bits of the value.
  [[nodiscard]] constexpr std::uint16_t ToBits() const { return bits_; }

  /// \brief Widens to float.
  ///
  /// \return The same value as a float. Exact for every non-NaN; a NaN is
  ///         returned quiet, with its sign and payload kept.
  [[nodiscard]] constexpr float ToFloat() const {
    const std::uint32_t bits = IsNan() ? (bits_ | 0x0040U) : bits_;
    return std::bit_cast<float>(bits << 16);
  }

  /// \brief Reports whether the value is a NaN.
  ///
  /// \return True for any NaN, quiet or signalling, of either sign.
  [[nodiscard]] constexpr bool IsNan() const {
    return (bits_ & 0x7fffU) > 0x7f80U;
  }

  /// \brief IEEE equality: NaN is unequal to everything, +0 equals -0.
  friend constexpr bool operator==(BFloat16 lhs, BFloat16 rhs) {
    return lhs.ToFloat() == rhs.ToFloat();
  }

  /// \brief IEEE ordering: unordered when either side is NaN.
  friend constexpr std::partial_ordering operator<=>(BFloat16 lhs,
                                                     BFloat16 rhs) {
    return lhs.ToFloat() <=> rhs.ToFloat();
  }

 private:
  std::uint16_t bits_ = 0;
};

static_assert(sizeof(BFloat16) == 2);
static_assert(std::is_trivially_copyable_v<BFloat16>);
static_assert(std::is_standard_layout_v<BFloat16>);

}  // namespace openinfer::base

#endif  // OPENINFER_BASE_BFLOAT16_H_
