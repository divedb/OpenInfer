// ChaCha20 random number generator, word-for-word compatible with the Rust
// `rand_chacha` 0.9 `ChaCha20Rng` that seeds the reference's samplers.

#ifndef OPENINFER_BASE_CHACHA_RNG_H_
#define OPENINFER_BASE_CHACHA_RNG_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "absl/numeric/int128.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"

namespace openinfer::base {

/// \brief ChaCha20 (20 rounds) stream generator with `rand_chacha` 0.9
/// semantics.
///
/// The output is the ChaCha20 keystream for a 256-bit key, a 64-bit block
/// counter starting at 0 and a zero 64-bit stream id, read as 32-bit words.
/// Words are produced four blocks (64 words) at a time, and every observable
/// detail matches `rand_chacha::ChaCha20Rng` with `rand_core` 0.9.3:
///   * `NextU64` joins two consecutive words, the first as the low half,
///     also across a buffer refill;
///   * `FillBytes` writes words little-endian and discards the unused bytes
///     of the last word it touches;
///   * `GetWordPos` counts consumed words, and `SetWordPos` resumes the
///     stream at any word, so skipping `n` words equals drawing them.
///
/// A copyable value type; copies continue the same stream independently.
/// Not thread-safe: a generator belongs to one sampler at a time.
class ChaCha20Rng {
 public:
  /// The 32-byte key, as `rand_chacha`'s `Seed`.
  using Seed = std::array<std::uint8_t, 32>;

  /// \brief Creates a generator from a 32-byte key (`from_seed`).
  ///
  /// \param seed The key; bytes are read as eight little-endian words.
  /// \return     A generator at word position 0.
  static ChaCha20Rng FromSeed(const Seed& seed);

  /// \brief Creates a generator from a 64-bit seed (`seed_from_u64`).
  ///
  /// The key is expanded from `seed` with `rand_core` 0.9.3's PCG32 step,
  /// so equal seeds give the reference's stream.
  ///
  /// \param seed Any value; the request's `seed` field.
  /// \return     A generator at word position 0.
  static ChaCha20Rng SeedFromU64(std::uint64_t seed);

  /// \brief Creates a generator keyed with 32 bytes of OS entropy
  /// (`from_os_rng`).
  ///
  /// \return The generator, or the `getrandom` failure as a status (the
  ///         reference panics instead).
  static absl::StatusOr<ChaCha20Rng> FromOsRng();

  /// \brief Returns the next word of the stream.
  ///
  /// \return The word; the position advances by one.
  std::uint32_t NextU32();

  /// \brief Returns the next two words as one value, the first word low.
  ///
  /// \return The value; the position advances by two.
  std::uint64_t NextU64();

  /// \brief Fills `out` with stream bytes, each word little-endian.
  ///
  /// Consumes `ceil(out.size() / 4)` words; the bytes of the last word that
  /// do not fit are discarded.
  ///
  /// \param out The bytes to overwrite; may be empty.
  void FillBytes(absl::Span<std::uint8_t> out);

  /// \brief Returns the number of words consumed so far.
  ///
  /// \return The word position; at most 2^68.
  [[nodiscard]] absl::uint128 GetWordPos() const;

  /// \brief Moves to a word position, as if exactly that many words had been
  /// drawn since seeding.
  ///
  /// Generates the four blocks starting at the containing block. Positions
  /// beyond 2^68 wrap the block counter, as in `rand_chacha`.
  ///
  /// \param word_pos The word to read next.
  void SetWordPos(absl::uint128 word_pos);

  /// \brief Returns the key.
  ///
  /// \return The 32 bytes given to `FromSeed`, or expanded by `SeedFromU64`.
  [[nodiscard]] Seed GetSeed() const;

  /// \brief Equal when the key and the word position are equal, so both
  /// generators produce the same future output (`rand_chacha`'s
  /// `PartialEq`).
  friend bool operator==(const ChaCha20Rng& lhs, const ChaCha20Rng& rhs);

 private:
  static constexpr std::size_t kBlockWords = 16;
  static constexpr std::size_t kBufferBlocks = 4;
  static constexpr std::size_t kBufferWords = kBlockWords * kBufferBlocks;

  explicit ChaCha20Rng(const Seed& seed);

  // Generates the blocks [block_pos_, block_pos_ + 4) into buffer_ and
  // advances block_pos_ past them.
  void Refill();

  // The buffer as a span, for runtime indexing.
  [[nodiscard]] std::span<const std::uint32_t, kBufferWords> Buffer() const {
    return buffer_;
  }

  std::array<std::uint32_t, 8> key_{};
  // The counter of the next block to generate; the buffer holds the four
  // blocks before it once anything was generated.
  std::uint64_t block_pos_ = 0;
  std::array<std::uint32_t, kBufferWords> buffer_{};
  // Next word in buffer_; kBufferWords means empty.
  std::size_t index_ = kBufferWords;
};

}  // namespace openinfer::base

#endif  // OPENINFER_BASE_CHACHA_RNG_H_
