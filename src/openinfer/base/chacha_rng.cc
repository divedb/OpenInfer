#include "openinfer/base/chacha_rng.h"

#include <sys/random.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>

#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"

namespace openinfer::base {
namespace {

// "expand 32-byte k".
constexpr std::array<std::uint32_t, 4> kConstants = {0x6170'7865, 0x3320'646e,
                                                     0x7962'2d32, 0x6b20'6574};
constexpr int kDoubleRounds = 10;

template <std::size_t A, std::size_t B, std::size_t C, std::size_t D>
constexpr void QuarterRound(std::array<std::uint32_t, 16>& x) {
  std::get<A>(x) += std::get<B>(x);
  std::get<D>(x) = std::rotl(std::get<D>(x) ^ std::get<A>(x), 16);
  std::get<C>(x) += std::get<D>(x);
  std::get<B>(x) = std::rotl(std::get<B>(x) ^ std::get<C>(x), 12);
  std::get<A>(x) += std::get<B>(x);
  std::get<D>(x) = std::rotl(std::get<D>(x) ^ std::get<A>(x), 8);
  std::get<C>(x) += std::get<D>(x);
  std::get<B>(x) = std::rotl(std::get<B>(x) ^ std::get<C>(x), 7);
}

// One ChaCha20 block: key, 64-bit counter, zero 64-bit nonce.
void Block(std::span<const std::uint32_t, 8> key, std::uint64_t counter,
           std::span<std::uint32_t, 16> out) {
  std::array<std::uint32_t, 16> input{};
  std::ranges::copy(kConstants, input.begin());
  std::ranges::copy(key, input.begin() + 4);
  input[12] = static_cast<std::uint32_t>(counter);
  input[13] = static_cast<std::uint32_t>(counter >> 32);

  std::array<std::uint32_t, 16> x = input;
  for (int round = 0; round < kDoubleRounds; ++round) {
    QuarterRound<0, 4, 8, 12>(x);
    QuarterRound<1, 5, 9, 13>(x);
    QuarterRound<2, 6, 10, 14>(x);
    QuarterRound<3, 7, 11, 15>(x);
    QuarterRound<0, 5, 10, 15>(x);
    QuarterRound<1, 6, 11, 12>(x);
    QuarterRound<2, 7, 8, 13>(x);
    QuarterRound<3, 4, 9, 14>(x);
  }
  std::ranges::transform(x, input, out.begin(), std::plus<>());
}

// rand_core 0.9.3 SeedableRng::seed_from_u64: one PCG32 step per word.
std::uint32_t Pcg32(std::uint64_t& state) {
  constexpr std::uint64_t kMul = 6364136223846793005ULL;
  constexpr std::uint64_t kInc = 11634580027462260723ULL;
  state = (state * kMul) + kInc;
  const auto xorshifted =
      static_cast<std::uint32_t>(((state >> 18) ^ state) >> 27);
  const auto rot = static_cast<int>(state >> 59);
  return std::rotr(xorshifted, rot);
}

}  // namespace

ChaCha20Rng::ChaCha20Rng(const Seed& seed) {
  const std::span<const std::uint8_t> bytes(seed);
  const std::span<std::uint32_t> key(key_);
  for (std::size_t i = 0; i < key.size(); ++i) {
    key[i] = static_cast<std::uint32_t>(bytes[4 * i]) |
             (static_cast<std::uint32_t>(bytes[(4 * i) + 1]) << 8) |
             (static_cast<std::uint32_t>(bytes[(4 * i) + 2]) << 16) |
             (static_cast<std::uint32_t>(bytes[(4 * i) + 3]) << 24);
  }
}

ChaCha20Rng ChaCha20Rng::FromSeed(const Seed& seed) {
  return ChaCha20Rng(seed);
}

ChaCha20Rng ChaCha20Rng::SeedFromU64(std::uint64_t seed) {
  Seed bytes{};
  const std::span<std::uint8_t> out(bytes);
  for (std::size_t word = 0; word < out.size() / 4; ++word) {
    const std::uint32_t value = Pcg32(seed);
    for (std::size_t byte = 0; byte < 4; ++byte) {
      out[(4 * word) + byte] = static_cast<std::uint8_t>(value >> (8 * byte));
    }
  }
  return ChaCha20Rng(bytes);
}

absl::StatusOr<ChaCha20Rng> ChaCha20Rng::FromOsRng() {
  Seed seed{};
  std::size_t filled = 0;
  while (filled < seed.size()) {
    const ssize_t got =
        getrandom(seed.data() + filled, seed.size() - filled, 0);
    if (got < 0) {
      if (errno == EINTR) {
        continue;
      }
      return absl::ErrnoToStatus(errno, "getrandom for a ChaCha20 seed");
    }
    filled += static_cast<std::size_t>(got);
  }
  return ChaCha20Rng(seed);
}

void ChaCha20Rng::Refill() {
  const std::span<std::uint32_t> buffer(buffer_);
  for (std::size_t block = 0; block < kBufferBlocks; ++block) {
    Block(key_, block_pos_ + block,
          buffer.subspan(block * kBlockWords).first<kBlockWords>());
  }
  block_pos_ += kBufferBlocks;
}

std::uint32_t ChaCha20Rng::NextU32() {
  if (index_ >= kBufferWords) {
    Refill();
    index_ = 0;
  }
  return Buffer()[index_++];
}

std::uint64_t ChaCha20Rng::NextU64() {
  const auto join = [](std::uint32_t low, std::uint32_t high) {
    return (static_cast<std::uint64_t>(high) << 32) | low;
  };
  if (index_ + 1 < kBufferWords) {
    const std::uint64_t value = join(Buffer()[index_], Buffer()[index_ + 1]);
    index_ += 2;
    return value;
  }
  if (index_ >= kBufferWords) {
    Refill();
    index_ = 2;
    return join(buffer_[0], buffer_[1]);
  }
  // One word left: it is the low half, the refill supplies the high half.
  const std::uint32_t low = buffer_[kBufferWords - 1];
  Refill();
  index_ = 1;
  return join(low, buffer_[0]);
}

void ChaCha20Rng::FillBytes(absl::Span<std::uint8_t> out) {
  std::size_t written = 0;
  while (written < out.size()) {
    if (index_ >= kBufferWords) {
      Refill();
      index_ = 0;
    }
    const std::uint32_t word = Buffer()[index_++];
    const std::size_t count = std::min<std::size_t>(4, out.size() - written);
    for (std::size_t byte = 0; byte < count; ++byte) {
      out[written + byte] = static_cast<std::uint8_t>(word >> (8 * byte));
    }
    written += count;
  }
}

absl::uint128 ChaCha20Rng::GetWordPos() const {
  // The buffer holds the four blocks before block_pos_; before the first
  // refill both wrap to position 0, as in rand_chacha.
  const std::uint64_t block =
      block_pos_ - kBufferBlocks + (index_ / kBlockWords);
  return (absl::uint128(block) * kBlockWords) + (index_ % kBlockWords);
}

void ChaCha20Rng::SetWordPos(absl::uint128 word_pos) {
  block_pos_ = absl::Uint128Low64(word_pos / kBlockWords);
  Refill();
  index_ = static_cast<std::size_t>(absl::Uint128Low64(word_pos % kBlockWords));
}

ChaCha20Rng::Seed ChaCha20Rng::GetSeed() const {
  Seed seed{};
  const std::span<std::uint8_t> out(seed);
  for (std::size_t i = 0; i < key_.size(); ++i) {
    const std::uint32_t word = std::span(key_)[i];
    for (std::size_t byte = 0; byte < 4; ++byte) {
      out[(4 * i) + byte] = static_cast<std::uint8_t>(word >> (8 * byte));
    }
  }
  return seed;
}

bool operator==(const ChaCha20Rng& lhs, const ChaCha20Rng& rhs) {
  return lhs.key_ == rhs.key_ && lhs.GetWordPos() == rhs.GetWordPos();
}

}  // namespace openinfer::base
