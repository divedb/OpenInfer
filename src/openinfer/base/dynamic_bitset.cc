#include "openinfer/base/dynamic_bitset.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <limits>
#include <optional>

#include "absl/log/check.h"

namespace openinfer::base {
namespace {

using Word = std::uint64_t;

constexpr std::size_t kWordBits = std::numeric_limits<Word>::digits;
constexpr Word kAllOnes = ~Word{0};

constexpr std::size_t WordCount(std::size_t bits) {
  return (bits + kWordBits - 1) / kWordBits;
}

// Mask of bits [from, to) within one word, 0 <= from < to <= 64.
constexpr Word MaskBetween(std::size_t from, std::size_t to) {
  const Word upper = to == kWordBits ? kAllOnes : (Word{1} << to) - 1;
  return upper & (kAllOnes << from);
}

// Calls fn(word_index, mask) for each word overlapping [begin, end), which
// must be non-empty.
template <typename Fn>
void ForEachMaskedWord(std::size_t begin, std::size_t end, const Fn& fn) {
  const std::size_t first = begin / kWordBits;
  const std::size_t last = (end - 1) / kWordBits;
  for (std::size_t word = first; word <= last; ++word) {
    const std::size_t from = word == first ? begin % kWordBits : 0;
    const std::size_t to = word == last ? end - (last * kWordBits) : kWordBits;
    if (!fn(word, MaskBetween(from, to))) {
      return;
    }
  }
}

}  // namespace

DynamicBitset::DynamicBitset(std::size_t size)
    : size_(size), words_(WordCount(size), 0) {}

bool DynamicBitset::Test(std::size_t index) const {
  CHECK_LT(index, size_) << "bit index out of range";
  return ((words_[index / kWordBits] >> (index % kWordBits)) & 1U) != 0;
}

void DynamicBitset::Set(std::size_t index, bool value) {
  CHECK_LT(index, size_) << "bit index out of range";
  const Word bit = Word{1} << (index % kWordBits);
  Word& word = words_[index / kWordBits];
  word = value ? (word | bit) : (word & ~bit);
}

void DynamicBitset::SetRange(std::size_t begin, std::size_t end, bool value) {
  CheckRange(begin, end);
  if (begin == end) {
    return;
  }
  ForEachMaskedWord(begin, end, [&](std::size_t word, Word mask) {
    words_[word] = value ? (words_[word] | mask) : (words_[word] & ~mask);
    return true;
  });
}

std::optional<std::size_t> DynamicBitset::FindFirstZero() const {
  for (std::size_t word = 0; word < words_.size(); ++word) {
    if (words_[word] != kAllOnes) {
      // The tail past size_ is zero, so a hit there means every real bit is
      // set.
      const std::size_t index =
          (word * kWordBits) +
          static_cast<std::size_t>(std::countr_one(words_[word]));
      return index < size_ ? std::optional(index) : std::nullopt;
    }
  }
  return std::nullopt;
}

bool DynamicBitset::AnyInRange(std::size_t begin, std::size_t end) const {
  CheckRange(begin, end);
  if (begin == end) {
    return false;
  }
  bool found = false;
  ForEachMaskedWord(begin, end, [&](std::size_t word, Word mask) {
    found = (words_[word] & mask) != 0;
    return !found;
  });
  return found;
}

std::size_t DynamicBitset::CountZeroes() const {
  std::size_t ones = 0;
  for (const Word word : words_) {
    ones += static_cast<std::size_t>(std::popcount(word));
  }
  return size_ - ones;
}

bool DynamicBitset::IsFull() const { return !FindFirstZero().has_value(); }

bool DynamicBitset::IsClear() const {
  return std::ranges::all_of(words_, [](Word word) { return word == 0; });
}

void DynamicBitset::CheckRange(std::size_t begin, std::size_t end) const {
  CHECK_LE(begin, end) << "bit range is reversed";
  CHECK_LE(end, size_) << "bit range extends past the end";
}

}  // namespace openinfer::base
