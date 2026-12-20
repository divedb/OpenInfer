// DynamicBitset: edge sizes, the operations the KV page manager uses, and a
// randomized comparison against a std::vector<bool> model.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <vector>

#include "openinfer/base/dynamic_bitset.h"

namespace openinfer::base {
namespace {

constexpr std::array<std::size_t, 9> kEdgeSizes = {0,   1,   63,  64,   65,
                                                   127, 128, 129, 65535};

// The reference model: a plain vector of bools with the same operations.
class ModelBitset {
 public:
  explicit ModelBitset(std::size_t size) : bits_(size, false) {}

  void Set(std::size_t index, bool value) { bits_[index] = value; }

  void SetRange(std::size_t begin, std::size_t end, bool value) {
    std::fill(bits_.begin() + Offset(begin), bits_.begin() + Offset(end),
              value);
  }

  [[nodiscard]] std::optional<std::size_t> FindFirstZero() const {
    const auto it = std::ranges::find(bits_, false);
    if (it == bits_.end()) {
      return std::nullopt;
    }
    return static_cast<std::size_t>(it - bits_.begin());
  }

  [[nodiscard]] bool AnyInRange(std::size_t begin, std::size_t end) const {
    return std::any_of(bits_.begin() + Offset(begin),
                       bits_.begin() + Offset(end),
                       [](bool bit) { return bit; });
  }

  [[nodiscard]] std::size_t CountZeroes() const {
    return static_cast<std::size_t>(std::ranges::count(bits_, false));
  }

  [[nodiscard]] bool Test(std::size_t index) const { return bits_[index]; }

 private:
  static std::ptrdiff_t Offset(std::size_t index) {
    return static_cast<std::ptrdiff_t>(index);
  }

  std::vector<bool> bits_;
};

class DynamicBitsetSizeTest : public testing::TestWithParam<std::size_t> {};

TEST_P(DynamicBitsetSizeTest, StartsCleared) {
  const std::size_t size = GetParam();

  const DynamicBitset bits(size);

  EXPECT_EQ(bits.size(), size);
  EXPECT_TRUE(bits.IsClear());
  EXPECT_EQ(bits.IsFull(), size == 0);
  EXPECT_EQ(bits.CountZeroes(), size);
  EXPECT_EQ(bits.FindFirstZero(),
            size == 0 ? std::nullopt : std::optional<std::size_t>(0));
}

TEST_P(DynamicBitsetSizeTest, SetAllMakesFull) {
  const std::size_t size = GetParam();
  DynamicBitset bits(size);

  bits.SetRange(0, size, true);

  EXPECT_TRUE(bits.IsFull());
  EXPECT_EQ(bits.IsClear(), size == 0);
  EXPECT_EQ(bits.CountZeroes(), 0U);
  EXPECT_EQ(bits.FindFirstZero(), std::nullopt);
}

TEST_P(DynamicBitsetSizeTest, FindsLastBitAsOnlyZero) {
  const std::size_t size = GetParam();
  if (size == 0) {
    GTEST_SKIP() << "an empty set has no last bit";
  }
  DynamicBitset bits(size);
  bits.SetRange(0, size, true);

  bits.Set(size - 1, false);

  EXPECT_EQ(bits.FindFirstZero(), size - 1);
  EXPECT_EQ(bits.CountZeroes(), 1U);
  EXPECT_FALSE(bits.IsFull());
}

TEST(DynamicBitsetTest, EmptySetIsFullAndClear) {
  const DynamicBitset bits(0);

  EXPECT_TRUE(bits.IsFull());
  EXPECT_TRUE(bits.IsClear());
  EXPECT_FALSE(bits.AnyInRange(0, 0));
  EXPECT_EQ(bits.FindFirstZero(), std::nullopt);
}

TEST(DynamicBitsetTest, SetAndClearSingleBit) {
  DynamicBitset bits(130);

  bits.Set(64, true);

  EXPECT_TRUE(bits.Test(64));
  EXPECT_FALSE(bits.Test(63));
  EXPECT_FALSE(bits.Test(65));
  EXPECT_FALSE(bits.IsClear());

  bits.Set(64, false);

  EXPECT_FALSE(bits.Test(64));
  EXPECT_TRUE(bits.IsClear());
}

TEST(DynamicBitsetTest, SetRangeAcrossWordBoundaries) {
  DynamicBitset bits(200);

  bits.SetRange(60, 140, true);

  EXPECT_FALSE(bits.Test(59));
  EXPECT_TRUE(bits.Test(60));
  EXPECT_TRUE(bits.Test(139));
  EXPECT_FALSE(bits.Test(140));
  EXPECT_EQ(bits.CountZeroes(), 200U - 80U);
  EXPECT_EQ(bits.FindFirstZero(), 0U);
}

TEST(DynamicBitsetTest, EmptyRangeIsNoOp) {
  DynamicBitset bits(64);

  bits.SetRange(10, 10, true);

  EXPECT_TRUE(bits.IsClear());
  EXPECT_FALSE(bits.AnyInRange(10, 10));
  EXPECT_FALSE(bits.AnyInRange(64, 64));
}

TEST(DynamicBitsetTest, AnyInRangeSeesOnlyItsRange) {
  DynamicBitset bits(192);
  bits.Set(128, true);

  EXPECT_TRUE(bits.AnyInRange(128, 129));
  EXPECT_TRUE(bits.AnyInRange(0, 192));
  EXPECT_TRUE(bits.AnyInRange(64, 129));
  EXPECT_FALSE(bits.AnyInRange(0, 128));
  EXPECT_FALSE(bits.AnyInRange(129, 192));
}

TEST(DynamicBitsetTest, FirstZeroSkipsFullWords) {
  DynamicBitset bits(300);
  bits.SetRange(0, 200, true);

  EXPECT_EQ(bits.FindFirstZero(), 200U);

  bits.Set(70, false);

  EXPECT_EQ(bits.FindFirstZero(), 70U);
}

TEST(DynamicBitsetTest, CopiesAreIndependent) {
  DynamicBitset original(70);
  original.Set(3, true);

  DynamicBitset copy = original;
  copy.Set(69, true);

  EXPECT_TRUE(copy.Test(3));
  EXPECT_FALSE(original.Test(69));
  EXPECT_NE(copy, original);
}

// The aligned page search of the reference's KV page manager, written
// against the bitset: start at the first free page rounded up to the
// alignment, then step by the alignment until a free run fits.
std::optional<std::size_t> ReserveAligned(DynamicBitset& pages,
                                          std::size_t alignment) {
  const auto first = pages.FindFirstZero();
  if (!first.has_value()) {
    return std::nullopt;
  }
  for (std::size_t position = (*first + alignment - 1) / alignment * alignment;
       position + alignment <= pages.size(); position += alignment) {
    if (!pages.AnyInRange(position, position + alignment)) {
      pages.SetRange(position, position + alignment, true);
      return position;
    }
  }
  return std::nullopt;
}

TEST(DynamicBitsetTest, SupportsAlignedPageReservation) {
  DynamicBitset pages(10);
  pages.Set(0, true);

  EXPECT_EQ(ReserveAligned(pages, 4), 4U);
  EXPECT_EQ(ReserveAligned(pages, 4), std::nullopt);
  EXPECT_EQ(ReserveAligned(pages, 2), 2U);
  EXPECT_EQ(pages.CountZeroes(), 3U);
}

// Drives a DynamicBitset and the model through the same random operations.
class RandomOperations {
 public:
  explicit RandomOperations(std::size_t size)
      // A fixed seed keeps failures reproducible.
      // NOLINTNEXTLINE(cert-msc32-c,cert-msc51-cpp)
      : size_(size), actual_(size), model_(size), rng_(20261219) {}

  // Applies one random write, or compares one random range probe.
  void Step(int step) {
    const bool value = (rng_() & 1U) != 0;
    switch (Pick(4)) {
      case 0:
      case 1:
        if (size_ > 0) {
          const std::size_t index = Pick(size_ - 1);
          actual_.Set(index, value);
          model_.Set(index, value);
        }
        break;
      case 2:
      case 3: {
        // Mostly short runs, as page reservations are.
        const std::size_t begin = Pick(size_);
        const std::size_t end =
            std::min(size_, begin + Pick(Pick(1) == 0 ? 8 : 200));
        actual_.SetRange(begin, end, value);
        model_.SetRange(begin, end, value);
        break;
      }
      default: {
        const std::size_t begin = Pick(size_);
        const std::size_t end = std::min(size_, begin + Pick(130));
        ASSERT_EQ(actual_.AnyInRange(begin, end), model_.AnyInRange(begin, end))
            << "step " << step << " range [" << begin << ", " << end << ")";
        break;
      }
    }
  }

  void ExpectSameWholeSetQueries(int step) const {
    EXPECT_EQ(actual_.FindFirstZero(), model_.FindFirstZero())
        << "step " << step;
    EXPECT_EQ(actual_.CountZeroes(), model_.CountZeroes()) << "step " << step;
    EXPECT_EQ(actual_.IsFull(), model_.CountZeroes() == 0) << "step " << step;
    EXPECT_EQ(actual_.IsClear(), model_.CountZeroes() == size_)
        << "step " << step;
  }

  void ExpectSameBits() const {
    for (std::size_t index = 0; index < size_; ++index) {
      ASSERT_EQ(actual_.Test(index), model_.Test(index)) << "index " << index;
    }
  }

 private:
  std::size_t Pick(std::size_t bound) {
    return std::uniform_int_distribution<std::size_t>(0, bound)(rng_);
  }

  std::size_t size_;
  DynamicBitset actual_;
  ModelBitset model_;
  std::mt19937_64 rng_;
};

TEST_P(DynamicBitsetSizeTest, MatchesVectorBoolModel) {
  constexpr int kOperations = 100'000;
  const std::size_t size = GetParam();
  RandomOperations operations(size);

  for (int step = 0; step < kOperations; ++step) {
    ASSERT_NO_FATAL_FAILURE(operations.Step(step));
    // The model's whole-set queries are linear, so large sizes check them
    // periodically to keep the case fast under the sanitizers.
    if (size <= 1024 || step % 1000 == 0) {
      operations.ExpectSameWholeSetQueries(step);
      if (HasFailure()) {
        return;
      }
    }
  }

  operations.ExpectSameWholeSetQueries(kOperations);
  operations.ExpectSameBits();
}

INSTANTIATE_TEST_SUITE_P(EdgeSizes, DynamicBitsetSizeTest,
                         testing::ValuesIn(kEdgeSizes));

TEST(DynamicBitsetDeathTest, RejectsIndexPastEnd) {
  DynamicBitset bits(64);

  EXPECT_DEATH(bits.Set(64, true), "bit index out of range");
  EXPECT_DEATH(static_cast<void>(bits.Test(64)), "bit index out of range");
}

TEST(DynamicBitsetDeathTest, RejectsRangePastEnd) {
  DynamicBitset bits(64);

  EXPECT_DEATH(bits.SetRange(60, 65, true), "extends past the end");
  EXPECT_DEATH(static_cast<void>(bits.AnyInRange(0, 65)),
               "extends past the end");
}

TEST(DynamicBitsetDeathTest, RejectsReversedRange) {
  DynamicBitset bits(64);

  EXPECT_DEATH(bits.SetRange(5, 4, true), "reversed");
}

}  // namespace
}  // namespace openinfer::base
