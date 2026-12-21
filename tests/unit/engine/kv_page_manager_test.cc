#include "openinfer/engine/kv_page_manager.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "support/required.h"

namespace openinfer::engine {
namespace {
using ::openinfer::testing::Required;

constexpr std::array kAlignments = {std::size_t{1}, std::size_t{2},
                                    std::size_t{4}, std::size_t{8}};

TEST(KvPageManagerTest, SlotsAreFirstFitAndFreedSlotsAreReused) {
  KvPageManager manager(4, 16);
  EXPECT_TRUE(manager.IsEmpty());

  std::vector<std::optional<KvCacheSlot>> slots;
  slots.push_back(manager.ReserveSlot());
  slots.push_back(manager.ReserveSlot());
  ASSERT_TRUE(slots[0].has_value() && slots[1].has_value());
  EXPECT_EQ(Required(slots[0]).slot(), 0);
  EXPECT_EQ(Required(slots[1]).slot(), 1);

  slots[1].reset();
  auto reused = manager.ReserveSlot();
  ASSERT_TRUE(reused.has_value());
  EXPECT_EQ(Required(reused).slot(), 1);

  slots.push_back(std::move(reused));
  slots.push_back(manager.ReserveSlot());
  ASSERT_TRUE(slots[3].has_value());
  EXPECT_EQ(Required(slots[3]).slot(), 2);
  slots.push_back(manager.ReserveSlot());
  ASSERT_TRUE(slots[4].has_value());
  EXPECT_EQ(Required(slots[4]).slot(), 3);
  EXPECT_TRUE(manager.IsFull());

  EXPECT_FALSE(manager.ReserveSlot().has_value());
}

TEST(KvPageManagerTest, DestructorReleasesTheSlot) {
  KvPageManager manager(2, 4);
  {
    auto slot = manager.ReserveSlot();
    ASSERT_TRUE(slot.has_value());
    EXPECT_FALSE(manager.IsEmpty());
  }
  EXPECT_TRUE(manager.IsEmpty());
  EXPECT_TRUE(manager.ReserveSlot().has_value());
}

TEST(KvPageManagerTest, EmptyManagerIsEmptyAndFull) {
  KvPageManager manager(0, 0);
  EXPECT_TRUE(manager.IsEmpty());
  EXPECT_TRUE(manager.IsFull());
  EXPECT_FALSE(manager.ReserveSlot().has_value());
  EXPECT_FALSE(manager.ReservePageWithAlignment(1).has_value());
  EXPECT_EQ(manager.PagesAvailable(), 0U);
  EXPECT_EQ(manager.TotalPages(), 0U);
}

TEST(KvPageManagerTest, UnalignedPagesFillTheLowestFreePage) {
  KvPageManager manager(4, 8);
  auto first = manager.ReservePageWithAlignment(1);
  auto second = manager.ReservePageWithAlignment(1);
  ASSERT_TRUE(first.has_value() && second.has_value());
  EXPECT_EQ(Required(first).page(), 0U);
  EXPECT_EQ(Required(second).page(), 1U);
  EXPECT_EQ(manager.PagesAvailable(), 6U);
  EXPECT_EQ(manager.TotalPages(), 8U);
}

TEST(KvPageManagerTest, AlignedAllocationsStartAtAlignmentMultiples) {
  KvPageManager manager(4, 64);
  std::vector<std::optional<KvCachePage>> pages;
  for (std::size_t i = 0; i < 4; ++i) {
    pages.push_back(manager.ReservePageWithAlignment(4));
    ASSERT_TRUE(pages.back().has_value());
    EXPECT_EQ(Required(pages.back()).page(), 4 * i);
  }
  EXPECT_EQ(manager.PagesAvailable(), 48U);
}

TEST(KvPageManagerTest, AlignmentSkipsAnOccupiedRun) {
  KvPageManager manager(4, 64);
  auto blocker = manager.ReservePageWithAlignment(1);
  ASSERT_TRUE(blocker.has_value());
  EXPECT_EQ(Required(blocker).page(), 0U);

  // The first zero bit is 0, rounded up to 4; that run is blocked, so the
  // allocation starts at the next multiple.
  auto aligned = manager.ReservePageWithAlignment(4);
  ASSERT_TRUE(aligned.has_value());
  EXPECT_EQ(Required(aligned).page(), 4U);

  // Releasing the blocker lets a fresh aligned run start at 0.
  blocker.reset();
  auto reuse = manager.ReservePageWithAlignment(4);
  ASSERT_TRUE(reuse.has_value());
  EXPECT_EQ(Required(reuse).page(), 0U);
}

TEST(KvPageManagerTest, AlignmentExhaustion) {
  KvPageManager manager(2, 10);
  auto first = manager.ReservePageWithAlignment(4);
  auto second = manager.ReservePageWithAlignment(4);
  ASSERT_TRUE(first.has_value() && second.has_value());
  EXPECT_EQ(Required(first).page(), 0U);
  EXPECT_EQ(Required(second).page(), 4U);
  // Two free pages remain, too short for another 4-run.
  EXPECT_FALSE(manager.ReservePageWithAlignment(4).has_value());
  EXPECT_EQ(manager.PagesAvailable(), 2U);

  // Unaligned reservations can still consume the tail.
  auto tail = manager.ReservePageWithAlignment(1);
  ASSERT_TRUE(tail.has_value());
  EXPECT_EQ(Required(tail).page(), 8U);
}

TEST(KvPageManagerTest, RoundedUpStartMayPassTheEnd) {
  KvPageManager manager(1, 3);
  auto first = manager.ReservePageWithAlignment(1);
  auto second = manager.ReservePageWithAlignment(1);
  ASSERT_TRUE(first.has_value() && second.has_value());
  EXPECT_EQ(Required(first).page(), 0U);
  EXPECT_EQ(Required(second).page(), 1U);
  // The first zero bit 2 rounds up past the end for both alignments.
  EXPECT_FALSE(manager.ReservePageWithAlignment(4).has_value());
  EXPECT_FALSE(manager.ReservePageWithAlignment(2).has_value());
  EXPECT_EQ(manager.PagesAvailable(), 1U);
}

TEST(KvPageManagerTest, MixedAlignmentsFragmentTheMap) {
  KvPageManager manager(6, 64);
  std::vector<std::optional<KvCachePage>> pages;
  for (std::size_t i = 0; i < 3; ++i) {
    pages.push_back(manager.ReservePageWithAlignment(8));
    EXPECT_EQ(Required(pages.back()).page(), 8 * i);
  }
  pages.push_back(manager.ReservePageWithAlignment(1));
  EXPECT_EQ(Required(pages.back()).page(), 24U);

  pages[1].reset();
  auto reuse = manager.ReservePageWithAlignment(8);
  EXPECT_EQ(Required(reuse).page(), 8U);
  EXPECT_EQ(manager.PagesAvailable(), 64U - 3 * 8 - 1);
}

TEST(KvPageManagerTest, AlignmentEqualsCapacity) {
  KvPageManager manager(2, 16);
  auto whole = manager.ReservePageWithAlignment(16);
  ASSERT_TRUE(whole.has_value());
  EXPECT_EQ(Required(whole).page(), 0U);
  EXPECT_TRUE(manager.IsFull());
  EXPECT_EQ(manager.PagesAvailable(), 0U);

  whole.reset();
  EXPECT_EQ(manager.PagesAvailable(), 16U);
}

TEST(KvPageManagerTest, AlignmentBeyondCapacityNeverSucceeds) {
  KvPageManager manager(1, 16);
  EXPECT_FALSE(manager.ReservePageWithAlignment(17).has_value());
  EXPECT_EQ(manager.PagesAvailable(), 16U);
}

TEST(KvPageManagerTest, HandlesOutliveTheManager) {
  auto manager = std::make_unique<KvPageManager>(2, 4);
  auto slot = manager->ReserveSlot();
  auto page = manager->ReservePageWithAlignment(2);
  ASSERT_TRUE(slot.has_value() && page.has_value());
  manager.reset();
  // Destruction releases into the shared maps without touching freed
  // memory.
  slot.reset();
  page.reset();
}

TEST(KvPageManagerTest, MovesTransferOwnership) {
  KvPageManager manager(2, 4);
  auto slot = manager.ReserveSlot();
  auto page = manager.ReservePageWithAlignment(2);
  ASSERT_TRUE(slot.has_value() && page.has_value());

  auto moved_slot = std::exchange(slot, std::nullopt);
  auto moved_page = std::exchange(page, std::nullopt);
  EXPECT_EQ(Required(moved_slot).slot(), 0U);
  EXPECT_EQ(Required(moved_page).page(), 0U);
  EXPECT_EQ(manager.PagesAvailable(), 2U);

  EXPECT_FALSE(slot.has_value());
  EXPECT_FALSE(page.has_value());
  EXPECT_EQ(manager.PagesAvailable(), 2U);
  moved_page.reset();
  EXPECT_EQ(manager.PagesAvailable(), 4U);
  moved_slot.reset();
  EXPECT_TRUE(manager.IsEmpty());
}

TEST(KvPageManagerTest, MoveAssignmentReleasesOldPageSlotAndCapacity) {
  KvPageManager manager(2, 8);
  {
    auto a = Required(manager.ReserveSlot());
    auto b = Required(manager.ReserveSlot());
    ASSERT_TRUE(a.ReserveCapacity(6));
    ASSERT_TRUE(b.ReserveCapacity(2));
    a = std::move(b);
    auto reused = Required(manager.ReserveSlot());
    EXPECT_EQ(reused.slot(), 0U);
    EXPECT_TRUE(reused.ReserveCapacity(6));
    auto first = Required(manager.ReservePageWithAlignment(4));
    auto second = Required(manager.ReservePageWithAlignment(2));
    first = std::move(second);
    EXPECT_EQ(first.page(), 4U);
    EXPECT_EQ(manager.PagesAvailable(), 6U);
  }
  EXPECT_EQ(manager.PagesAvailable(), 8U);
  EXPECT_TRUE(manager.IsEmpty());
  EXPECT_TRUE(Required(manager.ReserveSlot()).ReserveCapacity(8));
}

TEST(KvPageManagerTest, CapacityReservationTakesAndReleasesBudget) {
  KvPageManager manager(3, 10);
  auto first = manager.ReserveSlot();
  auto second = manager.ReserveSlot();
  ASSERT_TRUE(first.has_value() && second.has_value());

  EXPECT_FALSE(Required(first).HasReservedCapacity());
  EXPECT_TRUE(Required(first).ReserveCapacity(4));
  EXPECT_TRUE(Required(first).HasReservedCapacity());
  // Zero pages, a second reservation and over-budget requests all fail.
  EXPECT_FALSE(Required(first).ReserveCapacity(1));
  EXPECT_FALSE(Required(first).ReserveCapacity(0));
  EXPECT_FALSE(Required(second).ReserveCapacity(7));
  // 4 + 5 fits, 4 + 6 does not.
  EXPECT_TRUE(Required(second).ReserveCapacity(5));
  EXPECT_FALSE(Required(second).ReserveCapacity(1));

  // Reservations are budget only: pages stay allocatable.
  EXPECT_EQ(manager.PagesAvailable(), 10U);
  auto page = manager.ReservePageWithAlignment(10);
  EXPECT_TRUE(page.has_value());

  second.reset();
  auto third = manager.ReserveSlot();
  ASSERT_TRUE(third.has_value());
  EXPECT_TRUE(Required(third).ReserveCapacity(6));
  EXPECT_FALSE(Required(third).ReserveCapacity(1));
}

TEST(KvPageManagerDeathTest, ZeroAlignmentIsRejected) {
  KvPageManager manager(1, 4);
  EXPECT_DEATH(static_cast<void>(manager.ReservePageWithAlignment(0)),
               "page alignment must not be zero");
}

TEST(KvPageManagerDeathTest, TooManySlotsIsRejected) {
  EXPECT_DEATH(KvPageManager(0x10000, 1), "slot ids must fit a uint16_t");
}

// Independent first-fit model. The live handles include the width that
// must be released on destruction, including multi-page allocations.
struct PageRun {
  KvCachePage page;
  std::size_t width;
};

std::optional<std::size_t> FindRun(const std::vector<bool>& model,
                                   std::size_t width) {
  for (std::size_t start = 0; start + width <= model.size(); start += width) {
    bool free = true;
    for (std::size_t i = start; i < start + width; ++i) {
      free = free && !model[i];
    }
    if (free) {
      return start;
    }
  }
  return std::nullopt;
}

void AllocateRun(KvPageManager& manager, std::vector<PageRun>& runs,
                 std::vector<bool>& model, std::size_t width) {
  auto handle = manager.ReservePageWithAlignment(width);
  const auto expected = FindRun(model, width);
  ASSERT_EQ(handle.has_value(), expected.has_value());
  if (!handle || !expected) {
    return;
  }
  ASSERT_EQ(handle->page(), *expected);
  for (std::size_t i = *expected; i < *expected + width; ++i) {
    model[i] = true;
  }
  runs.push_back({std::move(*handle), width});
}

void FreeRun(std::vector<PageRun>& runs, std::vector<bool>& model,
             std::size_t index) {
  const auto begin = runs[index].page.page();
  for (std::size_t i = begin; i < begin + runs[index].width; ++i) {
    ASSERT_TRUE(model[i]);
    model[i] = false;
  }
  // Erasing in the middle also exercises move assignment of live handles.
  runs.erase(runs.begin() + static_cast<std::ptrdiff_t>(index));
}

TEST(KvPageManagerPropertyTest, MatchesBitmapModel) {
  const auto seed = static_cast<std::mt19937::result_type>(
      ::testing::UnitTest::GetInstance()->random_seed());
  std::mt19937 rng(seed);
  for (std::size_t round = 0; round < 40; ++round) {
    const std::size_t page_cnt = 1 + rng() % 200;
    KvPageManager manager(8, page_cnt);
    std::vector<bool> model(page_cnt, false);
    std::vector<PageRun> runs;
    for (std::size_t step = 0; step < 60; ++step) {
      if (!runs.empty() && rng() % 4 == 0) {
        FreeRun(runs, model, rng() % runs.size());
      } else {
        AllocateRun(manager, runs, model,
                    kAlignments.at(rng() % kAlignments.size()));
      }
      const auto free =
          static_cast<std::size_t>(std::ranges::count(model, false));
      ASSERT_EQ(manager.PagesAvailable(), free) << round << " step " << step;
    }
  }
}

}  // namespace
}  // namespace openinfer::engine
