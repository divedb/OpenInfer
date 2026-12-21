#include "openinfer/engine/kv_page_manager.h"

#include <utility>

#include "absl/log/check.h"

namespace openinfer::engine {

namespace {

// Rounds `value` up to the next multiple of `alignment`, mirroring the
// reference's usize::next_multiple_of.
std::size_t NextMultipleOf(std::size_t value, std::size_t alignment) {
  return value + (alignment - value % alignment) % alignment;
}

}  // namespace

KvPageManager::KvPageManager(std::size_t max_slots, std::size_t page_cnt)
    : state_(std::make_shared<KvPageManagerState>(KvPageManagerState{
          base::DynamicBitset(max_slots), base::DynamicBitset(page_cnt), 0})) {
  CHECK_LE(max_slots, 0xFFFFU) << "slot ids must fit a uint16_t";
}

bool KvPageManager::IsEmpty() const { return state_->slot_map.IsClear(); }

bool KvPageManager::IsFull() const {
  return state_->slot_map.IsFull() || state_->page_map.IsFull();
}

std::optional<KvCacheSlot> KvPageManager::ReserveSlot() {
  const std::optional<std::size_t> next_available =
      state_->slot_map.FindFirstZero();
  if (!next_available.has_value()) {
    return std::nullopt;
  }
  state_->slot_map.Set(*next_available, true);
  return KvCacheSlot(state_, *next_available);
}

std::optional<KvCachePage> KvPageManager::ReservePageWithAlignment(
    std::size_t alignment) {
  CHECK_NE(alignment, 0U) << "page alignment must not be zero";
  base::DynamicBitset& page_map = state_->page_map;
  if (alignment > page_map.size()) {
    return std::nullopt;
  }
  const std::optional<std::size_t> first_zero = page_map.FindFirstZero();
  if (!first_zero.has_value()) {
    return std::nullopt;
  }
  std::size_t next_available = NextMultipleOf(*first_zero, alignment);

  while (next_available <= page_map.size() - alignment) {
    if (!page_map.AnyInRange(next_available, next_available + alignment)) {
      page_map.SetRange(next_available, next_available + alignment, true);
      return KvCachePage(state_, next_available, alignment);
    }
    next_available += alignment;
  }
  return std::nullopt;
}

std::size_t KvPageManager::PagesAvailable() const {
  return state_->page_map.CountZeroes();
}

std::size_t KvPageManager::TotalPages() const {
  return state_->page_map.size();
}

KvCacheSlot::KvCacheSlot(std::shared_ptr<KvPageManagerState> state,
                         std::size_t slot)
    : state_(std::move(state)), slot_(static_cast<std::uint16_t>(slot)) {}

KvCacheSlot& KvCacheSlot::operator=(KvCacheSlot&& other) noexcept {
  if (this != &other) {
    Release();
    state_ = std::move(other.state_);
    slot_ = other.slot_;
    capacity_ = other.capacity_;
  }
  return *this;
}

KvCacheSlot::~KvCacheSlot() { Release(); }

void KvCacheSlot::Release() noexcept {
  if (state_ == nullptr) {
    return;
  }
  state_->slot_map.Set(slot_, false);
  state_->reserved_pages -= capacity_;
}

bool KvCacheSlot::ReserveCapacity(std::size_t pages) {
  if (!state_) {
    return false;
  }
  const std::size_t reserved = state_->reserved_pages;
  const std::size_t page_limit = state_->page_map.size();
  if (capacity_ != 0 || pages == 0 || pages > page_limit - reserved) {
    return false;
  }
  state_->reserved_pages = reserved + pages;
  capacity_ = pages;
  return true;
}

KvCachePage::KvCachePage(std::shared_ptr<KvPageManagerState> state,
                         std::size_t position, std::size_t alignment)
    : state_(std::move(state)), position_(position), alignment_(alignment) {}

KvCachePage& KvCachePage::operator=(KvCachePage&& other) noexcept {
  if (this != &other) {
    Release();
    state_ = std::move(other.state_);
    position_ = other.position_;
    alignment_ = other.alignment_;
  }
  return *this;
}

KvCachePage::~KvCachePage() { Release(); }

void KvCachePage::Release() noexcept {
  if (state_ == nullptr) {
    return;
  }
  state_->page_map.SetRange(position_, position_ + alignment_, false);
}

}  // namespace openinfer::engine
