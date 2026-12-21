#ifndef OPENINFER_SCHEDULER_PAGE_BUDGET_H_
#define OPENINFER_SCHEDULER_PAGE_BUDGET_H_

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <utility>

#include "absl/log/check.h"

namespace openinfer::scheduler {

namespace internal {

// The reservation counter shared by one budget and all its leases.
// Model-thread only; no locking.
struct PageBudgetState {
  std::size_t reserved = 0;
};

}  // namespace internal

/// \brief An admission lease on future KV growth.
///
/// Accounts for a request's future cache footprint without holding
/// physical pages. The lease follows its task through prefill, decode
/// and recompute, and releases on every completion, cancellation or
/// error drop path: the shared count drops by exactly `pages`, and an
/// underflow fails a `CHECK` as the reference panics.
class PageReservation {
 public:
  PageReservation(PageReservation&&) = default;
  // A defaulted move assignment would overwrite the destination's
  // shared state without releasing it, leaking the reserved pages
  // whenever a task store shifts its elements (vector erase/insert);
  // releasing first keeps every assignment leak-free.
  PageReservation& operator=(PageReservation&& other) noexcept {
    if (this != &other) {
      Release();
      pages_ = other.pages_;
      state_ = std::move(other.state_);
    }
    return *this;
  }
  PageReservation(const PageReservation&) = delete;
  PageReservation& operator=(const PageReservation&) = delete;

  ~PageReservation() { Release(); }

  /// \brief Returns the reserved page count.
  [[nodiscard]] std::size_t pages() const { return pages_; }

 private:
  friend class PageBudget;

  PageReservation(std::size_t pages,
                  std::shared_ptr<internal::PageBudgetState> state)
      : pages_(pages), state_(std::move(state)) {}

  // Releases this lease's pages; a moved-from reservation holds none.
  void Release() noexcept {
    if (state_ == nullptr) {
      return;
    }
    CHECK_GE(state_->reserved, pages_) << "KV admission reservation underflow";
    state_->reserved -= pages_;
    state_.reset();
  }

  std::size_t pages_ = 0;
  std::shared_ptr<internal::PageBudgetState> state_;
};

/// \brief The optional KV admission budget.
///
/// Bounds the total promised cache footprint of admitted and deferred
/// requests to the page capacity minus the prefill headroom. Physical
/// allocation stays with the executor; this only gates admission.
/// Model-thread only; not thread-safe.
class PageBudget {
 public:
  /// \brief Creates a budget over the executor's page count.
  ///
  /// The capacity keeps the prefill headroom free, matching the
  /// reference's `PageBudget::new`.
  ///
  /// \param total_pages The executor's total page count.
  explicit PageBudget(std::size_t total_pages)
      : capacity_(total_pages > kPrefillPageHeadroom
                      ? total_pages - kPrefillPageHeadroom
                      : total_pages),
        state_(std::make_shared<internal::PageBudgetState>()) {}

  /// \brief Reserves pages for one request.
  ///
  /// An individually oversized request is clamped to the capacity: it
  /// must still be able to enter an otherwise idle executor, keeping the
  /// best-effort cache behaviour instead of permanently blocking the
  /// admission queue.
  ///
  /// \param pages The requested footprint.
  /// \return      The lease, or nullopt when the budget is exhausted.
  [[nodiscard]] std::optional<PageReservation> Reserve(std::size_t pages) {
    pages = std::min(pages, capacity_);
    if (pages > capacity_ - state_->reserved) {
      return std::nullopt;
    }
    state_->reserved += pages;
    return PageReservation(pages, state_);
  }

  /// \brief Returns the currently reserved page count.
  [[nodiscard]] std::size_t reserved() const { return state_->reserved; }

  /// \brief Returns the shared reservation counter.
  ///
  /// Test hook: observing that every lease releases when the owning
  /// batcher is destroyed.
  [[nodiscard]] std::shared_ptr<const internal::PageBudgetState> state() const {
    return state_;
  }

  /// \brief Returns the budget's capacity.
  [[nodiscard]] std::size_t capacity() const { return capacity_; }

  /// The spare pages the cold prefill scheduler keeps free, shared with
  /// the batcher's admission checks.
  static constexpr std::size_t kPrefillPageHeadroom = 16;

 private:
  std::size_t capacity_;
  std::shared_ptr<internal::PageBudgetState> state_;
};

}  // namespace openinfer::scheduler

#endif  // OPENINFER_SCHEDULER_PAGE_BUDGET_H_
