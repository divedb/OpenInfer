#ifndef OPENINFER_ENGINE_KV_PAGE_MANAGER_H_
#define OPENINFER_ENGINE_KV_PAGE_MANAGER_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

#include "openinfer/base/dynamic_bitset.h"

namespace openinfer::engine {

/// \brief Shared bookkeeping of one page manager and every live handle to it.
///
/// Held through `std::shared_ptr` so RAII handles keep the maps alive after
/// the manager itself is destroyed, mirroring the reference's reference
/// counting. Not thread-safe.
struct KvPageManagerState {
  base::DynamicBitset slot_map;
  base::DynamicBitset page_map;
  /// Pages of transfer budget reserved by outstanding slots.
  std::size_t reserved_pages = 0;
};

/// \brief Owns the KV cache slot and page maps of one executor.
///
/// `ReserveSlot` hands out the lowest free slot; `ReservePageWithAlignment`
/// hands out the lowest free run of pages starting at a multiple of the
/// alignment. Both return RAII handles that release on destruction, so the
/// manager may be destroyed while handles are live.
///
/// A plain value: copyable (copies share the maps) and movable. The page
/// budget reservation of the transfer protocol is always compiled in.
///
/// Thread-compatible, owned by the model thread: concurrent `const` calls
/// (`PagesAvailable`, `TotalPages`, `IsEmpty`, `IsFull`) are safe; every
/// other call needs external synchronization.
class KvPageManager {
 public:
  /// \brief Creates a manager with all slots and pages free.
  ///
  /// \param max_slots The number of cache slots; must not exceed the range
  ///                  of a `std::uint16_t` because handles report their slot
  ///                  as one.
  /// \param page_cnt  The number of cache pages; zero is allowed.
  explicit KvPageManager(std::size_t max_slots, std::size_t page_cnt);

  /// \brief Reports whether no slot is reserved.
  ///
  /// \return True when the slot map is clear.
  [[nodiscard]] bool IsEmpty() const;

  /// \brief Reports whether no further reservation can succeed.
  ///
  /// \return True when the slot map or the page map is full.
  [[nodiscard]] bool IsFull() const;

  /// \brief Reserves the lowest free slot.
  ///
  /// \return The slot handle, or nullopt when every slot is taken.
  std::optional<class KvCacheSlot> ReserveSlot();

  /// \brief Reserves the lowest free run of pages at an alignment boundary.
  ///
  /// The search starts at the first free page rounded up to a multiple of
  /// `alignment` and steps by `alignment` until a whole free run fits.
  ///
  /// \param alignment The run length and address alignment; must not be zero.
  /// \return          The page handle, or nullopt when no run fits.
  std::optional<class KvCachePage> ReservePageWithAlignment(
      std::size_t alignment);

  /// \brief Returns the number of unreserved pages.
  ///
  /// \return The count of clear bits in the page map.
  [[nodiscard]] std::size_t PagesAvailable() const;

  /// \brief Returns the number of pages the manager was created with.
  ///
  /// \return The page map length.
  [[nodiscard]] std::size_t TotalPages() const;

 private:
  friend class KvCacheSlot;

  std::shared_ptr<KvPageManagerState> state_;
};

/// \brief An exclusive KV cache slot, released on destruction.
///
/// Also carries the transfer protocol's page-budget reservation: a decode
/// destination reserves a page count (`ReserveCapacity`) before its state
/// arrives, and dropping the slot releases the reservation again. The
/// reservation is budget only — it never marks pages busy.
///
/// Move-only. Not thread-safe. The underlying maps outlive both the handle
/// and the manager that produced it.
class KvCacheSlot {
 public:
  KvCacheSlot(KvCacheSlot&&) = default;
  KvCacheSlot& operator=(KvCacheSlot&& other) noexcept;
  KvCacheSlot(const KvCacheSlot&) = delete;
  KvCacheSlot& operator=(const KvCacheSlot&) = delete;
  ~KvCacheSlot();

  /// \brief Returns the reserved slot index.
  ///
  /// \return The slot the manager handed out.
  [[nodiscard]] std::uint16_t slot() const { return slot_; }

  /// \brief Reserves page budget for an incoming transfer.
  ///
  /// Fails when the slot already holds a reservation, `pages` is zero, or
  /// the outstanding reservations plus `pages` exceed the manager's page
  /// count. On success the budget is held until the slot is dropped.
  ///
  /// \param pages The page budget to reserve.
  /// \return      Whether the reservation was taken.
  bool ReserveCapacity(std::size_t pages);

  [[nodiscard]] std::size_t ReservedPages() const {
    return state_ ? capacity_ : 0;
  }

  /// \brief Reports whether this slot holds a page-budget reservation.
  ///
  /// \return True after a successful `ReserveCapacity`.
  [[nodiscard]] bool HasReservedCapacity() const {
    return state_ && capacity_ != 0;
  }

 private:
  friend class KvPageManager;
  void Release() noexcept;
  KvCacheSlot(std::shared_ptr<KvPageManagerState> state, std::size_t slot);

  std::shared_ptr<KvPageManagerState> state_;
  std::uint16_t slot_;
  /// Reserved page budget; released together with the slot.
  std::size_t capacity_ = 0;
};

/// \brief An exclusive run of KV cache pages, released on destruction.
///
/// Move-only. Not thread-safe. The page map outlives both the handle and
/// the manager that produced it.
class KvCachePage {
 public:
  KvCachePage(KvCachePage&&) = default;
  KvCachePage& operator=(KvCachePage&& other) noexcept;
  KvCachePage(const KvCachePage&) = delete;
  KvCachePage& operator=(const KvCachePage&) = delete;
  ~KvCachePage();

  /// \brief Returns the first page of the reserved run.
  ///
  /// \return The page index the manager handed out.
  [[nodiscard]] std::size_t page() const { return position_; }

 private:
  friend class KvPageManager;
  void Release() noexcept;
  KvCachePage(std::shared_ptr<KvPageManagerState> state, std::size_t position,
              std::size_t alignment);

  std::shared_ptr<KvPageManagerState> state_;
  std::size_t position_;
  std::size_t alignment_;
};

}  // namespace openinfer::engine

#endif  // OPENINFER_ENGINE_KV_PAGE_MANAGER_H_
