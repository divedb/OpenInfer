#ifndef OPENINFER_DISAGG_KV_TRANSFER_H_
#define OPENINFER_DISAGG_KV_TRANSFER_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/disagg/protocol.h"
#include "openinfer/engine/kv_cache_arena.h"
#include "openinfer/engine/kv_page_manager.h"
#include "openinfer/engine/model_executor.h"

namespace openinfer::disagg {

/// \brief One contiguous device-memory copy of a transfer plan.
struct TransferPage {
  /// Source address in an exported arena.
  std::uint64_t source = 0;
  /// Destination address parsed from the destination manifest.
  std::uint64_t target = 0;
  /// Bytes to copy.
  std::uint64_t length = 0;
  bool operator==(const TransferPage&) const = default;
};

/// \brief Plans the copies that move exported pages to a destination.
///
/// Kimi joins source stages on every destination rank. Qwen copies each
/// stage to the same rank, including its per-slot convolution history and
/// recurrent matrices. All handles must stay live until the writes finish.
///
/// \param arenas        The prefill server's arenas, ordered by rank.
/// \param source_pages  The physical page of each logical page, in order.
/// \param destination   The validated destination.
/// \param source_layout The prefill server's layout.
/// \param source_slot   Required for per-sequence regions.
/// \return              The copies, or `InvalidArgument` when a source
///                      page or rank is missing or an address overflows.
[[nodiscard]] absl::StatusOr<std::vector<TransferPage>> PlanTransfers(
    std::span<const engine::KvCacheArena> arenas,
    std::span<const std::size_t> source_pages,
    const AttachDestinationRequest& destination,
    const CacheLayout& source_layout,
    std::optional<std::uint16_t> source_slot = std::nullopt);

/// \brief Performs the writes of a transfer plan.
///
/// The host-test fake; the production transport is the transfer engine.
/// Called once per planned copy in order; the state machine treats any
/// failure as a partial write.
using TransferSink = std::function<absl::Status(const TransferPage& page)>;

/// Decoder-owned reservations. Keep them alive through cancellation or
/// successful installation and then through the decode task.
struct KvImport {
  engine::KvCacheSlot slot;
  std::vector<engine::KvCachePage> pages;
};

/// Builds a manifest from a live reservation and the executor's own arenas.
[[nodiscard]] absl::StatusOr<AttachDestinationRequest> PrepareDestination(
    const engine::ModelExecutor& decoder, const KvImport& reservation,
    const CacheLayout& layout, std::span<const std::uint32_t> tokens,
    std::string endpoint);

/// \brief Host-side state machine of one exported prefill.
///
/// Tracks the transfer of one sampled prefill's KV pages to a decode
/// destination. The source slot's capacity reservation and the page
/// reservations survive until a terminal result: a finished receipt, a
/// failed receipt or an explicit cancellation. Until then the
/// destination is not visible and the reservations stay held.
///
/// Not thread-safe; owned by the model thread.
class KvExport {
 public:
  /// \brief Opens an export.
  ///
  /// \param request_id    The request this export answers.
  /// \param slot          The source slot with its capacity reservation.
  /// \param pages         The source pages, logical order.
  /// \param first_token   The prefill's first sampled token.
  KvExport(std::string request_id, engine::KvCacheSlot slot,
           std::vector<engine::KvCachePage> pages, std::uint32_t first_token);

  /// \brief Runs the transfer plan through a sink.
  ///
  /// A sink failure is a partial write: the export stays open, the
  /// reservations stay held and the returned receipt is not terminal.
  /// Full success returns a terminal `finished` receipt.
  ///
  /// Both executors and the decoder reservation must outlive the call.
  /// No writes occur until the local destination matches the request.
  absl::StatusOr<TransferReceipt> Transfer(
      const engine::ModelExecutor& source, engine::ModelExecutor& decoder,
      const KvImport& reservation, const AttachDestinationRequest& destination,
      const CacheLayout& source_layout, std::span<const std::uint32_t> tokens,
      const TransferSink& sink);

  /// \brief Cancels the export.
  ///
  /// Returns the original receipt if the export is already terminal.
  [[nodiscard]] TransferReceipt Cancel();

  /// \brief Tells whether the export reached a terminal result.
  [[nodiscard]] bool IsTerminal() const { return terminal_; }

  /// \brief Tells whether the destination may see the state.
  ///
  /// True only after a terminal, finished transfer.
  [[nodiscard]] bool IsVisible() const { return visible_; }

  /// \brief Returns the request the export answers.
  [[nodiscard]] const std::string& request_id() const { return request_id_; }

 private:
  std::string request_id_;
  std::optional<engine::KvCacheSlot> slot_;
  std::vector<engine::KvCachePage> pages_;
  std::uint32_t first_token_;
  TransferReceipt receipt_;
  bool terminal_ = false;
  bool visible_ = false;
};

}  // namespace openinfer::disagg

#endif  // OPENINFER_DISAGG_KV_TRANSFER_H_
