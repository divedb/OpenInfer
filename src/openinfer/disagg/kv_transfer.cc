#include "openinfer/disagg/kv_transfer.h"

#include <algorithm>
#include <limits>
#include <utility>

#include "absl/status/status.h"
#include "absl/strings/str_format.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/engine/tokens_per_page.h"

namespace openinfer::disagg {
namespace {

absl::Status Invalid(std::string_view message) {
  return absl::InvalidArgumentError(std::string(message));
}

absl::Status CheckArenas(std::span<const engine::KvCacheArena> arenas,
                         const CacheLayout& layout) {
  if (arenas.size() != std::size_t{layout.tensor_parallel_size} *
                           layout.pipeline_parallel_size) {
    return Invalid("missing cache rank");
  }
  for (std::size_t i = 0; i < arenas.size(); ++i) {
    const auto& arena = arenas[i];
    const auto geo = layout.RankGeometry(i);
    if (arena.rank != i || arena.page_bytes != geo.page_bytes ||
        (arena.page_bytes != 0 &&
         (!arena.PageAddress(0) || arena.length % arena.page_bytes != 0))) {
      return Invalid("invalid cache arena");
    }
    const auto stride = geo.conv_bytes + geo.recurrent_bytes;
    if (stride != 0 &&
        (!arena.StateAddress(0, stride) ||
         (arena.length != 0 &&
          arena.state_address < arena.address + arena.length &&
          arena.address < arena.state_address + arena.state_length))) {
      return Invalid("invalid or overlapping state arena");
    }
  }
  return absl::OkStatus();
}

absl::Status AppendPage(std::span<const engine::KvCacheArena> arenas,
                        const CacheLayout& layout, std::size_t rank,
                        std::size_t physical, std::uint64_t target,
                        std::vector<TransferPage>& plan) {
  // Qwen copies between identical stage/rank pairs. Kimi's replicated
  // latent permits joining both PP slices into each decode rank.
  const auto parts = layout.qwen ? 1U : layout.pipeline_parallel_size;
  for (std::size_t stage = 0; stage < parts; ++stage) {
    const auto index = layout.qwen ? rank
                                   : stage * layout.tensor_parallel_size +
                                         rank % layout.tensor_parallel_size;
    const auto& arena = arenas[index];
    const auto source = arena.PageAddress(physical);
    if (!source) {
      return Invalid("source cache page address is invalid");
    }
    auto length = arena.page_bytes;
    if (parts == 2 && stage == 0) {
      length = std::size_t{layout.layer_count / 2} * layout.tokens_per_page *
               layout.row_bytes;
    }
    if (length == 0 || length > arena.page_bytes ||
        target > std::numeric_limits<std::uint64_t>::max() - length) {
      return Invalid("invalid cache copy length");
    }
    plan.push_back({*source, target, length});
    target += length;
  }
  return absl::OkStatus();
}

absl::StatusOr<DestinationRank> BuildRank(const engine::KvCacheArena& arena,
                                          const CacheLayout& layout,
                                          const KvImport& reservation,
                                          std::size_t token_count) {
  const auto geo = layout.RankGeometry(arena.rank);
  DestinationRank rank;
  rank.rank = static_cast<std::uint32_t>(arena.rank);
  rank.state_bytes = geo.conv_bytes + geo.recurrent_bytes;
  if (rank.state_bytes != 0) {
    const auto addr =
        arena.StateAddress(reservation.slot.slot(), rank.state_bytes);
    if (!addr) {
      return Invalid("destination state outside arena");
    }
    rank.state_address = absl::StrFormat("0x%x", *addr);
  }
  if (arena.page_bytes == 0) {
    return rank;
  }
  for (const auto& page : reservation.pages) {
    const auto addr = arena.PageAddress(page.page());
    if (!addr || page.page() > std::numeric_limits<std::uint32_t>::max()) {
      return Invalid("destination page outside arena");
    }
    const auto logical = rank.pages.size();
    const auto remaining = token_count - logical * engine::kTokensPerPage;
    rank.pages.push_back({static_cast<std::uint32_t>(logical),
                          static_cast<std::uint32_t>(page.page()),
                          absl::StrFormat("0x%x", *addr),
                          static_cast<std::uint32_t>(
                              std::min(remaining, engine::kTokensPerPage))});
  }
  return rank;
}

absl::Status AppendRankPages(std::span<const engine::KvCacheArena> arenas,
                             std::span<const std::size_t> source_pages,
                             const CacheLayout& source_layout,
                             const DestinationRank& rank,
                             std::vector<TransferPage>& plan) {
  for (const auto& page : rank.pages) {
    if (page.logical_page >= source_pages.size()) {
      return Invalid("source cache page is missing");
    }
    OPENINFER_ASSIGN_OR_RETURN(const auto target, ParseAddress(page.address));
    OPENINFER_RETURN_IF_ERROR(AppendPage(arenas, source_layout, rank.rank,
                                         source_pages[page.logical_page],
                                         target, plan));
  }
  return absl::OkStatus();
}

absl::Status AppendState(std::span<const engine::KvCacheArena> arenas,
                         const CacheLayout& source_layout,
                         const DestinationRank& rank,
                         std::optional<std::uint16_t> source_slot,
                         std::vector<TransferPage>& plan) {
  if (rank.state_bytes != 0) {
    if (!source_slot) {
      return Invalid("missing source slot");
    }
    const auto source =
        arenas[rank.rank].StateAddress(*source_slot, rank.state_bytes);
    if (!source) {
      return Invalid("source state outside arena");
    }
    OPENINFER_ASSIGN_OR_RETURN(const auto target,
                               ParseAddress(rank.state_address));
    const auto geo = source_layout.RankGeometry(rank.rank);
    plan.push_back({*source, target, geo.conv_bytes});
    plan.push_back({*source + geo.conv_bytes, target + geo.conv_bytes,
                    geo.recurrent_bytes});
  }
  return absl::OkStatus();
}

std::vector<std::size_t> PhysicalPages(
    std::span<const engine::KvCachePage> pages) {
  std::vector<std::size_t> result;
  result.reserve(pages.size());
  for (const auto& page : pages) {
    result.push_back(page.page());
  }
  return result;
}

absl::Status Publish(engine::ModelExecutor& decoder,
                     const KvImport& reservation, bool hybrid) {
  OPENINFER_RETURN_IF_ERROR(decoder.ValidateCacheImportVisibility());
  const auto imported = PhysicalPages(reservation.pages);
  return decoder.InstallCacheState(reservation.slot.slot(), imported, hybrid);
}

absl::Status ValidateReservation(const engine::ModelExecutor& decoder,
                                 const KvImport& reservation,
                                 const AttachDestinationRequest& destination,
                                 const CacheLayout& source_layout,
                                 std::span<const std::uint32_t> tokens) {
  OPENINFER_RETURN_IF_ERROR(
      ValidateAttachDestination(destination, tokens, source_layout));
  OPENINFER_ASSIGN_OR_RETURN(
      const auto local,
      PrepareDestination(decoder, reservation, destination.destination.layout,
                         tokens, destination.destination.mooncake.endpoint));
  if (local != destination) {
    return Invalid("destination does not match reserved ranges");
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<AttachDestinationRequest> PrepareDestination(
    const engine::ModelExecutor& decoder, const KvImport& reservation,
    const CacheLayout& layout, std::span<const std::uint32_t> tokens,
    std::string endpoint) {
  OPENINFER_ASSIGN_OR_RETURN(const auto decoded, layout.DecodedLayout());
  if (decoded != layout || tokens.empty() ||
      reservation.pages.size() !=
          (tokens.size() - 1) / engine::kTokensPerPage + 1 ||
      reservation.slot.ReservedPages() < reservation.pages.size()) {
    return Invalid("invalid import reservation or topology");
  }
  OPENINFER_ASSIGN_OR_RETURN(const auto arenas, decoder.CacheArenas());
  OPENINFER_RETURN_IF_ERROR(CheckArenas(arenas, layout));
  AttachDestinationRequest request;
  auto& dest = request.destination;
  dest.prompt_token_count = tokens.size();
  dest.prefill_token_count = tokens.size();
  dest.prompt_token_digest = PromptTokenDigest(tokens);
  dest.layout = layout;
  dest.mooncake.endpoint = std::move(endpoint);
  dest.mooncake.ranks.reserve(arenas.size());
  for (const auto& arena : arenas) {
    OPENINFER_ASSIGN_OR_RETURN(
        auto rank, BuildRank(arena, layout, reservation, tokens.size()));
    dest.mooncake.ranks.push_back(std::move(rank));
  }
  OPENINFER_RETURN_IF_ERROR(ValidateManifest(request, layout));
  return request;
}

absl::StatusOr<std::vector<TransferPage>> PlanTransfers(
    std::span<const engine::KvCacheArena> arenas,
    std::span<const std::size_t> source_pages,
    const AttachDestinationRequest& destination,
    const CacheLayout& source_layout,
    std::optional<std::uint16_t> source_slot) {
  OPENINFER_RETURN_IF_ERROR(ValidateManifest(destination, source_layout));
  OPENINFER_RETURN_IF_ERROR(CheckArenas(arenas, source_layout));
  std::vector<TransferPage> plan;
  for (const auto& rank : destination.destination.mooncake.ranks) {
    OPENINFER_RETURN_IF_ERROR(
        AppendRankPages(arenas, source_pages, source_layout, rank, plan));
    OPENINFER_RETURN_IF_ERROR(
        AppendState(arenas, source_layout, rank, source_slot, plan));
  }
  if (plan.empty()) {
    return Invalid("empty transfer");
  }
  return plan;
}

KvExport::KvExport(std::string request_id, engine::KvCacheSlot slot,
                   std::vector<engine::KvCachePage> pages,
                   std::uint32_t first_token)
    : request_id_(std::move(request_id)),
      slot_(std::move(slot)),
      pages_(std::move(pages)),
      first_token_(first_token) {}

absl::StatusOr<TransferReceipt> KvExport::Transfer(
    const engine::ModelExecutor& source, engine::ModelExecutor& decoder,
    const KvImport& reservation, const AttachDestinationRequest& destination,
    const CacheLayout& source_layout, std::span<const std::uint32_t> tokens,
    const TransferSink& sink) {
  if (terminal_ || !slot_ || !sink) {
    return Invalid("invalid or terminal export");
  }
  OPENINFER_RETURN_IF_ERROR(ValidateReservation(
      decoder, reservation, destination, source_layout, tokens));
  OPENINFER_ASSIGN_OR_RETURN(const auto arenas, source.CacheArenas());
  const auto pages = PhysicalPages(pages_);
  OPENINFER_ASSIGN_OR_RETURN(
      const auto plan,
      PlanTransfers(arenas, pages, destination, source_layout, slot_->slot()));
  OPENINFER_RETURN_IF_ERROR(source.SynchronizeCacheWrites());
  receipt_ = {1, request_id_, "in_progress", 0, 0, first_token_, false};
  for (const auto& copy : plan) {
    if (!sink(copy).ok()) {
      return receipt_;
    }
    receipt_.transferred_bytes += copy.length;
  }
  OPENINFER_RETURN_IF_ERROR(
      Publish(decoder, reservation, source_layout.state.has_value()));
  receipt_.transferred_tokens = tokens.size();
  receipt_.finished = true;
  receipt_.status = "ok";
  terminal_ = true;
  visible_ = true;
  pages_.clear();
  slot_.reset();
  return receipt_;
}

TransferReceipt KvExport::Cancel() {
  if (!terminal_) {
    receipt_ = {1, request_id_, "failed", 0, 0, first_token_, true};
    terminal_ = true;
    pages_.clear();
    slot_.reset();
  }
  return receipt_;
}

}  // namespace openinfer::disagg
