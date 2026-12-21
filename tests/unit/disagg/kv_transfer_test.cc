#include "openinfer/disagg/kv_transfer.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/strings/str_format.h"
#include "openinfer/disagg/layout.h"
#include "openinfer/disagg/protocol.h"
#include "openinfer/engine/kv_cache_arena.h"
#include "openinfer/engine/kv_page_manager.h"
#include "openinfer/engine/testing/mock_executor.h"
#include "support/required.h"

namespace openinfer::disagg {
namespace {
using ::openinfer::testing::Required;

constexpr std::uint64_t kLayerBytes = 64ULL * 576;
constexpr std::uint64_t kFullPageBytes = 61 * kLayerBytes;
constexpr std::uint64_t kStagePageBytes = 31 * kLayerBytes;

std::vector<engine::KvCacheArena> Arenas(std::uint64_t page_bytes) {
  std::vector<engine::KvCacheArena> arenas;
  for (std::size_t rank = 0; rank < 8; ++rank) {
    arenas.push_back(engine::KvCacheArena{
        .rank = rank,
        .address =
            0x80'0000 + static_cast<std::uint64_t>(rank) * 0x10'0000'0000ULL,
        .length = 4 * static_cast<std::size_t>(page_bytes),
        .page_bytes = static_cast<std::size_t>(page_bytes)});
  }
  return arenas;
}

KimiCacheLayout TestKimiLayout() { return KimiCacheLayout{61, 576}; }

AttachDestinationRequest Destination(std::span<const std::uint32_t> tokens) {
  auto layout = KimiFp8Layout(TestKimiLayout(), Arenas(kFullPageBytes), 1);
  CHECK(layout.ok()) << layout.status();
  const std::size_t prefill_tokens = tokens.size();
  AttachDestinationRequest request;
  request.destination.prompt_token_count = prefill_tokens;
  request.destination.prefill_token_count = prefill_tokens;
  request.destination.prompt_token_digest = PromptTokenDigest(tokens);
  request.destination.layout = *layout;
  request.destination.mooncake.endpoint = "127.0.0.1:1";
  for (std::uint32_t rank = 0; rank < 8; ++rank) {
    DestinationRank parsed_rank;
    parsed_rank.rank = rank;
    for (std::uint32_t logical_page = 0; logical_page < 2; ++logical_page) {
      DestinationPage page;
      page.logical_page = logical_page;
      page.physical_page = 1 + logical_page * 2;
      page.address = absl::StrFormat(
          "0x%x", 0x4000 +
                      static_cast<std::uint64_t>(rank) * 0x10'0000'0000ULL +
                      static_cast<std::uint64_t>(1 + logical_page * 2) *
                          kFullPageBytes);
      page.valid_tokens = logical_page == 0 ? 64 : 1;
      parsed_rank.pages.push_back(page);
    }
    request.destination.mooncake.ranks.push_back(std::move(parsed_rank));
  }
  return request;
}

void CheckSlice(const TransferPage& transfer,
                const AttachDestinationRequest& destination,
                std::span<const engine::KvCacheArena> arenas,
                std::size_t stages, std::size_t index) {
  const auto stage = index % stages;
  const auto rank = index / stages / 2;
  const auto logical = index / stages % 2;
  const auto& page =
      destination.destination.mooncake.ranks[rank].pages[logical];
  const auto target = ParseAddress(page.address);
  ASSERT_TRUE(target.ok());
  const auto& arena = arenas[stages == 2 ? rank % 4 + stage * 4 : rank];
  const auto source = arena.address + (logical + 2) * arena.page_bytes;
  const auto offset = stage == 1 ? 30 * kLayerBytes : 0;
  const auto length = stages == 1 ? kFullPageBytes : (30 + stage) * kLayerBytes;
  EXPECT_EQ(transfer, (TransferPage{source, *target + offset, length}));
  EXPECT_LE(transfer.source + transfer.length, source + arena.page_bytes);
  EXPECT_LE(transfer.target + transfer.length, *target + kFullPageBytes);
}

void CheckPlan(std::span<const std::uint32_t> tokens,
               const AttachDestinationRequest& destination,
               std::span<const engine::KvCachePage> source_pages,
               std::uint64_t stride, std::size_t stages) {
  const std::vector<engine::KvCacheArena> arenas = Arenas(stride);
  auto layout = KimiFp8Layout(TestKimiLayout(), arenas, stages);
  ASSERT_TRUE(layout.ok()) << layout.status();
  ASSERT_TRUE(ValidateAttachDestination(destination, tokens, *layout).ok());

  std::vector<std::size_t> pages{source_pages[0].page(),
                                 source_pages[1].page()};
  const auto transfers = PlanTransfers(arenas, pages, destination, *layout);
  ASSERT_TRUE(transfers.ok()) << transfers.status();
  ASSERT_EQ(transfers->size(), 16ULL * stages);

  for (std::size_t i = 0; i < transfers->size(); ++i) {
    CheckSlice((*transfers)[i], destination, arenas, stages, i);
  }
  std::uint64_t transferred_bytes = 0;
  for (const TransferPage& transfer : *transfers) {
    transferred_bytes += transfer.length;
  }
  EXPECT_EQ(transferred_bytes, 16 * kFullPageBytes);
}

// Port of the reference's transfer-planning test: every page boundary
// copies the right stage's rank and layer slice.
TEST(PlanTransfersTest, CopiesCorrectStageRankAndLayerPerBoundary) {
  const std::vector<std::uint32_t> tokens(65, 42);
  const AttachDestinationRequest destination = Destination(tokens);

  engine::KvPageManager manager(4, 6);
  std::vector<engine::KvCachePage> occupied;
  occupied.push_back(Required(manager.ReservePageWithAlignment(1)));
  occupied.push_back(Required(manager.ReservePageWithAlignment(1)));
  std::vector<engine::KvCachePage> source_pages;
  source_pages.push_back(Required(manager.ReservePageWithAlignment(1)));
  source_pages.push_back(Required(manager.ReservePageWithAlignment(1)));
  ASSERT_EQ(source_pages[0].page(), 2U);
  ASSERT_EQ(source_pages[1].page(), 3U);

  for (const auto& [stride, stages] :
       std::array<std::pair<std::uint64_t, std::size_t>, 2>{
           {{kFullPageBytes, 1}, {kStagePageBytes, 2}}}) {
    CheckPlan(tokens, destination, source_pages, stride, stages);
  }
}

TEST(PlanTransfersTest, RejectsMissingSourcePages) {
  const std::vector<std::uint32_t> tokens(65, 42);
  const AttachDestinationRequest destination = Destination(tokens);
  const std::vector<engine::KvCacheArena> arenas = Arenas(kFullPageBytes);
  auto layout = KimiFp8Layout(TestKimiLayout(), arenas, 1);
  ASSERT_TRUE(layout.ok());

  const std::vector<std::size_t> only_one{2};
  const auto plan = PlanTransfers(arenas, only_one, destination, *layout);
  ASSERT_FALSE(plan.ok());
  EXPECT_EQ(plan.status().message(), "source cache page is missing");
}

using engine::testing::MockExecutor;

KvImport Reserve(engine::ModelExecutor& decoder) {
  KvImport reservation{Required(decoder.ReserveSlot()), {}};
  CHECK(reservation.slot.ReserveCapacity(2));
  reservation.pages.push_back(Required(decoder.ReservePage(0)));
  reservation.pages.push_back(Required(decoder.ReservePage(64)));
  return reservation;
}

// The fake-transport state machine: partial writes never become visible
// and the reservations survive until a terminal result.
TEST(KvExportTest, PartialWriteKeepsReservationsAndVisibilityClosed) {
  const std::vector<std::uint32_t> tokens(65, 42);

  const std::vector<engine::KvCacheArena> arenas = Arenas(kFullPageBytes);
  auto layout = KimiFp8Layout(TestKimiLayout(), arenas, 1);
  ASSERT_TRUE(layout.ok());

  auto [source, source_trace] = MockExecutor::Create(1);
  auto [decoder, decode_trace] = MockExecutor::Create(1);
  source->SetCacheArenas(arenas);
  decoder->SetCacheArenas(arenas);
  const auto reservation = Reserve(*decoder);
  const auto destination =
      PrepareDestination(*decoder, reservation, *layout, tokens, "host");
  ASSERT_TRUE(destination.ok()) << destination.status();
  engine::KvPageManager manager(4, 8);
  auto slot = manager.ReserveSlot();
  ASSERT_TRUE(slot.has_value());
  ASSERT_TRUE(Required(slot).ReserveCapacity(2));
  std::vector<engine::KvCachePage> pages;
  pages.push_back(Required(manager.ReservePageWithAlignment(1)));
  pages.push_back(Required(manager.ReservePageWithAlignment(1)));

  KvExport kv_export("req-1", std::move(Required(slot)), std::move(pages), 42);
  EXPECT_FALSE(kv_export.IsTerminal());
  EXPECT_FALSE(kv_export.IsVisible());
  EXPECT_EQ(manager.PagesAvailable(), 6U);

  // The sink fails partway: three writes succeed, the fourth fails.
  std::size_t writes = 0;
  const TransferSink failing_sink = [&](const TransferPage&) {
    return ++writes == 4 ? absl::AbortedError("transport write failed")
                         : absl::OkStatus();
  };
  const auto partial =
      kv_export.Transfer(*source, *decoder, reservation, *destination, *layout,
                         tokens, failing_sink);
  ASSERT_TRUE(partial.ok()) << partial.status();
  EXPECT_FALSE(partial->finished);
  EXPECT_EQ(partial->status, "in_progress");
  EXPECT_FALSE(kv_export.IsTerminal());
  EXPECT_FALSE(kv_export.IsVisible());
  // The slot reservation and both page reservations are still held.
  EXPECT_EQ(manager.PagesAvailable(), 6U);
  EXPECT_TRUE(kv_export.Cancel().finished);
  EXPECT_TRUE(kv_export.IsTerminal());
  EXPECT_FALSE(kv_export.IsVisible());
  // Terminal: the pages and the budget are released.
  EXPECT_EQ(manager.PagesAvailable(), 8U);
}

TEST(KvExportTest, RetryAfterPartialWriteCanStillFinish) {
  const std::vector<std::uint32_t> tokens(65, 42);

  const std::vector<engine::KvCacheArena> arenas = Arenas(kFullPageBytes);
  auto layout = KimiFp8Layout(TestKimiLayout(), arenas, 1);
  ASSERT_TRUE(layout.ok());

  auto [source, source_trace] = MockExecutor::Create(1);
  auto [decoder, decode_trace] = MockExecutor::Create(1);
  source->SetCacheArenas(arenas);
  decoder->SetCacheArenas(arenas);
  const auto reservation = Reserve(*decoder);
  const auto destination =
      PrepareDestination(*decoder, reservation, *layout, tokens, "host");
  ASSERT_TRUE(destination.ok()) << destination.status();
  engine::KvPageManager manager(4, 8);
  auto slot = manager.ReserveSlot();
  ASSERT_TRUE(slot.has_value());
  ASSERT_TRUE(Required(slot).ReserveCapacity(2));
  std::vector<engine::KvCachePage> pages;
  pages.push_back(Required(manager.ReservePageWithAlignment(1)));
  pages.push_back(Required(manager.ReservePageWithAlignment(1)));

  KvExport kv_export("req-2", std::move(Required(slot)), std::move(pages), 7);
  std::size_t writes = 0;
  const auto partial = kv_export.Transfer(
      *source, *decoder, reservation, *destination, *layout, tokens,
      [&](const TransferPage&) {
        return ++writes == 4 ? absl::AbortedError("transient")
                             : absl::OkStatus();
      });
  ASSERT_TRUE(partial.ok());
  EXPECT_FALSE(partial->finished);

  // A retry runs the whole plan again and finishes terminally.
  const auto finished = kv_export.Transfer(
      *source, *decoder, reservation, *destination, *layout, tokens,
      [](const TransferPage&) { return absl::OkStatus(); });
  ASSERT_TRUE(finished.ok()) << finished.status();
  EXPECT_TRUE(finished->finished);
  EXPECT_EQ(finished->status, "ok");
  EXPECT_EQ(finished->first_token, 7U);
  EXPECT_EQ(finished->transferred_tokens, 65U);
  EXPECT_EQ(finished->transferred_bytes, 16 * kFullPageBytes);
  EXPECT_TRUE(kv_export.IsTerminal());
  EXPECT_TRUE(kv_export.IsVisible());
  EXPECT_EQ(manager.PagesAvailable(), 8U);

  EXPECT_EQ(kv_export.Cancel().status, "ok");
  EXPECT_TRUE(kv_export.IsVisible());
  // A terminal export refuses further transfers.
  const auto again = kv_export.Transfer(
      *source, *decoder, reservation, *destination, *layout, tokens,
      [](const TransferPage&) { return absl::OkStatus(); });
  ASSERT_FALSE(again.ok());
}

TEST(KvExportTest, CancelIsTerminalAndIdempotent) {
  const std::vector<std::uint32_t> tokens(65, 42);

  const std::vector<engine::KvCacheArena> arenas = Arenas(kFullPageBytes);
  auto layout = KimiFp8Layout(TestKimiLayout(), arenas, 1);
  ASSERT_TRUE(layout.ok());

  auto [source, source_trace] = MockExecutor::Create(1);
  auto [decoder, decode_trace] = MockExecutor::Create(1);
  source->SetCacheArenas(arenas);
  decoder->SetCacheArenas(arenas);
  const auto reservation = Reserve(*decoder);
  const auto destination =
      PrepareDestination(*decoder, reservation, *layout, tokens, "host");
  ASSERT_TRUE(destination.ok()) << destination.status();
  engine::KvPageManager manager(4, 8);
  auto slot = manager.ReserveSlot();
  std::vector<engine::KvCachePage> pages;
  pages.push_back(Required(manager.ReservePageWithAlignment(1)));
  pages.push_back(Required(manager.ReservePageWithAlignment(1)));
  KvExport kv_export("req-3", std::move(Required(slot)), std::move(pages), 9);
  EXPECT_EQ(manager.PagesAvailable(), 6U);

  const TransferReceipt cancelled = kv_export.Cancel();
  EXPECT_TRUE(cancelled.finished);
  EXPECT_EQ(cancelled.status, "failed");
  EXPECT_EQ(manager.PagesAvailable(), 8U);
  EXPECT_TRUE(kv_export.IsTerminal());
  EXPECT_FALSE(kv_export.IsVisible());
  // Cancelling again keeps the terminal state.
  const TransferReceipt again = kv_export.Cancel();
  EXPECT_TRUE(again.finished);
  EXPECT_EQ(manager.PagesAvailable(), 8U);
}

TEST(KvExportTest, HybridStateFencesAndSlotBoundaries) {
  const auto cfg = config::ModelConfig::ParseFile(
      std::string(OPENINFER_QWEN_DIR) + "/qwen3_5_122b_a10b/config.json");
  ASSERT_TRUE(cfg.ok());
  const auto stages = engine::QwenStages(*cfg, 2, 2);
  ASSERT_TRUE(stages.ok());
  const auto& stage = stages->front();
  const auto stride = stage.conv_bytes + stage.recurrent_bytes;
  auto arenas = Arenas(stage.page_bytes);
  arenas.resize(4);
  for (auto& arena : arenas) {
    arena.state_address = arena.address + arena.length;
    arena.state_length = 2 * stride;
  }
  const auto layout = QwenCacheLayout(*cfg, arenas, 2, 2, "revision1");
  ASSERT_TRUE(layout.ok()) << layout.status();
  auto [source, source_trace] = MockExecutor::Create(1);
  auto [decoder, decode_trace] = MockExecutor::Create(1);
  source->SetCacheArenas(arenas);
  auto other_slot = Required(source->ReserveSlot());
  auto reserved = Reserve(*source);
  KvExport transfer("hybrid", std::move(reserved.slot),
                    std::move(reserved.pages), 7);
  auto target = arenas;
  for (auto& arena : target) {
    arena.address += 0x100000000ULL;
    arena.state_address += 0x100000000ULL;
  }
  decoder->SetCacheArenas(target);
  const auto reservation = Reserve(*decoder);
  const std::vector<std::uint32_t> tokens(65, 42);
  auto request =
      PrepareDestination(*decoder, reservation, *layout, tokens, "host");
  ASSERT_TRUE(request.ok()) << request.status();
  std::vector<TransferPage> writes;
  const auto run = [&](std::size_t fail) {
    writes.clear();
    return transfer.Transfer(*source, *decoder, reservation, *request, *layout,
                             tokens, [&](const TransferPage& copy) {
                               writes.push_back(copy);
                               return writes.size() == fail
                                          ? absl::AbortedError("partial")
                                          : absl::OkStatus();
                             });
  };
  request->destination.mooncake.ranks[0].state_address = "0x900000000";
  EXPECT_FALSE(run(0).ok());
  EXPECT_TRUE(writes.empty());
  request = PrepareDestination(*decoder, reservation, *layout, tokens, "host");
  ASSERT_TRUE(request.ok());
  --arenas.front().state_length;
  source->SetCacheArenas(arenas);
  EXPECT_FALSE(run(0).ok());
  EXPECT_TRUE(writes.empty());
  ++arenas.front().state_length;
  source->SetCacheArenas(arenas);
  *source_trace.fail_cache_fence = true;
  EXPECT_FALSE(run(0).ok());
  EXPECT_TRUE(writes.empty());
  *source_trace.fail_cache_fence = false;
  const auto partial = run(16);
  ASSERT_TRUE(partial.ok()) << partial.status();
  EXPECT_FALSE(partial->finished);
  EXPECT_EQ(partial->transferred_tokens, 0U);
  EXPECT_FALSE(transfer.IsVisible());
  EXPECT_FALSE(decoder->InstalledSlot().has_value());
  *decode_trace.fail_cache_fence = true;
  EXPECT_FALSE(run(0).ok());
  EXPECT_FALSE(transfer.IsVisible());
  EXPECT_FALSE(decoder->InstalledSlot().has_value());
  EXPECT_EQ(source->AvailablePages(), source->TotalPages() - 2);
  *decode_trace.fail_cache_fence = false;
  const auto done = run(0);
  ASSERT_TRUE(done.ok()) << done.status();
  ASSERT_TRUE(done->finished);
  EXPECT_EQ(done->transferred_bytes, 4 * (2 * stage.page_bytes + stride));
  EXPECT_TRUE(transfer.IsVisible());
  EXPECT_TRUE(decoder->ImportedSequenceState());
  EXPECT_EQ(decoder->InstalledSlot(), 0U);
  EXPECT_EQ(source->AvailablePages(), source->TotalPages());
  EXPECT_EQ(decoder->AvailablePages(), decoder->TotalPages() - 2);
  ASSERT_EQ(writes.size(), 16U);
  for (std::size_t rank = 0; rank < 4; ++rank) {
    const auto& conv = writes[4 * rank + 2];
    const auto& rec = writes[4 * rank + 3];
    EXPECT_EQ(conv.source, arenas[rank].state_address + stride);
    EXPECT_EQ(conv.target, target[rank].state_address);
    EXPECT_EQ(conv.length, stage.conv_bytes);
    EXPECT_EQ(rec.source, conv.source + conv.length);
    EXPECT_EQ(rec.target + rec.length, target[rank].state_address + stride);
  }
}

}  // namespace
}  // namespace openinfer::disagg
