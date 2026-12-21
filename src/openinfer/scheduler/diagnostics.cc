#include "openinfer/scheduler/diagnostics.h"

#include <cstdint>

#include "absl/log/log.h"
#include "absl/strings/str_cat.h"

namespace openinfer::scheduler {

bool BatcherDiagnostics::MaybeReport(bool force, std::uint64_t total,
                                     std::size_t used_pages,
                                     std::size_t reserved_pages,
                                     std::size_t decode_tasks,
                                     std::size_t prefill_tasks) {
  const std::chrono::steady_clock::time_point now =
      std::chrono::steady_clock::now();
  if (!force && now - last_report_ < kInterval) {
    return false;
  }
  last_report_ = now;
  const BatcherCounters& counters = counters_;
  LOG(INFO) << absl::StrCat(
      "infire_batcher_stats admitted=", counters.admitted, " retired=", total,
      " admission_deferrals=", counters.admission_deferrals,
      " evictions=", counters.evictions,
      " prefill_tokens=", counters.prefill_tokens,
      " replay_tokens=", counters.replay_tokens,
      " decode_rows=", counters.decode_rows,
      " pure_decode_batches=", counters.pure_decode_batches,
      " mixed_batches=", counters.mixed_batches,
      " prefill_batches=", counters.prefill_batches,
      " empty_batches=", counters.empty_batches,
      " peak_used_pages=", counters.peak_used_pages, " used_pages=", used_pages,
      " reserved_pages=", reserved_pages, " decode_tasks=", decode_tasks,
      " prefill_tasks=", prefill_tasks);
  return true;
}

}  // namespace openinfer::scheduler
