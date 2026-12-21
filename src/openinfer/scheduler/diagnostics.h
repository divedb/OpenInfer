#ifndef OPENINFER_SCHEDULER_DIAGNOSTICS_H_
#define OPENINFER_SCHEDULER_DIAGNOSTICS_H_

#include <chrono>
#include <cstdint>

namespace openinfer::scheduler {

/// \brief The batcher's lifetime counters.
///
/// Field names and the report line match the reference's
/// `INFIRE_DECODE_DIAGNOSTICS` output so deployments keep their
/// dashboards.
struct BatcherCounters {
  std::uint64_t admitted = 0;
  std::uint64_t admission_deferrals = 0;
  std::uint64_t evictions = 0;
  std::uint64_t prefill_tokens = 0;
  std::uint64_t replay_tokens = 0;
  std::uint64_t decode_rows = 0;
  std::uint64_t pure_decode_batches = 0;
  std::uint64_t mixed_batches = 0;
  std::uint64_t prefill_batches = 0;
  std::uint64_t empty_batches = 0;
  std::size_t peak_used_pages = 0;
};

/// \brief Periodic reporting of the scheduler's counters.
///
/// Emits the reference's `infire_batcher_stats` line at most once per
/// interval, plus once when the batcher goes idle. Model-thread only;
/// not thread-safe.
class BatcherDiagnostics {
 public:
  /// \brief Creates the reporter.
  BatcherDiagnostics() = default;

  /// \brief Returns the counters to mutate before reporting.
  BatcherCounters& counters() { return counters_; }

  /// \brief Returns the counters for inspection.
  [[nodiscard]] const BatcherCounters& counters() const { return counters_; }

  /// \brief Resets the report clock.
  void Touch() { last_report_ = std::chrono::steady_clock::now(); }

  /// \brief Reports when the interval elapsed, or when forced.
  ///
  /// \param force          Report regardless of the interval.
  /// \param total          Completed (retired) requests.
  /// \param used_pages     Pages the executor holds now.
  /// \param reserved_pages The admission budget's reserved pages.
  /// \param decode_tasks   Running decode tasks.
  /// \param prefill_tasks  Queued prefill tasks.
  /// \return               True when a line was emitted.
  bool MaybeReport(bool force, std::uint64_t total, std::size_t used_pages,
                   std::size_t reserved_pages, std::size_t decode_tasks,
                   std::size_t prefill_tasks);

  /// The reference's report interval.
  static constexpr std::chrono::seconds kInterval{2};

 private:
  BatcherCounters counters_;
  std::chrono::steady_clock::time_point last_report_ =
      std::chrono::steady_clock::now();
};

}  // namespace openinfer::scheduler

#endif  // OPENINFER_SCHEDULER_DIAGNOSTICS_H_
