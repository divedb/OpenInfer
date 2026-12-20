#include "openinfer/base/logging.h"

#include <atomic>
#include <mutex>

#include "absl/base/log_severity.h"
#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/status/status.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"

namespace openinfer::base {
namespace {

// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
ABSL_CONST_INIT std::atomic<bool> g_initialized{false};

absl::LogSeverity ToAbslSeverity(LogLevel level) {
  switch (level) {
    case LogLevel::kInfo:
      return absl::LogSeverity::kInfo;
    case LogLevel::kWarning:
      return absl::LogSeverity::kWarning;
    case LogLevel::kError:
      return absl::LogSeverity::kError;
    case LogLevel::kFatal:
      return absl::LogSeverity::kFatal;
  }

  return absl::LogSeverity::kInfo;
}

}  // namespace

std::string_view LogLevelName(LogLevel level) {
  switch (level) {
    case LogLevel::kInfo:
      return "info";
    case LogLevel::kWarning:
      return "warning";
    case LogLevel::kError:
      return "error";
    case LogLevel::kFatal:
      return "fatal";
  }

  return "info";
}

absl::StatusOr<LogLevel> ParseLogLevel(std::string_view text) {
  for (const LogLevel level : {LogLevel::kInfo, LogLevel::kWarning,
                               LogLevel::kError, LogLevel::kFatal}) {
    if (absl::EqualsIgnoreCase(text, LogLevelName(level))) {
      return level;
    }
  }

  return absl::InvalidArgumentError(
      absl::StrCat("unknown log level \"", text,
                   "\"; expected one of info, warning, error, fatal"));
}

void InitializeLogging(LogLevel min_level) {
  // Serialize writers so concurrent calls cannot leave mismatched thresholds.
  static std::mutex mutex;
  const std::lock_guard lock(mutex);
  if (!g_initialized.load(std::memory_order_relaxed)) {
    absl::InitializeLog();
  }

  const auto threshold =
      static_cast<absl::LogSeverityAtLeast>(ToAbslSeverity(min_level));
  absl::SetMinLogLevel(threshold);
  absl::SetStderrThreshold(threshold);
  g_initialized.store(true, std::memory_order_release);
}

bool IsLoggingInitialized() {
  return g_initialized.load(std::memory_order_acquire);
}

}  // namespace openinfer::base
