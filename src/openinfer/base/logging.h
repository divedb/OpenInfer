#ifndef OPENINFER_BASE_LOGGING_H_
#define OPENINFER_BASE_LOGGING_H_

#include <string_view>

#include "absl/log/check.h"  // IWYU: export
#include "absl/log/log.h"    // IWYU: export
#include "absl/status/statusor.h"

namespace openinfer::base {

/// \brief The minimum severity a `LOG` statement must have to be emitted.
///
/// One-to-one with `absl::LogSeverity`; the value of the server's
/// `--log-level` flag. `kFatal` as a level is the quiet mode: only
/// FATAL-severity messages are emitted, and each of those — like a failed
/// `CHECK` — still terminates the process.
enum class LogLevel {
  /// Every severity is emitted.
  kInfo,
  /// `WARNING` and above.
  kWarning,
  /// `ERROR` and above.
  kError,
  /// `FATAL` only: messages that terminate the process, and failed `CHECK`s.
  kFatal,
};

/// \brief Returns the canonical lowercase spelling of a level.
///
/// \param level The level to name.
/// \return      One of "info", "warning", "error" or "fatal".
std::string_view LogLevelName(LogLevel level);

/// \brief Parses a `--log-level` value.
///
/// A `LogLevelName` is accepted in any case. Anything else (other words,
/// empty input, surrounding whitespace) is rejected with InvalidArgument
/// naming the rejected value, so startup can report it.
///
/// \param text The flag value to parse.
/// \return     The parsed level, or `InvalidArgumentError` naming the rejected
///             value and the accepted spellings.
absl::StatusOr<LogLevel> ParseLogLevel(std::string_view text);

/// \brief Initializes process logging and sets the minimum level.
///
/// Call it once from `main`, before anything logs: a message logged earlier
/// is still written to stderr, but with a placeholder timestamp.
///
/// What it does:
///   * runs `absl::InitializeLog()` exactly once per process. Abseil treats
///     a second direct call as fatal, so project code never calls that one;
///   * suppresses every `LOG` below `min_level`: nothing is dispatched, to
///     any sink, `VLOG` included. The stream operands of a plain `LOG` are
///     still evaluated, so they stay cheap and side-effect free
///     (docs/CODING.md);
///   * lowers Abseil's stderr threshold to `min_level`. Once initialized,
///     Abseil keeps only ERROR and above on stderr by default, which would
///     hide the startup lines. With both thresholds equal, everything that
///     passes the level filter is written to stderr as
///     `I1219 21:54:12.345678 1234567 file.cc:42] message`.
///
/// The reference wrote its startup lines to stdout with `println!`. Here
/// they keep their text and move to stderr behind that prefix.
///
/// Thread-safe and idempotent. A later call leaves the process initialized
/// and only moves the level, so tests may switch levels freely.
///
/// \param min_level The minimum severity to emit.
void InitializeLogging(LogLevel min_level);

/// \brief Reports whether process logging has been initialized.
///
/// \return True once `InitializeLogging` has completed in this process.
///         Thread-safe.
bool IsLoggingInitialized();

}  // namespace openinfer::base

#endif  // OPENINFER_BASE_LOGGING_H_
