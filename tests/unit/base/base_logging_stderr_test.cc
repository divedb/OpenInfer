#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <array>
#include <cstdio>
#include <string>
#include <vector>

#include "absl/strings/str_split.h"

namespace openinfer::base {
namespace {

using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::EndsWith;
using ::testing::ExitedWithCode;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::MatchesRegex;
using ::testing::Not;
using ::testing::ResultOf;

// EXPECT_EXIT captures stderr. exec gives each check fresh Abseil state.
[[noreturn]] void RunProbe(std::string argument) {
  std::string path = OPENINFER_LOGGING_PROBE_PATH;
  std::array<char*, 3> argv = {path.data(), argument.data(), nullptr};
  execv(path.c_str(), argv.data());
  std::perror(path.c_str());
  _exit(127);
}

std::vector<std::string> Lines(const std::string& output) {
  return absl::StrSplit(output, '\n', absl::SkipEmpty());
}

TEST(LoggingStderrTest, PrefixesMessagesWithSeverityTimeThreadAndLocation) {
  const std::string prefix =
      "[0-9]{4} [0-9]{2}:[0-9]{2}:[0-9]{2}[.][0-9]{6}"
      " +[0-9]+ logging_probe[.]cc:[0-9]+[]] ";

  EXPECT_EXIT(
      RunProbe("info"), ExitedWithCode(0),
      ResultOf(Lines,
               ElementsAre(MatchesRegex("I" + prefix + "info-message"),
                           MatchesRegex("W" + prefix + "warning-message"),
                           MatchesRegex("E" + prefix + "error-message"))));
}

TEST(LoggingStderrTest, WarningSuppressesInfo) {
  EXPECT_EXIT(RunProbe("warning"), ExitedWithCode(0),
              ResultOf(Lines, ElementsAre(EndsWith("warning-message"),
                                          EndsWith("error-message"))));
}

TEST(LoggingStderrTest, ErrorSuppressesInfoAndWarning) {
  EXPECT_EXIT(RunProbe("error"), ExitedWithCode(0),
              ResultOf(Lines, ElementsAre(EndsWith("error-message"))));
}

TEST(LoggingStderrTest, FatalSilencesNonfatalMessages) {
  EXPECT_EXIT(RunProbe("fatal"), ExitedWithCode(0), IsEmpty());
}

TEST(LoggingStderrTest, ReportsInvalidLevelBeforeLoggingMessages) {
  EXPECT_EXIT(RunProbe("verbose"), ExitedWithCode(2),
              AllOf(HasSubstr("unknown log level \"verbose\""),
                    Not(HasSubstr("-message"))));
}

TEST(InitializeLoggingTest, ConcurrentFirstCallsLeaveConsistentThresholds) {
  EXPECT_EXIT(RunProbe("--concurrent"), ExitedWithCode(0), IsEmpty());
}

}  // namespace
}  // namespace openinfer::base
