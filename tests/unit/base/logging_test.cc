#include "openinfer/base/logging.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/base/log_severity.h"
#include "absl/log/globals.h"
#include "absl/log/log_entry.h"
#include "absl/log/log_sink.h"
#include "absl/log/log_sink_registry.h"
#include "absl/status/status.h"

namespace openinfer::base {
namespace {

using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Values;

struct LevelCase {
  LogLevel level;
  std::string_view name;
  std::string_view alternate;
};

class LogLevelTest : public ::testing::TestWithParam<LevelCase> {};

TEST_P(LogLevelTest, ReturnsCanonicalName) {
  const auto& param = GetParam();

  EXPECT_EQ(LogLevelName(param.level), param.name);
}

TEST_P(LogLevelTest, ParsesNamesRegardlessOfCase) {
  const auto& param = GetParam();
  for (auto input : {param.name, param.alternate}) {
    SCOPED_TRACE(input);

    const auto parsed = ParseLogLevel(input);

    ASSERT_TRUE(parsed.ok()) << parsed.status();
    EXPECT_EQ(*parsed, param.level);
  }
}

INSTANTIATE_TEST_SUITE_P(
    Levels, LogLevelTest,
    Values(LevelCase{LogLevel::kInfo, "info", "INFO"},
           LevelCase{LogLevel::kWarning, "warning", "Warning"},
           LevelCase{LogLevel::kError, "error", "eRrOr"},
           LevelCase{LogLevel::kFatal, "fatal", "FATAL"}),
    [](const ::testing::TestParamInfo<LevelCase>& test_case) {
      return std::string(test_case.param.name);
    });

class InvalidLogLevelTest : public ::testing::TestWithParam<std::string> {};

TEST_P(InvalidLogLevelTest, ReportsRejectedInputAndValidNames) {
  const auto& input = GetParam();

  const auto result = ParseLogLevel(input);

  ASSERT_FALSE(result.ok());
  EXPECT_EQ(result.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(result.status().message(), HasSubstr("\"" + input + "\""));
  EXPECT_THAT(result.status().message(),
              HasSubstr("info, warning, error, fatal"));
}

INSTANTIATE_TEST_SUITE_P(InvalidInputs, InvalidLogLevelTest,
                         Values("", "warn", "verbose", "1", " info", "info ",
                                "Info,"));

using Message = std::pair<absl::LogSeverity, std::string>;

class RecordingSink final : public absl::LogSink {
 public:
  void Send(const absl::LogEntry& entry) override {
    messages.emplace_back(entry.log_severity(), entry.text_message());
  }

  std::vector<Message> messages;
};

class LoggingTest : public ::testing::Test {
 public:
  LoggingTest() { absl::AddLogSink(&sink_); }
  LoggingTest(const LoggingTest&) = delete;
  LoggingTest& operator=(const LoggingTest&) = delete;
  LoggingTest(LoggingTest&&) = delete;
  LoggingTest& operator=(LoggingTest&&) = delete;

  ~LoggingTest() override {
    absl::RemoveLogSink(&sink_);
    absl::SetMinLogLevel(min_level_);
    absl::SetStderrThreshold(stderr_threshold_);
    absl::SetGlobalVLogLevel(vlog_level_);
  }

 protected:
  [[nodiscard]] const std::vector<Message>& messages() const {
    return sink_.messages;
  }

 private:
  RecordingSink sink_;
  const absl::LogSeverityAtLeast min_level_ = absl::MinLogLevel();
  const absl::LogSeverityAtLeast stderr_threshold_ = absl::StderrThreshold();
  const int vlog_level_ = absl::SetGlobalVLogLevel(0);
};

TEST_F(LoggingTest, ReinitializationUpdatesBothThresholds) {
  InitializeLogging(LogLevel::kError);

  InitializeLogging(LogLevel::kInfo);

  EXPECT_TRUE(IsLoggingInitialized());
  EXPECT_EQ(absl::MinLogLevel(), absl::LogSeverityAtLeast::kInfo);
  EXPECT_EQ(absl::StderrThreshold(), absl::LogSeverityAtLeast::kInfo);
}

TEST_F(LoggingTest, EvaluatesOperandsOfSuppressedMessages) {
  InitializeLogging(LogLevel::kWarning);
  int evaluations = 0;

  LOG(INFO) << ++evaluations;

  EXPECT_EQ(evaluations, 1);
  EXPECT_THAT(messages(), IsEmpty());
}

TEST_F(LoggingTest, SuppressesEnabledVlogBelowWarning) {
  absl::SetGlobalVLogLevel(1);
  InitializeLogging(LogLevel::kInfo);
  VLOG(1) << "visible";

  InitializeLogging(LogLevel::kWarning);
  VLOG(1) << "suppressed";

  EXPECT_THAT(messages(), ::testing::ElementsAre(
                              Message{absl::LogSeverity::kInfo, "visible"}));
}

struct FilterCase {
  LogLevel level;
  absl::LogSeverityAtLeast threshold;
  std::vector<Message> expected;
};

class LogFilteringTest : public LoggingTest,
                         public ::testing::WithParamInterface<FilterCase> {};

TEST_P(LogFilteringTest, SetsBothThresholds) {
  const auto& param = GetParam();

  InitializeLogging(param.level);

  EXPECT_TRUE(IsLoggingInitialized());
  EXPECT_EQ(absl::MinLogLevel(), param.threshold);
  EXPECT_EQ(absl::StderrThreshold(), param.threshold);
}

TEST_P(LogFilteringTest, DispatchesOnlyEnabledMessages) {
  const auto& param = GetParam();
  InitializeLogging(param.level);

  LOG(INFO) << "info-message";
  LOG(WARNING) << "warning-message";
  LOG(ERROR) << "error-message";

  EXPECT_EQ(messages(), param.expected);
}

INSTANTIATE_TEST_SUITE_P(
    Thresholds, LogFilteringTest,
    Values(FilterCase{LogLevel::kInfo,
                      absl::LogSeverityAtLeast::kInfo,
                      {{absl::LogSeverity::kInfo, "info-message"},
                       {absl::LogSeverity::kWarning, "warning-message"},
                       {absl::LogSeverity::kError, "error-message"}}},
           FilterCase{LogLevel::kWarning,
                      absl::LogSeverityAtLeast::kWarning,
                      {{absl::LogSeverity::kWarning, "warning-message"},
                       {absl::LogSeverity::kError, "error-message"}}},
           FilterCase{LogLevel::kError,
                      absl::LogSeverityAtLeast::kError,
                      {{absl::LogSeverity::kError, "error-message"}}},
           FilterCase{LogLevel::kFatal, absl::LogSeverityAtLeast::kFatal, {}}),
    [](const ::testing::TestParamInfo<FilterCase>& test_case) {
      return std::string(LogLevelName(test_case.param.level));
    });

}  // namespace
}  // namespace openinfer::base
