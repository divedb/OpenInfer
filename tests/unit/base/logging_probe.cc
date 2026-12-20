#include <barrier>
#include <span>
#include <string_view>
#include <thread>
#include <vector>

#include "absl/log/globals.h"
#include "openinfer/base/logging.h"

namespace {

void InitializeConcurrently() {
  using openinfer::base::LogLevel;
  CHECK(!openinfer::base::IsLoggingInitialized());
  constexpr int kThreads = 8;
  std::barrier start(kThreads);
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int i = 0; i < kThreads; ++i) {
    const auto level = i % 2 == 0 ? LogLevel::kInfo : LogLevel::kWarning;
    threads.emplace_back([&start, level] {
      start.arrive_and_wait();
      openinfer::base::InitializeLogging(level);
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }

  // Either caller may win, but both thresholds must come from the same call.
  CHECK(openinfer::base::IsLoggingInitialized());
  const auto level = absl::MinLogLevel();
  CHECK(level == absl::LogSeverityAtLeast::kInfo ||
        level == absl::LogSeverityAtLeast::kWarning);
  CHECK_EQ(level, absl::StderrThreshold());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    return 2;
  }
  const std::string_view argument = std::span(argv, 2U)[1];
  if (argument == "--concurrent") {
    InitializeConcurrently();
    return 0;
  }

  const auto level = openinfer::base::ParseLogLevel(argument);
  if (!level.ok()) {
    LOG(ERROR) << level.status().message();
    return 2;
  }

  openinfer::base::InitializeLogging(*level);
  LOG(INFO) << "info-message";
  LOG(WARNING) << "warning-message";
  LOG(ERROR) << "error-message";
  return 0;
}
