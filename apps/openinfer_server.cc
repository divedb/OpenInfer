#include <pthread.h>

#include <cerrno>
#include <csignal>
#include <iostream>
#include <span>
#include <utility>

#include "openinfer/base/logging.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/serving/server_main.h"

namespace {
absl::Status Run(int argc, char** argv) {
  sigset_t signals;
  sigemptyset(&signals);
  sigaddset(&signals, SIGINT);
  sigaddset(&signals, SIGTERM);
  if (pthread_sigmask(SIG_BLOCK, &signals, nullptr) != 0) {
    return absl::InternalError("cannot block termination signals");
  }
  const auto arguments =
      std::span(argv, static_cast<std::size_t>(argc)).subspan(1);
  OPENINFER_ASSIGN_OR_RETURN(
      auto args,
      openinfer::serving::ParseServerArgs(
          std::vector<std::string>(arguments.begin(), arguments.end()),
          openinfer::base::Env::FromProcess()));
  if (!args.help.empty()) {
    std::cout << args.help;
    return absl::OkStatus();
  }
  const auto timeout = absl::Seconds(args.shutdown_timeout_seconds);
  OPENINFER_ASSIGN_OR_RETURN(
      auto server, openinfer::serving::Server::Start(std::move(args)));
  const timespec interval{0, 100000000};
  while (server->Status().ok()) {
    if (sigtimedwait(&signals, nullptr, &interval) >= 0) {
      break;
    }
    if (errno != EAGAIN && errno != EINTR) {
      return absl::InternalError("sigtimedwait failed");
    }
  }
  // Restore default signal delivery so a second signal forces termination.
  if (pthread_sigmask(SIG_UNBLOCK, &signals, nullptr) != 0) {
    return absl::InternalError("cannot unblock termination signals");
  }
  auto status = server->Shutdown(timeout);
  if (absl::IsDeadlineExceeded(status)) {
    std::cerr << status << '\n';
    return absl::OkStatus();
  }
  return status;
}
}  // namespace

int main(int argc, char** argv) {
  openinfer::base::InitializeLogging(openinfer::base::LogLevel::kInfo);
  const auto status = Run(argc, argv);
  if (!status.ok()) {
    std::cerr << status << '\n';
  }
  return status.ok() ? 0 : 1;
}
