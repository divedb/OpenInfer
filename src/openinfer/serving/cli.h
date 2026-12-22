#ifndef OPENINFER_SERVING_CLI_H_
#define OPENINFER_SERVING_CLI_H_

#include <cstdint>
#include <string>
#include <vector>

#include "openinfer/config/runtime_options.h"

namespace openinfer::serving {

struct ServerArgs {
  config::RuntimeOptions runtime;
  bool fake_executor = false;
  std::uint32_t shutdown_timeout_seconds = 30;
  std::string help;
};

/// Parses argv without the program name. Explicit values override the
/// environment.
absl::StatusOr<ServerArgs> ParseServerArgs(std::vector<std::string> args,
                                           const base::Env& env);

}  // namespace openinfer::serving

#endif  // OPENINFER_SERVING_CLI_H_
