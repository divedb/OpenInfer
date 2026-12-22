#include "openinfer/serving/cli.h"

#include <algorithm>
#include <map>

#include "CLI/CLI.hpp"
#include "openinfer/base/status_macros.h"

namespace openinfer::serving {

absl::StatusOr<ServerArgs> ParseServerArgs(std::vector<std::string> args,
                                           const base::Env& env) {
  ServerArgs result;
  config::CommandLineOptions cli;
  CLI::App app("OpenInfer inference server", "openinfer_server");
  app.add_option("--model-path", cli.model_path);
  app.add_option("--chat-template", cli.chat_template);
  app.add_option("--listen-ip", cli.listen_ip);
  app.add_option("--listen-port", cli.listen_port);
  app.add_option("--max-model-len", cli.max_model_len);
  app.add_option("--max-context-window", cli.max_context_window);
  app.add_option("--max-batch-tokens", cli.max_batch_tokens);
  app.add_option("--task-limit", cli.task_limit);
  app.add_option("--tensor-parallel-size", cli.tensor_parallel_size);
  app.add_option("--pipeline-parallel-size", cli.pipeline_parallel_size);
  app.add_option("--bootstrap-ip", cli.bootstrap_ip);
  app.add_option("--prefill-port", cli.prefill_port);
  app.add_option("--mooncake-peer-name", cli.mooncake_peer_name);
  app.add_option("--mooncake-hca", cli.mooncake_hca);
  using Role = config::ExecutionRole;
  using Transport = config::TransportKind;
  const std::map<std::string, Role> roles{{"standalone", Role::kStandalone},
                                          {"prefill", Role::kPrefill},
                                          {"decode", Role::kDecode}};
  const std::map<std::string, Transport> transports{{"tcp", Transport::kTcp},
                                                    {"rdma", Transport::kRdma}};
  std::string role;
  std::string transport;
  app.add_option("--execution-role,--execution-mode", role)
      ->check(CLI::IsMember(roles));
  app.add_option("--mooncake-transport", transport)
      ->check(CLI::IsMember(transports));
  app.add_option("--shutdown-timeout", result.shutdown_timeout_seconds,
                 "Seconds to drain in-flight requests (default 30)");
  app.add_flag("--fake-executor", result.fake_executor,
               "Use a deterministic test executor (CPU only)");
  std::reverse(args.begin(), args.end());
  try {
    app.parse(args);
  } catch (const CLI::CallForHelp&) {
    result.help = app.help();
    return result;
  } catch (const CLI::ParseError& e) {
    return absl::InvalidArgumentError(e.what());
  }
  if (!role.empty()) {
    cli.execution_role = roles.at(role);
  }
  if (!transport.empty()) {
    cli.mooncake_transport = transports.at(transport);
  }
  OPENINFER_ASSIGN_OR_RETURN(result.runtime,
                             config::RuntimeOptions::FromEnvironment(env, cli));
  return result;
}

}  // namespace openinfer::serving
