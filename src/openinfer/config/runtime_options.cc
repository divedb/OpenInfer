#include "openinfer/config/runtime_options.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/config/topology.h"

namespace openinfer::config {
namespace {

std::string FlagName(std::string_view flag) { return absl::StrCat("--", flag); }

absl::Status Invalid(std::string_view source, std::string_view message) {
  return absl::InvalidArgumentError(
      absl::StrCat("invalid ", source, ": ", message));
}

// The flag or variable a value came from, for error messages.
std::string SourceName(bool from_cli, std::string_view flag,
                       std::string_view variable) {
  return from_cli ? FlagName(flag) : std::string(variable);
}

// The command-line value if given, else the variable's.
absl::StatusOr<std::optional<std::uint64_t>> ResolveUint64(
    const base::Env& env, const std::optional<std::uint64_t>& cli,
    std::string_view variable) {
  if (cli.has_value()) {
    return cli;
  }
  return env.GetUint64(variable);
}

absl::StatusOr<std::optional<std::string>> ResolveString(
    const base::Env& env, const std::optional<std::string>& cli,
    std::string_view variable) {
  if (cli.has_value()) {
    return cli;
  }
  return env.Get(variable);
}

// A count that must be at least 1 when given.
absl::StatusOr<std::optional<std::size_t>> PositiveOption(
    const base::Env& env, const std::optional<std::uint64_t>& cli,
    std::string_view flag, std::string_view variable) {
  OPENINFER_ASSIGN_OR_RETURN(const auto value,
                             ResolveUint64(env, cli, variable));
  if (value.has_value() && *value == 0) {
    return Invalid(SourceName(cli.has_value(), flag, variable),
                   "must be at least 1");
  }
  if (!value.has_value()) {
    return std::nullopt;
  }
  return static_cast<std::size_t>(*value);
}

absl::StatusOr<std::optional<std::uint16_t>> PortOption(
    const base::Env& env, const std::optional<std::uint64_t>& cli,
    std::string_view flag, std::string_view variable) {
  OPENINFER_ASSIGN_OR_RETURN(const auto value,
                             ResolveUint64(env, cli, variable));
  if (!value.has_value()) {
    return std::nullopt;
  }
  if (*value == 0 || *value > 65535) {
    return Invalid(SourceName(cli.has_value(), flag, variable),
                   absl::StrCat(*value, " is not a TCP port (1-65535)"));
  }
  return static_cast<std::uint16_t>(*value);
}

absl::StatusOr<std::optional<std::string>> StringOption(
    const base::Env& env, const std::optional<std::string>& cli,
    std::string_view flag, std::string_view variable) {
  OPENINFER_ASSIGN_OR_RETURN(auto value, ResolveString(env, cli, variable));
  if (value.has_value() && value->empty()) {
    return Invalid(SourceName(cli.has_value(), flag, variable),
                   "must not be empty");
  }
  return value;
}

template <typename Enum, std::size_t N>
absl::StatusOr<std::optional<Enum>> EnumOption(
    const base::Env& env, const std::optional<Enum>& cli,
    std::string_view variable,
    const std::array<std::pair<std::string_view, Enum>, N>& names) {
  if (cli.has_value()) {
    return cli;
  }
  OPENINFER_ASSIGN_OR_RETURN(const std::optional<std::string> raw,
                             env.Get(variable));
  if (!raw.has_value()) {
    return std::nullopt;
  }
  const std::string lower = absl::AsciiStrToLower(*raw);
  std::string accepted;
  for (const auto& [name, value] : names) {
    if (name == lower) {
      return value;
    }
    absl::StrAppend(&accepted, accepted.empty() ? "" : ", ", name);
  }
  return Invalid(variable,
                 absl::StrCat("\"", *raw, "\" is not one of ", accepted));
}

constexpr std::array<std::pair<std::string_view, ExecutionRole>, 3> kRoles = {{
    {"standalone", ExecutionRole::kStandalone},
    {"prefill", ExecutionRole::kPrefill},
    {"decode", ExecutionRole::kDecode},
}};
constexpr std::array<std::pair<std::string_view, TransportKind>, 2>
    kTransports = {{
        {"rdma", TransportKind::kRdma},
        {"tcp", TransportKind::kTcp},
    }};

absl::Status ReadServer(const base::Env& env, const CommandLineOptions& cli,
                        ServerOptions& server) {
  OPENINFER_ASSIGN_OR_RETURN(
      auto model_path,
      StringOption(env, cli.model_path, "model-path", env::kModelPath));
  if (!model_path.has_value()) {
    return absl::InvalidArgumentError(
        absl::StrCat("missing --model-path (or ", env::kModelPath, ")"));
  }
  server.model_path = *std::move(model_path);
  OPENINFER_ASSIGN_OR_RETURN(
      server.max_model_len, PositiveOption(env, cli.max_model_len,
                                           "max-model-len", env::kMaxModelLen));
  OPENINFER_ASSIGN_OR_RETURN(
      server.max_context_window,
      PositiveOption(env, cli.max_context_window, "max-context-window",
                     env::kMaxContextWindow));
  OPENINFER_ASSIGN_OR_RETURN(server.chat_template_path,
                             StringOption(env, cli.chat_template,
                                          "chat-template", env::kChatTemplate));
  OPENINFER_ASSIGN_OR_RETURN(
      const auto ip,
      StringOption(env, cli.listen_ip, "listen-ip", env::kListenIp));
  server.listen_ip = ip.value_or(server.listen_ip);
  OPENINFER_ASSIGN_OR_RETURN(
      const auto port,
      PortOption(env, cli.listen_port, "listen-port", env::kListenPort));
  server.listen_port = port.value_or(server.listen_port);
  return absl::OkStatus();
}

absl::Status ReadParallelAndScheduler(const base::Env& env,
                                      const CommandLineOptions& cli,
                                      RuntimeOptions& options) {
  OPENINFER_ASSIGN_OR_RETURN(
      const auto tp,
      PositiveOption(env, cli.tensor_parallel_size, "tensor-parallel-size",
                     env::kTensorParallelSize));
  options.parallel.tensor_parallel_size = tp.value_or(1);
  OPENINFER_ASSIGN_OR_RETURN(
      const auto pp,
      PositiveOption(env, cli.pipeline_parallel_size, "pipeline-parallel-size",
                     env::kPipelineParallelSize));
  options.parallel.pipeline_parallel_size = pp.value_or(1);
  SchedulerOptions& scheduler = options.scheduler;
  OPENINFER_ASSIGN_OR_RETURN(
      const auto batch_tokens,
      PositiveOption(env, cli.max_batch_tokens, "max-batch-tokens",
                     env::kMaxBatchTokens));
  scheduler.max_batch_tokens =
      batch_tokens.value_or(scheduler.max_batch_tokens);
  OPENINFER_ASSIGN_OR_RETURN(
      const auto task_limit,
      PositiveOption(env, cli.task_limit, "task-limit", env::kTaskLimit));
  scheduler.task_limit = task_limit.value_or(scheduler.task_limit);
  OPENINFER_ASSIGN_OR_RETURN(scheduler.kv_admission,
                             env.GetBoolOr(env::kKvAdmission, false));
  OPENINFER_ASSIGN_OR_RETURN(scheduler.decode_diagnostics,
                             env.GetBoolOr(env::kDecodeDiagnostics, false));
  return absl::OkStatus();
}

// Sampling, graph and CPU-output settings: environment only.
absl::Status ReadEngineSettings(const base::Env& env, RuntimeOptions& options) {
  OPENINFER_ASSIGN_OR_RETURN(
      const auto top_k,
      PositiveOption(env, std::nullopt, "", env::kSampleTopK));
  options.sampling.distributed_top_k =
      top_k.value_or(options.sampling.distributed_top_k);
  GraphOptions& graph = options.graph;
  OPENINFER_ASSIGN_OR_RETURN(graph.capture,
                             env.GetBoolOr(env::kGraphCapture, true));
  OPENINFER_ASSIGN_OR_RETURN(
      graph.capture_max_size,
      PositiveOption(env, std::nullopt, "", env::kGraphCaptureMaxSize));
  OPENINFER_ASSIGN_OR_RETURN(
      const std::uint64_t cache_entries,
      env.GetUint64Or(env::kGraphCacheMaxEntries, graph.cache_max_entries));
  graph.cache_max_entries = static_cast<std::size_t>(cache_entries);
  OPENINFER_ASSIGN_OR_RETURN(options.cpu_output.enabled,
                             env.GetBoolOr(env::kCpuOutput, false));
  OPENINFER_ASSIGN_OR_RETURN(const auto threads,
                             env.GetUint64(env::kCpuOutputThreads));
  // 0 asks for the default, as in the reference.
  if (threads.has_value() && *threads > 0) {
    options.cpu_output.threads = static_cast<std::size_t>(*threads);
  }
  return absl::OkStatus();
}

// The PD settings as given, before the role decides whether they are allowed.
struct PdSettings {
  std::optional<ExecutionRole> role;
  std::optional<TransportKind> transport;
  std::optional<std::string> peer;
  std::optional<std::string> hca;
  std::optional<std::string> bootstrap_ip;
  std::optional<std::uint16_t> prefill_port;
  std::optional<bool> test_profile;
};

absl::StatusOr<PdSettings> ReadPdSettings(const base::Env& env,
                                          const CommandLineOptions& cli) {
  PdSettings pd;
  OPENINFER_ASSIGN_OR_RETURN(pd.role, EnumOption(env, cli.execution_role,
                                                 env::kExecutionRole, kRoles));
  OPENINFER_ASSIGN_OR_RETURN(pd.transport,
                             EnumOption(env, cli.mooncake_transport,
                                        env::kMooncakeTransport, kTransports));
  OPENINFER_ASSIGN_OR_RETURN(
      pd.peer, StringOption(env, cli.mooncake_peer_name, "mooncake-peer-name",
                            env::kMooncakePeerName));
  OPENINFER_ASSIGN_OR_RETURN(
      pd.hca,
      StringOption(env, cli.mooncake_hca, "mooncake-hca", env::kMooncakeHca));
  OPENINFER_ASSIGN_OR_RETURN(
      pd.bootstrap_ip,
      StringOption(env, cli.bootstrap_ip, "bootstrap-ip", env::kBootstrapIp));
  OPENINFER_ASSIGN_OR_RETURN(
      pd.prefill_port,
      PortOption(env, cli.prefill_port, "prefill-port", env::kPrefillPort));
  OPENINFER_ASSIGN_OR_RETURN(pd.test_profile,
                             env.GetBool(env::kDisaggTestProfile));
  return pd;
}

// PD settings without a PD role are a configuration mistake.
absl::Status RejectPdSettingsWhenStandalone(const PdSettings& pd,
                                            const CommandLineOptions& cli) {
  const std::array<std::pair<bool, std::string>, 6> settings = {{
      {pd.transport.has_value(),
       SourceName(cli.mooncake_transport.has_value(), "mooncake-transport",
                  env::kMooncakeTransport)},
      {pd.peer.has_value(),
       SourceName(cli.mooncake_peer_name.has_value(), "mooncake-peer-name",
                  env::kMooncakePeerName)},
      {pd.hca.has_value(), SourceName(cli.mooncake_hca.has_value(),
                                      "mooncake-hca", env::kMooncakeHca)},
      {pd.bootstrap_ip.has_value(),
       SourceName(cli.bootstrap_ip.has_value(), "bootstrap-ip",
                  env::kBootstrapIp)},
      {pd.prefill_port.has_value(),
       SourceName(cli.prefill_port.has_value(), "prefill-port",
                  env::kPrefillPort)},
      {pd.test_profile.value_or(false), std::string(env::kDisaggTestProfile)},
  }};
  for (const auto& [set, source] : settings) {
    if (set) {
      return absl::InvalidArgumentError(
          absl::StrCat(source,
                       " is set but the execution role is standalone; use "
                       "--execution-role prefill or decode (",
                       env::kExecutionRole, ")"));
    }
  }
  return absl::OkStatus();
}

// Every unset value falls back to the standalone, RDMA, non-test defaults,
// so a missing setting can never switch a mode on.
absl::Status ReadDisagg(const base::Env& env, const CommandLineOptions& cli,
                        bool test_profile_built, DisaggOptions& disagg) {
  OPENINFER_ASSIGN_OR_RETURN(PdSettings pd, ReadPdSettings(env, cli));
  disagg.role = pd.role.value_or(ExecutionRole::kStandalone);
  if (!disagg.IsDisaggregated()) {
    OPENINFER_RETURN_IF_ERROR(RejectPdSettingsWhenStandalone(pd, cli));
  } else if (!pd.peer.has_value()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "execution role ", ExecutionRoleName(disagg.role),
        " requires --mooncake-peer-name (", env::kMooncakePeerName, ")"));
  }
  disagg.mooncake_peer_name = std::move(pd.peer);
  disagg.transport = pd.transport.value_or(TransportKind::kRdma);
  disagg.mooncake_hca = pd.hca.value_or(disagg.mooncake_hca);
  disagg.bootstrap_ip = pd.bootstrap_ip.value_or(disagg.bootstrap_ip);
  disagg.prefill_port = pd.prefill_port.value_or(disagg.prefill_port);
  disagg.test_profile = pd.test_profile.value_or(false);
  if (disagg.test_profile && !test_profile_built) {
    return absl::FailedPreconditionError(
        absl::StrCat(env::kDisaggTestProfile,
                     "=1 needs a build with the disaggregation test profile"));
  }
  if (disagg.transport == TransportKind::kTcp && !disagg.test_profile) {
    return absl::InvalidArgumentError(
        absl::StrCat("the tcp transport is test-only and requires ",
                     env::kDisaggTestProfile, "=1"));
  }
  return absl::OkStatus();
}

}  // namespace

std::string_view ExecutionRoleName(ExecutionRole role) {
  for (const auto& [name, value] : kRoles) {
    if (value == role) {
      return name;
    }
  }
  return "unknown";
}

std::string_view TransportKindName(TransportKind transport) {
  for (const auto& [name, value] : kTransports) {
    if (value == transport) {
      return name;
    }
  }
  return "unknown";
}

absl::StatusOr<RuntimeOptions> RuntimeOptions::FromEnvironment(
    const base::Env& env, const CommandLineOptions& command_line,
    bool test_profile_built) {
  RuntimeOptions options;
  OPENINFER_RETURN_IF_ERROR(ReadServer(env, command_line, options.server));
  OPENINFER_RETURN_IF_ERROR(
      ReadParallelAndScheduler(env, command_line, options));
  OPENINFER_RETURN_IF_ERROR(ReadEngineSettings(env, options));
  OPENINFER_RETURN_IF_ERROR(
      ReadDisagg(env, command_line, test_profile_built, options.disagg));
  return options;
}

absl::Status RuntimeOptions::ValidateForModel(const ModelConfig& config) const {
  OPENINFER_RETURN_IF_ERROR(CheckTopology(config, parallel.tensor_parallel_size,
                                          parallel.pipeline_parallel_size))
      << "tp=" << parallel.tensor_parallel_size
      << " pp=" << parallel.pipeline_parallel_size;
  if (!disagg.IsDisaggregated()) {
    return absl::OkStatus();
  }
  if (!config.IsQwen()) {
    return absl::FailedPreconditionError(absl::StrCat(
        "execution role ", ExecutionRoleName(disagg.role),
        " is not supported for ", ModelTypeDebugName(config.model_type),
        " models; PD layouts exist for Qwen"));
  }
  return DescribeStateLayout(config, parallel.tensor_parallel_size,
                             parallel.pipeline_parallel_size)
      .status();
}

}  // namespace openinfer::config
