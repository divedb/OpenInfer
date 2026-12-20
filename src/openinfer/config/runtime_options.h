#ifndef OPENINFER_CONFIG_RUNTIME_OPTIONS_H_
#define OPENINFER_CONFIG_RUNTIME_OPTIONS_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/base/env.h"
#include "openinfer/config/model_config.h"

namespace openinfer::config {

/// \brief What a server process does.
enum class ExecutionRole {
  /// Prefill and decode in one process; the default and the PD baseline.
  kStandalone,
  /// Computes prompts and transfers their state to a decode peer.
  kPrefill,
  /// Receives prefilled state and owns generation and the response stream.
  kDecode,
};

/// \brief The PD state transport.
enum class TransportKind {
  /// Mooncake over RDMA; the only production transport.
  kRdma,
  /// Mooncake over TCP; test profile only.
  kTcp,
};

/// \brief Returns the spelling used by flags and variables (`"standalone"`).
///
/// \param role The role.
/// \return Its lowercase name.
[[nodiscard]] std::string_view ExecutionRoleName(ExecutionRole role);

/// \brief Returns the spelling used by flags and variables (`"rdma"`).
///
/// \param transport The transport.
/// \return Its lowercase name.
[[nodiscard]] std::string_view TransportKindName(TransportKind transport);

/// \brief The environment variables `RuntimeOptions` reads.
namespace env {
inline constexpr std::string_view kModelPath = "OPENINFER_MODEL_PATH";
inline constexpr std::string_view kMaxModelLen = "OPENINFER_MAX_MODEL_LEN";
inline constexpr std::string_view kMaxContextWindow =
    "OPENINFER_MAX_CONTEXT_WINDOW";
inline constexpr std::string_view kChatTemplate = "OPENINFER_CHAT_TEMPLATE";
inline constexpr std::string_view kListenIp = "OPENINFER_LISTEN_IP";
inline constexpr std::string_view kListenPort = "OPENINFER_LISTEN_PORT";
inline constexpr std::string_view kTensorParallelSize =
    "OPENINFER_TENSOR_PARALLEL_SIZE";
inline constexpr std::string_view kPipelineParallelSize =
    "OPENINFER_PIPELINE_PARALLEL_SIZE";
inline constexpr std::string_view kMaxBatchTokens =
    "OPENINFER_MAX_BATCH_TOKENS";
inline constexpr std::string_view kTaskLimit = "OPENINFER_TASK_LIMIT";
inline constexpr std::string_view kKvAdmission = "OPENINFER_KV_ADMISSION";
inline constexpr std::string_view kDecodeDiagnostics =
    "OPENINFER_DECODE_DIAGNOSTICS";
inline constexpr std::string_view kSampleTopK = "OPENINFER_SAMPLE_TOPK";
inline constexpr std::string_view kGraphCapture = "OPENINFER_GRAPH_CAPTURE";
inline constexpr std::string_view kGraphCaptureMaxSize =
    "OPENINFER_GRAPH_CAPTURE_MAX_SIZE";
inline constexpr std::string_view kGraphCacheMaxEntries =
    "OPENINFER_GRAPH_CACHE_MAX_ENTRIES";
inline constexpr std::string_view kCpuOutput = "OPENINFER_CPU_OUTPUT";
inline constexpr std::string_view kCpuOutputThreads =
    "OPENINFER_CPU_OUTPUT_THREADS";
inline constexpr std::string_view kExecutionRole = "OPENINFER_EXECUTION_ROLE";
inline constexpr std::string_view kMooncakeTransport =
    "OPENINFER_MOONCAKE_TRANSPORT";
inline constexpr std::string_view kMooncakePeerName =
    "OPENINFER_MOONCAKE_PEER_NAME";
inline constexpr std::string_view kMooncakeHca = "OPENINFER_MOONCAKE_HCA";
inline constexpr std::string_view kBootstrapIp = "OPENINFER_BOOTSTRAP_IP";
inline constexpr std::string_view kPrefillPort = "OPENINFER_PREFILL_PORT";
inline constexpr std::string_view kDisaggTestProfile =
    "OPENINFER_DISAGG_TEST_PROFILE";
}  // namespace env

/// \brief Values given explicitly on the command line; unset means "not
/// given". Each wins over its environment variable.
struct CommandLineOptions {
  std::optional<std::string> model_path;
  std::optional<std::uint64_t> max_model_len;
  std::optional<std::uint64_t> max_context_window;
  std::optional<std::string> chat_template;
  std::optional<std::string> listen_ip;
  std::optional<std::uint64_t> listen_port;
  std::optional<std::uint64_t> tensor_parallel_size;
  std::optional<std::uint64_t> pipeline_parallel_size;
  std::optional<std::uint64_t> max_batch_tokens;
  std::optional<std::uint64_t> task_limit;
  std::optional<ExecutionRole> execution_role;
  std::optional<TransportKind> mooncake_transport;
  std::optional<std::string> mooncake_peer_name;
  std::optional<std::string> mooncake_hca;
  std::optional<std::string> bootstrap_ip;
  std::optional<std::uint64_t> prefill_port;
};

/// \brief Model location and HTTP endpoint.
struct ServerOptions {
  std::string model_path;
  /// Caps the context; the effective window is the smaller of this and the
  /// model's `max_position_embeddings`.
  std::optional<std::size_t> max_model_len;
  /// Requests at or above this many prompt tokens are rejected.
  std::optional<std::size_t> max_context_window;
  /// A template file that replaces the bundle's.
  std::optional<std::string> chat_template_path;
  std::string listen_ip = "127.0.0.1";
  std::uint16_t listen_port = 3000;
};

/// \brief Tensor and pipeline parallelism.
struct ParallelOptions {
  std::size_t tensor_parallel_size = 1;
  std::size_t pipeline_parallel_size = 1;
};

/// \brief Continuous-batching limits.
struct SchedulerOptions {
  /// Tokens per forward pass, including prefill chunks.
  std::size_t max_batch_tokens = 4096;
  /// Concurrent tasks before TP scaling.
  std::size_t task_limit = 512;
  /// Admit tasks against the free KV page budget.
  bool kv_admission = false;
  /// Print periodic decode counters.
  bool decode_diagnostics = false;
};

/// \brief Sampler settings shared by all requests.
struct SamplingOptions {
  /// Candidates each TP rank contributes to the distributed sampler; the
  /// kernel clamps it to its supported range.
  std::size_t distributed_top_k = 512;
};

/// \brief CUDA graph capture of decode steps.
struct GraphOptions {
  bool capture = true;
  /// Largest decode batch captured; unset means the engine's batch size.
  std::optional<std::size_t> capture_max_size;
  /// LRU entries per pipeline stage; 0 disables caching.
  std::size_t cache_max_entries = 256;
};

/// \brief Host-side LM head and sampling.
struct CpuOutputOptions {
  bool enabled = false;
  /// Worker threads; unset means the available parallelism.
  std::optional<std::size_t> threads;
};

/// \brief Prefill/decode disaggregation.
struct DisaggOptions {
  ExecutionRole role = ExecutionRole::kStandalone;
  TransportKind transport = TransportKind::kRdma;
  /// Private address advertised to the Mooncake peer; required for PD roles.
  std::optional<std::string> mooncake_peer_name;
  /// RDMA device, one name or one per GPU rank.
  std::string mooncake_hca = "ibp0";
  std::string bootstrap_ip = "0.0.0.0";
  std::uint16_t prefill_port = 8998;
  /// Reduced test configurations and the TCP transport; never production.
  bool test_profile = false;

  /// \brief Tells whether the process takes part in PD.
  ///
  /// \return True for the prefill and decode roles.
  [[nodiscard]] bool IsDisaggregated() const {
    return role != ExecutionRole::kStandalone;
  }
};

/// \brief Every startup option, validated and immutable once built.
///
/// Built once from explicit command-line values, then `OPENINFER_*`
/// variables read through `base::Env`, then documented defaults; nothing
/// below `config` reads the environment. Shared by `const&`.
struct RuntimeOptions {
  ServerOptions server;
  ParallelOptions parallel;
  SchedulerOptions scheduler;
  SamplingOptions sampling;
  GraphOptions graph;
  CpuOutputOptions cpu_output;
  DisaggOptions disagg;

  /// \brief Resolves and validates the options that do not depend on the
  /// model.
  ///
  /// \param env                 The environment source.
  /// \param command_line        Explicit flags; each wins over its variable.
  /// \param test_profile_built  Whether this build includes the PD test
  ///                            profile; defaults to the build setting.
  /// \return The options; `InvalidArgument` naming the flag or variable for
  ///         a malformed, zero or out-of-range value, a missing model path,
  ///         a PD option without a PD role, a PD role without a peer, or TCP
  ///         without the test profile; `FailedPrecondition` for the test
  ///         profile in a build without it.
  static absl::StatusOr<RuntimeOptions> FromEnvironment(
      const base::Env& env, const CommandLineOptions& command_line = {},
      bool test_profile_built = kDisaggTestProfileBuilt);

  /// \brief Checks the options against the model.
  ///
  /// \param config The parsed model config.
  /// \return OK; `FailedPrecondition` when the topology does not shard the
  ///         model evenly or a PD role is requested for a model without a
  ///         validated state layout (only Qwen until Kimi K2 lands).
  absl::Status ValidateForModel(const ModelConfig& config) const;

  /// \brief Whether the build includes the PD test profile.
  static constexpr bool kDisaggTestProfileBuilt =
#ifdef OPENINFER_DISAGG_TEST_PROFILE_BUILT
      true;
#else
      false;
#endif
};

}  // namespace openinfer::config

#endif  // OPENINFER_CONFIG_RUNTIME_OPTIONS_H_
