#include "openinfer/config/runtime_options.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "openinfer/base/env.h"
#include "openinfer/config/model_config.h"

namespace openinfer::config {
namespace {

using Vars = std::map<std::string, std::string, std::less<>>;

base::Env EnvOf(Vars vars) {
  return base::Env::FromLookup([vars = std::move(vars)](std::string_view name)
                                   -> std::optional<std::string> {
    const auto it = vars.find(name);
    if (it == vars.end()) return std::nullopt;
    return it->second;
  });
}

Vars WithModel(Vars vars = {}) {
  vars.emplace(std::string(env::kModelPath), "/models/qwen");
  return vars;
}

absl::StatusOr<RuntimeOptions> Build(Vars vars,
                                     const CommandLineOptions& cli = {},
                                     bool test_profile_built = true) {
  return RuntimeOptions::FromEnvironment(EnvOf(std::move(vars)), cli,
                                         test_profile_built);
}

void ExpectRejected(
    const absl::StatusOr<RuntimeOptions>& options, std::string_view fragment,
    absl::StatusCode code = absl::StatusCode::kInvalidArgument) {
  ASSERT_FALSE(options.ok());
  EXPECT_EQ(options.status().code(), code);
  EXPECT_NE(options.status().message().find(fragment), std::string_view::npos)
      << options.status().message();
}

TEST(RuntimeOptionsTest, DefaultsMatchReference) {
  const auto options = Build(WithModel());

  ASSERT_TRUE(options.ok()) << options.status();
  EXPECT_EQ(options->server.model_path, "/models/qwen");
  EXPECT_EQ(options->server.listen_ip, "127.0.0.1");
  EXPECT_EQ(options->server.listen_port, 3000);
  EXPECT_FALSE(options->server.max_model_len.has_value());
  EXPECT_EQ(options->parallel.tensor_parallel_size, 1U);
  EXPECT_EQ(options->parallel.pipeline_parallel_size, 1U);
  EXPECT_EQ(options->scheduler.max_batch_tokens, 4096U);
  EXPECT_EQ(options->scheduler.task_limit, 512U);
  EXPECT_FALSE(options->scheduler.kv_admission);
  EXPECT_EQ(options->sampling.distributed_top_k, 512U);
  EXPECT_TRUE(options->graph.capture);
  EXPECT_EQ(options->graph.cache_max_entries, 256U);
  EXPECT_FALSE(options->cpu_output.enabled);
  EXPECT_EQ(options->disagg.role, ExecutionRole::kStandalone);
  EXPECT_EQ(options->disagg.transport, TransportKind::kRdma);
  EXPECT_EQ(options->disagg.mooncake_hca, "ibp0");
  EXPECT_EQ(options->disagg.bootstrap_ip, "0.0.0.0");
  EXPECT_EQ(options->disagg.prefill_port, 8998);
  EXPECT_FALSE(options->disagg.test_profile);
}

TEST(RuntimeOptionsTest, ReadsEnvironment) {
  const auto options = Build(WithModel({
      {std::string(env::kMaxBatchTokens), "8192"},
      {std::string(env::kTaskLimit), "+64"},
      {std::string(env::kKvAdmission), "on"},
      {std::string(env::kDecodeDiagnostics), "TRUE"},
      {std::string(env::kGraphCapture), "off"},
      {std::string(env::kGraphCaptureMaxSize), "128"},
      {std::string(env::kGraphCacheMaxEntries), "0"},
      {std::string(env::kCpuOutput), "1"},
      {std::string(env::kCpuOutputThreads), "6"},
      {std::string(env::kSampleTopK), "64"},
      {std::string(env::kTensorParallelSize), "2"},
      {std::string(env::kListenPort), "8080"},
  }));

  ASSERT_TRUE(options.ok()) << options.status();
  EXPECT_EQ(options->scheduler.max_batch_tokens, 8192U);
  EXPECT_EQ(options->scheduler.task_limit, 64U);
  EXPECT_TRUE(options->scheduler.kv_admission);
  EXPECT_TRUE(options->scheduler.decode_diagnostics);
  EXPECT_FALSE(options->graph.capture);
  EXPECT_EQ(options->graph.capture_max_size, 128U);
  EXPECT_EQ(options->graph.cache_max_entries, 0U);
  EXPECT_TRUE(options->cpu_output.enabled);
  EXPECT_EQ(options->cpu_output.threads, 6U);
  EXPECT_EQ(options->sampling.distributed_top_k, 64U);
  EXPECT_EQ(options->parallel.tensor_parallel_size, 2U);
  EXPECT_EQ(options->server.listen_port, 8080);
}

TEST(RuntimeOptionsTest, CommandLineWinsOverEnvironment) {
  CommandLineOptions cli;
  cli.model_path = "/cli/model";
  cli.tensor_parallel_size = 4;
  cli.task_limit = 7;
  cli.listen_ip = "0.0.0.0";

  const auto options =
      Build(WithModel({{std::string(env::kTensorParallelSize), "2"},
                       {std::string(env::kTaskLimit), "not a number"},
                       {std::string(env::kListenIp), "10.0.0.1"}}),
            cli);

  ASSERT_TRUE(options.ok()) << options.status();
  EXPECT_EQ(options->server.model_path, "/cli/model");
  EXPECT_EQ(options->parallel.tensor_parallel_size, 4U);
  EXPECT_EQ(options->scheduler.task_limit, 7U);
  EXPECT_EQ(options->server.listen_ip, "0.0.0.0");
}

TEST(RuntimeOptionsTest, ErrorsNameTheOption) {
  ExpectRejected(Build({}), "missing --model-path (or OPENINFER_MODEL_PATH)");
  ExpectRejected(Build(WithModel({{std::string(env::kTaskLimit), "12x"}})),
                 "OPENINFER_TASK_LIMIT");
  ExpectRejected(
      Build(WithModel({{std::string(env::kMaxBatchTokens), " 4096"}})),
      "OPENINFER_MAX_BATCH_TOKENS");
  ExpectRejected(Build(WithModel({{std::string(env::kKvAdmission), "maybe"}})),
                 "OPENINFER_KV_ADMISSION");
  ExpectRejected(Build(WithModel(
                     {{std::string(env::kTaskLimit), "99999999999999999999"}})),
                 "OPENINFER_TASK_LIMIT");
  ExpectRejected(
      Build(WithModel({{std::string(env::kExecutionRole), "router"}})),
      "OPENINFER_EXECUTION_ROLE: \"router\" is not one of standalone, "
      "prefill, decode");
  ExpectRejected(Build(WithModel({{std::string(env::kChatTemplate), ""}})),
                 "OPENINFER_CHAT_TEMPLATE: must not be empty");
  CommandLineOptions cli;
  cli.listen_port = 70000;
  ExpectRejected(Build(WithModel(), cli),
                 "invalid --listen-port: 70000 is not a TCP port");
}

TEST(RuntimeOptionsTest, ZeroHandlingIsPerOption) {
  for (const std::string_view name :
       {env::kMaxBatchTokens, env::kTaskLimit, env::kTensorParallelSize,
        env::kPipelineParallelSize, env::kMaxModelLen, env::kSampleTopK,
        env::kGraphCaptureMaxSize, env::kListenPort}) {
    SCOPED_TRACE(name);
    ExpectRejected(Build(WithModel({{std::string(name), "0"}})), name);
  }
  // 0 disables graph caching, and asks for the default CPU-output pool.
  const auto options =
      Build(WithModel({{std::string(env::kGraphCacheMaxEntries), "0"},
                       {std::string(env::kCpuOutputThreads), "0"}}));
  ASSERT_TRUE(options.ok()) << options.status();
  EXPECT_EQ(options->graph.cache_max_entries, 0U);
  EXPECT_FALSE(options->cpu_output.threads.has_value());
}

TEST(RuntimeOptionsTest, PrefillAndDecodeRoles) {
  for (const auto& [text, role] :
       {std::pair{"prefill", ExecutionRole::kPrefill},
        std::pair{"Decode", ExecutionRole::kDecode}}) {
    SCOPED_TRACE(text);
    const auto options =
        Build(WithModel({{std::string(env::kExecutionRole), text},
                         {std::string(env::kMooncakePeerName), "10.1.0.2"},
                         {std::string(env::kMooncakeHca), "mlx5_0"},
                         {std::string(env::kPrefillPort), "9000"}}));

    ASSERT_TRUE(options.ok()) << options.status();
    EXPECT_EQ(options->disagg.role, role);
    EXPECT_TRUE(options->disagg.IsDisaggregated());
    EXPECT_EQ(options->disagg.mooncake_peer_name, "10.1.0.2");
    EXPECT_EQ(options->disagg.mooncake_hca, "mlx5_0");
    EXPECT_EQ(options->disagg.prefill_port, 9000);
    EXPECT_EQ(options->disagg.transport, TransportKind::kRdma);
  }
}

TEST(RuntimeOptionsTest, PdRoleNeedsPeer) {
  ExpectRejected(
      Build(WithModel({{std::string(env::kExecutionRole), "decode"}})),
      "execution role decode requires --mooncake-peer-name");
}

TEST(RuntimeOptionsTest, PdSettingsWithoutPdRoleAreRejected) {
  for (const std::string_view name :
       {env::kMooncakePeerName, env::kMooncakeHca, env::kBootstrapIp,
        env::kMooncakeTransport}) {
    SCOPED_TRACE(name);
    const std::string value = name == env::kMooncakeTransport ? "rdma" : "x";
    ExpectRejected(
        Build(WithModel({{std::string(name), value}})),
        absl::StrCat(name, " is set but the execution role is standalone"));
  }
  ExpectRejected(
      Build(WithModel({{std::string(env::kDisaggTestProfile), "1"}})),
      "OPENINFER_DISAGG_TEST_PROFILE is set");
  CommandLineOptions cli;
  cli.mooncake_peer_name = "peer";
  ExpectRejected(Build(WithModel(), cli), "--mooncake-peer-name is set");
}

TEST(RuntimeOptionsTest, ExplicitFalseTestProfileIsNotAPdSetting) {
  const auto options =
      Build(WithModel({{std::string(env::kDisaggTestProfile), "0"}}));

  ASSERT_TRUE(options.ok()) << options.status();
  EXPECT_FALSE(options->disagg.test_profile);
}

TEST(RuntimeOptionsTest, TcpNeedsTheTestProfile) {
  const Vars pd = WithModel({{std::string(env::kExecutionRole), "prefill"},
                             {std::string(env::kMooncakePeerName), "peer"},
                             {std::string(env::kMooncakeTransport), "tcp"}});
  Vars with_profile = pd;
  with_profile.emplace(std::string(env::kDisaggTestProfile), "yes");

  ExpectRejected(Build(pd), "tcp transport is test-only");
  const auto test = Build(with_profile);
  ExpectRejected(Build(with_profile, {}, /*test_profile_built=*/false),
                 "needs a build with the disaggregation test profile",
                 absl::StatusCode::kFailedPrecondition);

  ASSERT_TRUE(test.ok()) << test.status();
  EXPECT_EQ(test->disagg.transport, TransportKind::kTcp);
  EXPECT_TRUE(test->disagg.test_profile);
}

TEST(RuntimeOptionsTest, EnvironmentLookupErrorsPropagate) {
  const base::Env failing = base::Env::FromLookup(
      [](std::string_view) -> absl::StatusOr<std::optional<std::string>> {
        return absl::UnavailableError("environment unavailable");
      });

  const auto options = RuntimeOptions::FromEnvironment(failing);

  EXPECT_EQ(options.status().code(), absl::StatusCode::kUnavailable);
}

ModelConfig Qwen3(std::size_t kv_heads = 4) {
  auto config = ModelConfig::Parse(absl::StrCat(R"({
    "attention_dropout": 0.0, "bos_token_id": 1, "eos_token_id": 2,
    "head_dim": 128, "hidden_act": "silu", "hidden_size": 2048,
    "initializer_range": 0.02, "intermediate_size": 6144,
    "max_position_embeddings": 40960, "model_type": "qwen3",
    "num_attention_heads": 32, "num_hidden_layers": 4, "num_key_value_heads": )",
                                                kv_heads, R"(,
    "rms_norm_eps": 1e-06, "rope_theta": 1000000.0, "torch_dtype": "bfloat16",
    "use_cache": true, "vocab_size": 151936})"));
  EXPECT_TRUE(config.ok()) << config.status();
  return *config;
}

TEST(RuntimeOptionsTest, ValidateForModelChecksTopologyAndPdSupport) {
  CommandLineOptions cli;
  cli.tensor_parallel_size = 8;
  cli.pipeline_parallel_size = 8;
  const auto bad_pp = Build(WithModel(), cli);
  ASSERT_TRUE(bad_pp.ok()) << bad_pp.status();
  const absl::Status pp_status = bad_pp->ValidateForModel(Qwen3());
  EXPECT_EQ(pp_status.code(), absl::StatusCode::kFailedPrecondition);
  EXPECT_NE(pp_status.message().find("tp=8 pp=8"), std::string_view::npos)
      << pp_status;

  const auto decode =
      Build(WithModel({{std::string(env::kExecutionRole), "decode"},
                       {std::string(env::kMooncakePeerName), "peer"}}));
  ASSERT_TRUE(decode.ok()) << decode.status();
  EXPECT_TRUE(decode->ValidateForModel(Qwen3()).ok());
  ModelConfig llama = Qwen3();
  llama.model_type = ModelType::kLlama;
  llama.qwen_specific.reset();
  EXPECT_EQ(decode->ValidateForModel(llama).code(),
            absl::StatusCode::kFailedPrecondition);
}

}  // namespace
}  // namespace openinfer::config
