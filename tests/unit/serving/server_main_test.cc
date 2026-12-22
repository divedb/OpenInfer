#include "openinfer/serving/server_main.h"

#include <gtest/gtest.h>

#include <chrono>
#include <stdexcept>
#include <utility>

#include "ylt/coro_http/coro_http_client.hpp"

namespace openinfer::serving {
namespace {

ServerArgs MockArgs() {
  ServerArgs args;
  args.fake_executor = true;
  args.runtime.server.model_path =
      OPENINFER_TEST_DATA_DIR "/llama3-mock-bundle";
  args.runtime.server.listen_port = 0;
  return args;
}

TEST(ServerCli, EnvironmentAndExplicitFlags) {
  const auto env = base::Env::FromLookup(
      [](std::string_view name) -> absl::StatusOr<std::optional<std::string>> {
        if (name == config::env::kModelPath)
          return std::optional<std::string>("model");
        if (name == config::env::kMaxBatchTokens)
          return std::optional<std::string>("128");
        if (name == config::env::kTaskLimit)
          return std::optional<std::string>("bad");
        return std::nullopt;
      });
  EXPECT_FALSE(ParseServerArgs({}, env).ok());
  auto parsed =
      ParseServerArgs({"--task-limit", "42", "--execution-mode", "prefill",
                       "--mooncake-peer-name", "local", "--fake-executor"},
                      env);
  ASSERT_TRUE(parsed.ok()) << parsed.status();
  EXPECT_EQ(parsed->runtime.disagg.role, config::ExecutionRole::kPrefill);
  EXPECT_EQ(parsed->runtime.server.model_path, "model");
  EXPECT_EQ(parsed->runtime.scheduler.max_batch_tokens, 128U);
  EXPECT_EQ(parsed->runtime.scheduler.task_limit, 42U);
  EXPECT_TRUE(parsed->fake_executor);
  EXPECT_FALSE(
      ParseServerArgs({"--task-limit", "1", "--listen-port", "65536"}, env)
          .ok());
  EXPECT_FALSE(
      ParseServerArgs({"--task-limit", "1", "--execution-role", "other"}, env)
          .ok());
  EXPECT_FALSE(ParseServerArgs({"--task-limit", "1", "--unknown"}, env).ok());
  EXPECT_TRUE(ParseServerArgs({"--help"}, env).ok());
}

TEST(ServerStartup, ModelThreadFailureReachesCaller) {
  auto failed = Server::Start(
      MockArgs(),
      [](const auto&, const auto&)
          -> absl::StatusOr<std::unique_ptr<engine::ModelExecutor>> {
        throw std::runtime_error("injected load failure");
      });
  EXPECT_EQ(failed.status().code(), absl::StatusCode::kInternal);
  EXPECT_NE(failed.status().message().find("injected load failure"),
            std::string_view::npos);
}

TEST(ServerStartup, RejectsMissingTemplateAndUnsupportedLayout) {
  auto args = MockArgs();
  args.runtime.server.chat_template_path = "/no/such/chat-template";
  EXPECT_FALSE(Server::Start(args).ok());
  args = MockArgs();
  args.runtime.disagg.role = config::ExecutionRole::kDecode;
  EXPECT_FALSE(Server::Start(args).ok());
}

TEST(ServerStartup, ContextAndShutdown) {
  auto args = MockArgs();
  args.runtime.server.max_model_len = 5;
  args.runtime.server.max_context_window = 10;
  auto server = Server::Start(std::move(args));
  ASSERT_TRUE(server.ok()) << server.status();
  auto port = (*server)->port();
  coro_http::coro_http_client client;
  const auto result =
      client.post("http://127.0.0.1:" + std::to_string(port),
                  R"({"prompt":"hello","raw":true})", cinatra::TEXT);
  EXPECT_EQ(result.status, 400);
  EXPECT_TRUE((*server)->Shutdown().ok());
  EXPECT_TRUE((*server)->Shutdown().ok());
  asio::ip::tcp::iostream socket;
  socket.expires_after(std::chrono::seconds(2));
  socket.connect("127.0.0.1", std::to_string(port));
  EXPECT_FALSE(socket);
}

}  // namespace
}  // namespace openinfer::serving
