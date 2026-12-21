#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"
#include "openinfer/chat/chat_template.h"
#include "openinfer/config/model_config.h"
#include "openinfer/engine/testing/fake_executor.h"
#include "openinfer/serving/http_server.h"
#include "openinfer/serving/inference_handler.h"
#include "openinfer/scheduler/batcher.h"
#include "openinfer/scheduler/command_queue.h"
#include "openinfer/tokenizer/hf_tokenizer.h"
#include "support/tokenizer_files.h"
#include "ylt/coro_http/coro_http_client.hpp"

namespace openinfer::serving {
namespace {
using Json = nlohmann::json;
using engine::testing::FakeExecutor;
using engine::testing::FakeExecutorOptions;

#ifdef OPENINFER_TSAN
#define SKIP_IF_TSAN()   GTEST_SKIP() << "coro_http's coroutine runtime races in its own shutdown"
#else
#define SKIP_IF_TSAN() (void)0
#endif

// The mock bundle's byte-level tokenizer: the ids 0..6 decode to the
// letters h e l o w r d, so the fake executor's first_token=0 samples
// decode to deterministic text.
constexpr std::string_view kMockBundle = "llama3-mock-bundle";

// The test template renders the first message's content; the mock
// vocabulary covers plain words such as "hello".
constexpr std::string_view kTemplate = "{{ messages[0].content }}";

// A complete fake serving stack: FakeExecutor under the ported batcher,
// driven by a model thread, behind the real HTTP server and handler.
class FakeServer {
 public:
  struct Options {
    FakeExecutorOptions executor;
    std::size_t admission_capacity = 256;
    std::size_t io_threads = 1;
    std::optional<std::size_t> max_context_window = std::nullopt;
  };

  explicit FakeServer(Options options) {
    const std::string tokenizer_path = absl::StrCat(
        OPENINFER_TEST_DATA_DIR, "/", kMockBundle, "/tokenizer.json");
    auto raw = tokenizer::HfTokenizer::FromBytes(
        testing::ReadFile(tokenizer_path));
    CHECK(raw.ok()) << raw.status();
    CHECK(raw->SetEncodeSpecialTokens(false).ok());
    auto decode = tokenizer::HfTokenizer::FromBytes(
        testing::ReadFile(tokenizer_path));
    CHECK(decode.ok()) << decode.status();
    CHECK(decode->SetEncodeSpecialTokens(true).ok());

    auto chat_template = chat::ChatTemplate::Create(
        std::string(kTemplate), /*bos=*/"",
        config::ModelType::kLlama);
    CHECK(chat_template.ok()) << chat_template.status();

    InferenceHandler::Options handler_options{
        .tokenizer = std::make_shared<tokenizer::HfTokenizer>(
            std::move(*decode)),
        .raw_tokenizer = std::make_shared<tokenizer::HfTokenizer>(
            std::move(*raw)),
        .chat_template = std::make_shared<chat::ChatTemplate>(
            std::move(*chat_template)),
        .max_context_window = options.max_context_window,
    };

    admission_ = std::make_shared<scheduler::CommandQueue>(
        options.admission_capacity);
    batcher_ = std::make_unique<scheduler::Batcher>(
        std::unique_ptr<engine::ModelExecutor>(
            std::make_unique<FakeExecutor>(options.executor)),
        scheduler::BatcherOptions{});

    handler_ = std::make_unique<InferenceHandler>(
        std::move(handler_options), admission_);
    server_ = std::make_unique<HttpInferenceServer>(
        HttpInferenceServer::Options{
            .listen_ip = "127.0.0.1", .listen_port = 0,
            .io_threads = options.io_threads},
        handler_.get());
    const absl::Status started = server_->Start();
    CHECK(started.ok()) << started;

    model_thread_ = std::thread([this] { ModelLoop(); });
  }

  FakeServer(const FakeServer&) = delete;
  FakeServer& operator=(const FakeServer&) = delete;

  ~FakeServer() { Shutdown(); }

  void Shutdown() {
    if (model_thread_.joinable()) {
      admission_->Close();
      model_thread_.join();
    }
    server_->Stop();
  }

  [[nodiscard]] std::string Url() const {
    return absl::StrCat("http://127.0.0.1:", server_->port());
  }

  [[nodiscard]] InferenceHandler& handler() const { return *handler_; }

  // One POST with optional headers; returns status, body and the
  // content-type header.
  struct Reply {
    int status = 0;
    std::string body;
    std::string content_type;
  };

  Reply Post(std::string_view path, std::string_view body,
             std::string_view accept = {}) {
    coro_http::coro_http_client client;
    if (!accept.empty()) {
      client.add_header("Accept", std::string(accept));
    }
    const auto result = client.post(absl::StrCat(Url(), path),
                                    std::string(body), cinatra::TEXT);
    Reply reply;
    reply.status = result.status;
    reply.body = std::string(result.resp_body);
    for (const auto& header : result.resp_headers) {
      if (header.name == "content-type") {
        reply.content_type = std::string(header.value);
      }
    }
    return reply;
  }

  Reply Get(std::string_view path) {
    coro_http::coro_http_client client;
    const auto result = client.get(absl::StrCat(Url(), path));
    Reply reply;
    reply.status = result.status;
    reply.body = std::string(result.resp_body);
    for (const auto& header : result.resp_headers) {
      if (header.name == "content-type") {
        reply.content_type = std::string(header.value);
      }
    }
    return reply;
  }

  Reply Put(std::string_view path, std::string_view body) {
    coro_http::coro_http_client client;
    const coro_http::resp_data result = async_simple::coro::syncAwait(
        client.async_put(absl::StrCat(Url(), path), std::string(body),
                         cinatra::TEXT));
    Reply reply;
    reply.status = result.status;
    reply.body = std::string(result.resp_body);
    for (const auto& header : result.resp_headers) {
      if (header.name == "content-type") {
        reply.content_type = std::string(header.value);
      }
    }
    return reply;
  }

 private:
  void ModelLoop() {
    while (true) {
      const absl::Status status = batcher_->Forward(*admission_);
      if (status.code() == absl::StatusCode::kFailedPrecondition) {
        // The admission queue closed and drained.
        return;
      }
      CHECK(status.ok()) << "model thread failed: " << status;
    }
  }

  std::shared_ptr<scheduler::CommandQueue> admission_;
  std::unique_ptr<scheduler::Batcher> batcher_;
  std::unique_ptr<InferenceHandler> handler_;
  std::unique_ptr<HttpInferenceServer> server_;
  std::thread model_thread_;
};

// The fake's sampled ids 0..4 decode to "helow".
constexpr std::string_view kFakeText = "helow";
// "hello" encodes to the five single-letter ids.
constexpr std::size_t kHelloPromptTokens = 5;

FakeExecutorOptions StreamedForever() {
  // Never samples EOS: the stream runs to max_tokens.
  FakeExecutorOptions options;
  options.first_token = 0;
  options.tokens_per_slot = 0;
  return options;
}

FakeExecutorOptions FiveTokens() {
  FakeExecutorOptions options;
  options.first_token = 0;
  options.tokens_per_slot = 6;  // Five samples, then EOS.
  options.eos_token = 99;       // Not in the mock vocabulary.
  return options;
}

std::vector<std::string> SseEvents(const std::string& stream) {
  std::vector<std::string> events;
  std::string_view rest = stream;
  while (true) {
    const std::size_t frame = rest.find("\n\n");
    if (frame == std::string_view::npos) {
      break;
    }
    std::string_view event = rest.substr(0, frame);
    rest.remove_prefix(frame + 2);
    event.remove_prefix(std::min<std::size_t>(6, event.size()));
    if (event == "[DONE]") {
      events.emplace_back("[DONE]");
      continue;
    }
    Json parsed = Json::parse(event);
    parsed.erase("p");
    events.push_back(parsed.dump());
  }
  return events;
}

TEST(InferenceHandlerTest, ServesRawPromptAsJson) {
  SKIP_IF_TSAN();
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  const auto reply = server.Post("/", R"({"prompt":"hello","raw":true})");
  ASSERT_EQ(reply.status, 200);
  EXPECT_EQ(reply.content_type, "application/json");
  EXPECT_EQ(reply.body,
            absl::StrCat("{\"response\":\"", kFakeText,
                         "\",\"usage\":{\"prompt_tokens\":5,"
                         "\"completion_tokens\":5,\"total_tokens\":10}}\n"));
}

TEST(InferenceHandlerTest, ServesChatPromptThroughTheTemplate) {
  SKIP_IF_TSAN();
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  const auto reply = server.Post(
      "/", R"({"messages":[{"role":"user","content":"hello"}]})");
  ASSERT_EQ(reply.status, 200);
  EXPECT_EQ(reply.content_type, "application/json");
  const Json body = Json::parse(reply.body);
  EXPECT_EQ(body.at("response").get<std::string>(), kFakeText);
  EXPECT_EQ(body.at("usage").at("prompt_tokens"), kHelloPromptTokens);
}

TEST(InferenceHandlerTest, NonRawPromptWithoutToolsUsesTheBosPrompt) {
  SKIP_IF_TSAN();
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  // The template's bos is empty, so a non-raw prompt encodes its text.
  const auto reply = server.Post("/", R"({"prompt":"hello"})");
  ASSERT_EQ(reply.status, 200);
  const Json body = Json::parse(reply.body);
  EXPECT_EQ(body.at("usage").at("prompt_tokens"), kHelloPromptTokens);
}

TEST(InferenceHandlerTest, MaxTokensBoundsTheCompletion) {
  SKIP_IF_TSAN();
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  const auto reply =
      server.Post("/", R"({"prompt":"hello","raw":true,"max_tokens":2})");
  ASSERT_EQ(reply.status, 200);
  const Json body = Json::parse(reply.body);
  EXPECT_EQ(body.at("response").get<std::string>(), "he");
  EXPECT_EQ(body.at("usage").at("completion_tokens"), 2);
  EXPECT_EQ(body.at("usage").at("total_tokens"), 7);
}

TEST(InferenceHandlerTest, StreamsLegacySseFromTheAcceptHeader) {
  SKIP_IF_TSAN();
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  const auto reply = server.Post(
      "/", R"({"prompt":"hello","raw":true,"stream":true})",
      "text/event-stream");
  ASSERT_EQ(reply.status, 200);
  EXPECT_EQ(reply.content_type, "text/event-stream");
  const std::vector<std::string> events = SseEvents(reply.body);
  EXPECT_EQ(events, (std::vector<std::string>{
                        R"({"response":"h"})",
                        R"({"response":"e"})",
                        R"({"response":"l"})",
                        R"({"response":"o"})",
                        R"({"response":"w"})",
                        R"({"usage":{"prompt_tokens":5,"completion_tokens":5,"total_tokens":10}})",
                        "[DONE]",
                    }));
}

TEST(InferenceHandlerTest, StreamingWithoutSseUpgradeFallsBackToLegacySse) {
  SKIP_IF_TSAN();
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  const auto reply =
      server.Post("/", R"({"prompt":"hello","raw":true,"stream":true})");
  ASSERT_EQ(reply.status, 200);
  EXPECT_EQ(reply.content_type, "text/event-stream");
  EXPECT_FALSE(reply.body.empty());
  EXPECT_EQ(reply.body.substr(0, 6), "data: ");
  {
    std::string hex;
    for (char c : reply.body) {
      absl::StrAppendFormat(&hex, "%02x",
                            static_cast<unsigned int>(
                                static_cast<unsigned char>(c)));
    }
    fprintf(stderr, "RAWHEX=[%s] RAW=[%s]\n", hex.c_str(),
            reply.body.c_str());
  }
}

TEST(InferenceHandlerTest, StreamsOpenAIChatChunks) {
  SKIP_IF_TSAN();
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  const auto reply = server.Post(
      "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":"hello"}],"stream":true})");
  ASSERT_EQ(reply.status, 200);
  EXPECT_EQ(reply.content_type, "text/event-stream");
  const std::vector<std::string> events = SseEvents(reply.body);
  EXPECT_EQ(events, (std::vector<std::string>{
                        R"({"choices":[{"delta":{"content":"h"}}]})",
                        R"({"choices":[{"delta":{"content":"e"}}]})",
                        R"({"choices":[{"delta":{"content":"l"}}]})",
                        R"({"choices":[{"delta":{"content":"o"}}]})",
                        R"({"choices":[{"delta":{"content":"w"}}]})",
                        R"({"usage":{"prompt_tokens":5,"completion_tokens":5,"total_tokens":10}})",
                        "[DONE]",
                    }));
}

TEST(InferenceHandlerTest, StreamsOpenAICompletionsChunks) {
  SKIP_IF_TSAN();
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  const auto reply = server.Post(
      "/v1/completions",
      R"({"prompt":"hello","raw":true,"stream":true})");
  ASSERT_EQ(reply.status, 200);
  const std::vector<std::string> events = SseEvents(reply.body);
  EXPECT_EQ(events, (std::vector<std::string>{
                        R"({"choices":[{"text":"h"}]})",
                        R"({"choices":[{"text":"e"}]})",
                        R"({"choices":[{"text":"l"}]})",
                        R"({"choices":[{"text":"o"}]})",
                        R"({"choices":[{"text":"w"}]})",
                        R"({"usage":{"prompt_tokens":5,"completion_tokens":5,"total_tokens":10}})",
                        "[DONE]",
                    }));
}

TEST(InferenceHandlerTest, OpenAIEmptyCompletionEmitsOneChoice) {
  SKIP_IF_TSAN();
  // A task whose every sampled token decodes to nothing: the empty-choice
  // rule still emits one chunk.
  FakeExecutorOptions options;
  options.first_token = 100;  // Not in the mock vocabulary.
  options.tokens_per_slot = 3;
  options.eos_token = 99;
  FakeServer server(FakeServer::Options{.executor = options});
  const auto reply = server.Post(
      "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":"hello"}],"stream":true})");
  ASSERT_EQ(reply.status, 200);
  const std::vector<std::string> events = SseEvents(reply.body);
  EXPECT_EQ(events, (std::vector<std::string>{
                        R"({"choices":[{"delta":{"content":""}}]})",
                        R"({"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}})",
                        "[DONE]",
                    }));
}

TEST(InferenceHandlerTest, EmptyPromptIsAClientError) {
  SKIP_IF_TSAN();
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  const auto reply =
      server.Post("/", R"({"prompt":"","raw":true})");
  EXPECT_EQ(reply.status, 400);
  EXPECT_EQ(reply.content_type, "text/plain");
  EXPECT_EQ(reply.body, "prompt must contain at least one effective token\n");
}

TEST(InferenceHandlerTest, MaxTokensZeroIsAClientError) {
  SKIP_IF_TSAN();
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  const auto reply = server.Post(
      "/", R"({"prompt":"hello","raw":true,"max_tokens":0,"stream":true})");
  EXPECT_EQ(reply.status, 400);
  EXPECT_EQ(reply.content_type, "text/plain");
  EXPECT_EQ(reply.body, "max_tokens must be greater than zero\n");
}

TEST(InferenceHandlerTest, ContextOverflowAnswersTheUsageBody) {
  SKIP_IF_TSAN();
  FakeServer server(FakeServer::Options{
      .executor = FiveTokens(), .max_context_window = 5});
  const auto reply =
      server.Post("/", R"({"prompt":"hello","raw":true})");
  EXPECT_EQ(reply.status, 400);
  EXPECT_EQ(reply.content_type, "text/plain");
  EXPECT_EQ(reply.body,
            "{\"response\":\"\",\"usage\":{\"prompt_tokens\":5,"
            "\"completion_tokens\":0,\"total_tokens\":0}}");
}

TEST(InferenceHandlerTest, ContextOverflowKeepsTheSseContentType) {
  SKIP_IF_TSAN();
  FakeServer server(FakeServer::Options{
      .executor = FiveTokens(), .max_context_window = 5});
  const auto reply = server.Post(
      "/", R"({"prompt":"hello","raw":true})", "text/event-stream");
  EXPECT_EQ(reply.status, 400);
  EXPECT_EQ(reply.content_type, "text/event-stream");
}

TEST(InferenceHandlerTest, MalformedBodyIsTheCatchAllBadRequest) {
  SKIP_IF_TSAN();
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  const auto reply = server.Post("/", "{not json");
  EXPECT_EQ(reply.status, 400);
  EXPECT_EQ(reply.content_type, "text/plain");
  EXPECT_EQ(reply.body, "Bad request\n");
}

TEST(InferenceHandlerTest, RouteAllAnswersEveryMethod) {
  SKIP_IF_TSAN();
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  // A GET without a body still reaches the handler and answers the
  // catch-all 400, not the library's 404.
  const auto get = server.Get("/");
  EXPECT_EQ(get.status, 400);
  EXPECT_EQ(get.body, "Bad request\n");
  // A PUT with a valid body serves inference.
  const auto put =
      server.Put("/anything/at/all", R"({"prompt":"hello","raw":true})");
  EXPECT_EQ(put.status, 200);
  const Json body = Json::parse(put.body);
  EXPECT_EQ(body.at("response").get<std::string>(), kFakeText);
}

TEST(InferenceHandlerTest, ShutdownGateAnswers503) {
  SKIP_IF_TSAN();
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  server.handler().SetAcceptingRequests(false);
  const auto reply = server.Post("/", R"({"prompt":"hello","raw":true})");
  EXPECT_EQ(reply.status, 503);
  EXPECT_EQ(reply.content_type, "text/plain");
}

// A raw TCP client that starts a streaming request and vanishes.
void HalfOpenRequest(const std::string& url, std::string_view body) {
  const std::size_t colon = url.rfind(':');
  ASSERT_NE(colon, std::string::npos);
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(fd, 0);
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_port = htons(
      static_cast<std::uint16_t>(std::stoi(url.substr(colon + 1))));
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(::connect(fd, reinterpret_cast<sockaddr*>(&address),
                      sizeof(address)),
            0);
  const std::string request = absl::StrCat(
      "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
      "content-type: application/json\r\ncontent-length: ",
      body.size(), "\r\n\r\n", body);
  ASSERT_EQ(::write(fd, request.data(), request.size()),
            static_cast<ssize_t>(request.size()));
  // Give the server time to admit the task and start streaming.
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  ::close(fd);
}

TEST(InferenceHandlerTest, DisconnectCancelsTheRequest) {
  SKIP_IF_TSAN();
  FakeServer server(FakeServer::Options{.executor = StreamedForever()});
  HalfOpenRequest(
      server.Url(),
      R"({"messages":[{"role":"user","content":"hello"}],"stream":true,"max_tokens":1000000})");
  // The handler observes the closed connection on its next event write,
  // drops the response receiver and finishes.
  for (int i = 0; i < 100; ++i) {
    if (server.handler().ActiveRequests() == 0) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  EXPECT_EQ(server.handler().ActiveRequests(), 0);
  // The server keeps serving afterwards.
  const auto reply = server.Post("/", R"({"prompt":"hello","raw":true})");
  EXPECT_EQ(reply.status, 200);
}

TEST(InferenceHandlerTest, AdmissionBackpressureDoesNotReject) {
  SKIP_IF_TSAN();
  // One admission slot: the second request parks until the first task
  // was received, and still completes.
  FakeServer server(FakeServer::Options{.executor = FiveTokens(),
                                        .admission_capacity = 1});
  const auto reply = server.Post("/", R"({"prompt":"hello","raw":true})");
  EXPECT_EQ(reply.status, 200);
  const auto second = server.Post("/", R"({"prompt":"hello","raw":true})");
  EXPECT_EQ(second.status, 200);
}

TEST(InferenceHandlerTest, ConcurrentRequestsAllComplete) {
  SKIP_IF_TSAN();
  FakeServer server(FakeServer::Options{
      .executor = FiveTokens(), .io_threads = 4});
  std::vector<std::thread> clients;
  std::vector<std::string> replies(8);
  for (int i = 0; i < 8; ++i) {
    clients.emplace_back([&server, &replies, i] {
      coro_http::coro_http_client client;
      const coro_http::resp_data result = client.post(
          server.Url(), R"({"prompt":"hello","raw":true})", cinatra::TEXT);
      replies[static_cast<std::size_t>(i)] = std::string(result.resp_body);
    });
  }
  for (auto& client : clients) {
    client.join();
  }
  for (const auto& body : replies) {
    const Json parsed = Json::parse(body);
    EXPECT_EQ(parsed.at("response").get<std::string>(), kFakeText);
    EXPECT_EQ(parsed.at("usage").at("completion_tokens"), 5);
  }
}

}  // namespace
}  // namespace openinfer::serving
