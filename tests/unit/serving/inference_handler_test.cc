#include "openinfer/serving/inference_handler.h"

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <iomanip>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/strings/str_cat.h"
#include "absl/time/time.h"
#include "nlohmann/json.hpp"
#include "openinfer/chat/chat_template.h"
#include "openinfer/config/model_config.h"
#include "openinfer/engine/testing/fake_executor.h"
#include "openinfer/scheduler/batcher.h"
#include "openinfer/scheduler/command_queue.h"
#include "openinfer/serving/http_server.h"
#include "openinfer/tokenizer/hf_tokenizer.h"
#include "support/tokenizer_files.h"
#include "ylt/coro_http/coro_http_client.hpp"

namespace openinfer::serving {
namespace {
using Json = nlohmann::json;
using engine::testing::FakeExecutor;
using engine::testing::FakeExecutorOptions;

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
    bool defer_model_start = false;
    std::optional<std::size_t> max_context_window = std::nullopt;
  };

  explicit FakeServer(Options options) {
    const std::string tokenizer_path = absl::StrCat(
        OPENINFER_TEST_DATA_DIR, "/", kMockBundle, "/tokenizer.json");
    auto raw =
        tokenizer::HfTokenizer::FromBytes(testing::ReadFile(tokenizer_path));
    CHECK(raw.ok()) << raw.status();
    CHECK(raw->SetEncodeSpecialTokens(false).ok());
    auto decode =
        tokenizer::HfTokenizer::FromBytes(testing::ReadFile(tokenizer_path));
    CHECK(decode.ok()) << decode.status();
    CHECK(decode->SetEncodeSpecialTokens(true).ok());

    auto chat_template = chat::ChatTemplate::Create(
        std::string(kTemplate), /*bos=*/"", config::ModelType::kLlama);
    CHECK(chat_template.ok()) << chat_template.status();

    InferenceHandler::Options handler_options{
        .tokenizer =
            std::make_shared<tokenizer::HfTokenizer>(std::move(*decode)),
        .raw_tokenizer =
            std::make_shared<tokenizer::HfTokenizer>(std::move(*raw)),
        .chat_template =
            std::make_shared<chat::ChatTemplate>(std::move(*chat_template)),
        .max_context_window = options.max_context_window,
    };

    admission_ =
        std::make_shared<scheduler::CommandQueue>(options.admission_capacity);
    batcher_ = std::make_unique<scheduler::Batcher>(
        std::unique_ptr<engine::ModelExecutor>(
            std::make_unique<FakeExecutor>(options.executor)),
        scheduler::BatcherOptions{});

    handler_ = std::make_unique<InferenceHandler>(std::move(handler_options),
                                                  admission_);
    server_ = std::make_unique<HttpInferenceServer>(
        HttpInferenceServer::Options{.listen_ip = "127.0.0.1",
                                     .listen_port = 0,
                                     .io_threads = options.io_threads},
        handler_.get());
    const absl::Status started = server_->Start();
    CHECK(started.ok()) << started;

    if (!options.defer_model_start) StartModel();
  }

  std::uint16_t port() const { return server_->port(); }
  std::size_t pending() const { return admission_->Len(); }

  void StartModel() {
    model_thread_ = std::thread([this] { ModelLoop(); });
  }

  FakeServer(const FakeServer&) = delete;
  FakeServer& operator=(const FakeServer&) = delete;

  ~FakeServer() { Shutdown(); }

  void Shutdown() {
    admission_->Close();
    if (model_thread_.joinable()) {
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
    const coro_http::resp_data result =
        async_simple::coro::syncAwait(client.async_put(
            absl::StrCat(Url(), path), std::string(body), cinatra::TEXT));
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
  options.max_slots = 1;
  options.eos_token = std::numeric_limits<std::uint32_t>::max();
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
      EXPECT_TRUE(rest.empty()) << rest;
      break;
    }
    std::string_view event = rest.substr(0, frame);
    rest.remove_prefix(frame + 2);
    if (!event.starts_with("data: ")) {
      ADD_FAILURE() << "Malformed SSE frame " << event;
      break;
    }
    event.remove_prefix(6);
    if (event == "[DONE]") {
      events.emplace_back("[DONE]");
      continue;
    }
    auto parsed = nlohmann::ordered_json::parse(event);
    EXPECT_EQ(parsed.erase("p"), 1U);
    events.push_back(parsed.dump());
  }
  return events;
}

TEST(InferenceHandlerTest, ServesRawPromptAsJson) {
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
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  const auto reply =
      server.Post("/", R"({"messages":[{"role":"user","content":"hello"}]})");
  ASSERT_EQ(reply.status, 200);
  EXPECT_EQ(reply.content_type, "application/json");
  const Json body = Json::parse(reply.body);
  EXPECT_EQ(body.at("response").get<std::string>(), kFakeText);
  EXPECT_EQ(body.at("usage").at("prompt_tokens"), kHelloPromptTokens);
}

TEST(InferenceHandlerTest, NonRawPromptWithoutToolsUsesTheBosPrompt) {
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  // The template's bos is empty, so a non-raw prompt encodes its text.
  const auto reply = server.Post("/", R"({"prompt":"hello"})");
  ASSERT_EQ(reply.status, 200);
  const Json body = Json::parse(reply.body);
  EXPECT_EQ(body.at("usage").at("prompt_tokens"), kHelloPromptTokens);
}

TEST(InferenceHandlerTest, MaxTokensBoundsTheCompletion) {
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
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  const auto reply =
      server.Post("/", R"({"prompt":"hello","raw":true,"stream":true})",
                  "text/event-stream");
  ASSERT_EQ(reply.status, 200);
  EXPECT_EQ(reply.content_type, "text/event-stream");
  const std::vector<std::string> events = SseEvents(reply.body);
  EXPECT_EQ(
      events,
      (std::vector<std::string>{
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
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  const auto reply =
      server.Post("/", R"({"prompt":"hello","raw":true,"stream":true})");
  ASSERT_EQ(reply.status, 200);
  EXPECT_EQ(reply.content_type, "text/event-stream");
  EXPECT_FALSE(reply.body.empty());
  EXPECT_EQ(reply.body.substr(0, 6), "data: ");
  EXPECT_TRUE(reply.body.ends_with("data: [DONE]\n\n"));
}

TEST(InferenceHandlerTest, StreamsOpenAIChatChunks) {
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  const auto reply = server.Post(
      "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":"hello"}],"stream":true})");
  ASSERT_EQ(reply.status, 200);
  EXPECT_EQ(reply.content_type, "text/event-stream");
  const std::vector<std::string> events = SseEvents(reply.body);
  EXPECT_EQ(
      events,
      (std::vector<std::string>{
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
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  const auto reply = server.Post(
      "/v1/completions", R"({"prompt":"hello","raw":true,"stream":true})");
  ASSERT_EQ(reply.status, 200);
  const std::vector<std::string> events = SseEvents(reply.body);
  EXPECT_EQ(
      events,
      (std::vector<std::string>{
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
  auto options = FiveTokens();
  options.tokens_per_slot = 1;  // Immediate EOS.
  FakeServer server(FakeServer::Options{.executor = options});
  const auto reply = server.Post(
      "/v1/completions", R"({"prompt":"hello","raw":true,"stream":true})");
  ASSERT_EQ(reply.status, 200);
  EXPECT_EQ(
      SseEvents(reply.body),
      (std::vector<std::string>{
          R"({"choices":[{"text":""}]})",
          R"({"usage":{"prompt_tokens":5,"completion_tokens":0,"total_tokens":0}})",
          "[DONE]"}));
}

TEST(InferenceHandlerTest, OpenAIEmitsOneChoicePerUndecodedToken) {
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
  EXPECT_EQ(
      events,
      (std::vector<std::string>{
          R"({"choices":[{"delta":{"content":""}}]})",
          R"({"choices":[{"delta":{"content":""}}]})",
          R"({"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}})",
          "[DONE]",
      }));
}

TEST(InferenceHandlerTest, EmptyPromptIsAClientError) {
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  const auto reply = server.Post("/", R"({"prompt":"","raw":true})");
  EXPECT_EQ(reply.status, 400);
  EXPECT_EQ(reply.content_type, "text/plain");
  EXPECT_EQ(reply.body, "prompt must contain at least one effective token\n");
}

TEST(InferenceHandlerTest, MaxTokensZeroIsAClientError) {
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  const auto reply = server.Post(
      "/", R"({"prompt":"hello","raw":true,"max_tokens":0,"stream":true})");
  EXPECT_EQ(reply.status, 400);
  EXPECT_EQ(reply.content_type, "text/plain");
  EXPECT_EQ(reply.body, "max_tokens must be greater than zero\n");
}

TEST(InferenceHandlerTest, ContextOverflowAnswersTheUsageBody) {
  FakeServer server(
      FakeServer::Options{.executor = FiveTokens(), .max_context_window = 5});
  const auto reply = server.Post("/", R"({"prompt":"hello","raw":true})");
  EXPECT_EQ(reply.status, 400);
  EXPECT_EQ(reply.content_type, "text/plain");
  EXPECT_EQ(reply.body,
            "{\"response\":\"\",\"usage\":{\"prompt_tokens\":5,"
            "\"completion_tokens\":0,\"total_tokens\":0}}");
}

TEST(InferenceHandlerTest, ContextOverflowKeepsTheSseContentType) {
  FakeServer server(
      FakeServer::Options{.executor = FiveTokens(), .max_context_window = 5});
  const auto reply =
      server.Post("/", R"({"prompt":"hello","raw":true})", "text/event-stream");
  EXPECT_EQ(reply.status, 400);
  EXPECT_EQ(reply.content_type, "text/event-stream");
}

TEST(InferenceHandlerTest, MalformedBodyIsTheCatchAllBadRequest) {
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  const auto reply = server.Post("/", "{not json");
  EXPECT_EQ(reply.status, 400);
  EXPECT_EQ(reply.content_type, "text/plain");
  EXPECT_EQ(reply.body, "Bad request\n");
}

TEST(InferenceHandlerTest, RouteAllAnswersEveryMethod) {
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

TEST(InferenceHandlerTest, MissingContentTypeDoesNotImplyWebSocket) {
  cinatra::http_parser parser;
  constexpr std::string_view request =
      "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
  ASSERT_GT(parser.parse_request(request.data(), request.size(), 0), 0);

  // Reproduce allocator reuse. Fresh zero-filled pages hide the upstream
  // uninitialized flag read which occurs before the handler runs.
  using Request = cinatra::coro_http_request;
  alignas(Request) std::array<std::byte, sizeof(Request)> storage;
  storage.fill(std::byte{0xa5});
  auto* parsed = std::construct_at(reinterpret_cast<Request*>(storage.data()),
                                   parser, nullptr);
  EXPECT_EQ(parsed->get_content_type(), cinatra::content_type::unknown);
  std::destroy_at(parsed);
}

TEST(InferenceHandlerTest, ExtensionMethodReachesInference) {
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  asio::ip::tcp::iostream stream;
  stream.expires_after(std::chrono::seconds(5));
  stream.connect("127.0.0.1", std::to_string(server.port()));
  ASSERT_TRUE(stream);
  constexpr std::string_view body = R"({"prompt":"hello"})";
  stream << "PROPFIND /other HTTP/1.1\r\nHost: localhost\r\n"
            "Connection: close\r\nContent-Length: "
         << body.size() << "\r\n\r\n"
         << body << std::flush;
  std::ostringstream buffer;
  buffer << stream.rdbuf();
  const auto reply = std::move(buffer).str();
  EXPECT_TRUE(reply.starts_with("HTTP/1.1 200")) << reply;
  EXPECT_NE(reply.find("\r\nDate: "), std::string::npos) << reply;
  EXPECT_NE(reply.find(" GMT\r\n"), std::string::npos);
  EXPECT_NE(reply.find(R"("response":"helow")"), std::string::npos);
}

TEST(InferenceHandlerTest, ReusesConnectionAfterStreaming) {
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  coro_http::coro_http_client client;
  auto stream = client.post(server.Url(), R"({"prompt":"hello","stream":true})",
                            cinatra::TEXT);
  ASSERT_EQ(stream.status, 200);
  EXPECT_TRUE(stream.resp_body.ends_with("data: [DONE]\n\n"));
  auto buffered =
      client.post(server.Url(), R"({"prompt":"hello"})", cinatra::TEXT);
  ASSERT_EQ(buffered.status, 200);
  EXPECT_EQ(Json::parse(buffered.resp_body).at("response"), kFakeText);
}

TEST(InferenceHandlerTest, ShutdownGateAnswers503) {
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  server.handler().SetAcceptingRequests(false);
  const auto reply = server.Post("/", R"({"prompt":"hello","raw":true})");
  EXPECT_EQ(reply.status, 503);
  EXPECT_EQ(reply.content_type, "text/plain");
}

TEST(InferenceHandlerTest, ValidatesDisaggregationBeforeTokenization) {
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  for (const auto& [fields, expected] :
       std::vector<std::pair<std::string, std::string>>{
           {R"("prefill_port":123)",
            "prefill_host and prefill_port must be provided together"},
           {R"("prefill_host":"host")",
            "prefill_host and prefill_port must be provided together"},
           {R"("prefill_host":"host","prefill_port":0)",
            "prefill fields require non-empty request_id"},
           {R"("prefill_host":"host","prefill_port":1,"request_id":"")",
            "prefill fields require non-empty request_id"},
           {R"("prefill_host":"","prefill_port":1,"request_id":"id")",
            "prefill_host must not be empty"},
           {R"("prefill_host":"host","prefill_port":1,"request_id":"id")",
            "prefill fields require a decode server"}}) {
    const auto reply = server.Post(
        "/", absl::StrCat(R"({"prompt":"","raw":true,)", fields, "}"));
    EXPECT_EQ(reply.status, 400);
    EXPECT_EQ(reply.content_type, "text/plain");
    EXPECT_EQ(reply.body, expected + "\n");
  }
  EXPECT_EQ(server.Post("/", R"({"prompt":"hello","request_id":"id"})").status,
            200);
}

TEST(InferenceHandlerTest, ListenerBindsOnlyConfiguredAddress) {
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  HttpInferenceServer::Options options{
      .listen_ip = "127.0.0.1", .listen_port = server.port(), .io_threads = 1};
  HttpInferenceServer duplicate(options, &server.handler());
  EXPECT_EQ(duplicate.Start().code(), absl::StatusCode::kUnavailable);
  options.listen_ip = "127.0.0.2";
  HttpInferenceServer other(options, &server.handler());
  ASSERT_TRUE(other.Start().ok());
  EXPECT_EQ(other.Start().code(), absl::StatusCode::kFailedPrecondition);
  other.Stop();
  other.Stop();
  EXPECT_TRUE(other.Start().ok());
  options.listen_ip = "bad-address";
  HttpInferenceServer invalid(options, &server.handler());
  EXPECT_EQ(invalid.Start().code(), absl::StatusCode::kInvalidArgument);
}

TEST(InferenceHandlerTest, ChunkedUploadAndConnectionCloseStream) {
  FakeServer server(FakeServer::Options{.executor = FiveTokens()});
  asio::ip::tcp::iostream stream;
  stream.expires_after(std::chrono::seconds(5));
  stream.connect("127.0.0.1", std::to_string(server.port()));
  ASSERT_TRUE(stream);
  stream << "POST /v1/completions?ignored=1 HTTP/1.1\r\nHost: localhost\r\n"
            "Connection: close\r\nTransfer-Encoding: chunked\r\n\r\n";
  for (std::string_view chunk :
       {R"({"prompt":"hel)", R"(lo","raw":true,"stream":true})"}) {
    stream << std::hex << chunk.size() << "\r\n" << chunk << "\r\n";
  }
  stream << "0\r\n\r\n" << std::flush;
  std::ostringstream buffer;
  buffer << stream.rdbuf();
  auto reply = std::move(buffer).str();
  EXPECT_TRUE(reply.starts_with("HTTP/1.1 200")) << reply;
  EXPECT_NE(reply.find("Transfer-Encoding: chunked"), std::string::npos)
      << reply;
  EXPECT_NE(reply.find(R"("choices":[{"text":"h"}])"), std::string::npos)
      << reply;
  EXPECT_TRUE(reply.ends_with("data: [DONE]\n\n\r\n0\r\n\r\n")) << reply;
}

TEST(InferenceHandlerTest, BufferedDisconnectBeforeFirstTokenCancels) {
  FakeServer server(
      FakeServer::Options{.executor = FiveTokens(), .defer_model_start = true});
  {
    asio::ip::tcp::iostream stream;
    stream.expires_after(std::chrono::seconds(5));
    stream.connect("127.0.0.1", std::to_string(server.port()));
    ASSERT_TRUE(stream);
    constexpr std::string_view body = R"({"prompt":"hello","raw":true})";
    stream << "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: "
           << body.size() << "\r\n\r\n"
           << body << std::flush;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (server.pending() == 0 &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(server.pending(), 1U);
    EXPECT_EQ(server.handler().ActiveRequests(), 1U);
  }
  // The model has produced no tokens, so only an EOF can unblock the handler.
  EXPECT_TRUE(server.handler().WaitUntilIdle(absl::Seconds(5)));
  server.StartModel();
  EXPECT_EQ(server.Post("/", R"({"prompt":"hello","raw":true})").status, 200);
}

TEST(InferenceHandlerTest, DisconnectCancelsTheRequest) {
  FakeServer server(FakeServer::Options{.executor = StreamedForever()});
  {
    asio::ip::tcp::iostream stream;
    stream.expires_after(std::chrono::seconds(5));
    stream.connect("127.0.0.1", std::to_string(server.port()));
    ASSERT_TRUE(stream);
    constexpr std::string_view body =
        R"({"prompt":"hello","stream":true,"max_tokens":1000000})";
    stream << "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
              "Content-Length: "
           << body.size() << "\r\n\r\n"
           << body << std::flush;
    std::string line;
    while (std::getline(stream, line) && !line.starts_with("data: ")) {
    }
    ASSERT_TRUE(line.starts_with("data: ")) << line;
    EXPECT_EQ(server.handler().ActiveRequests(), 1U);
  }
  EXPECT_TRUE(server.handler().WaitUntilIdle(absl::Seconds(5)));
  // The next request must reuse the only executor slot.
  const auto reply =
      server.Post("/", R"({"prompt":"hello","raw":true,"max_tokens":2})");
  ASSERT_EQ(reply.status, 200);
  EXPECT_EQ(Json::parse(reply.body).at("response"), "he");
}

TEST(InferenceHandlerTest, AdmissionBackpressureDoesNotReject) {
  FakeServer server(FakeServer::Options{.executor = FiveTokens(),
                                        .admission_capacity = 1,
                                        .defer_model_start = true});
  auto post = [&server] {
    return server.Post("/", R"({"prompt":"hello","raw":true})");
  };
  auto first = std::async(std::launch::async, post);
  auto second = std::async(std::launch::async, post);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while ((server.handler().ActiveRequests() != 2 || server.pending() != 1) &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  // One task waits for tokens, the other for admission. The sole IO
  // thread must still accept and reject a malformed request.
  EXPECT_EQ(server.Get("/").status, 400);
  EXPECT_EQ(server.handler().ActiveRequests(), 2U);
  EXPECT_EQ(server.pending(), 1U);
  server.StartModel();
  EXPECT_EQ(first.get().status, 200);
  EXPECT_EQ(second.get().status, 200);
}

TEST(InferenceHandlerTest, ConcurrentRequestsAllComplete) {
  FakeServer server(
      FakeServer::Options{.executor = FiveTokens(), .io_threads = 4});
  std::vector<std::thread> clients;
  std::vector<std::string> replies(64);
  for (std::size_t i = 0; i < replies.size(); ++i) {
    clients.emplace_back([&server, &replies, i] {
      coro_http::coro_http_client client;
      const coro_http::resp_data result = client.post(
          server.Url(), R"({"prompt":"hello","raw":true})", cinatra::TEXT);
      replies[i] = std::string(result.resp_body);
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
