#include "openinfer/serving/inference_handler.h"

#include <asio/bind_cancellation_slot.hpp>
#include <asio/cancellation_signal.hpp>
#include <limits>

#include "absl/cleanup/cleanup.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"
#include "openinfer/chat/tool_calls.h"
#include "openinfer/scheduler/task.h"
#include "openinfer/serving/pd_handler.h"
#include "openinfer/serving/sse.h"

namespace openinfer::serving {
namespace {

using Json = nlohmann::ordered_json;

// Each IO worker formats at most one HTTP date per second. The response
// owns a copy, so an asynchronous write never borrows the cache.
std::string HttpDate() {
  const auto now = absl::Now();
  const auto second = absl::ToUnixSeconds(now);
  thread_local std::int64_t cached_second = 0;
  thread_local std::string cached_date;
  if (cached_date.empty() || cached_second != second) {
    cached_date =
        absl::FormatTime("%a, %d %b %Y %H:%M:%S GMT", now, absl::UTCTimeZone());
    cached_second = second;
  }
  return cached_date;
}

// The `cf-ai-req-id` header, or the reference's placeholder. An empty
// header value is indistinguishable from an absent one through the
// library's lookup, so both fall back here; the id is for logs only.
std::string RequestIdOf(cinatra::coro_http_request& req) {
  const std::string_view id = req.get_header_value("cf-ai-req-id");
  if (id.empty()) {
    return "<no-id>";
  }
  return std::string(id);
}

// The request path, query stripped — hyper's `uri().path()`.
std::string_view PathOf(std::string_view url) {
  const std::size_t cut = url.find('?');
  return cut == std::string_view::npos ? url : url.substr(0, cut);
}

// One plain-text error response: status, `text/plain`, body.
void ReplyText(cinatra::coro_http_response& resp, cinatra::status_type status,
               std::string_view body) {
  resp.set_status(status);
  resp.add_header("content-type", "text/plain");
  resp.set_content(std::string(body));
}

// The reference's catch-all (FR-S8): any unexpected handler failure.
void ReplyBadRequest(cinatra::coro_http_response& resp) {
  ReplyText(resp, cinatra::status_type::bad_request, "Bad request\n");
}

// The reference's `processing_error_response`.
void ReplyInternalError(cinatra::coro_http_response& resp) {
  ReplyText(resp, cinatra::status_type::internal_server_error,
            "Internal server error\n");
}

// reply() and write_data() close a Connection: close socket after each
// write. Keep it open until the final chunk of the response instead.
template <class Buffers>
async_simple::coro::Lazy<bool> WriteStream(cinatra::coro_http_connection* conn,
                                           Buffers buffers) {
  const auto [error, written] = co_await conn->async_write(buffers);
  if (error) {
    conn->close();
    co_return false;
  }
  co_return true;
}

// Keep one HTTP chunk per SSE frame. Adjacent frames already available
// in the token queue can share a write without waiting for future tokens.
bool AppendChunk(std::string& output, absl::StatusOr<std::string> event) {
  if (!event.ok()) {
    return false;
  }
  absl::StrAppend(&output, absl::Hex(event->size()), "\r\n", *event, "\r\n");
  return true;
}

// The OpenAI token chunk of one decoded piece of text.
Json OpenAITokenChunk(bool chat_shape, std::string_view content) {
  Json choice = Json::object();
  if (chat_shape) {
    choice["delta"] = Json{{"content", content}};
  } else {
    choice["text"] = content;
  }
  return Json{{"choices", Json::array({std::move(choice)})}};
}

}  // namespace

// RAII in-flight bookkeeping; the guard keeps `mu_` only for the two
// counter touches.
class InferenceHandler::InFlightGuard {
 public:
  explicit InFlightGuard(InferenceHandler* handler) : handler_(handler) {
    const absl::MutexLock lock(handler_->mu_);
    ++handler_->active_;
  }

  InFlightGuard(const InFlightGuard&) = delete;
  InFlightGuard& operator=(const InFlightGuard&) = delete;

  InFlightGuard(InFlightGuard&&) = delete;
  InFlightGuard& operator=(InFlightGuard&&) = delete;

  ~InFlightGuard() {
    const absl::MutexLock lock(handler_->mu_);
    --handler_->active_;
  }

 private:
  InferenceHandler* handler_;
};

InferenceHandler::InferenceHandler(
    Options options, std::shared_ptr<scheduler::CommandQueue> admission)
    : options_(std::move(options)), admission_(std::move(admission)) {
  CHECK(options_.tokenizer != nullptr) << "decode tokenizer missing";
  CHECK(options_.raw_tokenizer != nullptr) << "raw tokenizer missing";
  CHECK(options_.chat_template != nullptr) << "chat template missing";
  CHECK(admission_ != nullptr) << "admission queue missing";
}

InferenceHandler::~InferenceHandler() = default;

void InferenceHandler::SetAcceptingRequests(bool accepting) {
  accepting_.store(accepting);
}

bool InferenceHandler::IsAcceptingRequests() const { return accepting_.load(); }

std::size_t InferenceHandler::ActiveRequests() const {
  const absl::MutexLock lock(mu_);
  return active_;
}

bool InferenceHandler::WaitUntilIdle(absl::Duration timeout) {
  const absl::MutexLock lock(mu_);
  return mu_.AwaitWithDeadline(
      absl::Condition(this, &InferenceHandler::IsIdleUnlocked),
      absl::Now() + timeout);
}

bool InferenceHandler::IsIdleUnlocked() const { return active_ == 0; }

async_simple::coro::Lazy<void> InferenceHandler::HandleRequest(
    cinatra::coro_http_request& req, cinatra::coro_http_response& resp) {
  InFlightGuard in_flight(this);
  co_await Dispatch(req, resp);
  // Include the buffered write in the shutdown drain.
  if (!resp.get_delay()) {
    resp.set_delay(true);
    co_await req.get_conn()->reply();
  }
}

async_simple::coro::Lazy<void> InferenceHandler::Dispatch(
    cinatra::coro_http_request& req, cinatra::coro_http_response& resp) {
  // Cinatra's gmtime shares storage with the logger's localtime.
  resp.need_date_head(false);
  resp.add_header("Date", HttpDate());

  if (!accepting_.load()) {
    // Shutdown gate: in-flight requests drain, new ones fail fast.
    ReplyText(resp, cinatra::status_type::service_unavailable,
              "Service unavailable\n");
    co_return;
  }

  const std::string request_id = RequestIdOf(req);
  const ResponseFormat format = DetectResponseFormat(
      PathOf(req.get_url()), req.get_header_value("Accept"));
  std::string body;
  if (req.is_chunked()) {
    while (true) {
      const auto chunk = co_await req.get_conn()->read_chunked();
      if (chunk.ec) {
        resp.set_delay(true);
        req.get_conn()->close();
        co_return;
      }
      if (chunk.eof) {
        break;
      }
      body.append(chunk.data);
    }
  } else {
    body.assign(req.get_body());
  }

  auto stream = base::TokenStream::Create();
  // A buffered response may wait a long time before its first write.
  // Watch for EOF on the same IO executor, without consuming any bytes
  // belonging to the next request on a persistent connection.
  auto receiver =
      std::make_shared<base::TokenStream::Receiver>(std::move(stream.second));
  auto* conn = req.get_conn();
  asio::cancellation_signal cancel;
  conn->tcp_socket().async_wait(
      asio::ip::tcp::socket::wait_read,
      asio::bind_cancellation_slot(
          cancel.slot(),
          [conn, weak = std::weak_ptr(receiver)](std::error_code ec) {
            auto live = weak.lock();
            if (!live || ec == asio::error::operation_aborted) {
              return;
            }
            if (!ec && conn->tcp_socket().available(ec) > 0) {
              return;
            }
            live->Close();
            conn->close();
          }));
  const absl::Cleanup stop_watching = [&cancel] {
    cancel.emit(asio::cancellation_type::terminal);
  };

  if (options_.bootstrap) {
    co_await AttachDestination(req, resp, body, *options_.control);
    co_return;
  }
  const auto prompt =
      chat::Prompt::Parse(body, options_.chat_template->model_type());
  if (!prompt.ok()) {
    LOG(ERROR) << "Error serving inference request (" << request_id
               << "): " << prompt.status();
    ReplyBadRequest(resp);
    co_return;
  }

  const auto validation = prompt->ValidateDisaggregation();
  if (!validation.ok()) {
    ReplyText(resp, cinatra::status_type::bad_request,
              absl::StrCat(validation.message(), "\n"));
    co_return;
  }
  if (prompt->prefill_host && options_.role != config::ExecutionRole::kDecode) {
    // A standalone executor cannot attach a remote prefill destination.
    ReplyText(resp, cinatra::status_type::bad_request,
              "prefill fields require a decode server\n");
    co_return;
  }

  auto outcome =
      prompt->Tokenize(*options_.chat_template, *options_.raw_tokenizer,
                       options_.max_context_window);
  Usage usage;
  std::vector<std::uint32_t> encoded;
  if (auto* ids = std::get_if<std::vector<std::uint32_t>>(&outcome)) {
    usage.prompt_tokens = ids->size();
    encoded = std::move(*ids);
  } else {
    const auto& error = std::get<chat::PromptTokenizeError>(outcome);
    switch (error.kind()) {
      case chat::PromptTokenizeErrorKind::kEmptyPrompt:
      case chat::PromptTokenizeErrorKind::kMaxTokensZero: {
        // The client-facing validation errors answer before admission,
        // for streaming and buffered requests alike.
        ReplyText(
            resp, cinatra::status_type::bad_request,
            absl::StrCat(error.ClientMessage().value_or("Bad request"), "\n"));
        co_return;
      }
      case chat::PromptTokenizeErrorKind::kExceededContextWindow: {
        // The reference answers the usage body with the detected
        // format's content type and no trailing newline.
        usage.prompt_tokens = error.prompt_len();
        const PromptResponse overflow{
            .response = "", .usage = usage, .tool_calls = {}};
        const auto serialized = Serialize(overflow);
        if (!serialized.ok()) {
          LOG(ERROR) << "Error serving inference request (" << request_id
                     << "): " << serialized.status();
          ReplyBadRequest(resp);
          co_return;
        }
        resp.set_status(cinatra::status_type::bad_request);
        resp.add_header("content-type",
                        std::string(ResponseFormatContentType(format)));
        resp.set_content(*serialized);
        co_return;
      }
      case chat::PromptTokenizeErrorKind::kProcessing: {
        LOG(ERROR) << "Error serving inference request (" << request_id
                   << "): " << error.message();
        ReplyInternalError(resp);
        co_return;
      }
    }
    ReplyInternalError(resp);
    co_return;
  }

  bool expect_tool_calls = false;
  if (const auto* text = std::get_if<chat::TextPrompt>(&prompt->kind)) {
    expect_tool_calls = !text->tools.empty();
  } else if (const auto* chat = std::get_if<chat::ChatPrompt>(&prompt->kind)) {
    expect_tool_calls = !chat->tools.empty();
  }

  scheduler::InferenceTask task{
      .prompt = std::move(encoded),
      .temperature = prompt->temperature,
      .top_k =
          prompt->top_k.value_or(std::numeric_limits<std::uint32_t>::max()),
      .top_p = prompt->top_p.value_or(1.0F),
      .presence_penalty = prompt->presence_penalty,
      .repetition_penalty = prompt->repetition_penalty,
      .frequency_penalty = prompt->frequency_penalty,
      .seed = prompt->seed,
      .response = std::move(stream.first),
      .max_tokens = prompt->max_tokens,
      .ignore_eos = prompt->ignore_eos,
  };

  if (options_.role == config::ExecutionRole::kPrefill) {
    const std::string id = prompt->request_id.value_or("");
    co_await AdmitPrefill(id, std::move(task), *admission_, resp);
    co_return;
  }
  absl::Status sent;
  if (prompt->prefill_host) {
    sent = co_await AdmitDecode(*prompt, std::move(task), *admission_,
                                *options_.control, *conn);
    if (!sent.ok()) {
      ReplyText(resp, cinatra::status_type::internal_server_error,
                absl::StrCat(sent.message(), "\n"));
      co_return;
    }
  } else {
    sent =
        co_await admission_->Send(scheduler::GenerateCommand{std::move(task)});
  }
  if (!conn->tcp_socket().is_open()) {
    resp.set_delay(true);
    co_return;
  }
  if (!sent.ok()) {
    LOG(ERROR) << "Error serving inference request (" << request_id
               << "): " << sent;
    ReplyBadRequest(resp);
    co_return;
  }

  if (prompt->stream) {
    // Streaming responses are always SSE; a raw request upgrades to the
    // legacy frames, exactly as the reference does.
    const ResponseFormat streaming_format =
        IsSse(format) ? format : ResponseFormat::kSseCloudflare;
    co_await StreamResponse(streaming_format, *receiver, usage, resp,
                            request_id);
    if (cinatra::iequal0(req.get_header_value("connection"), "close")) {
      req.get_conn()->close();
    }
    co_return;
  }

  co_await BufferedResponse(*receiver, usage, expect_tool_calls, resp,
                            request_id);
}

async_simple::coro::Lazy<void> InferenceHandler::StreamResponse(
    ResponseFormat format, base::TokenStream::Receiver& receiver, Usage usage,
    cinatra::coro_http_response& resp, const std::string& request_id) {
  auto* conn = resp.get_conn();
  tokenizer::StreamDecoder decoder;
  bool openai_choice_emitted = false;

  resp.set_delay(true);
  resp.set_status(cinatra::status_type::ok);
  resp.add_header("content-type",
                  std::string(ResponseFormatContentType(format)));
  resp.set_format_type(cinatra::format_type::chunked);
  std::vector<asio::const_buffer> headers;
  resp.to_buffers(headers);
  if (!(co_await WriteStream(conn, std::move(headers)))) {
    receiver.Close();
    co_return;
  }

  std::string chunks;
  constexpr std::size_t kMaxWrite = 16'384;
  while (conn->tcp_socket().is_open()) {
    auto token = receiver.TryNext();
    if (!token && receiver.IsFinished()) {
      break;
    }
    if (!chunks.empty() && (!token || chunks.size() >= kMaxWrite)) {
      if (!(co_await WriteStream(conn, asio::buffer(chunks)))) {
        receiver.Close();
        co_return;
      }
      chunks.clear();
    }
    if (!token) {
      token = co_await receiver.Next();
      if (!token || !conn->tcp_socket().is_open()) {
        break;
      }
    }
    usage.completion_tokens += 1;
    usage.total_tokens = usage.prompt_tokens + usage.completion_tokens;
    const auto decoded = decoder.DecodeStep(*options_.tokenizer, *token);
    if (!decoded.ok()) {
      // The reference fails the body and hyper aborts the connection.
      LOG(ERROR) << "Error serving inference request (" << request_id
                 << "): response token decoding failed: " << decoded.status();
      receiver.Close();
      conn->close();
      co_return;
    }

    if (IsOpenAISse(format)) {
      openai_choice_emitted = true;
      if (!AppendChunk(chunks,
                       sse::Event(OpenAITokenChunk(IsOpenAIChatSse(format),
                                                   decoded->value_or(""))))) {
        receiver.Close();
        co_return;
      }
    } else if (const auto& piece = *decoded; piece.has_value()) {
      if (!AppendChunk(chunks, sse::Event(Json{{"response", *piece}}))) {
        receiver.Close();
        co_return;
      }
    }
  }

  if (!conn->tcp_socket().is_open()) {
    co_return;
  }
  // OpenAI consumers expect one choices chunk even for an empty completion.
  if (IsOpenAISse(format) && !openai_choice_emitted &&
      !AppendChunk(chunks,
                   sse::Event(OpenAITokenChunk(IsOpenAIChatSse(format), "")))) {
    co_return;
  }
  if (!AppendChunk(chunks, sse::Event(Json{{"usage", ToJson(usage)}})) ||
      !AppendChunk(chunks, sse::Done())) {
    co_return;
  }
  chunks.append("0\r\n\r\n");
  co_await WriteStream(conn, asio::buffer(chunks));
}

async_simple::coro::Lazy<void> InferenceHandler::BufferedResponse(
    base::TokenStream::Receiver& receiver, Usage usage, bool expect_tool_calls,
    cinatra::coro_http_response& resp, const std::string& request_id) {
  tokenizer::StreamDecoder decoder;
  std::string response;
  while (true) {
    auto token = receiver.TryNext();
    if (!token && !receiver.IsFinished()) {
      token = co_await receiver.Next();
    }
    if (!resp.get_conn()->tcp_socket().is_open()) {
      resp.set_delay(true);
      co_return;
    }
    if (!token.has_value()) {
      break;
    }
    const auto decoded = decoder.DecodeStep(*options_.tokenizer, *token);
    if (!decoded.ok()) {
      LOG(ERROR) << "Error serving inference request (" << request_id
                 << "): " << decoded.status();
      ReplyInternalError(resp);
      co_return;
    }
    if (const auto& piece = *decoded; piece.has_value()) {
      response += *piece;
    }
    usage.completion_tokens += 1;
  }
  usage.total_tokens = usage.prompt_tokens + usage.completion_tokens;

  std::vector<ToolCall> tool_calls;
  if (expect_tool_calls) {
    tool_calls =
        chat::ExtractToolCalls(options_.chat_template->model_type(), response);
  }

  const PromptResponse body{.response = std::move(response),
                            .usage = usage,
                            .tool_calls = std::move(tool_calls)};
  const auto serialized = Serialize(body);
  if (!serialized.ok()) {
    // The reference propagates serialisation failures to the catch-all.
    LOG(ERROR) << "Error serving inference request (" << request_id
               << "): " << serialized.status();
    ReplyBadRequest(resp);
    co_return;
  }
  resp.set_status(cinatra::status_type::ok);
  resp.add_header("content-type", "application/json");
  resp.set_content(absl::StrCat(*serialized, "\n"));
}

}  // namespace openinfer::serving
