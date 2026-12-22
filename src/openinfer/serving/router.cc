#include "openinfer/serving/router.h"

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <memory>
#include <tuple>

#include "absl/cleanup/cleanup.h"
#include "absl/strings/ascii.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "async_simple/coro/Collect.h"
#include "nlohmann/json.hpp"
#include "openinfer/base/status_macros.h"

namespace openinfer::serving {
namespace {

using Tcp = asio::ip::tcp;
using async_simple::coro::Lazy;
using Status = cinatra::status_type;
constexpr std::string_view kText = "/v1/completions";
constexpr std::string_view kChat = "/v1/chat/completions";

struct Endpoint {
  std::string host;
  std::string port;
  std::string base;
};

absl::StatusOr<Endpoint> Parse(std::string_view url) {
  if (!url.starts_with("http://") ||
      (!url.ends_with(kText) && !url.ends_with(kChat)) ||
      url.find_first_of("\r\n ") != std::string_view::npos) {
    return absl::InvalidArgumentError("expected an HTTP completions URL");
  }
  url.remove_prefix(7);
  url.remove_suffix(url.ends_with(kChat) ? kChat.size() : kText.size());
  const auto slash = url.find('/');
  const auto host = url.substr(0, slash);
  const auto colon = host.rfind(':');
  if (host.empty() || colon == 0 || colon + 1 == host.size()) {
    return absl::InvalidArgumentError("invalid upstream host");
  }
  return Endpoint{
      std::string(host.substr(0, colon)),
      colon == std::string_view::npos ? "80"
                                      : std::string(host.substr(colon + 1)),
      slash == std::string_view::npos ? "" : std::string(url.substr(slash))};
}

struct Upstream {
  explicit Upstream(asio::io_context::executor_type executor)
      : socket(executor) {}
  Tcp::socket socket;
  asio::streambuf head{65536};
  int status = 0;
  void Close() {
    std::error_code ignored;
    std::ignore = socket.close(ignored);
  }
};

struct Pair {
  explicit Pair(asio::io_context::executor_type executor)
      : prefill(executor), decode(executor), timer(executor) {}
  Upstream prefill;
  Upstream decode;
  asio::steady_timer timer;
  bool cancelled = false;
  void Close() {
    cancelled = true;
    prefill.Close();
    decode.Close();
  }
};

std::string Post(const Endpoint& ep, std::string_view path,
                 cinatra::coro_http_request& request,
                 const nlohmann::json& payload) {
  std::string text = absl::StrCat(
      "POST ", ep.base, path, " HTTP/1.1\r\nHost: ", ep.host, ":", ep.port,
      "\r\nConnection: close\r\nContent-Type: application/json\r\n");
  for (const auto& field : request.get_headers()) {
    const auto name = absl::AsciiStrToLower(field.name);
    if (name == "host" || name == "content-length" || name == "content-type" ||
        name == "connection" || name == "transfer-encoding" ||
        name == "expect" || name == "upgrade" || name == "keep-alive" ||
        name == "trailer" || name == "te") {
      continue;
    }
    absl::StrAppend(&text, field.name, ": ", field.value, "\r\n");
  }
  const auto body = payload.dump();
  absl::StrAppend(&text, "Content-Length: ", body.size(), "\r\n\r\n", body);
  return text;
}

Lazy<void> Send(Pair& pair, const Endpoint& ep, bool decode,
                std::string request) {
  auto& peer = decode ? pair.decode : pair.prefill;
  auto& other = decode ? pair.prefill : pair.decode;
  coro_io::ExecutorWrapper<> executor(
      static_cast<asio::io_context&>(peer.socket.get_executor().context())
          .get_executor());
  auto error =
      co_await coro_io::async_connect(&executor, peer.socket, ep.host, ep.port);
  if (!error && !pair.cancelled) {
    error = (co_await coro_io::async_write(peer.socket, asio::buffer(request)))
                .first;
  }
  if (!error && !pair.cancelled) {
    error =
        (co_await coro_io::async_read_until(peer.socket, peer.head, "\r\n\r\n"))
            .first;
  }
  if (!error && !pair.cancelled) {
    const auto data = asio::buffer_cast<const char*>(peer.head.data());
    std::string_view header(data, peer.head.size());
    if (header.starts_with("HTTP/1.") && header.size() > 12) {
      if (!absl::SimpleAtoi(header.substr(9, 3), &peer.status)) {
        peer.status = 0;
      }
    }
  }
  if (peer.status < 200 || peer.status >= 300) {
    pair.cancelled = true;
    other.Close();
  }
}

void Error(cinatra::coro_http_response& resp, Status status, std::string text) {
  resp.need_date_head(false);
  resp.set_status(status);
  resp.add_header("content-type", "text/plain");
  resp.set_content(std::move(text));
}

Lazy<void> Route(std::atomic<std::uint64_t>& sequence,
                 const RouterOptions& options, const Endpoint& prefill,
                 const Endpoint& decode, cinatra::coro_http_request& req,
                 cinatra::coro_http_response& resp) {
  const auto path = req.get_url().substr(0, req.get_url().find('?'));
  if (req.get_method() != "POST" || (path != kText && path != kChat)) {
    Error(resp, Status::not_found, "not found");
    co_return;
  }
  auto* conn = req.get_conn();
  std::string body(req.get_body());
  if (req.is_chunked()) {
    body.clear();
    while (true) {
      auto chunk = co_await conn->read_chunked();
      if (chunk.ec) {
        conn->close();
        co_return;
      }
      if (chunk.eof) {
        break;
      }
      body.append(chunk.data);
    }
  }
  auto data = nlohmann::json::parse(body, nullptr, false);
  if (!data.is_object()) {
    Error(resp, Status::bad_gateway,
          "completion request body must be a JSON object");
    co_return;
  }
  const auto seq = sequence.fetch_add(1, std::memory_order_relaxed);
  const auto stamp = static_cast<std::uint64_t>(absl::ToUnixNanos(absl::Now()));
  data["request_id"] = absl::StrCat(absl::Hex(stamp), "-", absl::Hex(seq));
  if (!data.contains("seed")) {
    data["seed"] = stamp ^ std::rotl(seq, 32);
  }
  for (const auto* key : {"phase", "disagg", "prefill_host", "prefill_port"}) {
    data.erase(key);
  }
  auto first = Post(prefill, path, req, data);
  data["prefill_host"] = options.prefill_host;
  data["prefill_port"] = options.prefill_port;
  auto second = Post(decode, path, req, data);

  auto pair =
      std::make_shared<Pair>(static_cast<asio::io_context&>(
                                 conn->tcp_socket().get_executor().context())
                                 .get_executor());
  pair->timer.expires_after(std::chrono::seconds(300));
  pair->timer.async_wait([weak = std::weak_ptr(pair)](std::error_code ec) {
    if (auto live = weak.lock(); live && !ec) {
      live->Close();
    }
  });
  conn->tcp_socket().async_wait(Tcp::socket::wait_read,
                                [weak = std::weak_ptr(pair)](std::error_code) {
                                  if (auto live = weak.lock()) {
                                    live->Close();
                                  }
                                });
  const absl::Cleanup cleanup = [&] {
    pair->timer.cancel();
    std::error_code ignored;
    std::ignore = conn->tcp_socket().cancel(ignored);
  };
  co_await async_simple::coro::collectAll(
      Send(*pair, prefill, false, std::move(first)),
      Send(*pair, decode, true, std::move(second)));
  auto& upstream = pair->decode;
  if (upstream.status == 0 ||
      (upstream.status < 300 && pair->prefill.status != 200)) {
    Error(resp, Status::bad_gateway, "prefill or decode upstream failed");
    co_return;
  }
  // Both requests asked for Connection: close. Preserve HTTP chunk boundaries
  // and forward each read immediately, including data read with the headers.
  resp.set_delay(true);
  auto initial = upstream.head.data();
  auto error = (co_await conn->async_write(initial)).first;
  std::array<char, 16384> bytes;
  while (!error) {
    auto [ec, n] =
        co_await coro_io::async_read_some(upstream.socket, asio::buffer(bytes));
    if (ec || !n) {
      break;
    }
    error = (co_await conn->async_write(asio::buffer(bytes.data(), n))).first;
  }
  conn->close();
}

}  // namespace

absl::StatusOr<HttpInferenceServer::Handler> MakeRouter(
    const RouterOptions& options) {
  OPENINFER_ASSIGN_OR_RETURN(auto prefill, Parse(options.prefill_url));
  OPENINFER_ASSIGN_OR_RETURN(auto decode, Parse(options.decode_url));
  if (options.prefill_port == 0 || options.prefill_host.empty()) {
    return absl::InvalidArgumentError("missing prefill endpoint");
  }
  auto sequence = std::make_shared<std::atomic<std::uint64_t>>(0);
  return [options, prefill, decode, sequence](auto& req, auto& resp) {
    return Route(*sequence, options, prefill, decode, req, resp);
  };
}

}  // namespace openinfer::serving
