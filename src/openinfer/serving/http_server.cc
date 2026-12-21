#include "openinfer/serving/http_server.h"

#include <string>
#include <utility>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"

namespace openinfer::serving {
namespace {

// The route-all rule: every standard method over every path reaches the
// inference handler. The pattern is a regex the router matches against
// "METHOD /path", so one registration per method covers every URL.
constexpr std::string_view kRouteAllPattern = "/(.*)";

}  // namespace

HttpInferenceServer::HttpInferenceServer(Options options,
                                         InferenceHandler* handler)
    : options_(std::move(options)), handler_(handler) {
  CHECK(handler_ != nullptr) << "inference handler missing";
  server_ = std::make_unique<cinatra::coro_http_server>(
      static_cast<std::size_t>(options_.io_threads),
      static_cast<std::uint16_t>(options_.listen_port));
  server_->set_no_delay(true);

  // The same coroutine for every method; coro_http hands each request its
  // own handler invocation.
  auto route_all = [handler = handler_](cinatra::coro_http_request& req,
                                        cinatra::coro_http_response& resp)
      -> async_simple::coro::Lazy<void> {
    co_await handler->HandleRequest(req, resp);
  };

  using cinatra::CONNECT;
  using cinatra::DEL;
  using cinatra::GET;
  using cinatra::HEAD;
  using cinatra::OPTIONS;
  using cinatra::POST;
  using cinatra::PUT;
  server_->set_http_handler<GET, POST, PUT, DEL, HEAD,
                            cinatra::http_method::PATCH, CONNECT, OPTIONS,
                            cinatra::http_method::TRACE>(
      std::string(kRouteAllPattern), std::move(route_all));
}

HttpInferenceServer::~HttpInferenceServer() { Stop(); }

absl::Status HttpInferenceServer::Start() {
  // `sync_start` deadlocks on a live server: its future resolves only
  // when the accept loop ends, so the upstream examples start the loop
  // fire-and-forget. `listen()` runs synchronously inside `async_start`,
  // so a bind failure is already resolved when it returns.
  async_simple::Future<std::errc> started = server_->async_start();
  if (started.hasResult() && started.value() != std::errc{}) {
    return absl::UnavailableError(
        absl::StrCat("failed to listen on ", options_.listen_ip, ":",
                     options_.listen_port, ": ",
                     std::make_error_code(started.value()).message()));
  }
  return absl::OkStatus();
}

std::uint16_t HttpInferenceServer::port() const { return server_->port(); }

void HttpInferenceServer::Stop() {
  if (server_ != nullptr) {
    server_->stop();
  }
}

}  // namespace openinfer::serving
