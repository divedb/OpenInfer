#include "openinfer/serving/http_server.h"

#include <memory>
#include <system_error>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <utility>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/notification.h"
#include "openinfer/serving/coro_http.h"

namespace openinfer::serving {
namespace {

using Tcp = asio::ip::tcp;
using Connection = cinatra::coro_http_connection;

}  // namespace

// The pinned coro_http_server always binds INADDR_ANY. Own the acceptor
// so the configured address is enforced, keeping cinatra's HTTP stack.
class HttpInferenceServer::Listener {
 public:
  Listener(std::size_t threads, const Handler& handler)
      : pool_(threads), acceptor_(pool_.get_executor()->get_asio_executor()) {
    // Common endpoints use the exact route table. The fallback matches
    // Cinatra's entire "METHOD target" string, including extension methods.
    const auto dispatch = [handler](cinatra::coro_http_request& req,
                                    cinatra::coro_http_response& resp) {
      return handler(req, resp);
    };
    for (const auto* path : {"/", "/v1/completions", "/v1/chat/completions"}) {
      router_.set_http_handler<cinatra::POST>(path, dispatch);
    }
    router_.set_http_handler<cinatra::GET>("(.*)|[^ ]+ .*", dispatch);
  }

  absl::Status Start(const Tcp::endpoint& endpoint) {
    std::error_code ec;
    std::ignore = acceptor_.open(endpoint.protocol(), ec);
    if (!ec) {
      std::ignore =
          acceptor_.set_option(Tcp::acceptor::reuse_address(true), ec);
    }
    if (!ec) {
      std::ignore = acceptor_.bind(endpoint, ec);
    }
    if (!ec) {
      std::ignore =
          acceptor_.listen(asio::socket_base::max_listen_connections, ec);
    }
    if (!ec) {
      port_ = acceptor_.local_endpoint(ec).port();
    }
    if (ec) {
      return absl::UnavailableError(
          absl::StrCat("failed to listen on ", endpoint.address().to_string(),
                       ":", endpoint.port(), ": ", ec.message()));
    }
    Accept();
    worker_ = std::jthread([this] { pool_.run(); });
    return absl::OkStatus();
  }

  void Close(bool connections) {
    if (!worker_.joinable()) {
      return;
    }
    // The acceptor's executor owns connections_. Queue every close on
    // its socket's executor before dropping the pool's work guards.
    absl::Notification closing;
    asio::post(acceptor_.get_executor(), [this, connections, &closing] {
      std::error_code ignored;
      std::ignore = acceptor_.close(ignored);
      if (connections) {
        for (const auto& conn : connections_) {
          conn->get_executor().schedule([conn] { conn->close(); });
        }
      }
      closing.Notify();
    });
    closing.WaitForNotification();
  }

  ~Listener() {
    if (!worker_.joinable()) {
      return;
    }
    try {
      Close(true);
      pool_.stop();
    } catch (...) {
      // Callbacks still reference this object until the pool has stopped.
      LOG(FATAL) << "failed to stop HTTP listener";
    }
    // The jthread joins before the pool and router are destroyed.
  }

  std::uint16_t port() const { return port_; }

 private:
  void Accept() {
    auto* executor = pool_.get_executor();
    acceptor_.async_accept(
        executor->get_asio_executor(),
        [this, executor](std::error_code ec, Tcp::socket socket) {
          if (!acceptor_.is_open()) {
            return;
          }
          if (!ec) {
            std::ignore = socket.set_option(Tcp::no_delay(true), ec);
            auto conn = std::make_shared<Connection>(
                executor, std::move(socket), router_);
            connections_.insert(conn);
            Serve(conn).via(executor).detach();
          }
          Accept();
        });
  }

  async_simple::coro::Lazy<void> Serve(std::shared_ptr<Connection> conn) {
    co_await conn->start();
    conn->close();
    asio::post(acceptor_.get_executor(),
               [this, conn] { connections_.erase(conn); });
  }

  coro_io::io_context_pool pool_;
  Tcp::acceptor acceptor_;
  cinatra::coro_http_router router_;
  std::unordered_set<std::shared_ptr<Connection>> connections_;
  std::jthread worker_;
  std::uint16_t port_ = 0;
};

HttpInferenceServer::HttpInferenceServer(Options options,
                                         InferenceHandler* handler)
    : HttpInferenceServer(std::move(options), [handler](auto& req, auto& resp) {
        return handler->HandleRequest(req, resp);
      }) {
  CHECK(handler != nullptr);
}

HttpInferenceServer::HttpInferenceServer(Options options, Handler handler)
    : options_(std::move(options)), handler_(std::move(handler)) {
  CHECK(handler_ != nullptr) << "inference handler missing";
}

HttpInferenceServer::~HttpInferenceServer() = default;

absl::Status HttpInferenceServer::Start() {
  if (listener_) {
    return absl::FailedPreconditionError("already listening");
  }
  if (options_.io_threads == 0) {
    return absl::InvalidArgumentError("io_threads must be positive");
  }
  std::error_code ec;
  const auto address = asio::ip::make_address(options_.listen_ip, ec);
  if (ec) {
    return absl::InvalidArgumentError(
        absl::StrCat("invalid listen_ip: ", options_.listen_ip));
  }
  auto listener = std::make_unique<Listener>(options_.io_threads, handler_);
  const auto status = listener->Start({address, options_.listen_port});
  if (status.ok()) {
    listener_ = std::move(listener);
  }
  return status;
}

std::uint16_t HttpInferenceServer::port() const {
  return listener_ ? listener_->port() : 0;
}

void HttpInferenceServer::StopAccepting() {
  if (listener_) {
    listener_->Close(false);
  }
}
void HttpInferenceServer::CloseConnections() {
  if (listener_) {
    listener_->Close(true);
  }
}
void HttpInferenceServer::Stop() { listener_.reset(); }

}  // namespace openinfer::serving
