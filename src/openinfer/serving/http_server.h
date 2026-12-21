#ifndef OPENINFER_SERVING_HTTP_SERVER_H_
#define OPENINFER_SERVING_HTTP_SERVER_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/serving/inference_handler.h"
#include "ylt/coro_http/coro_http_server.hpp"

namespace openinfer::serving {

/// \brief The HTTP server of one inference endpoint, the port of the
/// reference's `InfireHttpServer` (main.rs).
///
/// One yalantinglibs `coro_http_server` with `io_threads` IO threads; the
/// route-all rule registers the same handler coroutine for every standard
/// method and path, so the service answers exactly as the reference's
/// hyper `Service` does (FR-S1, R-15): the response depends on the body,
/// not the route. Two pinned-library deviations: methods outside the
/// library's enum cannot be routed and answer 404, and `listen_ip` is
/// validated and logged but the listener binds every interface (the
/// library's `listen()` hard-codes the IPv4 any address).
class HttpInferenceServer {
 public:
  /// \brief The listener configuration.
  struct Options {
    /// The bind address.
    std::string listen_ip = "127.0.0.1";
    /// The port; 0 picks a free one (`port()` reports it).
    std::uint16_t listen_port = 3000;
    /// IO threads for connections, the reference's 8 tokio workers.
    std::size_t io_threads = 8;
  };

  /// \brief Creates the server around one handler.
  ///
  /// \param options  The listener configuration.
  /// \param handler  The inference handler every request goes through;
  ///                 must outlive `Stop`.
  HttpInferenceServer(Options options, InferenceHandler* handler);

  HttpInferenceServer(const HttpInferenceServer&) = delete;
  HttpInferenceServer& operator=(const HttpInferenceServer&) = delete;
  HttpInferenceServer(HttpInferenceServer&&) = delete;
  HttpInferenceServer& operator=(HttpInferenceServer&&) = delete;
  ~HttpInferenceServer();

  /// \brief Binds and starts listening.
  ///
  /// \return OK, or `UnavailableError` when the address cannot be bound.
  absl::Status Start();

  /// \brief The bound port (valid after `Start`).
  [[nodiscard]] std::uint16_t port() const;

  /// \brief Stops accepting and closes the connections.
  ///
  /// In-flight handler coroutines are interrupted: call it only after
  /// they drained (`InferenceHandler::WaitUntilIdle`).
  void Stop();

 private:
  Options options_;
  InferenceHandler* handler_;
  std::unique_ptr<cinatra::coro_http_server> server_;
};

}  // namespace openinfer::serving

#endif  // OPENINFER_SERVING_HTTP_SERVER_H_
