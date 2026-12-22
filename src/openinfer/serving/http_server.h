#ifndef OPENINFER_SERVING_HTTP_SERVER_H_
#define OPENINFER_SERVING_HTTP_SERVER_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "absl/status/status.h"
#include "openinfer/serving/inference_handler.h"

namespace openinfer::serving {

/// \brief The HTTP server of one inference endpoint, the port of the
/// reference's `InfireHttpServer` (main.rs).
///
/// Every HTTP method and path reaches the same handler.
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
  using Handler = std::function<async_simple::coro::Lazy<void>(
      cinatra::coro_http_request&, cinatra::coro_http_response&)>;
  HttpInferenceServer(Options options, Handler handler);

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

  /// Stops new connections while active handlers continue to run.
  void StopAccepting();
  void CloseConnections();

 private:
  Options options_;
  Handler handler_;
  class Listener;
  std::unique_ptr<Listener> listener_;
};

}  // namespace openinfer::serving

#endif  // OPENINFER_SERVING_HTTP_SERVER_H_
