#include <csignal>
#include <iostream>

#include "CLI/CLI.hpp"
#include "openinfer/serving/router.h"

// Include the serving Asio configuration before signal support.
#include <asio/signal_set.hpp>

int main(int argc, char** argv) try {
  using openinfer::serving::HttpInferenceServer;
  using openinfer::serving::RouterOptions;
  CLI::App cli("Pair prefill and decode requests");
  RouterOptions options;
  HttpInferenceServer::Options listener;
  cli.add_option("--listen-ip", listener.listen_ip);
  cli.add_option("--listen-port", listener.listen_port);
  cli.add_option("--prefill-url", options.prefill_url);
  cli.add_option("--decode-url", options.decode_url);
  cli.add_option("--prefill-host", options.prefill_host);
  cli.add_option("--prefill-port", options.prefill_port);
  CLI11_PARSE(cli, argc, argv);
  auto handler = MakeRouter(options);
  if (!handler.ok()) {
    std::cerr << handler.status() << '\n';
    return 1;
  }
  asio::io_context io;
  asio::signal_set signals(io, SIGTERM, SIGINT);
  HttpInferenceServer server(listener, std::move(*handler));
  auto started = server.Start();
  if (!started.ok()) {
    std::cerr << started << '\n';
    return 1;
  }
  std::cout << "Listening on " << listener.listen_ip << ":" << server.port()
            << '\n'
            << std::flush;
  signals.async_wait([&](auto, int) { server.StopAccepting(); });
  io.run();
  server.Stop();
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
} catch (...) {
  std::cerr << "unknown router failure\n";
  return 1;
}
