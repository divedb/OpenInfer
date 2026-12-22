#ifndef OPENINFER_SERVING_ROUTER_H_
#define OPENINFER_SERVING_ROUTER_H_

#include "openinfer/serving/http_server.h"

namespace openinfer::serving {

struct RouterOptions {
  std::string prefill_url = "http://127.0.0.1:3001/v1/completions";
  std::string decode_url = "http://127.0.0.1:3002/v1/completions";
  std::string prefill_host = "127.0.0.1";
  std::uint16_t prefill_port = 8998;
};

/// Pairs OpenAI requests and streams the decoder's HTTP response verbatim.
absl::StatusOr<HttpInferenceServer::Handler> MakeRouter(
    const RouterOptions& options);

}  // namespace openinfer::serving
#endif  // OPENINFER_SERVING_ROUTER_H_
