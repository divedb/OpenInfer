#ifndef OPENINFER_SERVING_SERVER_MAIN_H_
#define OPENINFER_SERVING_SERVER_MAIN_H_

#include <memory>

#include "openinfer/serving/cli.h"
#include "openinfer/serving/http_server.h"
#include "openinfer/serving/model_thread.h"

namespace openinfer::serving {

/// Owns the bundle through model teardown and the handler through IO teardown.
class Server {
 public:
  static absl::StatusOr<std::unique_ptr<Server>> Start(
      ServerArgs args, ExecutorFactory factory = {});
  ~Server();
  std::uint16_t port() const { return http_->port(); }
  absl::Status Status() const { return model_.Status(); }
  absl::Status Shutdown(absl::Duration timeout = absl::Seconds(30));

 private:
  Server(ServerArgs args, model::ModelBundle bundle);
  absl::Status Initialize(ExecutorFactory factory);

  ServerArgs args_;
  model::ModelBundle bundle_;
  ModelThread model_;
  std::unique_ptr<InferenceHandler> handler_;
  std::unique_ptr<HttpInferenceServer> http_;
  std::unique_ptr<InferenceHandler> bootstrap_handler_;
  std::unique_ptr<HttpInferenceServer> bootstrap_;
};

}  // namespace openinfer::serving
#endif  // OPENINFER_SERVING_SERVER_MAIN_H_
