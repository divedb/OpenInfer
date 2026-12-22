#ifndef OPENINFER_SERVING_MODEL_THREAD_H_
#define OPENINFER_SERVING_MODEL_THREAD_H_

#include <functional>
#include <future>
#include <memory>
#include <thread>

#include "openinfer/config/runtime_options.h"
#include "openinfer/model/model_bundle.h"
#include "openinfer/scheduler/batcher.h"

namespace openinfer::serving {

using ExecutorFactory =
    std::function<absl::StatusOr<std::unique_ptr<engine::ModelExecutor>>(
        const model::ModelBundle&, const config::RuntimeOptions&)>;

/// Constructs, drives and destroys the executor on its owner thread.
class ModelThread {
 public:
  ModelThread();
  ~ModelThread();
  absl::Status Start(const model::ModelBundle& bundle,
                     const config::RuntimeOptions& options,
                     ExecutorFactory factory);
  absl::Status Status() const;
  absl::Status Stop();
  const std::shared_ptr<scheduler::CommandQueue>& admission() const {
    return admission_;
  }
  const std::shared_ptr<scheduler::CommandQueue>& control() const {
    return control_;
  }

 private:
  std::shared_ptr<scheduler::CommandQueue> admission_;
  std::shared_ptr<scheduler::CommandQueue> control_;
  std::thread worker_;
  std::shared_future<absl::Status> finished_;
};

}  // namespace openinfer::serving
#endif  // OPENINFER_SERVING_MODEL_THREAD_H_
