#include "openinfer/serving/model_thread.h"

#include <chrono>
#include <exception>
#include <utility>

#include "absl/strings/str_cat.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/serving/host_transfer.h"

namespace openinfer::serving {

ModelThread::ModelThread() {
  auto wakeup = std::make_shared<scheduler::Wakeup>();
  admission_ = std::make_shared<scheduler::CommandQueue>(256, wakeup);
  control_ = std::make_shared<scheduler::CommandQueue>(256, wakeup);
}

ModelThread::~ModelThread() { (void)Stop(); }

absl::Status ModelThread::Start(const model::ModelBundle& bundle,
                                const config::RuntimeOptions& options,
                                ExecutorFactory factory) {
  if (finished_.valid()) {
    return absl::FailedPreconditionError("model thread already started");
  }
  std::promise<absl::Status> ready;
  auto started = ready.get_future();
  std::promise<absl::Status> done;
  finished_ = done.get_future().share();
  worker_ = std::thread([this, &bundle, &options, factory = std::move(factory),
                         ready = std::move(ready),
                         done = std::move(done)]() mutable {
    bool running = false;
    auto run = [&]() -> absl::Status {
      OPENINFER_ASSIGN_OR_RETURN(auto executor, factory(bundle, options));
      if (!executor || executor->PipelineDepth() == 0 ||
          executor->MaxBatchSize() == 0) {
        return absl::InvalidArgumentError("invalid executor or capacity");
      }
      const scheduler::BatcherOptions settings{
          .kv_admission = options.scheduler.kv_admission,
          .diagnostics = options.scheduler.decode_diagnostics};
      std::optional<scheduler::DisaggConfig> pd;
      if (options.disagg.IsDisaggregated()) {
        auto* fake =
            dynamic_cast<engine::testing::FakeExecutor*>(executor.get());
        if (!fake) {
          return absl::UnimplementedError("no production transfer manager");
        }
        OPENINFER_ASSIGN_OR_RETURN(
            pd, PrepareHostTransfer(*fake, bundle.config(),
                                    options.parallel.tensor_parallel_size,
                                    options.parallel.pipeline_parallel_size,
                                    options.server.model_path, control_));
      }
      scheduler::Batcher batcher(std::move(executor), settings, std::move(pd));
      if (options.disagg.IsDisaggregated()) {
        batcher.WithControlChannel(*control_);
      }
      running = true;
      ready.set_value(absl::OkStatus());
      while (!admission_->IsClosed()) {
        auto status = batcher.Forward(*admission_);
        if (!status.ok()) {
          if (admission_->IsClosed() && absl::IsFailedPrecondition(status)) {
            break;
          }
          return status;
        }
      }
      return absl::OkStatus();
    };
    absl::Status status;
    try {
      status = run();
    } catch (const std::exception& e) {
      status =
          absl::InternalError(absl::StrCat("model thread failed: ", e.what()));
    } catch (...) {
      status = absl::InternalError("unknown model thread failure");
    }
    // Destroy any queued response senders before the IO pool is stopped.
    admission_->Close();
    control_->Close();
    while (admission_->TryRecv()) {
    }
    while (control_->TryRecv()) {
    }
    done.set_value(status);
    if (!running) {
      ready.set_value(status);
    }
  });
  return started.get();
}

absl::Status ModelThread::Status() const {
  if (finished_.valid() && finished_.wait_for(std::chrono::seconds(0)) ==
                               std::future_status::ready) {
    return finished_.get();
  }
  return absl::OkStatus();
}

absl::Status ModelThread::Stop() {
  admission_->Close();
  if (worker_.joinable()) {
    worker_.join();
  }
  return Status();
}

}  // namespace openinfer::serving
