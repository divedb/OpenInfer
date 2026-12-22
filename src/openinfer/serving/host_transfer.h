#ifndef OPENINFER_SERVING_HOST_TRANSFER_H_
#define OPENINFER_SERVING_HOST_TRANSFER_H_

#include "openinfer/engine/testing/fake_executor.h"
#include "openinfer/scheduler/batcher.h"

namespace openinfer::serving {

/// The fake transport shares a single-use host staging buffer between
/// processes on the same Linux host. Only the decoder writes its own cache.
absl::StatusOr<scheduler::DisaggConfig> PrepareHostTransfer(
    engine::testing::FakeExecutor& executor, const config::ModelConfig& config,
    std::size_t tp, std::size_t pp, const std::string& checkpoint,
    std::shared_ptr<scheduler::CommandQueue> control);

}  // namespace openinfer::serving
#endif  // OPENINFER_SERVING_HOST_TRANSFER_H_
