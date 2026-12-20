#ifndef OPENINFER_MODEL_QWEN_WEIGHTS_H_
#define OPENINFER_MODEL_QWEN_WEIGHTS_H_

#include <cstddef>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/config/model_config.h"
#include "openinfer/model/dtype.h"
#include "openinfer/model/model_bundle.h"

namespace openinfer::model {

/// \brief One weight the Qwen text model reads.
struct ExpectedTensor {
  std::string name;
  std::vector<std::size_t> shape;
  /// File dtypes accepted for it: the model dtype, plus float32 for the
  /// DeltaNet decay and gate-norm parameters some checkpoints keep in full
  /// precision.
  std::vector<SafetensorsDtype> dtypes;
};

/// \brief Lists the tensors a Qwen text model needs, in layer order.
///
/// Derived from the parsed config alone: embeddings, final norm and LM head
/// (absent when embeddings are tied), then per layer the norms, the full or
/// linear attention projections, and the dense FFN, per-expert MoE weights
/// (Qwen3 MoE) or fused expert stacks with a gated shared expert (Qwen 3.5).
/// Vision and multi-token-prediction weights are not listed; a bundle may
/// carry them.
///
/// \param config A parsed Qwen config.
/// \return The manifest, or `FailedPrecondition` for a non-Qwen config or a
///         model dtype without a file counterpart.
absl::StatusOr<std::vector<ExpectedTensor>> QwenTextWeights(
    const config::ModelConfig& config);

/// \brief Checks a bundle against `QwenTextWeights`.
///
/// \param bundle An opened Qwen bundle.
/// \return OK; `NotFound` naming the first missing tensor (a missing expert
///         or an untied LM head included); `InvalidArgument` for the first
///         wrong shape or dtype, or for an `lm_head.weight` in a bundle whose
///         config ties embeddings.
absl::Status CheckQwenWeights(const ModelBundle& bundle);

}  // namespace openinfer::model

#endif  // OPENINFER_MODEL_QWEN_WEIGHTS_H_
