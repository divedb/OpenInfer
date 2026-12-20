#ifndef OPENINFER_MODEL_WEIGHT_MANIFEST_H_
#define OPENINFER_MODEL_WEIGHT_MANIFEST_H_

#include <cstddef>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/config/model_config.h"
#include "openinfer/model/dtype.h"

namespace openinfer::model {

class ModelBundle;

/// \brief Name, dimensions and permitted file types of a required weight.
struct WeightSpec {
  std::string name;
  std::vector<std::size_t> shape;
  std::vector<SafetensorsDtype> allowed_dtypes;

  /// \brief Checks whether the weight can be read with this file dtype.
  ///
  /// \param dtype The dtype recorded in the safetensors header.
  /// \return      True if the dtype is allowed.
  [[nodiscard]] bool Accepts(SafetensorsDtype dtype) const;
};

/// \brief Weight requirements for a model. Unlisted tensors are allowed.
struct WeightManifest {
  std::vector<WeightSpec> required;
  std::vector<std::string> forbidden;

  /// \brief Checks forbidden names first, then required weights in order.
  ///
  /// \param bundle An opened model bundle.
  /// \return       OK, `NotFound` for a missing weight, or `InvalidArgument`
  ///               for a forbidden weight, wrong shape or wrong dtype.
  [[nodiscard]] absl::Status Validate(const ModelBundle& bundle) const;
};

/// \brief Derives text model weights in layer order from a parsed config.
///
/// Currently supports Qwen models. Vision and multi-token prediction weights
/// may be present in the checkpoint and are ignored.
///
/// \param config The parsed model configuration.
/// \return       The manifest, or `FailedPrecondition` for an unsupported
///               model type, missing model dimensions or unsupported dtype.
[[nodiscard]] absl::StatusOr<WeightManifest> BuildWeightManifest(
    const config::ModelConfig& config);

}  // namespace openinfer::model

#endif  // OPENINFER_MODEL_WEIGHT_MANIFEST_H_
