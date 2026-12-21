#ifndef OPENINFER_ENGINE_ROPE_H_
#define OPENINFER_ENGINE_ROPE_H_

#include <cstddef>
#include <vector>

#include "openinfer/config/model_config.h"

namespace openinfer::engine {

/// \brief Computes the inverse rotary frequencies of a model.
///
/// One `f32` per rotary dimension pair, `RotaryDim() / 2` values:
/// `powf(rope_theta, -2i / rotary_dim)` for pair `i`. Llama 3 band or
/// YaRN scaling is applied only when `rope_scaling` is present and its
/// `original_max_position_embeddings` is below the model's.
///
/// The operation order mirrors the reference exactly, in `f32` throughout
/// (the translation unit is compiled without floating-point contraction),
/// so the bits match the reference on the same libm.
///
/// \param cfg The model config.
/// \return    The inverse frequencies.
[[nodiscard]] std::vector<float> ComputeRopeFactors(
    const config::ModelConfig& cfg);

/// \brief Returns the YaRN all-dimension attention-score multiplier.
///
/// Folded into the softmax scale; scaling both query and key contributes
/// the squared `mscale_all_dim` gain, independently of the rotary
/// amplitude ratio. Returns 1.0 for models without active YaRN scaling.
///
/// \param cfg The model config.
/// \return    The concentration factor.
[[nodiscard]] float RopeConcentrationFactor(const config::ModelConfig& cfg);

}  // namespace openinfer::engine

#endif  // OPENINFER_ENGINE_ROPE_H_
