// Sampling on top of ChaCha20Rng with the algorithms of the Rust `rand` 0.9
// crate, so seeded requests draw the reference's values.

#ifndef OPENINFER_BASE_RUST_RAND_H_
#define OPENINFER_BASE_RUST_RAND_H_

#include "openinfer/base/chacha_rng.h"

namespace openinfer::base {

/// \brief Draws a float in `[low, high]` like `rand` 0.9.1's
/// `rng.random_range(low..=high)` for `f32`.
///
/// Consumes exactly one word `w`: the result is
/// `(bit_cast<float>((w >> 9) | 0x3f800000) - 1) * (high - low) + low`,
/// rounded after each operation (no fused multiply-add). For the sampler's
/// `[0, 1]` that is `[0, 1 - 2^-23]` in steps of 2^-23; `high` itself is
/// never returned unless `low == high`.
///
/// `low` and `high` must be finite with `low <= high` and a finite
/// `high - low`; anything else fails a `CHECK`, where `rand` panics.
///
/// \param rng  The generator to draw from.
/// \param low  The lower bound.
/// \param high The upper bound.
/// \return     The drawn value.
float RandomRangeInclusiveF32(ChaCha20Rng& rng, float low, float high);

}  // namespace openinfer::base

#endif  // OPENINFER_BASE_RUST_RAND_H_
