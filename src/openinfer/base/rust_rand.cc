#include "openinfer/base/rust_rand.h"

#include <bit>
#include <cmath>
#include <cstdint>

#include "absl/log/check.h"
#include "openinfer/base/chacha_rng.h"

namespace openinfer::base {

float RandomRangeInclusiveF32(ChaCha20Rng& rng, float low, float high) {
  CHECK(std::isfinite(low) && std::isfinite(high))
      << "non-finite range bound: [" << low << ", " << high << "]";
  CHECK_LE(low, high) << "empty range";
  const float scale = high - low;
  CHECK(std::isfinite(scale))
      << "range width overflows: [" << low << ", " << high << "]";

  // 23 random mantissa bits under exponent 0: a value in [1, 2).
  const auto value1_2 =
      std::bit_cast<float>((rng.NextU32() >> 9) | 0x3f80'0000U);
  const float value0_1 = value1_2 - 1.0F;
  // Separate statements: a contracted multiply-add would round once and
  // differ from rand in the last bit.
  const float scaled = value0_1 * scale;
  return scaled + low;
}

}  // namespace openinfer::base
