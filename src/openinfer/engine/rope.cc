#include "openinfer/engine/rope.h"

#include <cmath>
#include <cstdint>
#include <numbers>
#include <variant>

namespace openinfer::engine {
namespace {

// The reference computes in f32 with f32 pi; the operation order of every
// expression is preserved. This translation unit is compiled with
// floating-point contraction off, so no fused multiply-add can change a
// result.
constexpr float kPi = std::numbers::pi_v<float>;

enum class RotationSpeed : std::uint8_t { kLow, kMedium, kHigh };

RotationSpeed RotationSpeedFor(float wave_len, float short_wave_len,
                               float long_wave_len) {
  if (wave_len < short_wave_len) {
    return RotationSpeed::kHigh;
  }
  if (wave_len > long_wave_len) {
    return RotationSpeed::kLow;
  }
  return RotationSpeed::kMedium;
}

bool Llama3ScalingActive(const config::RopeScalingLlama3& scaling,
                         const config::ModelConfig& cfg) {
  return scaling.original_max_position_embeddings < cfg.max_position_embeddings;
}

bool YarnScalingActive(const config::RopeScalingYarn& scaling,
                       const config::ModelConfig& cfg) {
  return scaling.original_max_position_embeddings < cfg.max_position_embeddings;
}

float Smooth(float freq, float wave_len, float smooth_zone_size,
             const config::RopeScalingLlama3& cfg) {
  const float smooth_zone_dist =
      static_cast<float>(cfg.original_max_position_embeddings) / wave_len -
      cfg.low_freq_factor;

  const float ratio = smooth_zone_dist / smooth_zone_size;

  return (1.0F - ratio) * freq / cfg.factor + ratio * freq;
}

void ScaleFreqs(std::vector<float>& freqs,
                const config::RopeScalingLlama3& cfg) {
  const float short_wave_len =
      static_cast<float>(cfg.original_max_position_embeddings) /
      cfg.high_freq_factor;
  const float long_wave_len =
      static_cast<float>(cfg.original_max_position_embeddings) /
      cfg.low_freq_factor;
  const float smooth_zone_size = cfg.high_freq_factor - cfg.low_freq_factor;

  for (float& freq : freqs) {
    const float wave_len = 2.0F * kPi / freq;
    const RotationSpeed speed =
        RotationSpeedFor(wave_len, short_wave_len, long_wave_len);

    switch (speed) {
      case RotationSpeed::kLow:
        freq = freq / cfg.factor;
        break;
      case RotationSpeed::kMedium:
        if (smooth_zone_size > 0.0F) {
          freq = Smooth(freq, wave_len, smooth_zone_size, cfg);
        }
        break;
      case RotationSpeed::kHigh:
        break;
    }
  }
}

float YarnFindCorrectionDim(float num_rotations, std::size_t dim, float base,
                            std::size_t max_position_embeddings) {
  return (static_cast<float>(dim) *
          std::log(static_cast<float>(max_position_embeddings) /
                   (num_rotations * 2.0F * kPi))) /
         (2.0F * std::log(base));
}

std::pair<float, float> YarnFindCorrectionRange(
    float beta_fast, float beta_slow, std::size_t dim, float base,
    std::size_t max_position_embeddings) {
  const float low =
      YarnFindCorrectionDim(beta_fast, dim, base, max_position_embeddings);
  const float high =
      YarnFindCorrectionDim(beta_slow, dim, base, max_position_embeddings);
  return {std::max(std::floor(low), 0.0F),
          std::min(std::ceil(high), static_cast<float>(dim - 1))};
}

float YarnLinearRampMask(float min, float max, std::size_t idx) {
  const float adjusted = std::abs(max - min) < 1e-6F ? min + 0.001F : max;
  const float linear = (static_cast<float>(idx) - min) / (adjusted - min);
  return std::clamp(linear, 0.0F, 1.0F);
}

float YarnGetMscale(float scale, float mscale) {
  if (scale <= 1.0F) {
    return 1.0F;
  }
  return 0.1F * mscale * std::log(scale) + 1.0F;
}

float YarnGetConcentrationFactor(const config::RopeScalingYarn& cfg) {
  const float mscale = YarnGetMscale(cfg.factor, cfg.mscale_all_dim);
  return mscale * mscale;
}

void ScaleFreqsYarn(std::vector<float>& freqs, std::size_t head_dim,
                    float rope_theta, const config::RopeScalingYarn& cfg) {
  const auto [low, high] =
      YarnFindCorrectionRange(cfg.beta_fast, cfg.beta_slow, head_dim,
                              rope_theta, cfg.original_max_position_embeddings);

  for (std::size_t i = 0; i < freqs.size(); ++i) {
    const float inv_freq_extrapolation = freqs[i];
    const float inv_freq_interpolation = freqs[i] / cfg.factor;
    const float ramp = YarnLinearRampMask(low, high, i);
    const float inv_freq_mask = 1.0F - ramp;

    freqs[i] = inv_freq_interpolation * (1.0F - inv_freq_mask) +
               inv_freq_extrapolation * inv_freq_mask;
  }
}

}  // namespace

std::vector<float> ComputeRopeFactors(const config::ModelConfig& cfg) {
  const std::size_t rotary_dim = cfg.RotaryDim();

  std::vector<float> freqs;
  freqs.reserve(rotary_dim / 2);
  for (std::size_t head = 0; head < rotary_dim; head += 2) {
    freqs.push_back(
        1.0F / std::pow(cfg.rope_theta, static_cast<float>(head) /
                                            static_cast<float>(rotary_dim)));
  }

  if (!cfg.rope_scaling) {
    return freqs;
  }
  if (const auto* llama3 =
          std::get_if<config::RopeScalingLlama3>(&*cfg.rope_scaling);
      llama3 != nullptr && Llama3ScalingActive(*llama3, cfg)) {
    ScaleFreqs(freqs, *llama3);
    return freqs;
  }
  if (const auto* yarn =
          std::get_if<config::RopeScalingYarn>(&*cfg.rope_scaling);
      yarn != nullptr && YarnScalingActive(*yarn, cfg)) {
    ScaleFreqsYarn(freqs, rotary_dim, cfg.rope_theta, *yarn);
  }
  return freqs;
}

float RopeConcentrationFactor(const config::ModelConfig& cfg) {
  if (!cfg.rope_scaling) {
    return 1.0F;
  }
  const auto* yarn = std::get_if<config::RopeScalingYarn>(&*cfg.rope_scaling);
  if (yarn == nullptr || !YarnScalingActive(*yarn, cfg)) {
    return 1.0F;
  }
  return YarnGetConcentrationFactor(*yarn);
}

}  // namespace openinfer::engine
