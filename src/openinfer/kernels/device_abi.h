#ifndef OPENINFER_KERNELS_DEVICE_ABI_H_
#define OPENINFER_KERNELS_DEVICE_ABI_H_

#include <cstddef>
#include <cstdint>

#include "openinfer/base/logging.h"

namespace openinfer::kernels {

/// \brief The per-task prompt parameters the scheduler writes and the
/// device-side kernels read.
///
/// The layout is the frozen host/device ABI: field order, types and the
/// `alignas(4)` match the kernel source exactly, and the static asserts
/// below pin the size, alignment and offsets so any drift fails the
/// build. Zero bits are a valid value (a task with no prompt).
struct alignas(4) PromptParams {
  /// \brief New token to process, if `new_prompt` is set.
  std::uint32_t token;
  /// \brief New position to process, if `new_prompt` is set.
  std::uint32_t position;
  /// \brief New cache page to assign to this task, `-1` if none.
  std::int32_t page;

  /// \brief Top-p sampling cutoff.
  float top_p;
  /// \brief Sampling temperature.
  float temperature;
  /// \brief Top-k sampling cutoff.
  std::uint32_t top_k;

  /// \brief Presence penalty.
  float presence_penalty;
  /// \brief Repetition penalty.
  float repetition_penalty;
  /// \brief Frequency penalty.
  float frequency_penalty;

  /// \brief The per-task random seed draw.
  float rand;

  /// \brief When this is not a new prompt (but a continue prompt), the
  /// batch slot to continue from.
  std::uint16_t slot;
  /// \brief The cache slot to use.
  std::uint16_t cache_slot;
  /// \brief Whether `token`/`position` start a new prompt.
  bool new_prompt;
  /// \brief Whether sampling skips this task.
  bool skip_sampling;
  /// \brief Whether the penalties apply to this task.
  bool use_penalties;
  /// \brief Whether the continue row already carries complete host-owned
  /// state and must not consult or increment a predecessor entry.
  bool explicit_host_continuation;
};

static_assert(sizeof(PromptParams) == 48, "PromptParams ABI size");
static_assert(alignof(PromptParams) == 4, "PromptParams ABI alignment");
static_assert(offsetof(PromptParams, token) == 0);
static_assert(offsetof(PromptParams, position) == 4);
static_assert(offsetof(PromptParams, page) == 8);
static_assert(offsetof(PromptParams, top_p) == 12);
static_assert(offsetof(PromptParams, temperature) == 16);
static_assert(offsetof(PromptParams, top_k) == 20);
static_assert(offsetof(PromptParams, presence_penalty) == 24);
static_assert(offsetof(PromptParams, repetition_penalty) == 28);
static_assert(offsetof(PromptParams, frequency_penalty) == 32);
static_assert(offsetof(PromptParams, rand) == 36);
static_assert(offsetof(PromptParams, slot) == 40);
static_assert(offsetof(PromptParams, cache_slot) == 42);
static_assert(offsetof(PromptParams, new_prompt) == 44);
static_assert(offsetof(PromptParams, skip_sampling) == 45);
static_assert(offsetof(PromptParams, use_penalties) == 46);
static_assert(offsetof(PromptParams, explicit_host_continuation) == 47);

/// \brief One task's slice of a prefill batch.
///
/// The layout is the frozen host/device ABI, as with `PromptParams`.
struct alignas(4) PrefillInstruction {
  /// \brief The batch slot (the cache slot in the kernel source's
  /// spelling; the runtime names it `slot`).
  std::uint16_t slot;
  /// \brief The encoded token count: `len` field holds `count - 1`, see
  /// `EncodeLen`.
  std::uint16_t len;
  /// \brief Position of the first token of this slice.
  std::uint32_t position;
  /// \brief Position of this slice within the batch.
  std::uint32_t batch_position;
};

static_assert(sizeof(PrefillInstruction) == 12, "PrefillInstruction ABI size");
static_assert(alignof(PrefillInstruction) == 4,
              "PrefillInstruction ABI alignment");
static_assert(offsetof(PrefillInstruction, slot) == 0);
static_assert(offsetof(PrefillInstruction, len) == 2);
static_assert(offsetof(PrefillInstruction, position) == 4);
static_assert(offsetof(PrefillInstruction, batch_position) == 8);

/// \brief The inclusive maximum token count of one prefill slice,
/// `u16::MAX + 1`.
inline constexpr std::size_t kPrefillMaxLen = 65536;

/// \brief Encodes a token count into the `len` field's storage.
///
/// \param len The count, in `[1, kPrefillMaxLen]`.
///
/// \return `len - 1` as the field value.
[[nodiscard]] constexpr std::uint16_t EncodePrefillLen(std::size_t len) {
  CHECK_GE(len, 1) << "prefill length must be at least one token";
  CHECK_LE(len, kPrefillMaxLen) << "prefill length exceeds the field";
  return static_cast<std::uint16_t>(len - 1);
}

/// \brief Decodes a `PrefillInstruction`'s token count.
///
/// \param instruction The instruction holding the encoded count.
///
/// \return The count in `[1, kPrefillMaxLen]`.
[[nodiscard]] constexpr std::size_t DecodePrefillLen(
    const PrefillInstruction& instruction) {
  return static_cast<std::size_t>(instruction.len) + 1;
}

}  // namespace openinfer::kernels

#endif  // OPENINFER_KERNELS_DEVICE_ABI_H_
