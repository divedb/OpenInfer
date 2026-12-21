#include "openinfer/kernels/device_abi.h"

#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <span>
#include <vector>

#include "openinfer/cuda/device.h"
#include "openinfer/cuda/kernel_call.h"
#include "openinfer/cuda/memory.h"
#include "openinfer/cuda/module.h"
#include "openinfer/cuda/stream.h"
#include "unit/cuda/test_support.h"

namespace openinfer::kernels {
namespace {

// The kernel source mirrors the struct definitions the kernel tree
// compiles: same field order, types and alignment. The probe reads every
// field and writes it to a separate output slot, so the round trip pins
// the host layout against the device one field by field.
constexpr char kProbe[] = R"CUDA(
// NVRTC compiles without the standard headers: spell the fixed-width
// types through the built-in ones, as the kernel tree does.
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef float f32;

struct alignas(4) PromptParams {
  u32 token;
  u32 position;
  i32 page;
  f32 top_p;
  f32 temperature;
  u32 top_k;
  f32 presence_penalty;
  f32 repetition_penalty;
  f32 frequency_penalty;
  f32 rand;
  u16 slot;
  u16 cache_slot;
  u8 new_prompt;
  u8 skip_sampling;
  u8 use_penalties;
  u8 explicit_host_continuation;
};

struct alignas(4) PrefillInstruction {
  u16 cache_slot;
  u16 len;
  u32 position;
  u32 batch_pos;
};

extern "C" __global__ void abi_probe(const PromptParams* params,
                                      const PrefillInstruction* prefill,
                                      u32* out) {
  out[0] = params->token;
  out[1] = params->position;
  out[2] = (u32)params->page;
  out[3] = __float_as_uint(params->top_p);
  out[4] = __float_as_uint(params->temperature);
  out[5] = params->top_k;
  out[6] = __float_as_uint(params->presence_penalty);
  out[7] = __float_as_uint(params->repetition_penalty);
  out[8] = __float_as_uint(params->frequency_penalty);
  out[9] = __float_as_uint(params->rand);
  out[10] = (u32)params->slot;
  out[11] = (u32)params->cache_slot;
  out[12] = (u32)params->new_prompt;
  out[13] = (u32)params->skip_sampling;
  out[14] = (u32)params->use_penalties;
  out[15] = (u32)params->explicit_host_continuation;
  out[16] = (u32)prefill->cache_slot;
  out[17] = (u32)prefill->len;
  out[18] = prefill->position;
  out[19] = prefill->batch_pos;
  out[20] = sizeof(PromptParams);
  out[21] = sizeof(PrefillInstruction);
}
)CUDA";

TEST(DeviceAbiTest, PrefillLenRoundTrips) {
  EXPECT_EQ(kPrefillMaxLen, 65536);
  EXPECT_EQ(EncodePrefillLen(1), 0);
  EXPECT_EQ(EncodePrefillLen(65536), 65535);

  PrefillInstruction instruction;
  instruction.slot = 3;
  instruction.len = EncodePrefillLen(512);
  EXPECT_EQ(DecodePrefillLen(instruction), 512);
}

TEST(DeviceAbiTest, ProbeKernelAgreesWithTheHostLayout) {
  OPENINFER_REQUIRE_GPU();

  PromptParams params;
  params.token = 17;
  params.position = 9001;
  params.page = -2;
  params.top_p = 0.9F;
  params.temperature = 0.6F;
  params.top_k = 40;
  params.presence_penalty = 0.1F;
  params.repetition_penalty = 1.2F;
  params.frequency_penalty = 0.3F;
  params.rand = 0.75F;
  params.slot = 9;
  params.cache_slot = 4;
  params.new_prompt = true;
  params.skip_sampling = false;
  params.use_penalties = true;
  params.explicit_host_continuation = false;

  PrefillInstruction instruction;
  instruction.slot = 6;
  instruction.len = 511;
  instruction.position = 4242;
  instruction.batch_position = 77;

  const auto device = cuda::Device::Get(0).value();
  const auto stream = device.NewStream().value();

  const auto program =
      cuda::CompileProgram(kProbe, {}, cuda::NvrtcArch::kSm80, {}).value();
  const auto module = device.LoadProgram(program).value();

  auto params_box = stream
                        .AllocFromSlice<kernels::PromptParams>(
                            std::span<const kernels::PromptParams>(&params, 1))
                        .value();
  auto prefill_box =
      stream
          .AllocFromSlice<kernels::PrefillInstruction>(
              std::span<const kernels::PrefillInstruction>(&instruction, 1))
          .value();
  auto out = stream.Calloc<std::uint32_t>(22).value();
  ASSERT_TRUE(stream.Sync().ok());

  ASSERT_TRUE(cuda::Gpu(module, "abi_probe", params_box, prefill_box, out)
                  .BlockX(1)
                  .CallIn(stream)
                  .ok());
  ASSERT_TRUE(stream.Sync().ok());

  const auto result = out.ToPageLocked(stream).value();
  EXPECT_EQ(result.data()[0], params.token);
  EXPECT_EQ(result.data()[1], params.position);
  EXPECT_EQ(static_cast<std::int32_t>(result.data()[2]), params.page);
  EXPECT_EQ(result.data()[3], std::bit_cast<std::uint32_t>(params.top_p));
  EXPECT_EQ(result.data()[4], std::bit_cast<std::uint32_t>(params.temperature));
  EXPECT_EQ(result.data()[5], params.top_k);
  EXPECT_EQ(result.data()[6],
            std::bit_cast<std::uint32_t>(params.presence_penalty));
  EXPECT_EQ(result.data()[7],
            std::bit_cast<std::uint32_t>(params.repetition_penalty));
  EXPECT_EQ(result.data()[8],
            std::bit_cast<std::uint32_t>(params.frequency_penalty));
  EXPECT_EQ(result.data()[9], std::bit_cast<std::uint32_t>(params.rand));
  EXPECT_EQ(result.data()[10], params.slot);
  EXPECT_EQ(result.data()[11], params.cache_slot);
  EXPECT_EQ(result.data()[12], 1);
  EXPECT_EQ(result.data()[13], 0);
  EXPECT_EQ(result.data()[14], 1);
  EXPECT_EQ(result.data()[15], 0);
  EXPECT_EQ(result.data()[16], instruction.slot);
  EXPECT_EQ(result.data()[17], instruction.len);
  EXPECT_EQ(result.data()[18], instruction.position);
  EXPECT_EQ(result.data()[19], instruction.batch_position);
  EXPECT_EQ(result.data()[20], sizeof(PromptParams));
  EXPECT_EQ(result.data()[21], sizeof(PrefillInstruction));
}

}  // namespace
}  // namespace openinfer::kernels
