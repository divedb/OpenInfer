#include "openinfer/kernels/device_abi.h"

#include <gtest/gtest.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <span>
#include <sstream>
#include <string>

#include "openinfer/cuda/device.h"
#include "openinfer/cuda/kernel_call.h"
#include "openinfer/cuda/memory.h"
#include "openinfer/cuda/module.h"
#include "openinfer/cuda/stream.h"
#include "unit/cuda/test_support.h"

namespace openinfer::kernels {
namespace {

// Compile the two declarations from the pinned reference. A hand-written
// mirror would let host and test agree even after the real kernel ABI changed.
constexpr char kTypes[] = R"CUDA(
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef float f32;

)CUDA";

constexpr char kProbe[] = R"CUDA(
#define OFFSET(ptr, field) ((const u8*)&(ptr)->field - (const u8*)(ptr))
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
  out[22] = OFFSET(params, token);
  out[23] = OFFSET(params, position);
  out[24] = OFFSET(params, page);
  out[25] = OFFSET(params, top_p);
  out[26] = OFFSET(params, temperature);
  out[27] = OFFSET(params, top_k);
  out[28] = OFFSET(params, presence_penalty);
  out[29] = OFFSET(params, repetition_penalty);
  out[30] = OFFSET(params, frequency_penalty);
  out[31] = OFFSET(params, rand);
  out[32] = OFFSET(params, slot);
  out[33] = OFFSET(params, cache_slot);
  out[34] = OFFSET(params, new_prompt);
  out[35] = OFFSET(params, skip_sampling);
  out[36] = OFFSET(params, use_penalties);
  out[37] = OFFSET(params, explicit_host_continuation);
  out[38] = OFFSET(prefill, cache_slot);
  out[39] = OFFSET(prefill, len);
  out[40] = OFFSET(prefill, position);
  out[41] = OFFSET(prefill, batch_pos);
  out[42] = alignof(PromptParams);
  out[43] = alignof(PrefillInstruction);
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

  std::ifstream file(OPENINFER_INFERENCE_CU);
  ASSERT_TRUE(file) << OPENINFER_INFERENCE_CU;
  std::ostringstream contents;
  contents << file.rdbuf();
  const std::string source = contents.str();
  std::string probe = kTypes;
  for (const char* declaration : {"struct alignas(4) PromptParams {",
                                  "struct alignas(4) PrefillInstruction {"}) {
    const auto start = source.find(declaration);
    ASSERT_NE(start, std::string::npos) << declaration;
    const auto end = source.find("};", start);
    ASSERT_NE(end, std::string::npos) << declaration;
    probe.append(source, start, end + 2 - start);
    probe += '\n';
  }
  probe += kProbe;
  const auto program =
      cuda::CompileProgram(probe, {}, cuda::testing::DeviceNvrtcArch(), {})
          .value();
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
  auto out = stream.Calloc<std::uint32_t>(44).value();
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
  EXPECT_EQ(result.data()[22], offsetof(PromptParams, token));
  EXPECT_EQ(result.data()[23], offsetof(PromptParams, position));
  EXPECT_EQ(result.data()[24], offsetof(PromptParams, page));
  EXPECT_EQ(result.data()[25], offsetof(PromptParams, top_p));
  EXPECT_EQ(result.data()[26], offsetof(PromptParams, temperature));
  EXPECT_EQ(result.data()[27], offsetof(PromptParams, top_k));
  EXPECT_EQ(result.data()[28], offsetof(PromptParams, presence_penalty));
  EXPECT_EQ(result.data()[29], offsetof(PromptParams, repetition_penalty));
  EXPECT_EQ(result.data()[30], offsetof(PromptParams, frequency_penalty));
  EXPECT_EQ(result.data()[31], offsetof(PromptParams, rand));
  EXPECT_EQ(result.data()[32], offsetof(PromptParams, slot));
  EXPECT_EQ(result.data()[33], offsetof(PromptParams, cache_slot));
  EXPECT_EQ(result.data()[34], offsetof(PromptParams, new_prompt));
  EXPECT_EQ(result.data()[35], offsetof(PromptParams, skip_sampling));
  EXPECT_EQ(result.data()[36], offsetof(PromptParams, use_penalties));
  EXPECT_EQ(result.data()[37],
            offsetof(PromptParams, explicit_host_continuation));
  EXPECT_EQ(result.data()[38], offsetof(PrefillInstruction, slot));
  EXPECT_EQ(result.data()[39], offsetof(PrefillInstruction, len));
  EXPECT_EQ(result.data()[40], offsetof(PrefillInstruction, position));
  EXPECT_EQ(result.data()[41], offsetof(PrefillInstruction, batch_position));
  EXPECT_EQ(result.data()[42], alignof(PromptParams));
  EXPECT_EQ(result.data()[43], alignof(PrefillInstruction));
}

}  // namespace
}  // namespace openinfer::kernels
