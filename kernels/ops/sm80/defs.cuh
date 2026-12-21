// Common definitions for the SM80 kernel family: fixed-width type
// aliases, the frozen host/device ABI structs and the block reduction
// helpers. The definitions are the reference's (kernels/ops/inference.cu
// and kernels/ops/reduce.cuh); the family file carries the attribution.
#ifndef SM80_DEFS_CUH_
#define SM80_DEFS_CUH_

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuComplex.h>
#include <cuda_bf16.h>

typedef nv_bfloat16 bf16;
typedef float f32;

typedef nv_bfloat162 bf16x2;
typedef float2 f32x2;

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

typedef signed char i8;
typedef int i32;

typedef u32 usize;

#include "reduce.cuh"

struct alignas(4) PromptParams {
  // New token to process, if new_prompt == 1
  u32 token;
  // New position to process, if new_prompt == 1
  u32 position;
  // New cache page to assign to this task
  i32 page;
  // Sampling params
  f32 top_p;
  f32 temperature;
  u32 top_k;
  f32 presence_penalty;
  f32 repetition_penalty;
  f32 frequency_penalty;
  f32 rand;
  // If this is not a new prompt (but a continue prompt), continue the
  // prompt from the batch slot with this value
  u16 slot;
  // The cache slot to use
  u16 cache_slot;
  u8 new_prompt;
  u8 skip_sampling;
  u8 use_penalties;
  // Complete host-owned Continue state; do not consult params_prev.
  u8 explicit_host_continuation;
};

struct alignas(4) PrefillInstruction {
  // The cache slot to use.
  u16 cache_slot;
  // Number of prefill tokens in this batch.
  u16 len;
  // Position of first token in this batch.
  u32 position;
  u32 batch_pos;
};

__device__ __forceinline__ usize prefill_len(const PrefillInstruction &p) {
  return (usize)p.len + 1;
}

#endif  // SM80_DEFS_CUH_
