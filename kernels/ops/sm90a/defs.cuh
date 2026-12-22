// Infire inference.cu lines 1–110, pinned fork. See THIRD_PARTY_NOTICES.md.
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuComplex.h>
#include <cuda/ptx>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#pragma nv_diag_suppress 2361

#define MIN_TEMP (1e-2)

namespace cg = cooperative_groups;
namespace ptx = cuda::ptx;

typedef nv_bfloat16 bf16;
typedef float f32;

typedef nv_bfloat162 bf16x2;
typedef float2 f32x2;

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

typedef int8_t i8;
typedef int32_t i32;

typedef u32 usize;

#include "peer_allreduce.cuh"

#include "ptx.cuh"
#include "reduce.cuh"

/**
 * Tensor map descriptor. This is copied form "cuda.h", which requires
 * "stdlib.h" which nvrtc doesn't like
 */
#define CU_TENSOR_MAP_NUM_QWORDS 16
typedef struct CUtensorMap_st {
  alignas(64) u64 opaque[CU_TENSOR_MAP_NUM_QWORDS];
} CUtensorMap;

#include "shared_memory_tile.cuh"
#include "tma_pipeline.cuh"

template <class Tile, usize N> struct PretiledTmaMap {
  TmaMap<Tile> tiles[N];
};

#ifndef PAGE_TOKENS
#define PAGE_TOKENS 256
#endif

struct AttentionLayerConfig {
  u64 chunk_size;
  u64 page_count;
  u64 chunked_page_alignment;

  __device__ constexpr u32
  get_page(u32 pos, const u32 *__restrict__ page_alloc_map) const {
    if (chunk_size == 0)
      return page_alloc_map[pos / PAGE_TOKENS];
    else
      return page_alloc_map[(pos % chunk_size) / PAGE_TOKENS] /
             chunked_page_alignment;
  }
};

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
  // If this is not a new prompt (but a continue prompt), continue the prompt
  // from the batch slot with this value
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
