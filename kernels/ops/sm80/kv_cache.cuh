// The SM80 family's paged KV cache access and the fused QK-RoPE + K/V
// scatter. The page table, the chunked-attention page mapping and the
// rotation are the reference's (kernels/ops/inference.cu, infire @ the
// pinned fork commit). The cache layout is the reference's tensor-map
// shape `[page][cache layer][PAGE_TOKENS][kv heads][head dim]`; without
// TMA the family addresses it through raw pointers:
//
// - `rope_scatter_fused` takes the key and value caches as pointers plus
//   the total cache layer count instead of the two `CUtensorMap`s, and
//   stores each row with plain global stores.
#ifndef SM80_KV_CACHE_CUH_
#define SM80_KV_CACHE_CUH_

#include "sm80/defs.cuh"
#include "sm80/shared.cuh"

__device__ constexpr usize div_ceil(usize a, usize b) {
  return (a + b - 1) / b;
}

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

  // The first position a token at `pos` attends to.
  __device__ constexpr u32 window_start(u32 pos) const {
    return chunk_size == 0 ? 0 : pos - pos % chunk_size;
  }
};

// The element offset of the `KV_SIZE`-wide row for token `pos` of
// `cache_slot` in cache layer `cache_layer`.
template <usize KV_SIZE, usize MAX_POSITION_EMBEDDINGS,
          AttentionLayerConfig CONF>
__device__ __forceinline__ u64
kv_cache_row(u32 pos, usize cache_slot, const u32 *__restrict__ page_alloc_map,
             usize cache_layers, usize cache_layer) {
  const u64 page = CONF.get_page(
      pos, &page_alloc_map[cache_slot *
                           div_ceil(MAX_POSITION_EMBEDDINGS, PAGE_TOKENS)]);
  return ((page * cache_layers + cache_layer) * PAGE_TOKENS +
          pos % PAGE_TOKENS) *
         (u64)KV_SIZE;
}

// Fused QK-RoPE + KV scatter. One CTA per batch row applies rotary position
// embeddings to the query (in place) and the key, optionally RMS-normalizes
// both per head, and writes the rotated key and the value into their paged
// KV-cache rows.
// Block dimensions: x - min(1024, q_len/2)
// Grid dimensions: x - 1, y - batch size
template <usize HEAD_DIM, usize Q_SIZE, usize KV_SIZE,
          usize MAX_POSITION_EMBEDDINGS, bool WITH_NORM, typename V_T,
          AttentionLayerConfig CONF>
__global__ void rope_scatter_fused(
    bf16 *__restrict__ q, const __grid_constant__ usize q_stride,
    bf16 *__restrict__ k, const __grid_constant__ usize k_stride,
    const V_T *__restrict__ v, const __grid_constant__ usize v_stride,
    const f32 *__restrict__ emb, const PromptParams *__restrict__ params,
    const u32 *__restrict__ page_alloc_map,
    const __grid_constant__ f32 rms_eps,
    const __grid_constant__ usize cache_layer,
    bf16 *__restrict__ key_cache, V_T *__restrict__ value_cache,
    const __grid_constant__ usize cache_layers) {
  constexpr usize DIM = HEAD_DIM / 2;
  constexpr usize Q_PAIRS = Q_SIZE / 2;
  constexpr usize KV_PAIRS = KV_SIZE / 2;

  const usize batch = blockIdx.y;
  const u32 pos = params[batch].position;
  const usize slot = params[batch].cache_slot;
  const u64 row =
      kv_cache_row<KV_SIZE, MAX_POSITION_EMBEDDINGS, CONF>(
          pos, slot, page_alloc_map, cache_layers, cache_layer);

  // --- Query RoPE (rotated in place, written back to `q`). ---
  for (usize x = threadIdx.x; x < Q_PAIRS; x += blockDim.x) {
    f32x2 z = rope_rotate_single<HEAD_DIM>(x, batch, q, q_stride, emb, params);

    if constexpr (WITH_NORM) {
      auto headtile = cg::tiled_partition<DIM>(cg::this_thread_block());

      z = __bfloat1622float2(__float22bfloat162_rn(z));
      f32 sqr_sum = z.x * z.x + z.y * z.y;
      sqr_sum = cg::reduce(headtile, sqr_sum, cg::plus<f32>());

      f32 scale = rsqrtf(sqr_sum / (f32)HEAD_DIM + rms_eps);
      z = make_float2(z.x * scale, z.y * scale);
    }

    ((bf16x2 *)(q + batch * q_stride))[x] = __float22bfloat162_rn(z);
  }

  __shared__ __align__(16) bf16x2 key_loc[KV_PAIRS];

  // --- Key RoPE staged into shared memory. ---
  for (usize x = threadIdx.x; x < KV_PAIRS; x += blockDim.x) {
    f32x2 z = rope_rotate_single<HEAD_DIM>(x, batch, k, k_stride, emb, params);
    key_loc[x] = __float22bfloat162_rn(z);
  }

  if constexpr (WITH_NORM) {
    __syncthreads();

    constexpr usize num_heads = KV_SIZE / HEAD_DIM;
    const usize warp_count = blockDim.x / 32;

    for (usize head_idx = threadIdx.x / 32; head_idx < num_heads;
         head_idx += warp_count) {
      const usize head_start = head_idx * DIM;

      f32 sqr_sum = 0.0;
      for (usize i = head_start + threadIdx.x % 32; i < head_start + DIM;
           i += 32) {
        f32x2 vv = __bfloat1622float2(key_loc[i]);
        sqr_sum += vv.x * vv.x + vv.y * vv.y;
      }

      sqr_sum = warp_reduce_sum(sqr_sum);
      f32 scale = rsqrtf(sqr_sum / HEAD_DIM + rms_eps);

      for (usize i = head_start + threadIdx.x % 32; i < head_start + DIM;
           i += 32) {
        f32x2 vv = __bfloat1622float2(key_loc[i]);
        key_loc[i] =
            __float22bfloat162_rn(make_float2(vv.x * scale, vv.y * scale));
      }
    }
  }

  __syncthreads();

  bf16x2 *key_row = (bf16x2 *)(key_cache + row);
  for (usize x = threadIdx.x; x < KV_PAIRS; x += blockDim.x)
    key_row[x] = key_loc[x];

  V_T *value_row = value_cache + row;
  for (usize x = threadIdx.x; x < KV_SIZE; x += blockDim.x)
    value_row[x] = v[batch * v_stride + x];
}

#endif  // SM80_KV_CACHE_CUH_
