// The SM80 family's paged attention. The reference attends through the
// Hopper TMA/WGMMA `flash_attention`; this family reads the same paged KV
// layout through raw pointers and shares one online-softmax loop between
// decode and causal prefill.
//
// One block serves one (KV head, query row): its warps split the cached
// positions, each keeps the running max, sum and output of every query
// head of the KV head's group in registers, and the block merges the warp
// partials at the end. Scores and the softmax run in f32.
#ifndef SM80_ATTENTION_CUH_
#define SM80_ATTENTION_CUH_

#include <math_constants.h>

#include "sm80/defs.cuh"
#include "sm80/kv_cache.cuh"

template <bool PREFILL>
struct AttentionParams {
  typedef PromptParams type;
};

template <>
struct AttentionParams<true> {
  typedef PrefillInstruction type;
};

// Attends one query row at position `pos` over the cached positions
// `[CONF.window_start(pos), pos]` of `cache_slot`.
template <usize ATTN_HEADS, usize KV_HEADS, usize HEAD_DIM, usize MAX_POS,
          AttentionLayerConfig CONF, usize WARPS>
__device__ void attend_row(bf16 *__restrict__ attn, const bf16 *__restrict__ q,
                           const bf16 *__restrict__ key_cache,
                           const bf16 *__restrict__ value_cache,
                           f32 head_dim_rsqrt, u32 pos, usize cache_slot,
                           const u32 *__restrict__ page_alloc_map,
                           usize cache_layers, usize cache_layer) {
  constexpr usize HEAD_RATIO = ATTN_HEADS / KV_HEADS;
  constexpr usize KV_SIZE = KV_HEADS * HEAD_DIM;
  constexpr usize DPL = HEAD_DIM / 32;
  static_assert(ATTN_HEADS % KV_HEADS == 0);
  static_assert(HEAD_DIM % 64 == 0, "lanes own whole bf16 pairs");
  static_assert(WARPS * HEAD_RATIO * (HEAD_DIM + 2) * sizeof(f32) <= 48 * 1024,
                "warp partials exceed static shared memory");

  const usize kv_head = blockIdx.x;
  const usize warp = threadIdx.x / 32;
  const usize lane = threadIdx.x % 32;

  f32 qreg[HEAD_RATIO][DPL];
  f32 o[HEAD_RATIO][DPL];
  f32 m[HEAD_RATIO];
  f32 l[HEAD_RATIO];

#pragma unroll
  for (usize h = 0; h < HEAD_RATIO; h++) {
    const bf16x2 *qh = (const bf16x2 *)(q + (kv_head * HEAD_RATIO + h) *
                                                HEAD_DIM +
                                        lane * DPL);
#pragma unroll
    for (usize d = 0; d < DPL / 2; d++) {
      const f32x2 qv = __bfloat1622float2(qh[d]);
      qreg[h][2 * d] = qv.x * head_dim_rsqrt;
      qreg[h][2 * d + 1] = qv.y * head_dim_rsqrt;
    }
#pragma unroll
    for (usize d = 0; d < DPL; d++)
      o[h][d] = 0.0f;
    m[h] = -CUDART_INF_F;
    l[h] = 0.0f;
  }

  const u32 start = CONF.window_start(pos);
  for (u32 t = start + warp; t <= pos; t += WARPS) {
    const u64 row = kv_cache_row<KV_SIZE, MAX_POS, CONF>(
                        t, cache_slot, page_alloc_map, cache_layers,
                        cache_layer) +
                    kv_head * HEAD_DIM + lane * DPL;
    const bf16x2 *kp = (const bf16x2 *)(key_cache + row);
    const bf16x2 *vp = (const bf16x2 *)(value_cache + row);

    f32 k[DPL];
    f32 v[DPL];
#pragma unroll
    for (usize d = 0; d < DPL / 2; d++) {
      const f32x2 kv = __bfloat1622float2(kp[d]);
      const f32x2 vv = __bfloat1622float2(vp[d]);
      k[2 * d] = kv.x;
      k[2 * d + 1] = kv.y;
      v[2 * d] = vv.x;
      v[2 * d + 1] = vv.y;
    }

#pragma unroll
    for (usize h = 0; h < HEAD_RATIO; h++) {
      f32 s = 0.0f;
#pragma unroll
      for (usize d = 0; d < DPL; d++)
        s += qreg[h][d] * k[d];
      s = warp_reduce_sum(s);

      const f32 m_new = fmaxf(m[h], s);
      const f32 correction = expf(m[h] - m_new);
      const f32 p = expf(s - m_new);
      l[h] = l[h] * correction + p;
#pragma unroll
      for (usize d = 0; d < DPL; d++)
        o[h][d] = o[h][d] * correction + p * v[d];
      m[h] = m_new;
    }
  }

  __shared__ f32 warp_m[WARPS][HEAD_RATIO];
  __shared__ f32 warp_l[WARPS][HEAD_RATIO];
  __shared__ f32 warp_o[WARPS][HEAD_RATIO][HEAD_DIM];

#pragma unroll
  for (usize h = 0; h < HEAD_RATIO; h++) {
    if (lane == 0) {
      warp_m[warp][h] = m[h];
      warp_l[warp][h] = l[h];
    }
#pragma unroll
    for (usize d = 0; d < DPL; d++)
      warp_o[warp][h][lane * DPL + d] = o[h][d];
  }
  __syncthreads();

  for (usize i = threadIdx.x; i < HEAD_RATIO * HEAD_DIM; i += blockDim.x) {
    const usize h = i / HEAD_DIM;
    const usize d = i % HEAD_DIM;
    f32 m_max = -CUDART_INF_F;
#pragma unroll
    for (usize w = 0; w < WARPS; w++)
      m_max = fmaxf(m_max, warp_m[w][h]);
    f32 sum = 0.0f;
    f32 out = 0.0f;
#pragma unroll
    for (usize w = 0; w < WARPS; w++) {
      const f32 scale =
          warp_m[w][h] == -CUDART_INF_F ? 0.0f : expf(warp_m[w][h] - m_max);
      sum += warp_l[w][h] * scale;
      out += warp_o[w][h][d] * scale;
    }
    attn[(kv_head * HEAD_RATIO + h) * HEAD_DIM + d] =
        __float2bfloat16(sum > 0.0f ? out / sum : 0.0f);
  }
  __syncthreads();
}

// Paged attention over the KV cache.
//
// Decode (`PREFILL == false`): `params` holds one `PromptParams` per query
// row; row `blockIdx.y` attends up to and including its own position.
// Prefill: `params` holds `PrefillInstruction`s; instruction `blockIdx.y`
// covers the query rows `batch_pos ..` at positions `position ..`, each
// attending causally; the z blocks stride over an instruction's rows.
// The caches must already hold the rows' own keys and values.
// Block dimensions: x - 128
// Grid dimensions: x - KV heads, y - rows or instructions, z - row stride
template <usize ATTN_HEADS, usize KV_HEADS, usize HEAD_DIM, usize MAX_POS,
          bool PREFILL, AttentionLayerConfig CONF>
__global__ __launch_bounds__(128) void paged_attention(
    bf16 *__restrict__ attn, const __grid_constant__ usize attn_stride,
    const bf16 *__restrict__ q, const __grid_constant__ usize q_stride,
    const bf16 *__restrict__ key_cache, const bf16 *__restrict__ value_cache,
    const __grid_constant__ f32 head_dim_rsqrt,
    const typename AttentionParams<PREFILL>::type *__restrict__ params,
    const u32 *__restrict__ page_alloc_map,
    const __grid_constant__ usize cache_layers,
    const __grid_constant__ usize cache_layer) {
  constexpr usize WARPS = 4;

  if constexpr (PREFILL) {
    const PrefillInstruction instruction = params[blockIdx.y];
    const usize len = prefill_len(instruction);
    for (usize r = blockIdx.z; r < len; r += gridDim.z) {
      const usize row = instruction.batch_pos + r;
      attend_row<ATTN_HEADS, KV_HEADS, HEAD_DIM, MAX_POS, CONF, WARPS>(
          attn + row * attn_stride, q + row * q_stride, key_cache,
          value_cache, head_dim_rsqrt, instruction.position + r,
          instruction.cache_slot, page_alloc_map, cache_layers, cache_layer);
    }
  } else {
    const usize row = blockIdx.y;
    attend_row<ATTN_HEADS, KV_HEADS, HEAD_DIM, MAX_POS, CONF, WARPS>(
        attn + row * attn_stride, q + row * q_stride, key_cache, value_cache,
        head_dim_rsqrt, params[row].position, params[row].cache_slot,
        page_alloc_map, cache_layers, cache_layer);
  }
}

#endif  // SM80_ATTENTION_CUH_
