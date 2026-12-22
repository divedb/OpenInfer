// The SM80 family's shared operators: the arch-neutral kernels of the
// reference's kernel tree, compiled for SM 8.x. The kernel bodies are the
// reference's (kernels/ops/inference.cu, infire @ the pinned fork
// commit); the deviations are the family's own:
//
// - `rmsnorm`, `rmsnorm_reg` and `peer_reduce_rmsnorm` drop the
//   `__cluster_dims__` attribute: the family only instantiates
//   CLUSTER_SIZE=1, whose reduction path is the plain block reduce
//   (`cluster_reduce_sum<T, 1>`).
// - `merge_params` replaces the whole-grid cluster barrier with a
//   single-block launch: rows and their predecessor slots stay in one
//   block, where `__syncthreads()` provides the same ordering. The
//   family serves decode batches (<= 1024 rows per block); the reference
//   notes the barrier-free redesign need above that.
#ifndef SM80_SHARED_CUH_
#define SM80_SHARED_CUH_

#include "defs.cuh"

namespace cg = cooperative_groups;

// Prepare an incoming batch by going over incoming batch parameters and
// merging them with current decoding tasks.
//
// SM80 scheme: one block over the batch; the barrier keeps the
// predecessor read separated from the result write.
template <usize ALLOC_MAP_SIZE>
__global__ void merge_params(PromptParams *params,
                             const PromptParams *params_prev,
                             const PromptParams *__restrict__ params_in,
                             u32 *__restrict__ page_alloc_map,
                             const __grid_constant__ usize batch_size,
                             const __grid_constant__ usize max_tasks,
                             const __grid_constant__ u32 relay_tokens) {
  usize batch = threadIdx.x + blockIdx.x * blockDim.x;

  // Every thread must reach the barrier below; guard the work instead of
  // returning early.
  const bool active = batch < batch_size;

  PromptParams incoming_params;
  PromptParams current_params;
  if (active) {
    incoming_params = params_in[batch];
    if (incoming_params.new_prompt == 1 ||
        incoming_params.explicit_host_continuation == 1) {
      // Host state is already complete and position-exact; do not read
      // the batch-global predecessor table, relay a global token, or
      // increment the position.
      current_params = incoming_params;
    } else {
      current_params = params_prev[incoming_params.slot];
      if (relay_tokens != 0) current_params.token = incoming_params.token;
      current_params.position += 1;
      current_params.rand = incoming_params.rand;
    }
  }

  __syncthreads();

  if (active) {
    params[batch] = current_params;

    // Continuations inherit the slot and advance the predecessor position.
    // Only the new page id comes from the incoming row.
    if (incoming_params.page != -1 &&
        (usize)current_params.cache_slot < max_tasks &&
        current_params.position < ALLOC_MAP_SIZE * PAGE_TOKENS) {
      page_alloc_map[ALLOC_MAP_SIZE * current_params.cache_slot +
                     current_params.position / PAGE_TOKENS] =
          incoming_params.page;
    }
  }
}

// Prepare an incoming prefill batch.
template <usize ALLOC_MAP_SIZE>
__global__ void merge_params_prefill(PromptParams *__restrict__ params,
                                     const PromptParams *__restrict__ params_in,
                                     u32 *__restrict__ page_alloc_map,
                                     const __grid_constant__ usize batch_size,
                                     const __grid_constant__ usize max_tasks) {
  usize batch = threadIdx.x + blockIdx.x * blockDim.x;

  if (batch < batch_size) {
    params[batch] = params_in[batch];

    if (params[batch].page != -1 &&
        (usize)params[batch].cache_slot < max_tasks &&
        params[batch].position < ALLOC_MAP_SIZE * PAGE_TOKENS) {
      page_alloc_map[ALLOC_MAP_SIZE * params[batch].cache_slot +
                     params[batch].position / PAGE_TOKENS] = params[batch].page;
    }
  }
}

// Gather the embeddings for multiple tokens into matrix `out` with
// dimensions `(gridDim.x x HIDDEN_SIZE)`.
template <typename T, usize HIDDEN_SIZE, usize VOCAB_SIZE,
          bool COUNT_FREQUENCIES>
__global__ void gather_embeddings(T *__restrict__ out,
                                  const T *__restrict__ embed_tokens,
                                  PromptParams *__restrict__ params,
                                  u32 *__restrict__ frequencies) {
  usize x = threadIdx.x;
  usize batch = blockIdx.x;

  usize token = params[batch].token;

  constexpr usize size = HIDDEN_SIZE * sizeof(T) / sizeof(f32x2);
  f32x2 *out_u = (f32x2 *)&out[batch * HIDDEN_SIZE];
  f32x2 *token_u = (f32x2 *)&embed_tokens[token * HIDDEN_SIZE];

  for (usize off = x; off < size; off += blockDim.x) out_u[off] = token_u[off];

  // Update the frequency count for the token, needed for penalty
  // calculations when GPU sampling.
  if constexpr (COUNT_FREQUENCIES) {
    if (x == 0)
      atomicAdd(&frequencies[params[batch].cache_slot * VOCAB_SIZE + token], 1);
  }
}

// Perform Root Mean Square Layer Normalization on a batch of vectors.
// Block dimensions: x - min(1024, HIDDEN_SIZE), y - 1, z - 1
// Grid dimensions: x - batch size, y - 1, z - 1
// The template signature mirrors the reference family's (cluster size
// then hidden size) so one name expression serves both; this family
// instantiates the cluster size at one only.
template <usize CLUSTER_SIZE, usize HIDDEN_SIZE>
__global__ void rmsnorm(bf16 *__restrict__ vout, const bf16 *__restrict__ v,
                        const bf16 *__restrict__ weight,
                        const __grid_constant__ f32 eps,
                        const __grid_constant__ usize row_stride) {
  static_assert(CLUSTER_SIZE == 1,
                "the SM80 family instantiates rmsnorm unclustered only");
  // CLUSTER_SIZE == 1: the reference's cluster_reduce_sum is exactly
  // block_reduce_sum; calling it directly keeps the cluster-group types
  // (unparsable at sm_80) out of this family entirely.
  static_assert(HIDDEN_SIZE % 8 == 0,
                "rmsnorm requires HIDDEN_SIZE to be a multiple of 8");

  // Cache v*weight (as f32) for this row in shared memory during the
  // sum-of-squares pass so the second pass only reads smem and multiplies
  // by the scale -- avoids re-reading v and weight from global memory.
  // Each thread reads back exactly the indices it wrote (same stride in
  // both loops), so no __syncthreads is needed between the passes.
  __shared__ f32x2 vw[HIDDEN_SIZE / 2];

  f32 rms = 0.0;

  usize x = threadIdx.x;
  usize batch = blockIdx.x;
  usize stride = blockDim.x;

  // 128-bit (uint4 = 8 bf16) path. Row bases stay 16-byte aligned because
  // `row_stride` is a multiple of 8 (asserted by the launcher).
  constexpr usize NVEC = HIDDEN_SIZE / 8;
  const uint4 *v4 = reinterpret_cast<const uint4 *>(&v[batch * row_stride]);
  const uint4 *w4 = reinterpret_cast<const uint4 *>(weight);

  for (usize j = x; j < NVEC; j += stride) {
    uint4 vv = v4[j];
    uint4 ww = w4[j];
    bf16x2 *vp = reinterpret_cast<bf16x2 *>(&vv);
    bf16x2 *wp = reinterpret_cast<bf16x2 *>(&ww);
#pragma unroll
    for (usize k = 0; k < 4; ++k) {
      f32x2 vi = __bfloat1622float2(vp[k]);
      f32x2 wi = __bfloat1622float2(wp[k]);
      vw[4 * j + k] = make_float2(vi.x * wi.x, vi.y * wi.y);
      rms += vi.x * vi.x + vi.y * vi.y;
    }
  }

  rms = block_reduce_sum(rms);
  f32 scale = rsqrtf(rms / (f32)HIDDEN_SIZE + eps);

  uint4 *out4 = reinterpret_cast<uint4 *>(&vout[batch * row_stride]);
  for (usize j = x; j < NVEC; j += stride) {
    uint4 o;
    bf16x2 *op = reinterpret_cast<bf16x2 *>(&o);
#pragma unroll
    for (usize k = 0; k < 4; ++k) {
      f32x2 s = vw[4 * j + k];
      op[k] = __float22bfloat162_rn(make_float2(s.x * scale, s.y * scale));
    }
    out4[j] = o;
  }
}

__device__ inline f32 silu_one(const f32 x) { return x / (1.0f + expf(-x)); }

__device__ inline f32x2 silu_two(const f32x2 x) {
  f32 a = x.x / (1.0f + expf(-x.x));
  f32 b = x.y / (1.0f + expf(-x.y));
  return make_float2(a, b);
}

template <usize INTERMEDIATE_SIZE>
__global__ void silu(bf16 *__restrict__ gate,
                     const __grid_constant__ usize gate_stride,
                     const bf16 *__restrict__ up,
                     const __grid_constant__ usize up_stride) {
  static_assert(INTERMEDIATE_SIZE % 8 == 0,
                "silu requires INTERMEDIATE_SIZE to be a multiple of 8");

  // Rows are indexed on `blockIdx.x` (max 2^31-1); the intermediate-column
  // tiles ride on `blockIdx.y`. The row count (routed tokens = batch *
  // top_k in the MoE) can exceed the 65535 `grid.y`/`grid.z` limit, so it
  // MUST use the x-dimension.
  usize x = blockDim.x * blockIdx.y + threadIdx.x;
  usize batch = blockIdx.x;
  usize stride = (usize)gridDim.y * blockDim.x;

  // 128-bit (uint4 = 8 bf16) path.
  constexpr usize NVEC = INTERMEDIATE_SIZE / 8;
  bf16 *g_row = &gate[batch * gate_stride];
  const bf16 *u_row = &up[batch * up_stride];

  for (usize j = x; j < NVEC; j += stride) {
    uint4 gv = *(uint4 *)&g_row[j * 8];
    uint4 uv = *(uint4 *)&u_row[j * 8];
    bf16x2 *gp = reinterpret_cast<bf16x2 *>(&gv);
    bf16x2 *up2 = reinterpret_cast<bf16x2 *>(&uv);
#pragma unroll
    for (usize k = 0; k < 4; ++k) {
      gp[k] =
          __float22bfloat162_rn(silu_two(__bfloat1622float2(gp[k]))) * up2[k];
    }
    *(uint4 *)&g_row[j * 8] = gv;
  }
}

// Perform Rotary Position Embedding on a batch of vectors.
// Block dimensions: x - min(1024, len/2), y - 1, z - 1
// Grid dimensions: x - ceil(len/2/1024), y - batch size, z - 1
template <usize HEAD_DIM>
__device__ __forceinline__ f32x2 rope_rotate_single(
    usize x, usize batch, bf16 *__restrict__ state, usize state_stride,
    const f32 *__restrict__ emb, const PromptParams *__restrict__ params) {
  const usize dim = HEAD_DIM / 2;

  usize pos = params[batch].position;

  usize row = x / dim;
  usize col = x % dim;

  f32 w = emb[col] * (f32)pos;

  f32 wcos, wsin;
  sincos(w, &wsin, &wcos);

  usize head_idx = batch * state_stride + row * HEAD_DIM;

  usize v_idx = head_idx + 2 * col;
  f32x2 vi = __bfloat1622float2(*(bf16x2 *)&state[v_idx]);

  return cuCmulf(make_float2(wcos, wsin), vi);
}

template <usize HEAD_DIM, usize HIDDEN_SIZE, bool WITH_NORM = false>
__global__ void rope(bf16 *__restrict__ r, const f32 *__restrict__ emb,
                     const PromptParams *__restrict__ params,
                     const __grid_constant__ f32 rms_eps,
                     const __grid_constant__ usize state_stride) {
  usize batch = blockIdx.y;

  constexpr usize SIZE = HIDDEN_SIZE / 2;
  constexpr usize DIM = HEAD_DIM / 2;

  for (usize x = threadIdx.x; x < SIZE; x += blockDim.x) {
    f32x2 z =
        rope_rotate_single<HEAD_DIM>(x, batch, r, state_stride, emb, params);

    if constexpr (WITH_NORM) {
      auto headtile = cg::tiled_partition<DIM>(cg::this_thread_block());

      z = __bfloat1622float2(__float22bfloat162_rn(z));
      f32 sqr_sum = z.x * z.x + z.y * z.y;
      sqr_sum = cg::reduce(headtile, sqr_sum, cg::plus<f32>());

      f32 scale = rsqrtf(sqr_sum / (f32)HEAD_DIM + rms_eps);

      z = make_float2(z.x * scale, z.y * scale);
    }

    ((bf16x2 *)(r + batch * state_stride))[x] = __float22bfloat162_rn(z);
  }
}

// In-place partial RoPE over the first `ROTARY_DIM` lanes of each head of
// a `[batch, num_heads, head_dim]` tensor.
template <usize ROTARY_DIM>
__global__ void rope_inplace(bf16 *__restrict__ v,
                             const f32 *__restrict__ inv_freq,
                             const PromptParams *__restrict__ params,
                             const __grid_constant__ usize num_heads,
                             const __grid_constant__ usize head_stride,
                             const __grid_constant__ usize batch_stride) {
  usize batch = blockIdx.x;

  usize pos = params[batch].position;

  auto warp = cg::tiled_partition<32>(cg::this_thread_block());
  for (usize head = warp.meta_group_rank(); head < num_heads;
       head += warp.meta_group_size()) {
    bf16 *v_out = &v[batch * batch_stride + head * head_stride];
    for (usize i = warp.thread_rank() * 2; i < ROTARY_DIM;
         i += warp.size() * 2) {
      f32 w = inv_freq[i / 2] * (f32)pos;

      f32 wcos, wsin;
      sincos(w, &wsin, &wcos);

      f32x2 vi = __bfloat1622float2(*(bf16x2 *)&v_out[i]);
      vi = cuCmulf(make_float2(wcos, wsin), vi);
      *(bf16x2 *)&v_out[i] = __float22bfloat162_rn(vi);
    }
  }
}

// Dense GEMV for the decode projections: `out[row, o] = in[row, :] @
// weight[o, :]^T`, one (row, output) pair per block.
__global__ __launch_bounds__(256, 4) void gemv_decode_bf16(
    bf16 *__restrict__ out, const __grid_constant__ usize out_stride,
    const bf16 *__restrict__ in, const __grid_constant__ usize in_stride,
    const bf16 *__restrict__ weight, const __grid_constant__ usize n,
    const __grid_constant__ usize k) {
  constexpr u32 WARPS = 8;
  const usize row = blockIdx.y;
  const usize o = blockIdx.x;
  const bf16 *in_row = in + row * in_stride;
  const bf16 *wrow = weight + o * k;
  const u32 lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const usize kvec = k / 8;
  f32 acc = 0.f;
  for (usize j = wid * 32 + lane; j < kvec; j += WARPS * 32) {
    const uint4 wv = __ldg(reinterpret_cast<const uint4 *>(wrow) + j);
    const uint4 iv = __ldg(reinterpret_cast<const uint4 *>(in_row) + j);
    const bf16 *wb = reinterpret_cast<const bf16 *>(&wv);
    const bf16 *ib = reinterpret_cast<const bf16 *>(&iv);
#pragma unroll
    for (usize t = 0; t < 8; t++)
      acc += __bfloat162float(wb[t]) * __bfloat162float(ib[t]);
  }
#pragma unroll
  for (u32 d = 16; d > 0; d >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, d);
  __shared__ f32 partials[WARPS];
  if (lane == 0) partials[wid] = acc;
  __syncthreads();
  if (wid == 0) {
    // The launcher sizes the block to the kvec count (short-k shapes get
    // fewer than WARPS warps); only read the partials that were written.
    acc = (lane < (blockDim.x >> 5)) ? partials[lane] : 0.f;
#pragma unroll
    for (u32 d = 16; d > 0; d >>= 1)
      acc += __shfl_xor_sync(0xffffffffu, acc, d);
    if (lane == 0) out[row * out_stride + o] = __float2bfloat16(acc);
  }
}

// Decode-sized RMSNorm variant: keep each thread's v*weight values in
// registers across the reduction instead of round-tripping them through
// shared memory.
// Block dimensions: x - 256
// Grid dimensions: x - batch size
template <usize CLUSTER_SIZE, usize HIDDEN_SIZE>
__global__ void rmsnorm_reg(bf16 *__restrict__ vout, const bf16 *__restrict__ v,
                            const bf16 *__restrict__ weight,
                            const __grid_constant__ f32 eps,
                            const __grid_constant__ usize row_stride) {
  static_assert(CLUSTER_SIZE == 1, "the SM80 family has no clusters");
  static_assert(HIDDEN_SIZE % 8 == 0);
  constexpr usize NVEC = HIDDEN_SIZE / 8;
  constexpr usize ITEMS = (NVEC + 255) / 256;
  static_assert(ITEMS <= 4, "register cache budget");

  const usize x = threadIdx.x;
  const usize batch = blockIdx.x;
  const uint4 *v4 = reinterpret_cast<const uint4 *>(&v[batch * row_stride]);
  const uint4 *w4 = reinterpret_cast<const uint4 *>(weight);
  f32x2 vw[ITEMS][4];
  f32 rms = 0.0f;
#pragma unroll
  for (usize it = 0; it < ITEMS; it++) {
    const usize j = x + it * 256;
    uint4 vv = make_uint4(0, 0, 0, 0);
    uint4 ww = make_uint4(0, 0, 0, 0);
    if (j < NVEC) {
      vv = v4[j];
      ww = w4[j];
    }
    const bf16x2 *vp = reinterpret_cast<const bf16x2 *>(&vv);
    const bf16x2 *wp = reinterpret_cast<const bf16x2 *>(&ww);
#pragma unroll
    for (usize k = 0; k < 4; k++) {
      const f32x2 vi = __bfloat1622float2(vp[k]);
      const f32x2 wi = __bfloat1622float2(wp[k]);
      vw[it][k] = make_float2(vi.x * wi.x, vi.y * wi.y);
      rms += vi.x * vi.x + vi.y * vi.y;
    }
  }

  rms = block_reduce_sum(rms);
  const f32 scale = rsqrtf(rms / (f32)HIDDEN_SIZE + eps);
  uint4 *out4 = reinterpret_cast<uint4 *>(&vout[batch * row_stride]);
#pragma unroll
  for (usize it = 0; it < ITEMS; it++) {
    const usize j = x + it * 256;
    if (j < NVEC) {
      uint4 o;
      bf16x2 *op = reinterpret_cast<bf16x2 *>(&o);
#pragma unroll
      for (usize k = 0; k < 4; k++) {
        const f32x2 s = vw[it][k];
        op[k] = __float22bfloat162_rn(make_float2(s.x * scale, s.y * scale));
      }
      out4[j] = o;
    }
  }
}

// Sums every peer's copy of the row, writes the sum to `reduced_state` and
// its RMS norm to `vout`. A single rank passes its own buffer as the one
// peer: the kernel then writes the residual and the normalised output.
// Block dimensions: x - min(1024, HIDDEN_SIZE / 2)
// Grid dimensions: x - 1, y - batch size
template <usize CLUSTER_SIZE, usize HIDDEN_SIZE, usize PEER_COUNT>
__global__ void peer_reduce_rmsnorm(bf16 *__restrict__ vout,
                                    bf16 *__restrict__ reduced_state,
                                    const u64 *__restrict__ peer_ptrs,
                                    const bf16 *__restrict__ weight,
                                    const __grid_constant__ f32 eps) {
  static_assert(CLUSTER_SIZE == 1, "the SM80 family has no clusters");
  __shared__ f32x2 peer_sum[HIDDEN_SIZE / 2];

  f32 rms = 0.0;

  usize x = blockIdx.x * blockDim.x + threadIdx.x;
  usize batch = blockIdx.y;

  for (usize offset = x * 2; offset < HIDDEN_SIZE;
       offset += gridDim.x * blockDim.x * 2) {
    f32 sx = 0.0f;
    f32 sy = 0.0f;

    for (usize peer = 0; peer < PEER_COUNT; ++peer) {
      const bf16 *src = reinterpret_cast<const bf16 *>(peer_ptrs[peer]);
      f32x2 vi =
          __bfloat1622float2(*(bf16x2 *)&src[batch * HIDDEN_SIZE + offset]);
      sx += vi.x;
      sy += vi.y;
    }

    peer_sum[offset / 2] = make_float2(sx, sy);
    rms += sx * sx + sy * sy;
  }

  rms = block_reduce_sum(rms);

  f32 scale = rsqrtf(rms / (f32)HIDDEN_SIZE + eps);

  for (usize offset = x * 2; offset < HIDDEN_SIZE;
       offset += gridDim.x * blockDim.x * 2) {
    usize batch_offset = batch * HIDDEN_SIZE + offset;
    f32x2 s = peer_sum[offset / 2];
    f32 sx = s.x;
    f32 sy = s.y;

    f32x2 wi = __bfloat1622float2(*(bf16x2 *)&weight[offset]);
    *(bf16x2 *)&reduced_state[batch_offset] =
        __float22bfloat162_rn(make_float2(sx, sy));
    *(bf16x2 *)&vout[batch_offset] = __float22bfloat162_rn(
        make_float2(sx * scale * wi.x, sy * scale * wi.y));
  }
}

// Write each sampled token into its batch slot, both in the token buffer
// and in the slot's parameters.
__global__ void scatter_sampled_tokens(
    PromptParams *__restrict__ params, u32 *tokens,
    const u32 *sampled_tokens, const u32 *__restrict__ sample_slots,
    const __grid_constant__ usize n) {
  const usize i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;

  const usize slot = sample_slots[i];
  const u32 token = sampled_tokens[i];
  tokens[slot] = token;
  params[slot].token = token;
}

#endif  // SM80_SHARED_CUH_
