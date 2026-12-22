// Infire inference.cu lines 112–518, pinned fork. See THIRD_PARTY_NOTICES.md.
// Prepare an incoming batch by going over incoming batch parameters and merging
// them with current decoding tasks.
template <usize ALLOC_MAP_SIZE>
__global__ void merge_params(PromptParams *__restrict__ params,
                             const PromptParams *__restrict__ params_prev,
                             const PromptParams *__restrict__ params_in,
                             u32 *__restrict__ page_alloc_map,
                             const __grid_constant__ usize batch_size,
                             const __grid_constant__ usize max_tasks,
                             const __grid_constant__ u32 relay_tokens) {
  auto group = cg::this_cluster();

  usize batch = group.thread_rank();

  // NOTE: every thread in the cluster MUST reach `group.sync()` below --
  // the cluster barrier deadlocks if any thread returns early. The grid is
  // sized `ceil(batch_size/1024)` blocks of `ceil(batch_size/grid_x)` threads,
  // so the total thread count only equals `batch_size` when `grid_x` divides it
  // evenly (e.g. 8192, 16384); for ragged counts (e.g. 12609) the tail threads
  // have `batch >= batch_size` and must still participate in the barrier while
  // skipping the read/write work. Guard the work with `active` instead of an
  // early return.
  bool active = batch < batch_size;

  PromptParams incoming_params;
  PromptParams current_params;
  if (active) {
    incoming_params = params_in[batch];
    if (incoming_params.explicit_host_continuation == 1) {
      // Host state is already complete and position-exact. In particular, do
      // not read the batch-global predecessor table, relay a global token, or
      // increment the position for this independently reconstructed row.
      current_params = incoming_params;
    } else {
      // PP1 chain source: sampling updates this same device params table in
      // stream order, so preserve the existing fast predecessor merge.
      current_params = params_prev[incoming_params.slot];
      if (relay_tokens != 0)
        current_params.token = incoming_params.token;
      current_params.position += 1;
      current_params.rand = incoming_params.rand;
    }
  }

  group.sync();

  if (active) {
    if (incoming_params.new_prompt == 1 ||
        incoming_params.explicit_host_continuation == 1)
      params[batch] = incoming_params;
    else
      params[batch] = current_params;

    if (incoming_params.page != -1 && (usize)params[batch].cache_slot < max_tasks &&
        params[batch].position < ALLOC_MAP_SIZE * PAGE_TOKENS) {
      // Want to add a new kv page for this task
      page_alloc_map[ALLOC_MAP_SIZE * params[batch].cache_slot +
                     params[batch].position / PAGE_TOKENS] = incoming_params.page;
    }
  }
}

template <usize ALLOC_MAP_SIZE>
__global__ void merge_params_prefill(PromptParams *__restrict__ params,
                                     const PromptParams *__restrict__ params_in,
                                     u32 *__restrict__ page_alloc_map,
                                     const __grid_constant__ usize batch_size,
                                     const __grid_constant__ usize max_tasks) {
  usize batch = blockIdx.x * blockDim.x + threadIdx.x;
  if (batch >= batch_size)
    return;

  PromptParams incoming_params = params_in[batch];
  params[batch] = incoming_params;

  // Bounds-check the write: the map row must exist. (Defensive -- a corrupt
  // PromptParams must never scribble the page table at a wild offset.)
  if (incoming_params.page != -1 &&
      (usize)incoming_params.cache_slot < max_tasks &&
      incoming_params.position < ALLOC_MAP_SIZE * PAGE_TOKENS) {
    page_alloc_map[ALLOC_MAP_SIZE * incoming_params.cache_slot +
                   incoming_params.position / PAGE_TOKENS] = incoming_params.page;
  }
}

// Gather the embeddings for multiple tokens into matrix `out` with dimensions
// `(gridDim.x x HIDDEN_SIZE)`. `out`: matrix with dimentions `(gridDim.x x
// HIDDEN_SIZE)` with the embedded tokens. `embed_tokens`: matrix with the
// dimentions `(vocabSize x HIDDEN_SIZE)` with the token embeddings. `params`: a
// vector of length `gridDim.x` holding the parameters from the next forward
// pass. Block dimensions: x - min(1024, HIDDEN_SIZE), y - 1, z - 1 Grid
// dimensions: x - number of tokens to embed, y - 1, z - 1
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

  for (usize off = x; off < size; off += blockDim.x)
    out_u[off] = token_u[off];

  // Update the frequency count for the token, needed for penalty calculations
  // when GPU sampling
  if constexpr (COUNT_FREQUENCIES) {
    if (x == 0)
      atomicAdd(&frequencies[params[batch].cache_slot * VOCAB_SIZE + token], 1);
  }
}

// Perform Root Mean Square Layer Normalization on a batch of vectors.
// Block dimensions: x - min(1024, HIDDEN_SIZE), y - 1, z - 1
// Grid dimensions: x - batch size, y - 1, z - 1
// Clustering: can be clustered up to 8 blocks in the x dimension
template <usize CLUSTER_SIZE, usize HIDDEN_SIZE>
__global__ __cluster_dims__(CLUSTER_SIZE, 1,
                            1) void rmsnorm(bf16 *__restrict__ vout,
                                            const bf16 *__restrict__ v,
                                            const bf16 *__restrict__ weight,
                                            const __grid_constant__ f32 eps,
                                            const __grid_constant__ usize row_stride) {
  static_assert(HIDDEN_SIZE % 8 == 0,
                "rmsnorm requires HIDDEN_SIZE to be a multiple of 8");

  // Cache v*weight (as f32) for this row in shared memory during the
  // sum-of-squares pass so the second pass only reads smem and multiplies by
  // the scale -- avoids re-reading v and weight from global memory. Each thread
  // reads back exactly the indices it wrote (same stride in both loops), so no
  // __syncthreads is needed between the passes.
  __shared__ f32x2 vw[HIDDEN_SIZE / 2];

  f32 rms = 0.0;

  usize x = threadIdx.x;
  usize batch = blockIdx.x;
  usize stride = blockDim.x;

  // 128-bit (uint4 = 8 bf16) path. Row bases stay 16-byte aligned because
  // `row_stride` is a multiple of 8 (asserted by the launcher). `row_stride`
  // lets the norm run on a sub-field of a wider packed row (e.g. the fused MLA
  // `[q_latent | kv_c | k_pe]` down-projection) while `HIDDEN_SIZE` remains the
  // field width; it defaults to `HIDDEN_SIZE` for contiguous rows.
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

  rms = cluster_reduce_sum<f32, CLUSTER_SIZE>(rms);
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

// Decode-sized RMSNorm variant: keep each thread's v*weight values in
// registers across the reduction instead of round-tripping them through
// shared memory. At hidden=7168 / block=256 this is 4 uint4 items = 32 f32
// registers/thread; the grid has only one block per row, so the extra register
// footprint is cheaper than 14KB of shared stores+loads per block.
template <usize CLUSTER_SIZE, usize HIDDEN_SIZE>
__global__ __cluster_dims__(CLUSTER_SIZE, 1, 1) void rmsnorm_reg(
    bf16 *__restrict__ vout, const bf16 *__restrict__ v,
    const bf16 *__restrict__ weight, const __grid_constant__ f32 eps,
    const __grid_constant__ usize row_stride) {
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

  rms = cluster_reduce_sum<f32, CLUSTER_SIZE>(rms);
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

template <usize CLUSTER_SIZE, usize HIDDEN_SIZE, usize PEER_COUNT>
__global__ __cluster_dims__(CLUSTER_SIZE, 1, 1) void peer_reduce_rmsnorm(
    bf16 *__restrict__ vout, bf16 *__restrict__ reduced_state,
    const u64 *__restrict__ peer_ptrs, const bf16 *__restrict__ weight,
    const __grid_constant__ f32 eps) {
  // Stage the cross-peer reduced sum for this batch row in shared memory so the
  // second pass reuses it instead of re-reading and re-summing from peer
  // memory.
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

  rms = cluster_reduce_sum<f32, CLUSTER_SIZE>(rms);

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

template <usize HIDDEN_SIZE, usize FLOOR_SCALE>
__global__ void temperature_tune(bf16 *__restrict__ state,
                                 const PromptParams *__restrict__ params,
                                 const __grid_constant__ f32 attn_scale,
                                 const __grid_constant__ usize state_stride) {
  usize x = threadIdx.x;

  const usize batch = blockIdx.y;

  if (x >= HIDDEN_SIZE / 2)
    return;

  const usize pos = params[batch].position;

  const usize floor = (pos + 1) / FLOOR_SCALE + 1;

  const bf16 scale = __float2bfloat16_rn(__logf((f32)floor) * attn_scale + 1.0);

  const bf16x2 scale_x2 = make_bfloat162(scale, scale);

  for (; x < HIDDEN_SIZE / 2; x += blockDim.x) {
    ((bf16x2 *)(state + batch * state_stride))[x] *= scale_x2;
  }
}

// Dense bf16 decode GEMV: out[row, o] = sum_k in[row, k] * weight[o, k],
// f32 accumulation. One block per (row, output): the warps split the K range
// and combine through smem (the shape the int4 decode GEMVs already measure
// at the memory roofline). cuBLASLt's m=1 nvjet kernels sit 2-8x off the
// roofline at the decode projections' tall/skinny shapes (measured: the
// 384x7168 router at 12.6us vs a 1.6us floor, 1536x1536 q_b at 7.1 vs 1.3).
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
    for (u32 d = 16; d > 0; d >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, d);
    if (lane == 0) out[row * out_stride + o] = __float2bfloat16(acc);
  }
}


__device__ inline f32 silu_one(const f32 x) { return x / (1.0f + expf(-x)); }

__device__ inline f32x2 silu_two(const f32x2 x) {
  f32 a = x.x / (1.0f + expf(-x.x));
  f32 b = x.y / (1.0f + expf(-x.y));
  return make_float2(a, b);
}

template <usize INTERMEDIATE_SIZE>
__global__ void
silu(bf16 *__restrict__ gate, const __grid_constant__ usize gate_stride,
     const bf16 *__restrict__ up, const __grid_constant__ usize up_stride) {
  static_assert(INTERMEDIATE_SIZE % 8 == 0,
                "silu requires INTERMEDIATE_SIZE to be a multiple of 8");

  // Rows are indexed on `blockIdx.x` (max 2^31-1); the intermediate-column
  // tiles ride on `blockIdx.y`. The row count (routed tokens = batch * top_k in
  // the MoE) can exceed the 65535 `grid.y`/`grid.z` limit, so it MUST use the
  // x-dimension.
  usize x = blockDim.x * blockIdx.y + threadIdx.x;
  usize batch = blockIdx.x;
  usize stride = (usize)gridDim.y * blockDim.x;

  // 128-bit (uint4 = 8 bf16) path. INTERMEDIATE_SIZE and both row strides are
  // multiples of 8 (the strides are checked in the launcher), so every row base
  // stays 16-byte aligned.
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
      gp[k] = __float22bfloat162_rn(silu_two(__bfloat1622float2(gp[k]))) *
              up2[k];
    }
    *(uint4 *)&g_row[j * 8] = gv;
  }
}
