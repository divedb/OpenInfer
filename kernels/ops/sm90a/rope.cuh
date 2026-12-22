// Infire inference.cu lines 2829–2921, pinned fork. See THIRD_PARTY_NOTICES.md.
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

// Perform Rotary Position Embedding on a batch of vectors.
// Block dimensions: x - min(1024, len/2), y - 1, z - 1
// Grid dimensions: x - ceil(len/2/1024), y - batch size, z - 1
template <usize HEAD_DIM, usize HIDDEN_SIZE, bool WITH_NORM = false>
__global__ void rope(bf16 *__restrict__ r, const f32 *__restrict__ emb,
                     const PromptParams *__restrict__ params,
                     const __grid_constant__ f32 rms_eps,
                     const __grid_constant__ usize state_stride) {
  usize batch = blockIdx.y;

  constexpr usize SIZE = HIDDEN_SIZE / 2;
  constexpr usize DIM = HEAD_DIM / 2;

  for (usize x = threadIdx.x; x < SIZE; x += blockDim.x) {
    f32x2 z = rope_rotate_single<HEAD_DIM>(
        x, batch, r, state_stride, emb, params);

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

// Kimi-K2 MLA helpers for the native-direct prefill and absorbed decode paths.
//
// `rope_inplace` applies Rotary Position Embedding in place to the first
// `ROTARY_DIM` lanes of each head of a `[batch, num_heads, head_stride]`
// tensor (Neox/half-split convention, matching `compute_rope_factors`). It is
// used for the MLA partial RoPE: the query `q_pe` slice (one rope block per
// head) and the shared key `k_pe` (a single broadcast head).
// Grid: x - batch size. Block: num_heads warps.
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
