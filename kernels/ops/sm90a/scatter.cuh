// Infire inference.cu lines 3588–3808, pinned fork. See THIRD_PARTY_NOTICES.md.
template <usize HEAD_DIM, usize KV_SIZE, usize MAX_POSITION_EMBEDDINGS,
          bool DO_ROPE, bool WITH_NORM, AttentionLayerConfig CONF>
__global__ void scatter_key(const __grid_constant__ CUtensorMap key_cache,
                            bf16 *__restrict__ key,
                            const __grid_constant__ usize key_stride,
                            const f32 *__restrict__ emb,
                            const PromptParams *__restrict__ params,
                            const u32 *__restrict__ page_alloc_map,
                            const __grid_constant__ f32 rms_eps,
                            const __grid_constant__ usize cache_layer) {
  constexpr usize dim = HEAD_DIM / 2;

  usize batch = blockIdx.y;

  usize pos = params[batch].position;
  usize slot = params[batch].cache_slot;

  usize page = CONF.get_page(
      pos,
      &page_alloc_map[slot * div_ceil(MAX_POSITION_EMBEDDINGS, PAGE_TOKENS)]);

  __shared__ __align__(256) bf16x2 loc[KV_SIZE / 2];

  // Grid-stride over the KV_SIZE/2 packed elements. The launch caps block_x at
  // 1024, which is smaller than KV_SIZE/2 for wide (many-head) shards, so a
  // single loc[threadIdx.x] write would leave the tail of `loc` uninitialized
  // and the TMA below would store that shared-memory garbage into the KV cache
  // (matching scatter_value, which already loops).
  for (usize x = threadIdx.x; x < KV_SIZE / 2; x += blockDim.x) {
    if constexpr (DO_ROPE) {
      f32x2 z = rope_rotate_single<HEAD_DIM>(x, batch, key, key_stride,
                                                      emb, params);
      loc[x] = __float22bfloat162_rn(z);
    } else {
      loc[x] = ((bf16x2 *)(key + batch * key_stride))[x];
    }
  }

  if constexpr (DO_ROPE && WITH_NORM) {
    __syncthreads();

    constexpr usize num_heads = KV_SIZE / HEAD_DIM;

    for (usize head_idx = threadIdx.x / 32; head_idx < num_heads;
         head_idx += (KV_SIZE / 2 / 32)) {
      usize head_start = head_idx * dim;

      f32 sqr_sum = 0.0;

      for (usize i = head_start + threadIdx.x % 32; i < head_start + dim;
           i += 32) {
        f32x2 v = __bfloat1622float2(loc[i]);
        sqr_sum += v.x * v.x + v.y * v.y;
      }

      sqr_sum = warp_reduce_sum(sqr_sum);
      f32 scale = rsqrtf(sqr_sum / HEAD_DIM + rms_eps);

      for (usize i = head_start + threadIdx.x % 32; i < head_start + dim;
           i += 32) {
        f32x2 v = __bfloat1622float2(loc[i]);
        loc[i] = __float22bfloat162_rn(make_float2(v.x * scale, v.y * scale));
      }
    }
  }

  ptx::fence_proxy_async(ptx::space_shared);
  __syncthreads();

  if (threadIdx.x == 0) {
    ptx::cp_async_bulk_tensor(ptx::space_global, ptx::space_shared, &key_cache,
                              {0, 0, pos % PAGE_TOKENS, cache_layer, page},
                              loc);
    ptx::cp_async_bulk_commit_group();
    ptx::cp_async_bulk_wait_group_read(ptx::n32_t<0>{});
  }
}

template <typename T, usize KV_SIZE, usize MAX_POSITION_EMBEDDINGS,
          AttentionLayerConfig CONF>
__global__ void scatter_value(const __grid_constant__ CUtensorMap value_cache,
                              const T *__restrict__ entries,
                              const __grid_constant__ usize entries_stride,
                              const PromptParams *__restrict__ params,
                              const u32 *__restrict__ page_alloc_map,
                              const __grid_constant__ usize cache_layer) {
  usize batch = blockIdx.y;

  usize pos = params[batch].position;
  usize slot = params[batch].cache_slot;

  u64 page = CONF.get_page(
      pos,
      &page_alloc_map[slot * div_ceil(MAX_POSITION_EMBEDDINGS, PAGE_TOKENS)]);

  __shared__ __align__(256) T loc[KV_SIZE];

  for (usize x = threadIdx.x; x < KV_SIZE; x += blockDim.x)
    loc[x] = entries[batch * entries_stride + x];

  ptx::fence_proxy_async(ptx::space_shared);
  __syncthreads();

  if (threadIdx.x == 0) {
    ptx::cp_async_bulk_tensor(
        ptx::space_global, ptx::space_shared, &value_cache,
        {0, 0, pos % PAGE_TOKENS, cache_layer, page}, loc);
    ptx::cp_async_bulk_commit_group();
    ptx::cp_async_bulk_wait_group_read(ptx::n32_t<0>{});
  }
}

// Fused QK-RoPE + KV scatter. One CTA per batch row applies rotary position
// embeddings to the query (in place) and the key, optionally RMS-normalizes
// both per head, then stages the rotated key and the value into shared memory
// and writes each into its paged KV-cache slot with a TMA store. This collapses
// the previous three kernels (rope on Q, scatter_key with rope on K,
// scatter_value on V) and their inter-stream synchronization into one launch.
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
    const __grid_constant__ CUtensorMap key_cache,
    const __grid_constant__ CUtensorMap value_cache) {
  constexpr usize DIM = HEAD_DIM / 2;
  constexpr usize Q_PAIRS = Q_SIZE / 2;
  constexpr usize KV_PAIRS = KV_SIZE / 2;

  const usize batch = blockIdx.y;
  const usize pos = params[batch].position;
  const usize slot = params[batch].cache_slot;
  const u64 page = CONF.get_page(
      pos,
      &page_alloc_map[slot * div_ceil(MAX_POSITION_EMBEDDINGS, PAGE_TOKENS)]);

  // --- Query RoPE (rotated in place, written back to `q`). ---
  for (usize x = threadIdx.x; x < Q_PAIRS; x += blockDim.x) {
    f32x2 z = rope_rotate_single<HEAD_DIM>(x, batch, q, q_stride, emb,
                                                   params);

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

  __shared__ __align__(256) bf16x2 key_loc[KV_PAIRS];
  __shared__ __align__(256) V_T value_loc[KV_SIZE];

  // --- Key RoPE staged into shared memory. ---
  for (usize x = threadIdx.x; x < KV_PAIRS; x += blockDim.x) {
    f32x2 z = rope_rotate_single<HEAD_DIM>(x, batch, k, k_stride, emb,
                                                    params);
    key_loc[x] = __float22bfloat162_rn(z);
  }

  // --- Value copied into shared memory. ---
  for (usize x = threadIdx.x; x < KV_SIZE; x += blockDim.x)
    value_loc[x] = v[batch * v_stride + x];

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

  ptx::fence_proxy_async(ptx::space_shared);
  __syncthreads();

  if (threadIdx.x == 0) {
    ptx::cp_async_bulk_tensor(ptx::space_global, ptx::space_shared, &key_cache,
                              {0, 0, pos % PAGE_TOKENS, cache_layer, page},
                              key_loc);
    ptx::cp_async_bulk_tensor(ptx::space_global, ptx::space_shared,
                              &value_cache,
                              {0, 0, pos % PAGE_TOKENS, cache_layer, page},
                              value_loc);
    ptx::cp_async_bulk_commit_group();
    ptx::cp_async_bulk_wait_group_read(ptx::n32_t<0>{});
  }
}
