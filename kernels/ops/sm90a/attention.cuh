// Infire inference.cu lines 2235–2794, pinned fork. See THIRD_PARTY_NOTICES.md.
// Algorithm is from cutlass
__device__ __forceinline__ usize swizzle128(usize offset) {
  constexpr usize BBits = 3;
  constexpr usize MBase = 4;
  constexpr usize SShift = BBits;

  constexpr usize bit_msk = (1 << BBits) - 1;
  constexpr usize yyy_msk = bit_msk << (MBase + SShift);

  return offset ^ ((offset & yyy_msk) >> SShift);
}

__device__ constexpr usize div_ceil(usize a, usize b) {
  return (a % b != 0) ? (a / b + 1) : (a / b);
}

template <usize D, usize HEAD_TILES, usize HEAD_DIM, usize BN, usize K,
          class OutputTile>
__device__ __forceinline__ void
copy_attention_output_tile(WgmmaAcc<f32, 64, BN> (&acc)[HEAD_TILES],
                           OutputTile &out) {
  if constexpr (D < HEAD_TILES) {
    acc[D].template copy_to_rows<HEAD_DIM, BN, Swizzle::None, Majority::MN, D * K>(out);
    copy_attention_output_tile<D + 1, HEAD_TILES, HEAD_DIM, BN, K>(acc, out);
  }
}

template <class QueryTile, class KeyTile, class ValueTile, usize ATTN_HEADS,
          usize KV_HEADS, usize HEAD_DIM, usize MAX_POS, usize BN, bool PREFILL,
          usize Q_SIZE = 2, usize K = 64, usize BM = 64,
          AttentionLayerConfig CONF>
__device__ __forceinline__ void
do_attention(const TmaMap<QueryTile> &query_t, const TmaMap<KeyTile> &keys_t,
             const TmaMap<ValueTile> &values_t, const f32 &head_dim_rsqrt,
             usize batch_pos, usize pos_start, usize pos_end, usize cache_len,
             usize cache_slot, u32 *__restrict__ page_alloc_map,
             usize cache_layer) {
  extern __shared__ __align__(256) u8 smem[];

  constexpr usize WGMMA_TILES = BN == 8 ? 1 : BN / 16;
  constexpr usize WGMMA_TILE_SZ = BN == 8 ? 4 : 8;

  constexpr usize HEAD_RATIO = ATTN_HEADS / KV_HEADS;
  constexpr usize HEAD_TILES = HEAD_DIM / K;
  constexpr usize POS_PER_ITER = K;
  // Tokens packed per block. Derived from the query tile chosen by the host
  // launcher (`prefill_tiling`) so the host is the single source of truth: the
  // query StackedTile has `query_rows = BATCH_PER_ITER * HEAD_RATIO` rows.
  constexpr usize BATCH_PER_ITER = PREFILL ? QueryTile::nm_dim / HEAD_RATIO : 1;

  static_assert(QueryTile::k_dim == K);
  static_assert(QueryTile::nm_dim == BATCH_PER_ITER * HEAD_RATIO);
  static_assert(QueryTile::swizzle == Swizzle::Swizzle128B);
  static_assert(QueryTile::majority == Majority::K);
  static_assert(ValueTile::k_dim == K);
  static_assert(ValueTile::nm_dim == K);
  static_assert(ValueTile::swizzle == Swizzle::Swizzle128B);
  static_assert(ValueTile::majority == Majority::MN);

  u32 *__restrict__ slot_page_map =
      &page_alloc_map[cache_slot * div_ceil(MAX_POS, PAGE_TOKENS)];

  constexpr usize query_tile_size =
      BATCH_PER_ITER * HEAD_RATIO * HEAD_DIM * sizeof(bf16);
  constexpr usize key_tile_size = POS_PER_ITER * HEAD_DIM * sizeof(bf16);
  constexpr usize values_tile_size = POS_PER_ITER * HEAD_DIM * sizeof(bf16);

  using ScoreTile = SharedMemoryTile<bf16, BM, BN, Swizzle::None, Majority::MN>;
  using OutputTile =
      SharedMemoryTile<bf16, HEAD_DIM, BN, Swizzle::None, Majority::MN>;
  using WgmmaKTile =
      SharedMemoryTile<bf16, K, BM, Swizzle::Swizzle128B, Majority::K>;
  using WgmmaVTile =
      SharedMemoryTile<bf16, K, K, Swizzle::Swizzle128B, Majority::MN>;
  using WgmmaNTile =
      SharedMemoryTile<bf16, K, BN, Swizzle::Swizzle128B, Majority::K>;

  static_assert(KeyTile::k_dim == WgmmaKTile::k_dim);
  static_assert(KeyTile::nm_dim == WgmmaKTile::nm_dim);
  static_assert(KeyTile::swizzle == WgmmaKTile::swizzle);
  static_assert(KeyTile::majority == WgmmaKTile::majority);
  static_assert(QueryTile::tx_bytes * HEAD_TILES <= OutputTile::tx_bytes);
  static_assert(sizeof(KeyTile) == KeyTile::tx_bytes);
  static_assert(sizeof(ValueTile) == ValueTile::tx_bytes);
  static_assert(KeyTile::tx_bytes * HEAD_TILES == key_tile_size);
  static_assert(ValueTile::tx_bytes * HEAD_TILES == values_tile_size);

  union QueryOutputSMem {
    bf16 query[HEAD_TILES][QueryTile::elem_count];
    OutputTile output;
  };

  union KeyScoreSMem {
    KeyTile keys[HEAD_TILES];
    ScoreTile scores;
  };

  struct AttentionSMem {
    QueryOutputSMem query_output;
    ValueTile values[Q_SIZE][HEAD_TILES];
    KeyScoreSMem key_score[Q_SIZE];
    f32 rescale[BATCH_PER_ITER * HEAD_RATIO];
    f32 running_norm[BATCH_PER_ITER * HEAD_RATIO];
    bf16 max[BATCH_PER_ITER * HEAD_RATIO];
  };

  AttentionSMem &shared = *reinterpret_cast<AttentionSMem *>(smem);

  f32 *rescale = shared.rescale;
  f32 *running_norm = shared.running_norm;
  bf16 *max = shared.max;

  __shared__ Barrier tile_full[Q_SIZE];
  __shared__ Barrier tile_empty[Q_SIZE];
  __shared__ Barrier score_ready[Q_SIZE];

  auto warpgroup = cg::tiled_partition<128>(cg::this_thread_block());

  bool producer = warpgroup.meta_group_rank() == 2;
  bool writer = warpgroup.meta_group_rank() == 1;
  bool scorer = warpgroup.meta_group_rank() == 0;

  usize tid = warpgroup.thread_rank();

  usize kv_head = blockIdx.x;
  usize attn_head = kv_head * HEAD_RATIO;
  f32 softmax_scale = head_dim_rsqrt * 1.4426950408889634f;

  if (threadIdx.x == 0) {
    for (usize i = 0; i < Q_SIZE; i++) {
      tile_full[i].init(1);
      tile_empty[i].init(128);
      score_ready[i].init(128);
    }

    async_proxy_fence_shared();
  }

  __syncthreads();

  usize pos = pos_start;

  if (producer) {
    warpgroup_reg_dealloc<24>();

    i32 parity = 0;

    for (usize q = 0; q < Q_SIZE; q++)
      tile_empty[q].arrive();

    if (tid != 0)
      return;

    u32 page = CONF.get_page(pos, slot_page_map);

    tile_full[0].arrive_expect_tx_relaxed(query_tile_size + key_tile_size +
                                          values_tile_size);

    tile_empty[0].wait_parity(parity);

    // The query is loaded only once

    for (usize d = 0; d < HEAD_TILES; d++)
      query_t.load_async(shared.query_output.query[d], tile_full[0], d * 64,
                         attn_head, batch_pos);

    for (usize d = 0; d < HEAD_TILES; d++)
      keys_t.load_async(shared.key_score[0].keys[d].raw_data(), tile_full[0],
                        d * 64, kv_head, pos % PAGE_TOKENS, cache_layer, page);

    for (usize d = 0; d < HEAD_TILES; d++)
      values_t.load_async(shared.values[0][d].raw_data(), tile_full[0], d * K,
                          kv_head, pos % PAGE_TOKENS, cache_layer, page);

    for (pos += POS_PER_ITER; pos < pos_end; pos += POS_PER_ITER) {
      usize q = ((pos - pos_start) / POS_PER_ITER) % Q_SIZE;

      if (q == 0)
        parity ^= 1;

      tile_empty[q].wait_parity(parity);

      u32 page = CONF.get_page(pos, slot_page_map);

      tile_full[q].arrive_expect_tx_relaxed(key_tile_size + values_tile_size);

      for (usize d = 0; d < HEAD_TILES; d++)
        keys_t.load_async(shared.key_score[q].keys[d].raw_data(), tile_full[q],
                          d * 64, kv_head, pos % PAGE_TOKENS, cache_layer,
                          page);

      for (usize d = 0; d < HEAD_TILES; d++)
        values_t.load_async(shared.values[q][d].raw_data(), tile_full[q], d * K,
                            kv_head, pos % PAGE_TOKENS, cache_layer, page);
    }

    return;
  }

  i32 parity = 1;

  // The scorer warpgroup produces the Si = Qi X Ki tiles
  if (scorer) {
    warpgroup_reg_alloc<BN == 8 ? 48 : 128>();

    WgmmaAcc<f32, 64, BN> score_acc;

    for (; pos < pos_end; pos += POS_PER_ITER) {
      usize q = ((pos - pos_start) / POS_PER_ITER) % Q_SIZE;

      if (q == 0)
        parity ^= 1;

      // Wait for indication that tile is full
      tile_full[q].wait_parity(parity);

      wgmma_fence();

      // Each batch produces 64 * HEAD_RATIO scores
      auto &key_tile = shared.key_score[q].keys[0];
      auto &query_tile =
          *reinterpret_cast<WgmmaNTile *>(shared.query_output.query[0]);
      score_acc.template wgmma<true>(key_tile, query_tile);

      for (usize d = 1; d < HEAD_TILES; d++) {
        auto &key_tile = shared.key_score[q].keys[d];
        auto &query_tile =
            *reinterpret_cast<WgmmaNTile *>(shared.query_output.query[d]);
        score_acc.template wgmma<false>(key_tile, query_tile);
      }

      wgmma_commit();
      wgmma_wait<0>();

      __barrier_sync_count(warpgroup.meta_group_rank(), 128);

      auto &scores_tile = shared.key_score[q].scores;
      score_acc.copy_to(scores_tile);

      score_ready[q].arrive();
    }

    return;
  }

  if (writer) {
    warpgroup_reg_alloc<BN == 8 ? 48 : 128>();

    WgmmaAcc<f32, 64, BN> pv_acc[HEAD_TILES];

    usize warp_offset = cg::tiled_partition<32>(warpgroup).meta_group_rank();

    for (usize d = 0; d < HEAD_TILES; d++)
      pv_acc[d].clear();

    if (tid < HEAD_RATIO * BATCH_PER_ITER) {
      max[tid] = neg_inf_value<bf16>();
      running_norm[tid] = 0.0;
    }

    __barrier_sync_count(warpgroup.meta_group_rank(), 128);

    for (; pos < pos_end; pos += POS_PER_ITER) {
      usize q = ((pos - pos_start) / POS_PER_ITER) % Q_SIZE;

      if (q == 0)
        parity ^= 1;

      bf16 *scores = shared.key_score[q].scores.raw_data();

      score_ready[q].wait_parity(parity);

      // At this stage dout contains HEAD_RATIO (up to 8) X POS_PER_ITER of the
      // QK tile, perfrom local max and store

      bool unpadded_tile =
          cache_len - pos >=
          POS_PER_ITER + BATCH_PER_ITER; // Tile is fully utilized and does
                                         // not require masking/padding

      if (unpadded_tile) {
        for (usize h = warp_offset; h < HEAD_RATIO * BATCH_PER_ITER; h += 4) {
          // Score for the current head
          bf16 *score = &scores[h * POS_PER_ITER];

          f32 local_norm = 0.0;
          bf16 local_max = max[h];
          bf16 old_max = local_max;

          // Get the new max value so far
          bf16x2 local_max_x2 = make_bfloat162(local_max, local_max);
          for (usize off = tid % 32; off < POS_PER_ITER / 2; off += 32)
            local_max_x2 = __hmax2(local_max_x2, ((bf16x2 *)score)[off]);

          local_max = __hmax(local_max_x2.x, local_max_x2.y);
          local_max = warp_reduce_max(local_max);

          // Online softmax
          for (usize off = tid % 32; off < POS_PER_ITER; off += 32) {
            f32 v = exp2f(
                (__bfloat162float(score[off]) - __bfloat162float(local_max)) *
                softmax_scale);
            score[off] = v;
            local_norm += v;
          }

          local_norm = warp_reduce_sum(local_norm);

          max[h] = local_max;
          f32 prev_norm = running_norm[h];

          __syncwarp();

          f32 rescale_factor =
              exp2f(__bfloat162float(old_max - local_max) * softmax_scale);
          running_norm[h] = rescale_factor * prev_norm + local_norm;
          rescale[h] = rescale_factor;
        }
      } else {
        for (usize h = warp_offset; h < HEAD_RATIO * BATCH_PER_ITER; h += 4) {
          usize left = min(POS_PER_ITER, (cache_len - (h / HEAD_RATIO) - pos));

          if (left == 0)
            break;

          // Score for the current head
          bf16 *score = &scores[h * POS_PER_ITER];

          f32 local_norm = 0.0;
          bf16 local_max = max[h];
          bf16 old_max = local_max;

          usize off = tid % 32;

          bool warp_leader = off == 0;

          for (; off < left; off += 32) {
            bf16 v = score[off];
            local_max = __hmax(local_max, v);
          }

          local_max = warp_reduce_max(local_max);

          for (off = tid % 32; off < left; off += 32) {
            f32 v = exp2f(
                (__bfloat162float(score[off]) - __bfloat162float(local_max)) *
                softmax_scale);
            score[off] = v;
            local_norm += v;
          }

          for (; off < POS_PER_ITER; off += 32)
            score[off] = 0.0;

          local_norm = warp_reduce_sum(local_norm);

          if (warp_leader) {
            max[h] = local_max;
            f32 rescale_factor =
                exp2f(__bfloat162float(old_max - local_max) * softmax_scale);
            running_norm[h] = rescale_factor * running_norm[h] + local_norm;
            rescale[h] = rescale_factor;
          }
        }
      }

      const usize score_base =
          static_cast<u32>(__cvta_generic_to_shared(scores));
      const usize swizzled_offset =
          (swizzle128(score_base + tid * 8) - score_base) / 8;

      __barrier_sync_count(warpgroup.meta_group_rank(), 128);

      // Perform manual swizzle for wgmma
      f32x2 swizzled_scores[BN / 8];

      for (usize i = 0; i < BN / 8; i++)
        swizzled_scores[i] = ((f32x2 *)scores)[tid + 128 * i];

      for (usize d = 0; d < HEAD_TILES; d++) {
        for (usize w = 0; w < WGMMA_TILES; w++) {
          usize wgmma_reg_idx = (tid % 4) * 2 + w * 16;
          f32 local_rescale0 = rescale[wgmma_reg_idx];
          f32 local_rescale1 = rescale[wgmma_reg_idx + 1];

          f32 *acc = pv_acc[d].data_ptr() + w * WGMMA_TILE_SZ;
          acc[0] *= local_rescale0;
          acc[1] *= local_rescale1;
          acc[2] *= local_rescale0;
          acc[3] *= local_rescale1;

          if constexpr (WGMMA_TILE_SZ > 4) {
            f32 local_rescale2 = rescale[wgmma_reg_idx + 8];
            f32 local_rescale3 = rescale[wgmma_reg_idx + 9];

            acc[4] *= local_rescale2;
            acc[5] *= local_rescale3;
            acc[6] *= local_rescale2;
            acc[7] *= local_rescale3;
          }
        }
      }

      __syncwarp();

      for (usize i = 0; i < BN / 8; i++)
        ((f32x2 *)scores)[swizzled_offset + 128 * i] = swizzled_scores[i];

      async_proxy_fence_shared();

      wgmma_fence();

      for (usize d = 0; d < HEAD_TILES; d++) {
        auto &value_tile = shared.values[q][d];
        auto &prob_tile = *reinterpret_cast<WgmmaNTile *>(scores);
        pv_acc[d].template wgmma<false>(value_tile, prob_tile);
      }

      wgmma_commit();
      wgmma_wait<0>();

      tile_empty[q].arrive();
    }

    // Final normalization
    for (usize d = 0; d < HEAD_TILES; d++) {
      for (usize w = 0; w < WGMMA_TILES; w++) {
        usize wgmma_reg_idx = (tid % 4) * 2 + w * 16;
        f32 local_rescale0 = running_norm[wgmma_reg_idx];
        f32 local_rescale1 = running_norm[wgmma_reg_idx + 1];

        f32 *acc = pv_acc[d].data_ptr() + w * WGMMA_TILE_SZ;
        acc[0] /= local_rescale0;
        acc[1] /= local_rescale1;
        acc[2] /= local_rescale0;
        acc[3] /= local_rescale1;

        if constexpr (WGMMA_TILE_SZ > 4) {
          f32 local_rescale2 = running_norm[wgmma_reg_idx + 8];
          f32 local_rescale3 = running_norm[wgmma_reg_idx + 9];

          acc[4] /= local_rescale2;
          acc[5] /= local_rescale3;
          acc[6] /= local_rescale2;
          acc[7] /= local_rescale3;
        }
      }
    }

    __barrier_sync_count(warpgroup.meta_group_rank(), 128);

    auto &output_tile = shared.query_output.output;
    copy_attention_output_tile<0, HEAD_TILES, HEAD_DIM, BN, K>(pv_acc,
                                                               output_tile);
  }
}

template <class AttnTile, class QueryTile, class KeyTile, class ValueTile,
          usize ATTN_HEADS, usize KV_HEADS, usize HEAD_DIM, usize MAX_POS,
          usize BN = 8, usize Q_SIZE = 2, usize K = 64, usize BM = 64,
          bool PREFILL = false, AttentionLayerConfig CONF>
  requires(!PREFILL)
__global__ __launch_bounds__(2 * 128 + 128, 1) void flash_attention(
    const __grid_constant__ TmaMap<AttnTile> attn_t,
    const __grid_constant__ TmaMap<QueryTile> query_t,
    const __grid_constant__ TmaMap<KeyTile> keys_t,
    const __grid_constant__ TmaMap<ValueTile> values_t,
    const __grid_constant__ f32 head_dim_rsqrt,
    PromptParams *__restrict__ const params, u32 *__restrict__ page_alloc_map,
    usize cache_layer) {
  extern __shared__ __align__(256) u8 smem[];

  constexpr usize HEAD_RATIO = ATTN_HEADS / KV_HEADS;

  usize batch_pos = blockIdx.y;
  usize cache_len = params[batch_pos].position + 1;
  usize cache_slot = params[batch_pos].cache_slot;

  // Chunked attention starts the scan at the chunk boundary; full attention
  // scans from 0.
  usize pos_start;
  usize pos_end = cache_len;
  if constexpr (CONF.chunk_size != 0) {
    usize position = params[batch_pos].position;
    pos_start = position - position % CONF.chunk_size;
  } else {
    pos_start = 0;
  }

  do_attention<QueryTile, KeyTile, ValueTile, ATTN_HEADS, KV_HEADS, HEAD_DIM,
               MAX_POS, BN, false, Q_SIZE, K, BM, CONF>(
      query_t, keys_t, values_t, head_dim_rsqrt, batch_pos, pos_start, pos_end,
      cache_len, cache_slot, page_alloc_map, cache_layer);

  if (threadIdx.x / 128 == 1) {
    async_proxy_fence_shared();
    cg::tiled_partition<128>(cg::this_thread_block()).sync();

    usize kv_head = blockIdx.x;
    usize attn_head = kv_head * HEAD_RATIO;

    if (threadIdx.x % 128 == 0) {
      attn_t.store_async(smem, 0, attn_head, batch_pos);
      tma_store_commit();
      tma_store_wait_read<0>();
    }
  }
}

template <class AttnTile, class QueryTile, class KeyTile, class ValueTile,
          usize ATTN_HEADS, usize KV_HEADS, usize HEAD_DIM, usize MAX_POS,
          usize BN = 64, usize Q_SIZE = 3, usize K = 64, usize BM = 64,
          bool PREFILL = true, AttentionLayerConfig CONF>
__global__ __launch_bounds__(2 * 128 + 128, 1) void flash_attention(
    const __grid_constant__
        PretiledTmaMap<AttnTile, BN / (ATTN_HEADS / KV_HEADS)>
            attn_t,
    const __grid_constant__ TmaMap<QueryTile> query_t,
    const __grid_constant__ TmaMap<KeyTile> keys_t,
    const __grid_constant__ TmaMap<ValueTile> values_t,
    const __grid_constant__ f32 head_dim_rsqrt,
    const PrefillInstruction *__restrict__ params,
    u32 *__restrict__ page_alloc_map, const __grid_constant__ usize cache_layer)
  requires(PREFILL)
{
  extern __shared__ __align__(256) u8 smem[];

  usize prefill_pos = blockIdx.y;
  usize len = prefill_len(params[prefill_pos]);
  usize cache_len = params[prefill_pos].position + len;
  usize cache_slot = params[prefill_pos].cache_slot;
  usize batch_pos = params[prefill_pos].batch_pos;

  usize pos_start;
  if constexpr (CONF.chunk_size != 0) {
    usize position = params[prefill_pos].position;
    pos_start = position - position % CONF.chunk_size;
  } else {
    pos_start = 0;
  }

  do_attention<QueryTile, KeyTile, ValueTile, ATTN_HEADS, KV_HEADS, HEAD_DIM,
               MAX_POS, BN, true, Q_SIZE, K, BM, CONF>(
      query_t, keys_t, values_t, head_dim_rsqrt, batch_pos, pos_start,
      cache_len, cache_len, cache_slot, page_alloc_map, cache_layer);

  if (threadIdx.x / 128 == 1) {
    async_proxy_fence_shared();
    cg::tiled_partition<128>(cg::this_thread_block()).sync();

    usize kv_head = blockIdx.x;
    usize attn_head = kv_head * (ATTN_HEADS / KV_HEADS);

    if (threadIdx.x % 128 == 0) {
      attn_t.tiles[len - 1].store_async(smem, 0, attn_head, batch_pos);
      tma_store_commit();
      tma_store_wait_read<0>();
    }
  }
}
