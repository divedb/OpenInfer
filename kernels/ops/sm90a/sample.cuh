// Infire inference.cu lines 3810–4523, pinned fork. See THIRD_PARTY_NOTICES.md.
template <usize VOCAB_SIZE, usize TP_LOGITS_COLS>
__device__ inline usize logit_offset(const usize batch, const usize vocab_idx) {
  if constexpr (TP_LOGITS_COLS != VOCAB_SIZE) {
    usize shard = vocab_idx / TP_LOGITS_COLS;
    usize col = vocab_idx % TP_LOGITS_COLS;
    usize shard_stride = gridDim.y * TP_LOGITS_COLS;
    return shard * shard_stride + batch * TP_LOGITS_COLS + col;
  }

  return batch * VOCAB_SIZE + vocab_idx;
}

template <typename T, usize VOCAB_SIZE, usize TP_LOGITS_COLS>
__device__ inline T read_logit(const T *__restrict__ logits, const usize batch,
                               const usize vocab_idx) {
  return logits[logit_offset<VOCAB_SIZE, TP_LOGITS_COLS>(batch, vocab_idx)];
}

template <typename T, usize VOCAB_SIZE, usize TP_LOGITS_COLS>
__device__ inline void write_logit(T *__restrict__ logits, const usize batch,
                                   const usize vocab_idx, const T value) {
  logits[logit_offset<VOCAB_SIZE, TP_LOGITS_COLS>(batch, vocab_idx)] = value;
}

template <typename T, usize SAMPLE_CLUSTER_SIZE, usize VOCAB_SIZE,
          usize TP_LOGITS_COLS>
__device__ void sample_argmax(u32 *__restrict__ tokens,
                              const T *__restrict__ logits,
                              PromptParams *__restrict__ params) {
  usize x = blockIdx.x * blockDim.x + threadIdx.x;
  usize y = blockIdx.y;

  T max_val = read_logit<T, VOCAB_SIZE, TP_LOGITS_COLS>(logits, y, 0);
  usize max_idx = 0;

  for (usize offset = x; offset < VOCAB_SIZE;
       offset += gridDim.x * blockDim.x) {
    T logit = read_logit<T, VOCAB_SIZE, TP_LOGITS_COLS>(logits, y, offset);
    if (logit > max_val) {
      max_val = logit;
      max_idx = offset;
    }
  }

  max_val = block_reduce_argmax(max_val, &max_idx);

  // If part of a cluster.
  if (gridDim.x > 1) {
    cg::cluster_group g = cg::this_cluster();

    __shared__ T cluster_max;
    __shared__ usize cluster_idx;

    if (threadIdx.x == 0) {
      cluster_max = max_val;
      cluster_idx = max_idx;
    }

    g.sync();

    if (threadIdx.x == 0 && blockIdx.x == 0) {
      for (usize rank = 0; rank < gridDim.x; rank++) {
        T other_max = *g.map_shared_rank(&cluster_max, rank);
        usize other_idx = *g.map_shared_rank(&cluster_idx, rank);

        if (other_max == max_val) {
          max_idx = min(max_idx, other_idx);
        } else if (other_max > max_val) {
          max_val = other_max;
          max_idx = other_idx;
        }
      }
    }

    g.sync();
  }

  if (threadIdx.x == 0 && blockIdx.x == 0) {
    tokens[y] = max_idx;
    params[y].token = max_idx;
  }
}

__device__ inline u16 bf16_to_radix_key(bf16 f) {
  u16 key = *(u16 *)&f;
  return (key & 0x8000) ? ~key : key ^ 0x8000;
}

template <typename T, usize SLICE_SIZE>
__device__ void distributed_prefix_sum(T *data) {
  __shared__ T max[32];

  cg::cluster_group cluster = cg::this_cluster();

  cluster.sync();

  // Perform prefix sum on the data in place
  usize lane_id = threadIdx.x % 32;

  for (usize offset = 0; offset < SLICE_SIZE; offset += blockDim.x) {
    // Sum at the warp level
    T v = 0;

    if (offset + threadIdx.x < SLICE_SIZE)
      v = data[offset + threadIdx.x];

    for (usize i = 1; i <= 32; i *= 2) {
      T t = __shfl_up_sync(0xffffffff, v, i);
      if (lane_id >= i)
        v += t;
    }

    if (offset + threadIdx.x < SLICE_SIZE)
      data[offset + threadIdx.x] = v;

    __syncthreads();

    // Sum at the CTA level
    if (threadIdx.x < 32) {
      T v = 0;

      if (offset + lane_id * 32 + 31 < SLICE_SIZE)
        v = data[offset + lane_id * 32 + 31];

      for (usize i = 1; i <= 32; i *= 2) {
        T t = __shfl_up_sync(0xffffffff, v, i);
        if (lane_id >= i)
          v += t;
      }

      max[lane_id] = v;
    }

    __syncthreads();

    // Add CTA level max
    if (threadIdx.x >= 32 && offset + threadIdx.x < SLICE_SIZE)
      data[offset + threadIdx.x] += max[threadIdx.x / 32 - 1];

    __syncthreads();
  }

  // Sum at the slice level
  usize n_slices = (SLICE_SIZE + 1023) / blockDim.x;

  if (threadIdx.x < n_slices) {
    T v = 0;

    if ((lane_id + 1) * blockDim.x - 1 < SLICE_SIZE)
      v = data[(lane_id + 1) * blockDim.x - 1];

    u32 mask = (1 << n_slices) - 1;

    for (usize i = 1; i <= n_slices; i *= 2) {
      T t = __shfl_up_sync(mask, v, i);
      if (lane_id >= i)
        v += t;
    }

    max[lane_id] = v;
  }

  __syncthreads();

  // Add slice level max

  for (usize offset = 1; offset < n_slices; offset++) {
    if (offset * blockDim.x + threadIdx.x < SLICE_SIZE)
      data[offset * blockDim.x + threadIdx.x] += max[offset - 1];
  }

  __syncthreads();

  // Record this block's total (= prefix of the last element) for the
  // cross-block carry below. Computing it from `data[SLICE_SIZE - 1]` is
  // correct for any SLICE_SIZE, including SLICE_SIZE < blockDim and partial
  // trailing chunks, where the slice-level scan above would otherwise miss the
  // tail.
  if (threadIdx.x == 0)
    max[n_slices - 1] = data[SLICE_SIZE - 1];

  cluster.sync();

  // Add cluster level max

  for (usize c = 0; c < blockIdx.x; c++) {
    T other_max = *cluster.map_shared_rank(&max[n_slices - 1], c);

    for (usize offset = 0; offset < n_slices; offset++) {
      if (offset * blockDim.x + threadIdx.x < SLICE_SIZE)
        data[offset * blockDim.x + threadIdx.x] += other_max;
    }
  }

  cluster.sync();
}

// Because the logits are only 16-bit, we can use counting sort to sort them
// as this fits neatly into distributed shared memory and is faster (and
// stabler) than parallel radix sort.
template <usize SAMPLE_CLUSTER_SIZE, usize VOCAB_SIZE, usize TP_LOGITS_COLS>
__device__ void counting_sort(const bf16 *logits, const usize batch,
                              bf16 *sorted_logits, u32 *sorted_indices,
                              u32 *buckets) {
  const usize SLICE_SIZE = VOCAB_SIZE / SAMPLE_CLUSTER_SIZE;
  const usize BUCKET_SLICE_SIZE = (64 * 1024) / SAMPLE_CLUSTER_SIZE;

  static_assert(BUCKET_SLICE_SIZE % 32 == 0);

  cg::cluster_group cluster = cg::this_cluster();

  const usize x = blockIdx.x * blockDim.x + threadIdx.x;

  // Initialize the buckets to zero
  for (usize offset = threadIdx.x; offset < BUCKET_SLICE_SIZE;
       offset += blockDim.x)
    buckets[offset] = 0;

  cluster.sync();

  // For each possible value, count the number of occurrences in distributed
  // shared buckets
  for (usize offset = x; offset < VOCAB_SIZE;
       offset += gridDim.x * blockDim.x) {
    u16 key = bf16_to_radix_key(
        read_logit<bf16, VOCAB_SIZE, TP_LOGITS_COLS>(logits, batch, offset));

    u32 key_slice = key / BUCKET_SLICE_SIZE;
    u32 key_offset = key % BUCKET_SLICE_SIZE;

    atomicAdd(cluster.map_shared_rank(&buckets[key_offset], key_slice), 1);
  }

  distributed_prefix_sum<u32, BUCKET_SLICE_SIZE>(buckets);

  // Finally sort the values in distributed shared memory

  for (usize offset = x; offset < VOCAB_SIZE;
       offset += gridDim.x * blockDim.x) {
    bf16 logit =
        read_logit<bf16, VOCAB_SIZE, TP_LOGITS_COLS>(logits, batch, offset);
    u16 key = bf16_to_radix_key(logit);

    u32 key_slice = key / BUCKET_SLICE_SIZE;
    u32 key_offset = key % BUCKET_SLICE_SIZE;

    // Position is in reversed order (descending)
    u32 sorted_position =
        VOCAB_SIZE -
        atomicSub(cluster.map_shared_rank(&buckets[key_offset], key_slice), 1);

    u32 slice = sorted_position / SLICE_SIZE;
    u32 off = sorted_position % SLICE_SIZE;

    *cluster.map_shared_rank(&sorted_logits[off], slice) = logit;
    *cluster.map_shared_rank(&sorted_indices[off], slice) = offset;
  }

  cluster.sync();
}

// Perform softmax adjusting for temperature. We know the largest logit is the
// first one, so no need to scan for it again, hence "fast". Limit the softmax
// computations to the first `top_k` values.
template <typename T, usize SAMPLE_CLUSTER_SIZE, usize VOCAB_SIZE>
__device__ inline void fast_softmax(T *sorted_logits, const f32 temperature,
                                    const u32 top_k) {
  const usize SLICE_SIZE = VOCAB_SIZE / SAMPLE_CLUSTER_SIZE;

  cg::cluster_group cluster = cg::this_cluster();

  f32 max = __bfloat162float(*cluster.map_shared_rank(&sorted_logits[0], 0)) /
            temperature;
  f32 prob_sum = 0.0;

  cluster.sync();

  usize global_off = blockIdx.x * SLICE_SIZE;

  for (usize off = threadIdx.x; off < SLICE_SIZE && (off + global_off < top_k);
       off += blockDim.x) {
    f32 prob = expf((__bfloat162float(sorted_logits[off]) / temperature) - max);
    prob_sum += prob;
    sorted_logits[off] = __float2bfloat16(prob);
  }

  prob_sum = cluster_reduce_sum<f32, SAMPLE_CLUSTER_SIZE>(prob_sum);

  for (usize off = threadIdx.x; off < SLICE_SIZE && (off + global_off < top_k);
       off += blockDim.x) {
    sorted_logits[off] =
        __float2bfloat16(__bfloat162float(sorted_logits[off]) / prob_sum);
  }

  __syncthreads();
}

template <typename T, usize VOCAB_SIZE, usize TP_LOGITS_COLS>
__device__ void apply_penalties(T *__restrict__ logits,
                                u32 *__restrict__ frequencies,
                                f32 presence_penalty, f32 repetition_penalty,
                                f32 frequency_penalty, const usize batch) {
  for (usize offset = blockIdx.x * blockDim.x + threadIdx.x;
       offset < VOCAB_SIZE; offset += gridDim.x * blockDim.x) {
    u32 count = frequencies[offset];

    if (count == 0) {
      continue;
    }

    f32 logit =
        read_logit<T, VOCAB_SIZE, TP_LOGITS_COLS>(logits, batch, offset);

    if (logit <= 0.0)
      logit *= repetition_penalty;
    else
      logit /= repetition_penalty;

    f32 new_logit = logit - f32(count) * frequency_penalty - presence_penalty;

    write_logit<T, VOCAB_SIZE, TP_LOGITS_COLS>(logits, batch, offset,
                                               __float2bfloat16(new_logit));
  }
}

template <typename T, usize SAMPLE_CLUSTER_SIZE, usize VOCAB_SIZE,
          usize TP_LOGITS_COLS>
__global__ __cluster_dims__(SAMPLE_CLUSTER_SIZE, 1,
                            1) void sample(u32 *__restrict__ tokens,
                                           T *__restrict__ logits,
                                           PromptParams *__restrict__ params,
                                           u32 *__restrict__ frequencies) {
  const usize SLICE_SIZE = VOCAB_SIZE / SAMPLE_CLUSTER_SIZE;

  static_assert(VOCAB_SIZE % SAMPLE_CLUSTER_SIZE == 0);

  cg::cluster_group cluster = cg::this_cluster();

  // Lay the u32 arrays out first so they stay 4-byte aligned from the
  // 256-aligned base; the bf16 array goes last. Placing bf16 first would put
  // the following u32 arrays at a 2-byte offset whenever SLICE_SIZE is odd
  // (e.g. an odd per-rank shard slice), triggering CUDA_ERROR_MISALIGNED_ADDRESS.
  extern __shared__ __align__(256) u8 smem[];
  u32 *sorted_indices = reinterpret_cast<u32 *>(smem);
  u32 *buckets = reinterpret_cast<u32 *>(smem + SLICE_SIZE * sizeof(u32));
  bf16 *sorted_logits = reinterpret_cast<bf16 *>(
      smem + (SLICE_SIZE + (64 * 1024) / SAMPLE_CLUSTER_SIZE) * sizeof(u32));

  const usize y = blockIdx.y;

  f32 temperature = params[y].temperature;
  u32 top_k = min(params[y].top_k, (u32)VOCAB_SIZE);

  if (params[y].skip_sampling == 1)
    return;

  if (temperature == 0.0 || top_k < 2)
    return sample_argmax<T, SAMPLE_CLUSTER_SIZE, VOCAB_SIZE, TP_LOGITS_COLS>(
        tokens, logits, params);

  // Clamp the temperature minimal value to prevent numerical errors
  temperature = max(temperature, MIN_TEMP);

  if (params[y].use_penalties) {
    apply_penalties<T, VOCAB_SIZE, TP_LOGITS_COLS>(
        logits, &frequencies[params[y].cache_slot * VOCAB_SIZE],
        params[y].presence_penalty, params[y].repetition_penalty,
        params[y].frequency_penalty, y);

    cg::this_cluster().sync();
  }

  // Perform sort so logits are ordered from most to least probable
  counting_sort<SAMPLE_CLUSTER_SIZE, VOCAB_SIZE, TP_LOGITS_COLS>(
      logits, y, sorted_logits, sorted_indices, buckets);

  // Perform softmax on the first top_k logits (top_k defaults to u32::MAX)
  fast_softmax<T, SAMPLE_CLUSTER_SIZE, VOCAB_SIZE>(sorted_logits, temperature,
                                                   top_k);

  // Compute accumulative distribution
  distributed_prefix_sum<T, SLICE_SIZE>(sorted_logits);

  // Finally find the largest position such that its cumulative probability <
  // top_p
  bf16 thresh = __float2bfloat16(params[y].rand * params[y].top_p);

  u32 max_idx = 0;
  usize global_off = blockIdx.x * SLICE_SIZE;

  for (usize offset = threadIdx.x;
       offset < SLICE_SIZE && (offset + global_off < top_k);
       offset += blockDim.x) {
    T prob = sorted_logits[offset];
    if (prob < thresh) {
      max_idx = offset;
    }
  }

  max_idx = cluster_reduce_max<u32, SAMPLE_CLUSTER_SIZE>(max_idx);

  if (threadIdx.x == 0 && blockIdx.x == 0) {

    u32 idx_slice = max_idx / SLICE_SIZE;
    u32 idx_offset = max_idx % SLICE_SIZE;

    u32 out_token =
        *cluster.map_shared_rank(&sorted_indices[idx_offset], idx_slice);

    tokens[y] = out_token;
    params[y].token = out_token;
  }

  cluster.sync();
}

// ---- Distributed (tensor-parallel) sampling ----
//
// To avoid an all-gather of the full logits onto rank 0, sampling is split into
// two stages. `sample_topk` runs on every TP rank over that rank's vocabulary
// shard: it applies penalties, sorts the shard and writes the local top-K
// candidates (logit + GLOBAL token id) into compact buffers. The small per-rank
// candidate lists are gathered to rank 0 and finalized by `sample_merged`. The
// merge is approximate: only the union of the per-rank top-K participates in the
// softmax / top-p nucleus, which is effectively exact for any realistic top_p.
template <typename T, usize SAMPLE_CLUSTER_SIZE, usize SHARD_COLS, usize TOP_K>
__global__ __cluster_dims__(SAMPLE_CLUSTER_SIZE, 1, 1) void
sample_topk(T *__restrict__ cand_logits, u32 *__restrict__ cand_indices,
            T *__restrict__ logits, PromptParams *__restrict__ params,
            u32 *__restrict__ frequencies,
            const __grid_constant__ u32 rank_offset,
            const __grid_constant__ u32 valid_cols,
            const __grid_constant__ u32 full_vocab_size) {
  const usize SLICE_SIZE = SHARD_COLS / SAMPLE_CLUSTER_SIZE;

  static_assert(SHARD_COLS % SAMPLE_CLUSTER_SIZE == 0);
  static_assert(TOP_K <= SHARD_COLS / SAMPLE_CLUSTER_SIZE,
                "top-K must fit inside the first cluster slice");

  cg::cluster_group cluster = cg::this_cluster();

  // Lay the u32 arrays out first so they stay 4-byte aligned from the
  // 256-aligned base; the bf16 array goes last. Placing bf16 first would put
  // the following u32 arrays at a 2-byte offset whenever SLICE_SIZE is odd
  // (e.g. an odd per-rank shard slice), triggering CUDA_ERROR_MISALIGNED_ADDRESS.
  extern __shared__ __align__(256) u8 smem[];
  u32 *sorted_indices = reinterpret_cast<u32 *>(smem);
  u32 *buckets = reinterpret_cast<u32 *>(smem + SLICE_SIZE * sizeof(u32));
  bf16 *sorted_logits = reinterpret_cast<bf16 *>(
      smem + (SLICE_SIZE + (64 * 1024) / SAMPLE_CLUSTER_SIZE) * sizeof(u32));

  const usize y = blockIdx.y;
  const usize x = blockIdx.x * blockDim.x + threadIdx.x;
  const usize stride = gridDim.x * blockDim.x;

  if (params[y].skip_sampling == 1)
    return;

  f32 temperature = params[y].temperature;
  u32 top_k = min(params[y].top_k, valid_cols);

  // Greedy / argmax path: emit only this rank's single best token.
  if (temperature == 0.0 || top_k < 2) {
    T max_val = read_logit<T, SHARD_COLS, SHARD_COLS>(logits, y, 0);
    usize max_idx = 0;

    for (usize offset = x; offset < valid_cols; offset += stride) {
      T logit = read_logit<T, SHARD_COLS, SHARD_COLS>(logits, y, offset);
      if (logit > max_val) {
        max_val = logit;
        max_idx = offset;
      }
    }

    max_val = block_reduce_argmax(max_val, &max_idx);

    __shared__ T cluster_max;
    __shared__ usize cluster_idx;

    if (threadIdx.x == 0) {
      cluster_max = max_val;
      cluster_idx = max_idx;
    }

    cluster.sync();

    if (blockIdx.x == 0) {
      // Pad the candidate list cooperatively: a serial per-thread fill of
      // TOP_K slots dominated this path at TOP_K=512.
      for (usize i = 1 + threadIdx.x; i < TOP_K; i += blockDim.x) {
        cand_logits[y * TOP_K + i] = min_value<bf16>();
        cand_indices[y * TOP_K + i] = 0;
      }
      if (threadIdx.x == 0) {
        for (usize rank = 0; rank < gridDim.x; rank++) {
          T other_max = *cluster.map_shared_rank(&cluster_max, rank);
          usize other_idx = *cluster.map_shared_rank(&cluster_idx, rank);

          if (other_max == max_val) {
            max_idx = min(max_idx, other_idx);
          } else if (other_max > max_val) {
            max_val = other_max;
            max_idx = other_idx;
          }
        }

        cand_logits[y * TOP_K] = max_val;
        cand_indices[y * TOP_K] = rank_offset + (u32)max_idx;
      }
    }

    cluster.sync();
    return;
  }

  temperature = max(temperature, MIN_TEMP);

  // Mask padding columns (only the last rank has valid_cols < SHARD_COLS).
  for (usize offset = x; offset < SHARD_COLS; offset += stride) {
    if (offset >= valid_cols)
      logits[y * SHARD_COLS + offset] = min_value<bf16>();
  }

  // Apply penalties over the valid shard columns, indexing the replicated
  // full-vocab frequency table at this rank's global offset.
  if (params[y].use_penalties) {
    u32 *freq =
        &frequencies[params[y].cache_slot * full_vocab_size + rank_offset];
    f32 presence = params[y].presence_penalty;
    f32 repetition = params[y].repetition_penalty;
    f32 frequency = params[y].frequency_penalty;

    for (usize offset = x; offset < valid_cols; offset += stride) {
      u32 count = freq[offset];
      if (count == 0)
        continue;

      f32 logit = read_logit<T, SHARD_COLS, SHARD_COLS>(logits, y, offset);

      if (logit <= 0.0)
        logit *= repetition;
      else
        logit /= repetition;

      f32 new_logit = logit - f32(count) * frequency - presence;
      write_logit<T, SHARD_COLS, SHARD_COLS>(logits, y, offset,
                                             __float2bfloat16(new_logit));
    }
  }

  // counting_sort begins with bucket-init + cluster.sync, which also publishes
  // the masking / penalty writes above to the rest of the cluster.
  counting_sort<SAMPLE_CLUSTER_SIZE, SHARD_COLS, SHARD_COLS>(
      logits, y, sorted_logits, sorted_indices, buckets);

  // The top-K positions live entirely in the first cluster slice (block 0).
  if (blockIdx.x == 0) {
    for (usize i = threadIdx.x; i < TOP_K; i += blockDim.x) {
      cand_logits[y * TOP_K + i] = sorted_logits[i];
      cand_indices[y * TOP_K + i] = rank_offset + sorted_indices[i];
    }
  }

  cluster.sync();
}

// Stage 2 (rank 0): finalize sampling over the gathered per-rank candidate
// lists. The gathered buffers are laid out [TP, batch, TOP_K_PER_RANK], which is
// exactly the sharded addressing of `logit_offset<MERGED_N, TOP_K_PER_RANK>`, so
// the existing counting_sort / softmax / prefix-sum machinery can be reused over
// the merged candidate set. `cand_indices` carries the GLOBAL token id for each
// candidate, so the final selection is a single indirection.
template <typename T, usize SAMPLE_CLUSTER_SIZE, usize MERGED_N,
          usize TOP_K_PER_RANK>
__global__ __cluster_dims__(SAMPLE_CLUSTER_SIZE, 1, 1) void
sample_merged(u32 *__restrict__ tokens, T *__restrict__ cand_logits,
              const u32 *__restrict__ cand_indices,
              PromptParams *__restrict__ params) {
  const usize SLICE_SIZE = MERGED_N / SAMPLE_CLUSTER_SIZE;

  static_assert(MERGED_N % SAMPLE_CLUSTER_SIZE == 0);

  cg::cluster_group cluster = cg::this_cluster();

  // Lay the u32 arrays out first so they stay 4-byte aligned from the
  // 256-aligned base; the bf16 array goes last. Placing bf16 first would put
  // the following u32 arrays at a 2-byte offset whenever SLICE_SIZE is odd
  // (e.g. an odd per-rank shard slice), triggering CUDA_ERROR_MISALIGNED_ADDRESS.
  extern __shared__ __align__(256) u8 smem[];
  u32 *sorted_indices = reinterpret_cast<u32 *>(smem);
  u32 *buckets = reinterpret_cast<u32 *>(smem + SLICE_SIZE * sizeof(u32));
  bf16 *sorted_logits = reinterpret_cast<bf16 *>(
      smem + (SLICE_SIZE + (64 * 1024) / SAMPLE_CLUSTER_SIZE) * sizeof(u32));

  const usize y = blockIdx.y;
  const usize x = blockIdx.x * blockDim.x + threadIdx.x;
  const usize stride = gridDim.x * blockDim.x;

  if (params[y].skip_sampling == 1)
    return;

  f32 temperature = params[y].temperature;
  u32 top_k = min(params[y].top_k, (u32)MERGED_N);

  // Greedy / argmax path: pick the candidate with the largest logit (ties go to
  // the smallest global token id, matching the dense argmax path).
  if (temperature == 0.0 || top_k < 2) {
    T max_val = read_logit<T, MERGED_N, TOP_K_PER_RANK>(cand_logits, y, 0);
    u32 max_token =
        cand_indices[logit_offset<MERGED_N, TOP_K_PER_RANK>(y, 0)];

    for (usize offset = x; offset < MERGED_N; offset += stride) {
      T logit = read_logit<T, MERGED_N, TOP_K_PER_RANK>(cand_logits, y, offset);
      u32 token =
          cand_indices[logit_offset<MERGED_N, TOP_K_PER_RANK>(y, offset)];

      if (logit > max_val || (logit == max_val && token < max_token)) {
        max_val = logit;
        max_token = token;
      }
    }

    usize max_idx = max_token;
    max_val = block_reduce_argmax(max_val, &max_idx);
    max_token = (u32)max_idx;

    __shared__ T cluster_max;
    __shared__ u32 cluster_token;

    if (threadIdx.x == 0) {
      cluster_max = max_val;
      cluster_token = max_token;
    }

    cluster.sync();

    if (threadIdx.x == 0 && blockIdx.x == 0) {
      for (usize rank = 0; rank < gridDim.x; rank++) {
        T other_max = *cluster.map_shared_rank(&cluster_max, rank);
        u32 other_token = *cluster.map_shared_rank(&cluster_token, rank);

        if (other_max == max_val) {
          max_token = min(max_token, other_token);
        } else if (other_max > max_val) {
          max_val = other_max;
          max_token = other_token;
        }
      }

      tokens[y] = max_token;
      params[y].token = max_token;
    }

    cluster.sync();
    return;
  }

  temperature = max(temperature, MIN_TEMP);

  // Sort the merged candidates from most to least probable.
  counting_sort<SAMPLE_CLUSTER_SIZE, MERGED_N, TOP_K_PER_RANK>(
      cand_logits, y, sorted_logits, sorted_indices, buckets);

  fast_softmax<T, SAMPLE_CLUSTER_SIZE, MERGED_N>(sorted_logits, temperature,
                                                 top_k);

  distributed_prefix_sum<T, SLICE_SIZE>(sorted_logits);

  bf16 thresh = __float2bfloat16(params[y].rand * params[y].top_p);

  u32 max_idx = 0;
  usize global_off = blockIdx.x * SLICE_SIZE;

  for (usize offset = threadIdx.x;
       offset < SLICE_SIZE && (offset + global_off < top_k);
       offset += blockDim.x) {
    T prob = sorted_logits[offset];
    if (prob < thresh) {
      max_idx = offset + global_off;
    }
  }

  max_idx = cluster_reduce_max<u32, SAMPLE_CLUSTER_SIZE>(max_idx);

  if (threadIdx.x == 0 && blockIdx.x == 0) {
    u32 idx_slice = max_idx / SLICE_SIZE;
    u32 idx_offset = max_idx % SLICE_SIZE;

    // The sorted index is a logical position into the merged candidate set;
    // map it back to a global token via `cand_indices`.
    u32 logical = *cluster.map_shared_rank(&sorted_indices[idx_offset], idx_slice);
    u32 out_token =
        cand_indices[logit_offset<MERGED_N, TOP_K_PER_RANK>(y, logical)];

    tokens[y] = out_token;
    params[y].token = out_token;
  }

  cluster.sync();
}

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
