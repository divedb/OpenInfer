// The SM80 family's sampling. The reference samples with a cluster-wide
// counting sort in distributed shared memory; this family keeps the
// algorithm (penalties, temperature, top-k, the softmax over the kept
// logits, the top-p nucleus and the `rand` draw, the greedy path and
// `skip_sampling`) in one block per row and deviates where the hardware
// differs:
//
// - The 64K-key counting sort histogram lives in a caller-provided global
//   scratch row instead of distributed shared memory, and the sorted order
//   is never materialised: the draw walks the histogram in descending key
//   order and picks the token id last.
// - Keep probabilities in f32. Include the token crossing top-p, then
//   draw from the renormalised nucleus using an inclusive CDF.
// - Equal logits keep ascending token order, so the draw is deterministic
//   (the reference's atomic scatter orders ties arbitrarily); the greedy
//   path breaks ties towards the smallest token id like the reference.
#ifndef SM80_SAMPLE_CUH_
#define SM80_SAMPLE_CUH_

#include "sm80/defs.cuh"

#define MIN_TEMP (1e-2)

constexpr usize SAMPLE_BUCKETS = 64 * 1024;
constexpr usize SAMPLE_THREADS = 1024;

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

__device__ inline u16 bf16_to_radix_key(bf16 f) {
  u16 key = *(u16 *)&f;
  return (key & 0x8000) ? ~key : key ^ 0x8000;
}

__device__ inline f32 radix_key_to_f32(u32 key) {
  const u16 bits = (key & 0x8000) ? (u16)(key ^ 0x8000) : (u16)~key;
  return __bfloat162float(*(const bf16 *)&bits);
}

// Block-wide exclusive prefix sum in thread order; every thread receives
// its prefix and the block total. Deterministic: the combination order
// depends on the thread index only.
template <typename V>
__device__ V block_exclusive_scan(V value, V *total) {
  __shared__ V warp_sums[32];
  const usize lane = threadIdx.x % 32;
  const usize warp = threadIdx.x / 32;
  const usize warps = blockDim.x / 32;

  V inclusive = value;
  for (usize offset = 1; offset < 32; offset *= 2) {
    const V other = __shfl_up_sync(0xffffffff, inclusive, offset);
    if (lane >= offset)
      inclusive += other;
  }
  if (lane == 31)
    warp_sums[warp] = inclusive;
  __syncthreads();

  if (warp == 0) {
    V sum = lane < warps ? warp_sums[lane] : V(0);
    for (usize offset = 1; offset < 32; offset *= 2) {
      const V other = __shfl_up_sync(0xffffffff, sum, offset);
      if (lane >= offset)
        sum += other;
    }
    warp_sums[lane] = sum;
  }
  __syncthreads();

  const V warp_prefix = warp == 0 ? V(0) : warp_sums[warp - 1];
  *total = warp_sums[warps - 1];
  __syncthreads();
  return warp_prefix + inclusive - value;
}

template <typename V>
__device__ V block_min(V value) {
  __shared__ V warp_mins[32];
  const usize lane = threadIdx.x % 32;
  const usize warp = threadIdx.x / 32;
  for (usize offset = 16; offset > 0; offset /= 2)
    value = min(value, __shfl_xor_sync(0xffffffff, value, offset));
  if (lane == 0)
    warp_mins[warp] = value;
  __syncthreads();
  value = warp_mins[0];
  for (usize w = 1; w < blockDim.x / 32; w++)
    value = min(value, warp_mins[w]);
  __syncthreads();
  return value;
}

template <typename T, usize VOCAB_SIZE, usize TP_LOGITS_COLS>
__device__ void sample_argmax(u32 *__restrict__ tokens,
                              const T *__restrict__ logits,
                              PromptParams *__restrict__ params) {
  const usize y = blockIdx.y;

  T max_val = read_logit<T, VOCAB_SIZE, TP_LOGITS_COLS>(logits, y, 0);
  usize max_idx = 0;

  for (usize offset = threadIdx.x; offset < VOCAB_SIZE;
       offset += blockDim.x) {
    T logit = read_logit<T, VOCAB_SIZE, TP_LOGITS_COLS>(logits, y, offset);
    if (logit > max_val) {
      max_val = logit;
      max_idx = offset;
    }
  }

  __shared__ T warp_max[32];
  __shared__ usize warp_idx[32];
  const usize lane = threadIdx.x % 32;
  const usize warp = threadIdx.x / 32;

  max_val = warp_reduce_argmax(max_val, &max_idx);
  if (lane == 0) {
    warp_max[warp] = max_val;
    warp_idx[warp] = max_idx;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    for (usize w = 1; w < blockDim.x / 32; w++) {
      if (warp_max[w] == max_val) {
        max_idx = min(max_idx, warp_idx[w]);
      } else if (warp_max[w] > max_val) {
        max_val = warp_max[w];
        max_idx = warp_idx[w];
      }
    }
    tokens[y] = max_idx;
    params[y].token = max_idx;
  }
}

template <typename T, usize VOCAB_SIZE, usize TP_LOGITS_COLS>
__device__ void apply_penalties(T *__restrict__ logits,
                                u32 *__restrict__ frequencies,
                                f32 presence_penalty, f32 repetition_penalty,
                                f32 frequency_penalty, const usize batch) {
  for (usize offset = threadIdx.x; offset < VOCAB_SIZE;
       offset += blockDim.x) {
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

// Samples one token per row.
//
// `buckets` is scratch: `SAMPLE_BUCKETS` u32 per row (`gridDim.y` rows),
// clobbered by the launch. Penalties rewrite the row's logits in place, as
// in the reference.
// Block dimensions: x - 1024
// Grid dimensions: x - 1, y - batch size
template <typename T, usize SAMPLE_CLUSTER_SIZE, usize VOCAB_SIZE,
          usize TP_LOGITS_COLS>
__global__ __launch_bounds__(SAMPLE_THREADS) void sample(
    u32 *__restrict__ tokens, T *__restrict__ logits,
    PromptParams *__restrict__ params, u32 *__restrict__ frequencies,
    u32 *__restrict__ buckets) {
  static_assert(SAMPLE_CLUSTER_SIZE == 1, "the SM80 family has no clusters");
  constexpr usize KEYS_PER_THREAD = SAMPLE_BUCKETS / SAMPLE_THREADS;
  constexpr usize VOCAB_PER_THREAD =
      (VOCAB_SIZE + SAMPLE_THREADS - 1) / SAMPLE_THREADS;

  const usize y = blockIdx.y;

  f32 temperature = params[y].temperature;
  const u32 top_k = min(params[y].top_k, (u32)VOCAB_SIZE);

  if (params[y].skip_sampling == 1)
    return;

  if (params[y].use_penalties) {
    apply_penalties<T, VOCAB_SIZE, TP_LOGITS_COLS>(
        logits, &frequencies[params[y].cache_slot * VOCAB_SIZE],
        params[y].presence_penalty, params[y].repetition_penalty,
        params[y].frequency_penalty, y);
    __syncthreads();
  }

  if (temperature == 0.0 || top_k < 2)
    return sample_argmax<T, VOCAB_SIZE, TP_LOGITS_COLS>(tokens, logits,
                                                        params);

  // Clamp the temperature minimal value to prevent numerical errors
  temperature = max(temperature, MIN_TEMP);

  // Histogram of the 16-bit radix keys.
  u32 *row_buckets = buckets + y * SAMPLE_BUCKETS;
  for (usize key = threadIdx.x; key < SAMPLE_BUCKETS; key += blockDim.x)
    row_buckets[key] = 0;
  __syncthreads();
  for (usize offset = threadIdx.x; offset < VOCAB_SIZE;
       offset += blockDim.x) {
    const u16 key = bf16_to_radix_key(
        read_logit<T, VOCAB_SIZE, TP_LOGITS_COLS>(logits, y, offset));
    atomicAdd(&row_buckets[key], 1);
  }
  __syncthreads();

  // Thread t owns the descending key run `[t * KEYS_PER_THREAD, ...)`:
  // descending index j is key `SAMPLE_BUCKETS - 1 - j`.
  const usize first_j = threadIdx.x * KEYS_PER_THREAD;
  u32 run_count = 0;
  u32 run_first = 0xffffffffu;
  for (usize i = 0; i < KEYS_PER_THREAD; i++) {
    const u32 count = row_buckets[SAMPLE_BUCKETS - 1 - (first_j + i)];
    if (count != 0 && run_first == 0xffffffffu)
      run_first = first_j + i;
    run_count += count;
  }
  u32 total_count;
  const u32 count_before = block_exclusive_scan<u32>(run_count, &total_count);
  const u32 first_j_overall = block_min<u32>(run_first);
  const f32 max_logit =
      radix_key_to_f32(SAMPLE_BUCKETS - 1 - first_j_overall) / temperature;

  // Softmax mass of the kept (top-k) positions of this run.
  f32 run_mass = 0.0f;
  {
    u32 before = count_before;
    for (usize i = 0; i < KEYS_PER_THREAD && before < top_k; i++) {
      const u32 key = SAMPLE_BUCKETS - 1 - (first_j + i);
      const u32 count = row_buckets[key];
      if (count == 0)
        continue;
      const u32 kept = min(count, top_k - before);
      run_mass +=
          (f32)kept * expf(radix_key_to_f32(key) / temperature - max_logit);
      before += count;
    }
  }
  f32 total_mass;
  const f32 mass_before = block_exclusive_scan<f32>(run_mass, &total_mass);
  // Two histogram passes. The first identifies the complete nucleus,
  // including the boundary token. The second samples its actual mass.
  __shared__ f32 nucleus_mass;
  f32 threshold = params[y].top_p * total_mass;
  u32 position = 0;
  for (int pass = 0; pass < 2; ++pass) {
    u32 crossing = 0xffffffffu;
    f32 cumulative = 0;
    u32 before = count_before;
    f32 base = mass_before;
    for (usize i = 0; i < KEYS_PER_THREAD && before < top_k; i++) {
      const u32 key = SAMPLE_BUCKETS - 1 - (first_j + i);
      const u32 count = row_buckets[key];
      if (count == 0)
        continue;
      const u32 kept = min(count, top_k - before);
      const f32 weight = expf(radix_key_to_f32(key) / temperature - max_logit);
      if (base + (f32)kept * weight >= threshold) {
        // Lower bound among equal logits, without dividing by subnormal mass.
        u32 lo = 1, hi = kept;
        while (lo < hi) {
          const u32 mid = (lo + hi) / 2;
          if (base + (f32)mid * weight >= threshold)
            hi = mid;
          else
            lo = mid + 1;
        }
        crossing = before + lo - 1;
        cumulative = base + (f32)lo * weight;
        break;
      }
      base += (f32)kept * weight;
      before += count;
    }
    const u32 first = block_min<u32>(crossing);
    if (pass == 0) {
      // The scan and the final run can round in different directions.
      position = min(first, top_k - 1);
      if (first == 0xffffffffu) {
        if (threadIdx.x == 0)
          nucleus_mass = total_mass;
      } else if (crossing == first) {
        nucleus_mass = cumulative;
      }
      __syncthreads();
      threshold = params[y].rand * nucleus_mass;
    } else {
      position = min(position, first);
    }
  }

  // Resolve the sorted position to a key and a rank among the key's ties.
  __shared__ u32 chosen_key;
  __shared__ u32 chosen_rank;
  if (position >= count_before && position < count_before + run_count) {
    u32 before = count_before;
    for (usize i = 0; i < KEYS_PER_THREAD; i++) {
      const u32 key = SAMPLE_BUCKETS - 1 - (first_j + i);
      const u32 count = row_buckets[key];
      if (position < before + count) {
        chosen_key = key;
        chosen_rank = position - before;
        break;
      }
      before += count;
    }
  }
  __syncthreads();
  const u32 key = chosen_key;
  const u32 rank = chosen_rank;

  // The rank-th smallest token id carrying the key.
  const usize vocab_first = threadIdx.x * VOCAB_PER_THREAD;
  u32 matches = 0;
  for (usize i = 0; i < VOCAB_PER_THREAD && vocab_first + i < VOCAB_SIZE;
       i++) {
    const u16 k = bf16_to_radix_key(read_logit<T, VOCAB_SIZE, TP_LOGITS_COLS>(
        logits, y, vocab_first + i));
    matches += k == key ? 1 : 0;
  }
  u32 total_matches;
  const u32 matches_before = block_exclusive_scan<u32>(matches, &total_matches);
  if (rank >= matches_before && rank < matches_before + matches) {
    u32 seen = matches_before;
    for (usize i = 0; i < VOCAB_PER_THREAD && vocab_first + i < VOCAB_SIZE;
         i++) {
      const u16 k = bf16_to_radix_key(
          read_logit<T, VOCAB_SIZE, TP_LOGITS_COLS>(logits, y,
                                                    vocab_first + i));
      if (k != key)
        continue;
      if (seen == rank) {
        const u32 out_token = (u32)(vocab_first + i);
        tokens[y] = out_token;
        params[y].token = out_token;
        break;
      }
      seen++;
    }
  }
}

#endif  // SM80_SAMPLE_CUH_
