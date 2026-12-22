// Each instruction owns a distinct slot. A zero starting position resets
// both caches, including a recycled slot containing non-finite data.
// Packed channels are [all Q heads, all K heads, all V heads].
template <usize C, usize W>
__global__ void qwen_conv(bf16* out, bf16* history, const bf16* input,
                          const bf16* weights,
                          const PrefillInstruction* batch) {
  static_assert(W >= 2);
  const usize c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const auto p = batch[blockIdx.y];
  bf16* cache = history + ((u64)p.cache_slot * C + c) * (W - 1);
  bf16 past[W - 1];
  for (usize j = 0; j < W - 1; ++j) past[j] = p.position ? cache[j] : bf16(0.f);
  for (usize t = 0; t < prefill_len(p); ++t) {
    const u64 i = (u64)(p.batch_pos + t) * C + c;
    const bf16 x = input[i];
    float sum = 0;
    for (usize j = 0; j < W - 1; ++j) {
      sum += float(past[j]) * float(weights[c * W + j]);
      past[j] = j + 1 < W - 1 ? past[j + 1] : x;
    }
    sum += float(x) * float(weights[c * W + W - 1]);
    out[i] = __float2bfloat16(sum * qwen_sigmoid(sum));
  }
  for (usize j = 0; j < W - 1; ++j) cache[j] = past[j];
}

// One CTA owns a value head of a sequence. Each lane keeps one state
// column across the chunk. Decode is the length-one specialization.
// State layout [slot,VH,K,V] in fp32, conv history in model precision.
template <usize KH, usize VH, usize K, usize V, bool DECODE>
__global__ void qwen_delta(bf16* out, float* state, const bf16* qkv,
                           const bf16* a, const bf16* b, const float* a_log,
                           const float* dt_bias, const bf16* z,
                           const float* norm, const PrefillInstruction* batch,
                           float eps) {
  static_assert(VH % KH == 0 && V % 32 == 0 && V <= 1024);
  constexpr usize C = 2 * KH * K + VH * V;
  const auto p = batch[blockIdx.y];
  const usize h = blockIdx.x, kh = h / (VH / KH), col = threadIdx.x;
  float* base = state + ((u64)p.cache_slot * VH + h) * K * V + col;
  float s[K];
#pragma unroll
  for (usize j = 0; j < K; ++j) s[j] = p.position ? base[j * V] : 0.f;
  // Form the lower triangular within-chunk interactions once per head.
  // A decode tile has one token, so it reduces to the recurrent rule.
  constexpr usize T = DECODE ? 1 : 8;
  __shared__ float q[T][K], key[T][K];
  __shared__ float decay[T], beta[T], prefix[T];
  __shared__ float kk[T][T], qk[T][T], tail[T];
  const usize len = DECODE ? 1 : prefill_len(p);
  for (usize start = 0; start < len; start += T) {
    const usize n = min(T, len - start);
    const usize row = p.batch_pos + start;
    for (usize t = col; t < n; t += V) {
      const usize i = (row + t) * VH + h;
      const float dt = float(a[i]) + dt_bias[h];
      decay[t] =
          expf(-expf(a_log[h]) * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt)))));
      beta[t] = qwen_sigmoid(b[i]);
    }
    // Each warp normalises a separate token.
    const usize lane = col % 32;
    for (usize t = col / 32; t < n; t += V / 32) {
      const bf16* x = qkv + (u64)(row + t) * C;
      float qs = 0, ks = 0;
      for (usize j = lane; j < K; j += 32) {
        q[t][j] = x[kh * K + j];
        key[t][j] = x[(KH + kh) * K + j];
        qs += q[t][j] * q[t][j];
        ks += key[t][j] * key[t][j];
      }
      const float qr = rsqrtf(warp_reduce_sum(qs) + 1.e-6f) * rsqrtf(float(K));
      const float kr = rsqrtf(warp_reduce_sum(ks) + 1.e-6f);
      for (usize j = lane; j < K; j += 32) {
        q[t][j] *= qr;
        key[t][j] *= kr;
      }
    }
    __syncthreads();
    for (usize pair = col; pair < n * T; pair += V) {
      const usize t = pair / T, j = pair % T;
      if (j > t) continue;
      // Products avoid division by an underflowed cumulative decay.
      float factor = 1;
      for (usize l = j + 1; l <= t; ++l) factor *= decay[l];
      if (j == 0) prefix[t] = factor * decay[0];
      if (t + 1 == n) tail[j] = factor;
      float kdot = 0, qdot = 0;
      for (usize l = 0; l < K; ++l) {
        kdot += key[t][l] * key[j][l];
        qdot += q[t][l] * key[j][l];
      }
      kk[t][j] = factor * kdot;
      qk[t][j] = factor * qdot;
    }
    __syncthreads();
    float delta[T];
    for (usize t = 0; t < n; ++t) {
      const usize i = (row + t) * VH + h;
      float predicted = 0, y = 0;
      for (usize l = 0; l < K; ++l) {
        predicted += s[l] * key[t][l];
        y += s[l] * q[t][l];
      }
      predicted *= prefix[t];
      y *= prefix[t];
      for (usize j = 0; j < t; ++j) predicted += kk[t][j] * delta[j];
      const float value = qkv[(u64)(row + t) * C + 2 * KH * K + h * V + col];
      delta[t] = (value - predicted) * beta[t];
      for (usize j = 0; j <= t; ++j) y += qk[t][j] * delta[j];
      const float rms = rsqrtf(block_reduce_sum(y * y) / V + eps);
      const float gate = z[i * V + col];
      out[i * V + col] =
          __float2bfloat16(y * rms * norm[col] * gate * qwen_sigmoid(gate));
      __syncthreads();
    }
    // Materialise the outgoing matrix only at the chunk boundary.
    for (usize l = 0; l < K; ++l) {
      s[l] *= prefix[n - 1];
      for (usize t = 0; t < n; ++t) s[l] += key[t][l] * (tail[t] * delta[t]);
    }
    __syncthreads();
  }
#pragma unroll
  for (usize j = 0; j < K; ++j) base[j * V] = s[j];
}
