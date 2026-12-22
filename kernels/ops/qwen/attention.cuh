// Qwen text attention. The projection interleaves a gate after each query
// head. The rotary subspace uses split halves, unlike Llama's adjacent pairs.
template <usize QH, usize KH, usize D, usize ROT, usize MAX_POS>
__global__ void qwen_prepare(bf16* query, bf16* gate, bf16* kc, bf16* vc,
                             const bf16* qg, const bf16* key, const bf16* value,
                             const bf16* qw, const bf16* kw, const float* freq,
                             const PromptParams* params, const u32* pages,
                             u32 layers, u32 layer, float eps) {
  static_assert(QH % KH == 0 && ROT <= D && ROT % 2 == 0);
  const usize r = blockIdx.y, h = blockIdx.x;
  const bool q = h < QH;
  const usize src = q ? (r * QH + h) * 2 * D : (r * KH + h - QH) * D;
  const bf16* x = (q ? qg : key) + src;
  const bf16* weight = q ? qw : kw;
  const auto p = params[r];
  const u64 dst =
      q ? (r * QH + h) * D
        : kv_cache_row<KH * D, MAX_POS, AttentionLayerConfig{0, 0, 1}>(
              p.position, p.cache_slot, pages, layers, layer) +
              (h - QH) * D;
  float sq = 0;
  for (usize i = threadIdx.x; i < D; i += blockDim.x) {
    const float v = x[i];
    sq += v * v;
  }
  const float scale = rsqrtf(block_reduce_sum(sq) / D + eps);
  __shared__ float normalized[D];
  for (usize i = threadIdx.x; i < D; i += blockDim.x) {
    normalized[i] = float(x[i]) * scale * (1.f + float(weight[i]));
    if (q)
      gate[dst + i] = x[D + i];
    else
      vc[dst + i] = value[src + i];
  }
  __syncthreads();
  for (usize i = threadIdx.x; i < D; i += blockDim.x) {
    float v = normalized[i];
    if (i < ROT) {
      const usize j = i % (ROT / 2);
      float s, c;
      sincosf(freq[j] * p.position, &s, &c);
      v = v * c + (i < ROT / 2 ? -normalized[j + ROT / 2] : normalized[j]) * s;
    }
    (q ? query : kc)[dst + i] = __float2bfloat16(v);
  }
}

__device__ inline float qwen_sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__global__ void qwen_gate(bf16* out, const bf16* gate, usize n) {
  const usize i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2bfloat16(float(out[i]) * qwen_sigmoid(gate[i]));
}
