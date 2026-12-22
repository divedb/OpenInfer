// One warp per row. Ties always select the lower expert id. Normalising
// only the selected logits cancels the common full-softmax denominator.
template <usize E, usize TOP>
__global__ void qwen_route(u32* ids, float* weights, const bf16* scores) {
  static_assert(TOP > 0 && TOP <= E);
  const usize row = blockIdx.x, lane = threadIdx.x;
  // XOR reductions broadcast the winner to every lane. Keep private
  // histories so that a later selection cannot race a shared-memory read.
  u32 selected[TOP];
  float peak = 0, total = 0;
  for (usize rank = 0; rank < TOP; ++rank) {
    float best = -__int_as_float(0x7f800000);
    u32 id = 0xffffffffu;
    for (usize i = lane; i < E; i += 32) {
      bool used = false;
      for (usize j = 0; j < rank; ++j) used |= selected[j] == i;
      const float score = scores[row * E + i];
      if (!used && (score > best || (score == best && i < id))) {
        best = score;
        id = i;
      }
    }
    for (usize d = 16; d; d >>= 1) {
      const float other = __shfl_xor_sync(0xffffffff, best, d);
      const u32 idx = __shfl_xor_sync(0xffffffff, id, d);
      if (other > best || (other == best && idx < id)) {
        best = other;
        id = idx;
      }
    }
    if (!rank) peak = best;
    const float mass = expf(best - peak);
    total += mass;
    selected[rank] = id;
    if (lane == rank % 32) {
      ids[row * TOP + rank] = id;
      weights[row * TOP + rank] = mass;
    }
  }
  for (usize i = lane; i < TOP; i += 32) weights[row * TOP + i] /= total;
}

// Stable counting sort. The final group E contains all shared-expert rows.
// offsets has E+2 entries, inverse maps each (token,rank) to a packed row.
template <usize E, usize TOP>
__global__ void qwen_group(u32* offsets, u32* inverse, u32* source,
                           const u32* ids, usize rows) {
  const usize e = threadIdx.x;
  __shared__ u32 count[E];
  u32 n = 0;
  for (usize i = 0; i < rows * TOP; ++i) n += ids[i] == e;
  count[e] = n;
  __syncthreads();
  u32 pos = 0;
  for (usize i = 0; i < e; ++i) pos += count[i];
  offsets[e] = pos;
  for (usize i = 0; i < rows * TOP; ++i)
    if (ids[i] == e) {
      inverse[i] = pos;
      source[pos++] = i / TOP;
    }
  if (e == 0) {
    offsets[E] = rows * TOP;
    offsets[E + 1] = rows * (TOP + 1);
  }
  for (usize i = e; i < rows; i += E) source[rows * TOP + i] = i;
}

// Packed groups use [expert,output,input] BF16 weights, shared expert last.
// The first projection gathers the rows, the down projection reads packed
// activations. An empty group has no tiles. Accumulate each tile in fp32.
template <usize E, usize K, usize N, bool GATHER>
__global__ void qwen_grouped_gemm(bf16* out, const bf16* x, const bf16* w,
                                  const u32* offsets, const u32* source) {
  const usize tx = threadIdx.x % 16, ty = threadIdx.x / 16;
  const usize col = blockIdx.x * 16 + tx;
  usize tile = blockIdx.y, e = 0;
  for (; e <= E; ++e) {
    const usize tiles = (offsets[e + 1] - offsets[e] + 15) / 16;
    if (tile < tiles) break;
    tile -= tiles;
  }
  if (e > E) return;
  const usize row = offsets[e] + 16 * tile + ty;
  const bool valid = row < offsets[e + 1];
  const usize src = valid && GATHER ? source[row] : row;
  __shared__ float a[16][16], b[16][17];
  float acc = 0;
  for (usize j = 0; j < K; j += 16) {
    a[ty][tx] = valid && j + tx < K ? float(x[(u64)src * K + j + tx]) : 0.f;
    const usize oc = blockIdx.x * 16 + ty;
    b[ty][tx] =
        oc < N && j + tx < K ? float(w[((u64)e * N + oc) * K + j + tx]) : 0.f;
    __syncthreads();
#pragma unroll
    for (usize d = 0; d < 16; ++d) acc += a[ty][d] * b[tx][d];
    __syncthreads();
  }
  if (valid && col < N) out[(u64)row * N + col] = __float2bfloat16(acc);
}

template <usize I>
__global__ void qwen_expert_silu(bf16* x, const bf16* gate_up) {
  const usize row = blockIdx.x;
  for (usize j = threadIdx.x; j < I; j += blockDim.x) {
    const float gate = gate_up[row * 2 * I + j],
                up = gate_up[row * 2 * I + I + j];
    x[row * I + j] = __float2bfloat16(gate * qwen_sigmoid(gate) * up);
  }
}

template <usize H, usize TOP>
__global__ void qwen_combine(bf16* out, const bf16* packed, const u32* inverse,
                             const float* scale, const bf16* shared_gate) {
  const usize row = blockIdx.x;
  for (usize j = threadIdx.x; j < H; j += blockDim.x) {
    float sum = 0;
    for (usize r = row * TOP; r < (row + 1) * TOP; ++r)
      sum += scale[r] * float(packed[(u64)inverse[r] * H + j]);
    sum += qwen_sigmoid(shared_gate[row]) *
           float(packed[((u64)gridDim.x * TOP + row) * H + j]);
    out[row * H + j] = __float2bfloat16(sum);
  }
}
