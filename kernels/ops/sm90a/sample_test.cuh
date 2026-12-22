// Infire inference.cu lines 5300–5352, pinned fork. See THIRD_PARTY_NOTICES.md.
template <typename T, usize SAMPLE_CLUSTER_SIZE, usize VOCAB_SIZE>
__global__ __cluster_dims__(SAMPLE_CLUSTER_SIZE, 1,
                            1) void test_sort(T *__restrict__ logits,
                                              u32 *__restrict__ indices) {

  const usize SLICE_SIZE = VOCAB_SIZE / SAMPLE_CLUSTER_SIZE;

  // u32 arrays first (4-byte aligned from the 256-aligned base), bf16 last, so
  // an odd SLICE_SIZE cannot misalign the u32 accesses.
  extern __shared__ __align__(256) u8 smem[];
  u32 *sorted_indices = reinterpret_cast<u32 *>(smem);
  u32 *buckets = reinterpret_cast<u32 *>(smem + SLICE_SIZE * sizeof(u32));
  bf16 *sorted_logits = reinterpret_cast<bf16 *>(
      smem + (SLICE_SIZE + (64 * 1024) / SAMPLE_CLUSTER_SIZE) * sizeof(u32));

  static_assert(VOCAB_SIZE % SAMPLE_CLUSTER_SIZE == 0);

  counting_sort<SAMPLE_CLUSTER_SIZE, VOCAB_SIZE, VOCAB_SIZE>(
      logits, 0, sorted_logits, sorted_indices, buckets);

  for (usize off = threadIdx.x; off < SLICE_SIZE; off += blockDim.x) {
    logits[blockIdx.x * SLICE_SIZE + off] = sorted_logits[off];
  }

  for (usize off = threadIdx.x; off < SLICE_SIZE; off += blockDim.x) {
    indices[blockIdx.x * SLICE_SIZE + off] = sorted_indices[off];
  }

  cg::this_cluster().sync();
}

template <typename T, usize SAMPLE_CLUSTER_SIZE, usize VOCAB_SIZE>
__global__ __cluster_dims__(SAMPLE_CLUSTER_SIZE, 1,
                            1) void test_prefix_sum(T *__restrict__ logits) {
  const usize SLICE_SIZE = VOCAB_SIZE / SAMPLE_CLUSTER_SIZE;

  extern __shared__ __align__(256) u8 smem[];
  T *local_logits = reinterpret_cast<T *>(smem);

  for (usize off = threadIdx.x; off < SLICE_SIZE; off += blockDim.x) {
    local_logits[off] = logits[blockIdx.x * SLICE_SIZE + off];
  }

  cg::this_cluster().sync();

  distributed_prefix_sum<T, SLICE_SIZE>(local_logits);

  for (usize off = threadIdx.x; off < SLICE_SIZE; off += blockDim.x) {
    logits[blockIdx.x * SLICE_SIZE + off] = local_logits[off];
  }

  cg::this_cluster().sync();
}
