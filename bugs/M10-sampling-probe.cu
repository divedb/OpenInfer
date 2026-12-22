#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <random>

#include "sm80/entry.cu"

#define CUDA(call)                                         \
  do {                                                     \
    auto status = (call);                                  \
    if (status != cudaSuccess) {                           \
      fprintf(stderr, "%s\n", cudaGetErrorString(status)); \
      return 1;                                            \
    }                                                      \
  } while (0)
int main() {
  constexpr int rows = 1024, vocab = 2048;
  bf16* scores;
  u32 *tokens, *scratch;
  PromptParams* params;
  CUDA(cudaMallocManaged(&scores, rows * vocab * sizeof(bf16)));
  CUDA(cudaMallocManaged(&tokens, rows * sizeof(u32)));
  CUDA(cudaMallocManaged(&params, rows * sizeof(PromptParams)));
  CUDA(cudaMalloc(&scratch, rows * 65536 * sizeof(u32)));
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> uniform(0, 1);
  unsigned expected = 0;
  for (int i = 0; i < rows; i++) {
    for (int j = 0; j < vocab; j++)
      scores[i * vocab + j] = bf16(j == 1 ? 1.f : j == 2 ? 0.f : -10.f);
    tokens[i] = 999;
    params[i] = {};
    params[i].top_p = 1;
    params[i].top_k = 2;
    params[i].temperature = 1;
    params[i].rand = uniform(rng);
    expected += params[i].rand > 1.f / (1.f + expf(-1.f));
  }
  sample<bf16, 1, vocab, vocab>
      <<<dim3(1, rows), 1024>>>(tokens, scores, params, nullptr, scratch);
  CUDA(cudaDeviceSynchronize());
  unsigned second = 0, first = 0;
  for (int i = 0; i < rows; i++) {
    second += tokens[i] == 2;
    first += tokens[i] == 1;
  }
  printf("n=%d first=%u second=%u expected_second_for_same_draws=%u\n", rows,
         first, second, expected);
  CUDA(cudaFree(scores));
  CUDA(cudaFree(tokens));
  CUDA(cudaFree(params));
  CUDA(cudaFree(scratch));
}
