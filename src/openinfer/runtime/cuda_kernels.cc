#include "openinfer/runtime/cuda_kernels.h"

#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>

#include "absl/status/status.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/kernel_call.h"
#include "openinfer/cuda/module.h"
#include "openinfer/kernels/jit/kernel_compiler.h"
#include "openinfer/runtime/kernel_launchers/gemv.h"

namespace openinfer::runtime {

namespace {

// The GEMV dispatch boundary and the deterministic-algorithm cache are
// the reference's `do_matmul`.
using MatmulKey =
    std::tuple<std::size_t, std::size_t, std::size_t, std::size_t>;

}  // namespace

namespace {

// Registers one kernel launch setting on the loaded module; the first
// prefill batch seen wins.
absl::Status ApplySpec(const cuda::Module& module,
                       const kernels::KernelSpec& spec,
                       std::optional<std::size_t>& prefill_batch) {
  OPENINFER_ASSIGN_OR_RETURN(const cuda::Function* function,
                             module.Get(spec.name));
  if (spec.smem.has_value()) {
    OPENINFER_RETURN_IF_ERROR(function->SetMaxDynamicSmem(*spec.smem));
  }
  if (spec.cluster_size.has_value() && *spec.cluster_size > 8) {
    OPENINFER_RETURN_IF_ERROR(function->SetNonPortableClusterSize(true));
  }
  if (!prefill_batch.has_value() && spec.prefill_batch.has_value()) {
    prefill_batch = spec.prefill_batch;
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<CudaKernels> CudaKernels::Load(
    const kernels::jit::KernelCompiler& compiler, const cuda::Device& device) {
  const int capability = static_cast<int>(
      std::lround(device.attributes().compute_capability * 10.0F));
  OPENINFER_ASSIGN_OR_RETURN(
      const auto arch, cuda::NvrtcArchFor(capability / 10, capability % 10));
  OPENINFER_ASSIGN_OR_RETURN(const cuda::Program program,
                             compiler.Compile(arch));

  OPENINFER_ASSIGN_OR_RETURN(cuda::Module module, device.LoadProgram(program));

  std::optional<std::size_t> prefill_batch;
  for (const kernels::KernelSpec& spec : compiler.specs()) {
    OPENINFER_RETURN_IF_ERROR(ApplySpec(module, spec, prefill_batch));
  }

  OPENINFER_ASSIGN_OR_RETURN(cuda::CublasLt cublaslt, cuda::CublasLt::Create());

  return CudaKernels(std::move(module), std::move(cublaslt),
                     prefill_batch.value_or(1));
}

template <typename C>
absl::Status CudaKernels::Matmul(const TensorView<C>& r, const TensorView<C>& a,
                                 const TensorView<C>& b, std::size_t batch_sz,
                                 const cuda::Stream& stream, bool add) const {
  const std::size_t k = a.shape()[1];
  const std::size_t n = b.shape()[0];
  CHECK_EQ(b.shape()[1], k) << "matmul operand shapes disagree";
  CHECK_LE(batch_sz, a.shape()[0]);
  CHECK_LE(batch_sz, r.shape()[0]);

  const std::size_t a_ld = a.stride()[0];
  const std::size_t b_ld = b.stride()[0];
  const std::size_t c_ld = r.stride()[0];

  // Decode-sized batches: the dense GEMV beats cuBLASLt's nvjet kernels
  // (the kernel is bf16; other operand types stay on cuBLASLt).
  if constexpr (std::is_same_v<C, base::BFloat16>) {
    if (!add && batch_sz > 0 && batch_sz <= 2 && n <= 3072 && k % 8 == 0 &&
        a_ld % 8 == 0 && c_ld % 8 == 0 && b_ld == k) {
      return kernels::GemvDecodeLauncher().Launch(*this, stream, r, a, b,
                                                  batch_sz);
    }
  }

  cuda::CublasLtMatmul<C, C> matmul = cublaslt_.Matmul<C, C>(
      r.device_ptr(), 1.0F, a.device_ptr(), b.device_ptr(), batch_sz, n, k,
      a_ld, b_ld, c_ld, add);

  OPENINFER_ASSIGN_OR_RETURN(const std::optional<cuda::CublasLtAlgo> algo,
                             Heuristic(matmul, MatmulKey{batch_sz, n, k, 0}));
  return std::move(matmul).CallIn(stream, algo);
}

template <typename C>
absl::Status CudaKernels::MatmulBatched(
    const TensorView<C>& r, const TensorView<C>& a, const TensorView<C>& b,
    std::size_t batch_sz, std::size_t batch, std::size_t stride_a,
    std::size_t stride_b, std::size_t stride_c,
    const cuda::Stream& stream) const {
  // b is [batch, n, k] (row-major per batch), a is [m, .., k] with its own
  // leading stride, r is [m, .., n] likewise.
  const std::size_t n = b.shape()[1];
  const std::size_t k = b.shape()[2];
  const std::size_t a_ld = a.stride()[0];
  const std::size_t b_ld = b.stride()[1];
  const std::size_t c_ld = r.stride()[0];

  cuda::CublasLtMatmul<C, C> matmul = cublaslt_.MatmulBatched<C, C>(
      r.device_ptr(), 1.0F, a.device_ptr(), b.device_ptr(), batch_sz, n, k,
      a_ld, b_ld, c_ld, batch, stride_a, stride_b, stride_c);

  OPENINFER_ASSIGN_OR_RETURN(
      const std::optional<cuda::CublasLtAlgo> algo,
      Heuristic(matmul, MatmulKey{batch_sz, n, k, batch}));
  return std::move(matmul).CallIn(stream, algo);
}

// Deterministic-algorithm cache, keyed on the full matmul shape; the
// heuristic query happens once per shape per process.
template <typename C>
absl::StatusOr<std::optional<cuda::CublasLtAlgo>> CudaKernels::Heuristic(
    const cuda::CublasLtMatmul<C, C>& matmul, const MatmulKey& key) const {
  static absl::Mutex cache_mutex;
  static std::map<MatmulKey, std::optional<cuda::CublasLtAlgo>> cache
      ABSL_GUARDED_BY(cache_mutex);

  const absl::MutexLock lock(cache_mutex);
  const auto it = cache.find(key);
  if (it != cache.end()) {
    return it->second;
  }
  // The failure propagates as in the reference (`?`), without caching.
  absl::StatusOr<std::optional<cuda::CublasLtAlgo>> algo = matmul.Heuristic();
  if (algo.ok()) {
    cache.emplace(key, *algo);
  }
  return algo;
}

template absl::Status CudaKernels::Matmul<base::BFloat16>(
    const TensorView<base::BFloat16>&, const TensorView<base::BFloat16>&,
    const TensorView<base::BFloat16>&, std::size_t, const cuda::Stream&,
    bool) const;
template absl::Status CudaKernels::Matmul<float>(
    const TensorView<float>&, const TensorView<float>&,
    const TensorView<float>&, std::size_t, const cuda::Stream&, bool) const;

}  // namespace openinfer::runtime
