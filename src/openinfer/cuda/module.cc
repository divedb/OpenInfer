#include "openinfer/cuda/module.h"

#include <utility>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "openinfer/base/logging.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/internal/error.h"
#include "openinfer/cuda/program.h"
#include "openinfer/cuda/stream.h"

namespace openinfer::cuda {

namespace internal {

ModuleInner::~ModuleInner() {
  const absl::Status unload =
      internal::CuStatus(cuModuleUnload(module_), "cuModuleUnload");
  if (!unload.ok()) {
    LOG(ERROR) << unload;
  }
}

}  // namespace internal

absl::StatusOr<std::pair<std::string, Function>> Function::Create(
    const std::shared_ptr<internal::ModuleInner>& module, CUfunction hfunc) {
  OPENINFER_RETURN_IF_ERROR(
      internal::CuStatus(cuFuncLoad(hfunc), "cuFuncLoad"));

  const char* raw_name = nullptr;
  OPENINFER_RETURN_IF_ERROR(
      internal::CuStatus(cuFuncGetName(&raw_name, hfunc), "cuFuncGetName"));
  const std::string name = raw_name == nullptr ? "" : raw_name;

  int max_threads = 0;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuFuncGetAttribute(&max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                         hfunc),
      "cuFuncGetAttribute(MAX_THREADS_PER_BLOCK)"));
  int shared_size = 0;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuFuncGetAttribute(&shared_size, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                         hfunc),
      "cuFuncGetAttribute(SHARED_SIZE_BYTES)"));
  int num_regs = 0;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuFuncGetAttribute(&num_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, hfunc),
      "cuFuncGetAttribute(NUM_REGS)"));

  FunctionAttributes attributes;
  attributes.max_threads_per_block = static_cast<std::size_t>(max_threads);
  attributes.shared_size = static_cast<std::size_t>(shared_size);
  attributes.num_regs = static_cast<std::size_t>(num_regs);

  return std::make_pair(name, Function(hfunc, attributes, module));
}

absl::StatusOr<const Function*> Module::Get(std::string_view name) const {
  const auto it = by_name_.find(name);
  if (it == by_name_.end()) {
    return absl::NotFoundError(absl::StrCat("no such kernel: ", name));
  }
  return &functions_[it->second];
}

absl::Status Function::SetMaxDynamicSmem(std::size_t smem) const {
  return internal::CuStatus(
      cuFuncSetAttribute(function_,
                         CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                         static_cast<int>(smem)),
      "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)");
}

absl::Status Function::SetNonPortableClusterSize(bool allowed) const {
  return internal::CuStatus(
      cuFuncSetAttribute(function_,
                         CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
                         allowed ? 1 : 0),
      "cuFuncSetAttribute(NON_PORTABLE_CLUSTER_SIZE_ALLOWED)");
}

absl::Status Function::Load() const {
  return internal::CuStatus(cuFuncLoad(function_), "cuFuncLoad");
}

absl::StatusOr<std::size_t> Function::Occupancy(std::size_t block_size,
                                                std::size_t smem) const {
  int blocks = 0;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks, function_, static_cast<int>(block_size), smem),
      "cuOccupancyMaxActiveBlocksPerMultiprocessor"));
  return static_cast<std::size_t>(blocks);
}

absl::Status Function::Launch(const Stream& stream, dim3 grid, dim3 block,
                              std::optional<dim3> cluster, std::uint32_t smem,
                              std::span<void* const> params) const {
  CUlaunchAttribute attr = {};
  attr.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
  attr.value.clusterDim.x = cluster.has_value() ? cluster->x : 1;
  attr.value.clusterDim.y = cluster.has_value() ? cluster->y : 1;
  attr.value.clusterDim.z = cluster.has_value() ? cluster->z : 1;

  CUlaunchConfig config = {};
  config.gridDimX = grid.x;
  config.gridDimY = grid.y;
  config.gridDimZ = grid.z;
  config.blockDimX = block.x;
  config.blockDimY = block.y;
  config.blockDimZ = block.z;
  config.sharedMemBytes = smem;
  config.hStream = stream.handle();
  config.attrs = cluster.has_value() ? &attr : nullptr;
  config.numAttrs = cluster.has_value() ? 1 : 0;

  return internal::CuStatus(
      cuLaunchKernelEx(&config, function_, const_cast<void**>(params.data()),
                       nullptr),
      "cuLaunchKernelEx");
}

}  // namespace openinfer::cuda
