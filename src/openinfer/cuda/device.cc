#include "openinfer/cuda/device.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <array>
#include <utility>

#include "absl/status/statusor.h"
#include "openinfer/base/logging.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/event.h"
#include "openinfer/cuda/graph.h"
#include "openinfer/cuda/internal/error.h"
#include "openinfer/cuda/module.h"
#include "openinfer/cuda/program.h"
#include "openinfer/cuda/stream.h"

namespace openinfer::cuda {

absl::Status Device::InitDriver() {
  return internal::CuStatus(cuInit(0), "cuInit");
}

absl::StatusOr<std::pair<std::uint32_t, std::uint32_t>> Device::CudaVersion() {
  int version = 0;
  OPENINFER_RETURN_IF_ERROR(
      internal::CuStatus(cuDriverGetVersion(&version), "cuDriverGetVersion"));
  const int minor = version % 100 / 10;
  const int major = version / 1000;
  return std::make_pair(static_cast<std::uint32_t>(major),
                        static_cast<std::uint32_t>(minor));
}

absl::StatusOr<std::size_t> Device::Count() {
  OPENINFER_RETURN_IF_ERROR(InitDriver());
  int count = 0;
  OPENINFER_RETURN_IF_ERROR(
      internal::CuStatus(cuDeviceGetCount(&count), "cuDeviceGetCount"));
  return static_cast<std::size_t>(count);
}

namespace {

absl::StatusOr<int> DeviceAttributeInt(CUdevice device,
                                       CUdevice_attribute attribute,
                                       std::string_view op) {
  int value = 0;
  OPENINFER_RETURN_IF_ERROR(
      internal::CuStatus(cuDeviceGetAttribute(&value, attribute, device), op));
  return value;
}

absl::StatusOr<std::size_t> DeviceAttributeSize(CUdevice device,
                                                CUdevice_attribute attribute,
                                                std::string_view op) {
  OPENINFER_ASSIGN_OR_RETURN(const int value,
                             DeviceAttributeInt(device, attribute, op));
  return static_cast<std::size_t>(value);
}

// Reads every cached attribute of the device; the helper exists to keep
// Device::Get linear.
absl::StatusOr<DeviceAttributes> ReadDeviceAttributes(CUdevice cu_device,
                                                      std::string name,
                                                      std::size_t total_mem) {
  DeviceAttributes attributes;
  attributes.name = std::move(name);
  attributes.total_mem = total_mem;
  OPENINFER_ASSIGN_OR_RETURN(
      attributes.max_threads_per_block,
      DeviceAttributeSize(cu_device, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                          "cuDeviceGetAttribute(MAX_THREADS_PER_BLOCK)"));
  OPENINFER_ASSIGN_OR_RETURN(
      attributes.max_smem_per_block,
      DeviceAttributeSize(cu_device,
                          CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                          "cuDeviceGetAttribute(MAX_SHARED_MEMORY_PER_BLOCK)"));
  OPENINFER_ASSIGN_OR_RETURN(
      attributes.max_regs_per_block,
      DeviceAttributeSize(cu_device,
                          CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK,
                          "cuDeviceGetAttribute(MAX_REGISTERS_PER_BLOCK)"));
  OPENINFER_ASSIGN_OR_RETURN(
      attributes.warp_size,
      DeviceAttributeSize(cu_device, CU_DEVICE_ATTRIBUTE_WARP_SIZE,
                          "cuDeviceGetAttribute(WARP_SIZE)"));
  OPENINFER_ASSIGN_OR_RETURN(
      attributes.sm_count,
      DeviceAttributeSize(cu_device, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                          "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)"));
  OPENINFER_ASSIGN_OR_RETURN(
      attributes.max_smem_per_sm,
      DeviceAttributeSize(
          cu_device, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
          "cuDeviceGetAttribute(MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)"));
  OPENINFER_ASSIGN_OR_RETURN(
      attributes.max_regs_per_sm,
      DeviceAttributeSize(
          cu_device, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR,
          "cuDeviceGetAttribute(MAX_REGISTERS_PER_MULTIPROCESSOR)"));
  OPENINFER_ASSIGN_OR_RETURN(
      attributes.l2_cache_size,
      DeviceAttributeSize(cu_device, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
                          "cuDeviceGetAttribute(L2_CACHE_SIZE)"));
  OPENINFER_ASSIGN_OR_RETURN(
      const int major,
      DeviceAttributeInt(cu_device,
                         CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                         "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MAJOR)"));
  OPENINFER_ASSIGN_OR_RETURN(
      const int minor,
      DeviceAttributeInt(cu_device,
                         CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                         "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MINOR)"));
  attributes.compute_capability =
      static_cast<float>(major) + static_cast<float>(minor) / 10.0F;
  return attributes;
}

}  // namespace

absl::StatusOr<Device> Device::Get(int ordinal) {
  OPENINFER_RETURN_IF_ERROR(InitDriver());

  CUdevice cu_device = 0;
  OPENINFER_RETURN_IF_ERROR(
      internal::CuStatus(cuDeviceGet(&cu_device, ordinal), "cuDeviceGet"));

  std::size_t total_mem = 0;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuDeviceTotalMem_v2(&total_mem, cu_device), "cuDeviceTotalMem"));

  std::array<char, 256> name = {};
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuDeviceGetName(name.data(), static_cast<int>(name.size()), cu_device),
      "cuDeviceGetName"));

  OPENINFER_ASSIGN_OR_RETURN(
      DeviceAttributes attributes,
      ReadDeviceAttributes(cu_device, std::string(name.data()), total_mem));

  CUcontext context = nullptr;
  OPENINFER_RETURN_IF_ERROR(
      internal::CuStatus(cuDevicePrimaryCtxRetain(&context, cu_device),
                         "cuDevicePrimaryCtxRetain"));
  auto retained = std::make_shared<internal::Context>(context, cu_device);
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuDevicePrimaryCtxSetFlags_v2(
          cu_device, static_cast<unsigned int>(CU_CTX_SCHED_BLOCKING_SYNC)),
      "cuDevicePrimaryCtxSetFlags"));

  return Device(cu_device, std::move(attributes), std::move(retained));
}

Device::Device(Device&& other) noexcept
    : cu_device_(std::exchange(other.cu_device_, 0)),
      attributes_(std::move(other.attributes_)),
      context_(std::move(other.context_)) {}

Device& Device::operator=(Device&& other) noexcept {
  if (this != &other) {
    const absl::Status sync = Sync();
    if (!sync.ok()) {
      LOG(ERROR) << sync;
    }
    cu_device_ = std::exchange(other.cu_device_, 0);
    attributes_ = std::move(other.attributes_);
    context_ = std::move(other.context_);
  }
  return *this;
}

Device::~Device() {
  const absl::Status sync = Sync();
  if (!sync.ok()) {
    LOG(ERROR) << sync;
  }
}

absl::Status Device::SetCurrent() const { return context_->SetCurrent(); }

absl::Status Device::Sync() const {
  if (context_ == nullptr) {
    return absl::OkStatus();
  }
  OPENINFER_RETURN_IF_ERROR(SetCurrent());
  return internal::CuStatus(cuCtxSynchronize(), "cuCtxSynchronize");
}

absl::StatusOr<std::pair<std::size_t, std::size_t>> Device::GetMem() const {
  OPENINFER_RETURN_IF_ERROR(SetCurrent());
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuMemGetInfo_v2(&free_bytes, &total_bytes), "cuMemGetInfo"));
  return std::make_pair(free_bytes, total_bytes);
}

absl::StatusOr<CUGPUDirectRDMAWritesOrdering>
Device::GpuDirectRdmaWritesOrdering() const {
  OPENINFER_ASSIGN_OR_RETURN(
      const int ordering,
      DeviceAttributeInt(
          cu_device_, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING,
          "cuDeviceGetAttribute(GPU_DIRECT_RDMA_WRITES_ORDERING)"));
  return static_cast<CUGPUDirectRDMAWritesOrdering>(ordering);
}

absl::StatusOr<Stream> Device::NewStream() const {
  return Stream::New(context_);
}

absl::StatusOr<Module> Device::LoadProgram(const Program& prog) const {
  OPENINFER_RETURN_IF_ERROR(SetCurrent());

  CUmodule cu_module = nullptr;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuModuleLoadData(&cu_module, prog.cubin().data()), "cuModuleLoadData"));

  const auto module =
      std::make_shared<internal::ModuleInner>(cu_module, context_);

  unsigned int function_count = 0;
  absl::Status count = internal::CuStatus(
      cuModuleGetFunctionCount(&function_count, module->handle()),
      "cuModuleGetFunctionCount");
  if (!count.ok()) {
    return count;
  }
  if (function_count == 0) {
    return internal::CuStatus(CUDA_ERROR_INVALID_PTX, "cuModuleLoadData");
  }

  std::vector<CUfunction> handles(function_count, nullptr);
  OPENINFER_RETURN_IF_ERROR(
      internal::CuStatus(cuModuleEnumerateFunctions(
                             handles.data(), function_count, module->handle()),
                         "cuModuleEnumerateFunctions"));

  std::vector<Function> functions;
  functions.reserve(function_count);
  absl::flat_hash_map<std::string, std::size_t> by_name;
  for (CUfunction hfunc : handles) {
    using FunctionEntry = std::pair<std::string, Function>;
    OPENINFER_ASSIGN_OR_RETURN(FunctionEntry entry,
                               Function::Create(module, hfunc));
    // Symbols lowered under an alias are filed under the alias so the
    // module's callers never see a mangled name.
    if (std::optional<std::string_view> alias =
            prog.LoweredAlias(entry.first)) {
      entry.first = std::string(*alias);
    }
    by_name.emplace(entry.first, functions.size());
    functions.push_back(std::move(entry.second));
  }

  return Module(std::move(functions), std::move(by_name));
}

absl::StatusOr<Event> Device::NewEvent() const {
  OPENINFER_RETURN_IF_ERROR(SetCurrent());
  return Event::New(context_);
}

absl::StatusOr<Event> Device::NewEventWithTiming() const {
  OPENINFER_RETURN_IF_ERROR(SetCurrent());
  return Event::NewWithTiming(context_);
}

absl::StatusOr<GraphCapture> Device::NewStreamCapture() const {
  OPENINFER_ASSIGN_OR_RETURN(Stream stream, Stream::New(context_));
  return GraphCapture(std::move(stream));
}

absl::StatusOr<bool> Device::CanAccessPeer(const Device& peer) const {
  OPENINFER_RETURN_IF_ERROR(SetCurrent());
  int can_access = 0;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuDeviceCanAccessPeer(&can_access, cu_device_, peer.cu_device_),
      "cuDeviceCanAccessPeer"));
  return can_access == 1;
}

absl::Status Device::EnablePeerAccess(const Device& peer) const {
  OPENINFER_RETURN_IF_ERROR(SetCurrent());
  return internal::CuStatus(cuCtxEnablePeerAccess(peer.context_->handle(), 0),
                            "cuCtxEnablePeerAccess");
}

absl::StatusOr<bool> Device::EnablePeerAccessRuntime(const Device& peer) const {
  OPENINFER_RETURN_IF_ERROR(SetCurrent());
  // The runtime's enable targets the runtime's current device, which the
  // driver-only layers never set; set it explicitly.
  cudaSetDevice(cu_device_);
  int can = 0;
  cudaDeviceCanAccessPeer(&can, cu_device_, peer.cu_device_);
  if (can != 1) {
    return false;
  }
  const cudaError_t result = cudaDeviceEnablePeerAccess(peer.cu_device_, 0);
  if (result == cudaSuccess || result == cudaErrorPeerAccessAlreadyEnabled) {
    return true;
  }
  cudaGetLastError();
  return false;
}

absl::StatusOr<PeerAccessAttributes> Device::PeerAccessAttributesFor(
    const Device& peer) const {
  OPENINFER_RETURN_IF_ERROR(SetCurrent());

  auto p2p_attribute = [&](CUdevice_P2PAttribute attribute,
                           std::string_view op) -> absl::StatusOr<int> {
    int value = 0;
    OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
        cuDeviceGetP2PAttribute(&value, attribute, cu_device_, peer.cu_device_),
        op));
    return value;
  };

  OPENINFER_ASSIGN_OR_RETURN(
      const int performance_rank,
      p2p_attribute(CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK,
                    "cuDeviceGetP2PAttribute(PERFORMANCE_RANK)"));
  OPENINFER_ASSIGN_OR_RETURN(
      const int access_supported,
      p2p_attribute(CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED,
                    "cuDeviceGetP2PAttribute(ACCESS_SUPPORTED)"));
  OPENINFER_ASSIGN_OR_RETURN(
      const int native_atomics,
      p2p_attribute(CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED,
                    "cuDeviceGetP2PAttribute(NATIVE_ATOMIC_SUPPORTED)"));
  OPENINFER_ASSIGN_OR_RETURN(
      const int array_access,
      p2p_attribute(CU_DEVICE_P2P_ATTRIBUTE_ACCESS_ACCESS_SUPPORTED,
                    "cuDeviceGetP2PAttribute(ACCESS_ACCESS_SUPPORTED)"));

  PeerAccessAttributes attributes;
  attributes.performance_rank = performance_rank;
  attributes.is_supported = access_supported == 1;
  attributes.native_atomics_supported = native_atomics == 1;
  attributes.array_access_supported = array_access == 1;
  return attributes;
}

}  // namespace openinfer::cuda
