#ifndef OPENINFER_CUDA_KERNEL_CALL_H_
#define OPENINFER_CUDA_KERNEL_CALL_H_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/base/logging.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/host_alloc.h"
#include "openinfer/cuda/mappable.h"
#include "openinfer/cuda/memory.h"
#include "openinfer/cuda/module.h"
#include "openinfer/cuda/program.h"
#include "openinfer/cuda/stream.h"

namespace openinfer::cuda {

/// \brief The kernel argument a type passes to a launch.
///
/// Scalars pass the address of their value; device buffers pass the
/// address of their device pointer. The argument must outlive the
/// asynchronous launch.
template <typename T>
[[nodiscard]] void* KernelParam(const T& value) {
  // Scalars: the driver reads the value at this address. Buffer and view
  // types overload this with their device-pointer address.
  return const_cast<T*>(&value);
}

template <typename T>
[[nodiscard]] void* KernelParam(const DevBox<T>& box) {
  return box.kernel_param();
}

template <typename T>
[[nodiscard]] void* KernelParam(const DevSlice<T>& slice) {
  return slice.kernel_param();
}

template <typename T>
[[nodiscard]] void* KernelParam(const MappedBox<T>& box) {
  return box.kernel_param();
}

template <typename T>
[[nodiscard]] void* KernelParam(ManagedBuffer<T>& buffer) {
  return buffer.kernel_param();
}

template <typename T>
[[nodiscard]] void* KernelParam(const ManagedBuffer<T>& buffer) {
  return buffer.kernel_param();
}

/// \brief A kernel launch under construction.
///
/// Set the launch geometry, then `CallIn` launches on a stream. Every
/// argument pointer must stay valid until the launch completes.
class KernelCall {
 public:
  /// \brief Starts a call of `kernel_name` in `module`.
  ///
  /// \param module      The module holding the kernel.
  /// \param kernel_name The name the function is filed under.
  /// \param args        Kernel parameters, as produced by `KernelParam`.
  KernelCall(const Module& module, std::string_view kernel_name,
             std::vector<void*> args)
      : module_(&module), kernel_name_(kernel_name), args_(std::move(args)) {}

  KernelCall&& Smem(std::size_t bytes) &&;
  KernelCall&& GridX(std::size_t blocks) &&;
  KernelCall&& GridY(std::size_t blocks) &&;
  KernelCall&& GridZ(std::size_t blocks) &&;
  KernelCall&& BlockX(std::size_t threads) &&;
  KernelCall&& BlockXMax1024() &&;
  KernelCall&& ClusterX(std::size_t blocks) &&;

  /// \brief Launches on `stream`.
  ///
  /// \return `NotFound` when the kernel is not in the module; `Internal`
  ///         when the driver rejects the launch (the error is also
  ///         logged with the launch geometry).
  [[nodiscard]] absl::Status CallIn(const Stream& stream) &&;

 private:
  const Module* module_;
  std::string kernel_name_;
  std::vector<void*> args_;
  std::size_t smem_ = 0;
  std::size_t grid_x_ = 1;
  std::size_t grid_y_ = 1;
  std::size_t grid_z_ = 1;
  std::size_t block_x_ = 1;
  std::optional<std::size_t> cluster_x_;
};

/// \brief Builds a kernel call from the kernel's arguments.
///
/// Each argument is passed by reference and must outlive the launch;
/// device buffers pass their device pointer, scalars their value.
///
/// \param module      The module holding the kernel.
/// \param kernel_name The kernel name.
/// \param args        One reference per kernel argument.
template <typename... Args>
[[nodiscard]] KernelCall Gpu(const Module& module, std::string_view kernel_name,
                             const Args&... args) {
  return KernelCall(module, kernel_name,
                    std::vector<void*>{KernelParam(args)...});
}

/// \brief Compiles CUDA source with the default include directories.
///
/// Compiles for `arch`, adds the toolkit's include directories and the
/// CCCL headers to the NVRTC search path, and lowers the listed symbols.
///
/// \param source   The CUDA C++ source.
/// \param headers  Named in-memory headers.
/// \param arch     The target architecture.
/// \param lowered  Pairs of `(name expression, alias)` to lower.
///
/// \return The compiled program, or the NVRTC error with the build log.
[[nodiscard]] absl::StatusOr<Program> CompileProgram(
    std::string_view source, std::span<const NvrtcHeader> headers,
    NvrtcArch arch,
    std::span<const std::pair<std::string, std::string>> lowered);

/// \brief Returns the default NVRTC include directories (the toolkit's
/// headers and CCCL), from the build-time toolkit location.
[[nodiscard]] std::vector<std::string> DefaultNvrtcIncludes();

inline KernelCall&& KernelCall::Smem(std::size_t bytes) && {
  smem_ = bytes;
  return std::move(*this);
}

inline KernelCall&& KernelCall::GridX(std::size_t blocks) && {
  grid_x_ = blocks;
  return std::move(*this);
}

inline KernelCall&& KernelCall::GridY(std::size_t blocks) && {
  grid_y_ = blocks;
  return std::move(*this);
}

inline KernelCall&& KernelCall::GridZ(std::size_t blocks) && {
  grid_z_ = blocks;
  return std::move(*this);
}

inline KernelCall&& KernelCall::BlockX(std::size_t threads) && {
  block_x_ = threads;
  return std::move(*this);
}

inline KernelCall&& KernelCall::BlockXMax1024() && {
  block_x_ = 1024;
  return std::move(*this);
}

inline KernelCall&& KernelCall::ClusterX(std::size_t blocks) && {
  cluster_x_ = blocks != 1 ? std::optional<std::size_t>(blocks) : std::nullopt;
  return std::move(*this);
}

inline absl::Status KernelCall::CallIn(const Stream& stream) && {
  OPENINFER_ASSIGN_OR_RETURN(const Function* function,
                             module_->Get(kernel_name_));

  const dim3 grid(static_cast<std::uint32_t>(grid_x_),
                  static_cast<std::uint32_t>(grid_y_),
                  static_cast<std::uint32_t>(grid_z_));
  const dim3 block(static_cast<std::uint32_t>(block_x_), 1, 1);
  const std::optional<dim3> cluster =
      cluster_x_.has_value()
          ? std::optional<dim3>(
                dim3(static_cast<std::uint32_t>(*cluster_x_), 1, 1))
          : std::nullopt;

  const absl::Status launch = function->Launch(
      stream, grid, block, cluster, static_cast<std::uint32_t>(smem_),
      std::span<void* const>(args_.data(), args_.size()));
  if (!launch.ok()) {
    const absl::Status annotated =
        base::WithContext(launch, "launching kernel ", kernel_name_);
    LOG(ERROR) << annotated << " grid=" << grid_x_ << "," << grid_y_ << ","
               << grid_z_ << " block=" << block_x_ << " cluster="
               << (cluster_x_.has_value() ? std::to_string(*cluster_x_)
                                          : std::string("none"))
               << " smem=" << smem_;
    return annotated;
  }
  return launch;
}

}  // namespace openinfer::cuda

#endif  // OPENINFER_CUDA_KERNEL_CALL_H_
