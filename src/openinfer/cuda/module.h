#ifndef OPENINFER_CUDA_MODULE_H_
#define OPENINFER_CUDA_MODULE_H_

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/cuda/stream.h"

namespace openinfer::cuda {

class Program;
class Stream;

namespace internal {

/// \brief Shared module state: the loaded `CUmodule` and the context it
/// was loaded in. Function handles keep this alive; the module unloads
/// when the last reference drops.
class ModuleInner {
 public:
  ModuleInner(CUmodule module, std::shared_ptr<Context> context)
      : module_(module), context_(std::move(context)) {}

  ModuleInner(const ModuleInner&) = delete;
  ModuleInner& operator=(const ModuleInner&) = delete;

  ~ModuleInner();

  /// \brief Returns the raw module handle.
  [[nodiscard]] CUmodule handle() const { return module_; }

 private:
  CUmodule module_;
  std::shared_ptr<Context> context_;
};

}  // namespace internal

/// \brief The static properties of a loaded kernel.
struct FunctionAttributes {
  /// \brief Maximum threads per block a launch of this function allows.
  std::size_t max_threads_per_block = 0;
  /// \brief Statically allocated shared memory per block, in bytes.
  std::size_t shared_size = 0;
  /// \brief Registers used per thread.
  std::size_t num_regs = 0;
};

/// \brief A loaded kernel function.
///
/// Functions are created by `Device::LoadProgram`; they keep their module
/// and context alive. Cheap to copy (a handle plus shared state).
class Function {
 public:
  Function() = default;

  /// \brief Loads one `CUfunction`: prefetches the code, then reads its
  /// name and static attributes.
  ///
  /// \param module  The module state the function keeps alive.
  /// \param hfunc  The raw function handle.
  ///
  /// \return `(name, function)` — the name the module reports, before any
  ///         program alias is applied.
  [[nodiscard]] static absl::StatusOr<std::pair<std::string, Function>> Create(
      const std::shared_ptr<internal::ModuleInner>& module, CUfunction hfunc);

  /// \brief Returns the static attributes of the function.
  [[nodiscard]] const FunctionAttributes& attributes() const {
    return attributes_;
  }

  /// \brief Raises the dynamic shared memory ceiling of the function.
  ///
  /// \param smem Dynamic shared memory bytes per block.
  [[nodiscard]] absl::Status SetMaxDynamicSmem(std::size_t smem) const;

  /// \brief Sets whether non-portable cluster sizes may be used.
  [[nodiscard]] absl::Status SetNonPortableClusterSize(bool allowed) const;

  /// \brief Prefetches the function's code onto the device.
  [[nodiscard]] absl::Status Load() const;

  /// \brief Returns the occupancy: maximum blocks per multiprocessor.
  ///
  /// \param block_size Threads per block of the intended launches.
  /// \param smem        Dynamic shared memory bytes per block.
  [[nodiscard]] absl::StatusOr<std::size_t> Occupancy(std::size_t block_size,
                                                      std::size_t smem) const;

  /// \brief Launches the kernel on `stream`.
  ///
  /// \param stream The stream to launch on.
  /// \param grid   Grid dimensions.
  /// \param block  Block dimensions.
  /// \param cluster Cluster dimensions, if the kernel uses thread-block
  ///                clusters.
  /// \param smem   Dynamic shared memory bytes per block.
  /// \param params Kernel parameters: one pointer per kernel argument,
  ///               each pointing at the argument value. The values must
  ///               outlive the asynchronous launch.
  [[nodiscard]] absl::Status Launch(const Stream& stream, dim3 grid, dim3 block,
                                    std::optional<dim3> cluster,
                                    std::uint32_t smem,
                                    std::span<void* const> params) const;

 private:
  friend class Device;

  Function(CUfunction function, FunctionAttributes attributes,
           std::shared_ptr<internal::ModuleInner> module)
      : function_(function),
        attributes_(attributes),
        module_(std::move(module)) {}

  CUfunction function_ = nullptr;
  FunctionAttributes attributes_;
  std::shared_ptr<internal::ModuleInner> module_;
};  /// \brief A loaded NVRTC program: the module's functions by name.
///
/// Functions are looked up by the name `Program::LoweredAlias` filed them
/// under (the alias, or the plain symbol for `extern "C"` kernels).
class Module {
 public:
  Module() = default;

  /// \brief Returns the function registered under `name`.
  ///
  /// \param name The kernel name.
  ///
  /// \return The function, or `NotFound` when no function is filed under
  ///         the name.
  [[nodiscard]] absl::StatusOr<const Function*> Get(
      std::string_view name) const;

  /// \brief Returns the number of loaded functions.
  [[nodiscard]] std::size_t function_count() const { return functions_.size(); }

 private:
  friend class Device;

  Module(std::vector<Function> functions,
         absl::flat_hash_map<std::string, std::size_t> by_name)
      : functions_(std::move(functions)), by_name_(std::move(by_name)) {}

  // Populated once at load time; the vector never moves afterwards, so
  // the pointers returned by Get stay valid for the module's lifetime.
  std::vector<Function> functions_;
  absl::flat_hash_map<std::string, std::size_t> by_name_;
};

}  // namespace openinfer::cuda

#endif  // OPENINFER_CUDA_MODULE_H_
