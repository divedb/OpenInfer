#ifndef OPENINFER_KERNELS_JIT_KERNEL_COMPILER_H_
#define OPENINFER_KERNELS_JIT_KERNEL_COMPILER_H_

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/cuda/program.h"
#include "openinfer/kernels/jit/kernel_spec.h"

namespace openinfer::kernels::jit {

/// \brief Compiles the selected kernels of one family and registers them
/// on a device.
///
/// The kernels come from launcher specifications (sorted and deduplicated
/// by name); the sources come from the embedded registry through the
/// family's entry point and header set.
class KernelCompiler {
 public:
  /// \brief Collects the launcher specifications.
  ///
  /// \param family The operator family to compile.
  /// \param specs  One specification per kernel; duplicates by name are
  ///               dropped, the rest sorted.
  /// \param arch   The NVRTC target; defaults to the device target when
  ///               loading or the family default for offline compilation.
  ///               `Compile` rejects a target the family does not list.
  [[nodiscard]] static absl::StatusOr<KernelCompiler> Create(
      std::string_view family, std::span<const KernelSpec> specs,
      std::optional<cuda::NvrtcArch> arch = std::nullopt);

  KernelCompiler(KernelCompiler&& other) noexcept;
  KernelCompiler& operator=(KernelCompiler&& other) noexcept;
  KernelCompiler(const KernelCompiler&) = delete;
  KernelCompiler& operator=(const KernelCompiler&) = delete;
  ~KernelCompiler();

  /// \brief Compiles the family for the selected target architecture.
  ///
  /// The peer-collective symbols are lowered only when the peer gate is
  /// on; `PAGE_TOKENS` comes from the family.
  ///
  /// \param device_arch Target of the loading device, absent for offline
  /// builds.
  /// \return The compiled program, `InvalidArgument` for a target the
  ///         family does not list, or the NVRTC failure with the build
  ///         log.
  [[nodiscard]] absl::StatusOr<cuda::Program> Compile(
      std::optional<cuda::NvrtcArch> device_arch = std::nullopt) const;

  /// \brief Returns the collected kernel specifications, sorted by name.
  [[nodiscard]] std::span<const KernelSpec> specs() const { return specs_; }

 private:
  KernelCompiler() = default;

  std::string family_;
  std::vector<KernelSpec> specs_;
  std::optional<cuda::NvrtcArch> arch_;
  std::optional<cuda::Program> program_;
};

}  // namespace openinfer::kernels::jit

#endif  // OPENINFER_KERNELS_JIT_KERNEL_COMPILER_H_
