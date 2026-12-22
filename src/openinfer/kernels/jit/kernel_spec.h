#ifndef OPENINFER_KERNELS_JIT_KERNEL_SPEC_H_
#define OPENINFER_KERNELS_JIT_KERNEL_SPEC_H_

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace openinfer::kernels {

/// \brief One kernel the dispatch compiles and registers on a device.
///
/// `name` is the name expression NVRTC lowers (templated kernels spell
/// their template arguments, as in `rmsnorm<1, 5120>`); `smem`,
/// `cluster_size` and `prefill_batch` carry the registration settings of
/// the reference's `KernelLauncher` trait.
struct KernelSpec {
  /// \brief The name expression to lower and file the function under.
  std::string name;

  /// \brief The dynamic shared memory ceiling to raise the function to.
  std::optional<std::size_t> smem = std::nullopt;

  /// \brief The launch cluster size; above 8 also allows the
  /// non-portable cluster attribute.
  std::optional<std::size_t> cluster_size = std::nullopt;

  /// \brief The prefill batch the family launches with; the compiler
  /// collects the value of the first launcher that names one.
  std::optional<std::size_t> prefill_batch = std::nullopt;
};

/// \brief The launcher contract: what the dispatch needs from one
/// operator launcher.
class KernelLauncher {
 public:
  virtual ~KernelLauncher() = default;

  /// \brief Returns the launcher's kernel specification.
  [[nodiscard]] virtual KernelSpec Spec() const = 0;
};

}  // namespace openinfer::kernels

#endif  // OPENINFER_KERNELS_JIT_KERNEL_SPEC_H_
