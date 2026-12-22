#ifndef OPENINFER_KERNELS_JIT_KERNEL_FAMILY_H_
#define OPENINFER_KERNELS_JIT_KERNEL_FAMILY_H_

#include <cuda.h>

#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "openinfer/cuda/program.h"

namespace openinfer::kernels::jit {

/// \brief One operator family of the kernel tree: its entry point, its
/// sources and the architectures it compiles for.
///
/// Families come from the kernel tree's manifest (embedded as
/// `manifest.json`), the single source of truth the CI kernel-source
/// check validates against.
class KernelFamily {
 public:
  /// \brief Loads the family named `name` from the embedded manifest.
  ///
  /// \param name The family name (`"sm80"`, `"reference"`).
  ///
  /// \return The family, or `NotFound` when the manifest names no such
  ///         family; `Internal` when the manifest or any named source is
  ///         malformed or missing from the registry.
  [[nodiscard]] static absl::StatusOr<KernelFamily> Load(std::string_view name);

  /// \brief Returns the entry point's virtual include name.
  [[nodiscard]] std::string_view entry() const { return entry_; }

  /// \brief Returns the family's source names, entry first.
  [[nodiscard]] const std::vector<std::string>& sources() const {
    return sources_;
  }

  /// \brief Returns the family's default NVRTC target: the first the
  /// manifest lists.
  [[nodiscard]] std::optional<cuda::NvrtcArch> arch() const {
    return archs_.empty() ? std::nullopt
                          : std::optional<cuda::NvrtcArch>(archs_.front());
  }

  /// \brief Returns every NVRTC target the family compiles for, default
  /// first.
  [[nodiscard]] const std::vector<cuda::NvrtcArch>& archs() const {
    return archs_;
  }

  /// \brief Returns the `PAGE_TOKENS` definition the family compiles
  /// with.
  [[nodiscard]] std::size_t page_tokens() const { return page_tokens_; }

 private:
  KernelFamily(std::string entry, std::vector<std::string> sources,
               std::vector<cuda::NvrtcArch> archs, std::size_t page_tokens)
      : entry_(std::move(entry)),
        sources_(std::move(sources)),
        archs_(std::move(archs)),
        page_tokens_(page_tokens) {}

  std::string entry_;
  std::vector<std::string> sources_;
  std::vector<cuda::NvrtcArch> archs_;
  std::size_t page_tokens_ = 64;
};

}  // namespace openinfer::kernels::jit

#endif  // OPENINFER_KERNELS_JIT_KERNEL_FAMILY_H_
