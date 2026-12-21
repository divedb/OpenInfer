#include "openinfer/kernels/jit/embedded_sources.h"

namespace openinfer::kernels::jit {

std::optional<EmbeddedSource> FindEmbeddedSource(std::string_view name) {
  for (const EmbeddedSource& source : EmbeddedKernelSources()) {
    if (source.name == name) {
      return source;
    }
  }
  return std::nullopt;
}

}  // namespace openinfer::kernels::jit
