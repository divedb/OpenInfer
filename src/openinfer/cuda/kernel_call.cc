#include "openinfer/cuda/kernel_call.h"

#include <absl/strings/str_split.h>

#include <utility>

#include "absl/status/status.h"
#include "openinfer/base/status_macros.h"

#ifndef OPENINFER_NVRTC_DEFAULT_INCLUDES
#define OPENINFER_NVRTC_DEFAULT_INCLUDES ""
#endif

namespace openinfer::cuda {

std::vector<std::string> DefaultNvrtcIncludes() {
  const std::vector<std::string> parts =
      absl::StrSplit(OPENINFER_NVRTC_DEFAULT_INCLUDES, ':');
  std::vector<std::string> includes;
  includes.reserve(parts.size());
  for (const std::string& part : parts) {
    if (!part.empty()) {
      includes.push_back(part);
    }
  }
  return includes;
}

absl::StatusOr<Program> CompileProgram(
    std::string_view source, std::span<const NvrtcHeader> headers,
    NvrtcArch arch,
    std::span<const std::pair<std::string, std::string>> lowered) {
  OPENINFER_ASSIGN_OR_RETURN(
      ProgBuilder builder,
      ProgBuilder::FromCuda(source, std::span<const NvrtcHeader>(headers)));
  ProgBuilder&& pending = std::move(builder).Arch(arch);
  const std::vector<std::string> default_includes = DefaultNvrtcIncludes();
  pending = std::move(pending).Include(
      std::span<const std::string>(default_includes));
  for (const auto& [expression, alias] : lowered) {
    pending = std::move(pending).LowerSymbol(expression, alias);
  }
  return std::move(pending).Compile();
}

}  // namespace openinfer::cuda
