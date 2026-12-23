#include "openinfer/kernels/jit/kernel_family.h"

#include <utility>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/program.h"
#include "openinfer/kernels/jit/embedded_sources.h"

namespace openinfer::kernels::jit {

namespace {

std::optional<cuda::NvrtcArch> ArchFor(std::string_view spelling) {
  if (spelling == "sm_80") {
    return cuda::NvrtcArch::kSm80;
  }
  if (spelling == "sm_90a") {
    return cuda::NvrtcArch::kSm90a;
  }
  if (spelling == "sm_100a") {
    return cuda::NvrtcArch::kSm100a;
  }
  return std::nullopt;
}

absl::StatusOr<std::vector<cuda::NvrtcArch>> LoadArchitectures(
    const nlohmann::json& family, std::string_view name) {
  const auto listed = family.find("archs");
  if (listed == family.end() || !listed->is_array() || listed->empty()) {
    return absl::InternalError(
        absl::StrCat("kernel family ", name, " has no target architectures"));
  }

  std::vector<cuda::NvrtcArch> archs;
  for (const auto& spelling : *listed) {
    if (!spelling.is_string()) {
      return absl::InternalError(absl::StrCat(
          "kernel family ", name, " has a non-string architecture"));
    }
    const auto& target = spelling.get_ref<const std::string&>();
    const auto arch = ArchFor(target);
    if (!arch) {
      return absl::InternalError(
          absl::StrCat("kernel family ", name, " lists unknown arch ", target));
    }
    archs.push_back(*arch);
  }
  return archs;
}

}  // namespace

absl::StatusOr<KernelFamily> KernelFamily::Load(std::string_view name) {
  const std::optional<EmbeddedSource> manifest =
      FindEmbeddedSource("manifest.json");
  if (!manifest.has_value()) {
    return absl::InternalError("kernel manifest missing from the registry");
  }

  const std::string_view manifest_text(manifest->content, manifest->size);
  const nlohmann::json parsed = nlohmann::json::parse(
      manifest_text.begin(), manifest_text.end(), nullptr, false);
  if (parsed.is_discarded()) {
    return absl::InternalError("kernel manifest is not valid JSON");
  }

  const auto families = parsed.find("families");
  if (families == parsed.end() || !families->is_array()) {
    return absl::InternalError("kernel manifest has no families array");
  }

  for (const nlohmann::json& family : *families) {
    const auto family_name = family.find("name");
    if (family_name == family.end() ||
        family_name->get<std::string>() != name) {
      continue;
    }

    const auto entry = family.find("entry");
    const auto sources = family.find("sources");
    if (entry == family.end() || sources == family.end() ||
        !sources->is_array()) {
      return absl::InternalError(
          absl::StrCat("kernel family ", name, " is malformed"));
    }

    std::vector<std::string> registered;
    for (const nlohmann::json& source : *sources) {
      const auto virtual_name = source.find("name");
      if (virtual_name == source.end()) {
        return absl::InternalError(
            absl::StrCat("kernel family ", name, " has a nameless source"));
      }
      const std::string source_name = virtual_name->get<std::string>();
      const std::optional<EmbeddedSource> embedded =
          FindEmbeddedSource(source_name);
      if (!embedded.has_value()) {
        return absl::NotFoundError(absl::StrCat("kernel source ", source_name,
                                                " missing from the registry"));
      }
      registered.emplace_back(embedded->name);
    }

    OPENINFER_ASSIGN_OR_RETURN(auto archs, LoadArchitectures(family, name));

    std::size_t page_tokens = 64;
    const auto tokens = family.find("page_tokens");
    if (tokens != family.end()) {
      page_tokens = tokens->get<std::size_t>();
    }

    return KernelFamily(entry->get<std::string>(), std::move(registered),
                        std::move(archs), page_tokens);
  }

  return absl::NotFoundError(absl::StrCat("no kernel family named ", name));
}

}  // namespace openinfer::kernels::jit
