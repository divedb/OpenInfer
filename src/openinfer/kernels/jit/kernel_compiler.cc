#include "openinfer/kernels/jit/kernel_compiler.h"

#include <algorithm>
#include <array>
#include <utility>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/kernel_call.h"
#include "openinfer/kernels/jit/embedded_sources.h"
#include "openinfer/kernels/jit/kernel_family.h"
#include "openinfer/kernels/peer_allreduce.h"

namespace openinfer::kernels::jit {

namespace {

// The peer-collective symbols of the reference family, lowered only when
// the peer gate is on (the SM80 family has none).
constexpr std::array<std::string_view, 9> kPeerSymbols = {{
    "peer_allreduce_k",
    "peer_allreduce_rms_push_k",
    "peer_allreduce_rms_push_rows1_4cta_k",
    "peer_allreduce_rms_push_cluster8_k",
    "peer_allreduce_rms_2sp_k",
    "peer_allreduce_rms_k",
    "copy_bf16_k",
    "peer_broadcast_k",
    "peer_gather_k",
}};

}  // namespace

absl::StatusOr<KernelCompiler> KernelCompiler::Create(
    std::string_view family, std::span<const KernelSpec> specs,
    std::optional<cuda::NvrtcArch> arch) {
  KernelCompiler compiler;
  compiler.family_ = std::string(family);
  compiler.arch_ = arch;
  for (const KernelSpec& spec : specs) {
    compiler.specs_.push_back(spec);
  }
  std::sort(compiler.specs_.begin(), compiler.specs_.end(),
            [](const KernelSpec& left, const KernelSpec& right) {
              return left.name < right.name;
            });
  // Drop duplicate name expressions; two launchers asking for the same
  // kernel compile it once.
  compiler.specs_.erase(
      std::unique(compiler.specs_.begin(), compiler.specs_.end(),
                  [](const KernelSpec& left, const KernelSpec& right) {
                    return left.name == right.name;
                  }),
      compiler.specs_.end());
  return compiler;
}

KernelCompiler::KernelCompiler(KernelCompiler&& other) noexcept = default;
KernelCompiler& KernelCompiler::operator=(KernelCompiler&& other) noexcept =
    default;
KernelCompiler::~KernelCompiler() = default;

absl::StatusOr<cuda::Program> KernelCompiler::Compile(
    std::optional<cuda::NvrtcArch> device_arch) const {
  if (arch_ && device_arch && arch_ != device_arch) {
    return absl::InvalidArgumentError("NVRTC target does not match device");
  }
  const auto target = arch_ ? arch_ : device_arch;
  OPENINFER_ASSIGN_OR_RETURN(const KernelFamily loaded,
                             KernelFamily::Load(family_));

  const std::optional<EmbeddedSource> entry =
      FindEmbeddedSource(loaded.entry());
  if (!entry.has_value()) {
    return absl::NotFoundError(
        absl::StrCat("kernel entry ", loaded.entry(), " not embedded"));
  }

  std::vector<cuda::NvrtcHeader> headers;
  headers.reserve(loaded.sources().size());
  for (const std::string& name : loaded.sources()) {
    const std::optional<EmbeddedSource> source = FindEmbeddedSource(name);
    if (!source.has_value()) {
      return absl::NotFoundError(
          absl::StrCat("kernel source ", name, " not embedded"));
    }
    if (source->name != loaded.entry()) {
      headers.push_back(
          cuda::NvrtcHeader{std::string(source->name),
                            std::string(source->content, source->size)});
    }
  }

  const std::string_view entry_source(entry->content, entry->size);
  absl::StatusOr<cuda::ProgBuilder> builder = cuda::ProgBuilder::FromCuda(
      entry_source, std::span<const cuda::NvrtcHeader>(headers));
  OPENINFER_RETURN_IF_ERROR(builder.status());

  std::optional<cuda::NvrtcArch> arch = loaded.arch();
  if (target.has_value()) {
    if (std::find(loaded.archs().begin(), loaded.archs().end(), *target) ==
        loaded.archs().end()) {
      return absl::InvalidArgumentError(
          absl::StrCat("kernel family ", family_, " does not target ",
                       cuda::NvrtcArchName(*target)));
    }
    arch = target;
  }

  cuda::ProgBuilder&& pending = std::move(*builder);
  if (arch.has_value()) {
    pending = std::move(pending).Arch(*arch);
  }
  // The kernel sources include CCCL headers (cooperative_groups and
  // friends) the way the kernel tree's compile helper does.
  pending = std::move(pending).Include(cuda::DefaultNvrtcIncludes());
  for (const KernelSpec& spec : specs_) {
    pending = std::move(pending).LowerSymbol(spec.name, spec.name);
  }
  // The peer symbols exist only in families that compile the peer
  // collective sources; lowering them elsewhere fails NVRTC's name
  // expression lookup.
  const bool family_has_peer_sources =
      std::any_of(loaded.sources().begin(), loaded.sources().end(),
                  [](const std::string& name) {
                    return name.find("peer_allreduce") != std::string::npos;
                  });
  if (family_has_peer_sources && PeerAllreduceEnabled()) {
    for (const std::string_view symbol : kPeerSymbols) {
      pending = std::move(pending).LowerSymbol(symbol, symbol);
    }
  }
  return std::move(pending)
      .Define(absl::StrCat("PAGE_TOKENS=", loaded.page_tokens()))
      .Compile();
}

}  // namespace openinfer::kernels::jit
