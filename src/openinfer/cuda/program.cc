#include "openinfer/cuda/program.h"

#include <nvrtc.h>

#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "openinfer/base/logging.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/internal/error.h"

namespace openinfer::cuda {

namespace {

// NVRTC wants NUL-terminated strings at stable addresses: the strings are
// collected first, and the pointer array is built from them once every
// string is in place (an SSO string's buffer lives inside the vector
// element, so pointers taken mid-append dangle on reallocation).
struct NvrtcOptions {
  std::vector<std::string> storage;

  [[nodiscard]] std::vector<const char*> pointers() const {
    std::vector<const char*> result;
    result.reserve(storage.size());
    for (const std::string& option : storage) {
      result.push_back(option.c_str());
    }
    return result;
  }
};

std::string_view StripTrailing(std::string_view text) {
  // NVRTC sizes the log including its NUL terminator; an empty log is
  // one NUL byte, a non-empty one ends with newline then NUL.
  while (!text.empty() && (text.back() == '\n' || text.back() == '\0')) {
    text.remove_suffix(1);
  }
  return text;
}

absl::StatusOr<std::string> GetProgramLog(nvrtcProgram program) {
  std::size_t log_size = 0;
  OPENINFER_RETURN_IF_ERROR(internal::NvrtcStatus(
      nvrtcGetProgramLogSize(program, &log_size), "nvrtcGetProgramLogSize"));
  std::string log(log_size, '\0');
  if (log_size > 0) {
    OPENINFER_RETURN_IF_ERROR(internal::NvrtcStatus(
        nvrtcGetProgramLog(program, log.data()), "nvrtcGetProgramLog"));
  }
  return std::string(StripTrailing(log));
}

}  // namespace

std::string_view NvrtcArchName(NvrtcArch arch) {
  switch (arch) {
    case NvrtcArch::kSm80:
      return "sm_80";
    case NvrtcArch::kSm90a:
      return "sm_90a";
    case NvrtcArch::kSm100a:
      return "sm_100a";
  }
  return "sm_90a";
}

absl::StatusOr<NvrtcArch> NvrtcArchFor(int major, int minor) {
  if (major == 8) {
    return NvrtcArch::kSm80;
  }
  if (major == 9 && minor == 0) {
    return NvrtcArch::kSm90a;
  }
  if (major == 10 && minor == 0) {
    return NvrtcArch::kSm100a;
  }
  return absl::UnimplementedError(absl::StrCat(
      "no NVRTC target for compute capability ", major, ".", minor));
}

Program::Program(std::vector<char> cubin,
                 std::map<std::string, std::string> lowered,
                 std::string build_log)
    : cubin_(std::move(cubin)),
      lowered_(std::move(lowered)),
      build_log_(std::move(build_log)) {}

std::optional<std::string_view> Program::LoweredAlias(
    std::string_view name) const {
  const auto it = lowered_.find(std::string(name));
  if (it == lowered_.end()) {
    return std::nullopt;
  }
  return std::string_view(it->second);
}

absl::StatusOr<ProgBuilder> ProgBuilder::FromCuda(
    std::string_view source, std::span<const NvrtcHeader> headers) {
  const std::string source_cstr(source);

  // The header pointers must reference storage that outlives the
  // nvrtcCreateProgram call only; names and contents are copied below.
  std::vector<std::string> names;
  std::vector<std::string> contents;
  names.reserve(headers.size());
  contents.reserve(headers.size());
  for (const NvrtcHeader& header : headers) {
    names.push_back(header.name);
    contents.push_back(header.content);
  }
  std::vector<const char*> name_pointers;
  std::vector<const char*> content_pointers;
  name_pointers.reserve(names.size());
  content_pointers.reserve(contents.size());
  for (std::size_t i = 0; i < names.size(); ++i) {
    name_pointers.push_back(names[i].c_str());
    content_pointers.push_back(contents[i].c_str());
  }

  nvrtcProgram program = nullptr;
  OPENINFER_RETURN_IF_ERROR(internal::NvrtcStatus(
      nvrtcCreateProgram(
          &program, source_cstr.c_str(), nullptr,
          static_cast<int>(name_pointers.size()),
          content_pointers.empty() ? nullptr : content_pointers.data(),
          name_pointers.empty() ? nullptr : name_pointers.data()),
      "nvrtcCreateProgram"));

  ProgBuilder builder;
  builder.program_ = program;
  return builder;
}

ProgBuilder::ProgBuilder(ProgBuilder&& other) noexcept
    : program_(std::exchange(other.program_, nullptr)),
      arch_(std::exchange(other.arch_, std::nullopt)),
      lowered_(std::move(other.lowered_)),
      includes_(std::move(other.includes_)),
      defines_(std::move(other.defines_)) {}

ProgBuilder& ProgBuilder::operator=(ProgBuilder&& other) noexcept {
  if (this != &other) {
    Destroy();
    program_ = std::exchange(other.program_, nullptr);
    arch_ = std::exchange(other.arch_, std::nullopt);
    lowered_ = std::move(other.lowered_);
    includes_ = std::move(other.includes_);
    defines_ = std::move(other.defines_);
  }
  return *this;
}

ProgBuilder::~ProgBuilder() { Destroy(); }

void ProgBuilder::Destroy() {
  if (program_ != nullptr) {
    const absl::Status destroy = internal::NvrtcStatus(
        nvrtcDestroyProgram(&program_), "nvrtcDestroyProgram");
    if (!destroy.ok()) {
      LOG(ERROR) << destroy;
    }
    program_ = nullptr;
  }
}

ProgBuilder&& ProgBuilder::Arch(NvrtcArch arch) && {
  arch_ = arch;
  return std::move(*this);
}

ProgBuilder&& ProgBuilder::Include(std::span<const std::string> includes) && {
  includes_.insert(includes_.end(), includes.begin(), includes.end());
  return std::move(*this);
}

ProgBuilder&& ProgBuilder::Include(std::string_view include) && {
  includes_.emplace_back(include);
  return std::move(*this);
}

ProgBuilder&& ProgBuilder::Define(std::string_view definition) && {
  defines_.emplace_back(definition);
  return std::move(*this);
}

ProgBuilder&& ProgBuilder::LowerSymbol(std::string_view expression,
                                       std::string_view alias) && {
  lowered_[std::string(alias)] = std::string(expression);
  return std::move(*this);
}

std::vector<std::string> ProgBuilder::CompileOptions() const {
  std::vector<std::string> options;
  options.push_back(
      std::string("-arch=") +
      std::string(NvrtcArchName(arch_.value_or(DefaultNvrtcArch()))));
  for (const std::string& include : includes_) {
    // One entry may carry several ':'-separated directories.
    std::size_t start = 0;
    while (start <= include.size()) {
      const std::size_t end = include.find(':', start);
      const std::string dir = include.substr(
          start, end == std::string::npos ? std::string::npos : end - start);
      if (!dir.empty()) {
        options.push_back("-I=" + dir);
      }
      if (end == std::string::npos) {
        break;
      }
      start = end + 1;
    }
  }
  for (const std::string& define : defines_) {
    options.push_back("--define-macro=" + define);
  }
  options.emplace_back("-lineinfo");
  options.emplace_back("-minimal");
  options.emplace_back("--use_fast_math");
  options.emplace_back("--split-compile=64");
  options.emplace_back("--std=c++20");

  return options;
}

absl::StatusOr<Program> ProgBuilder::Compile() && {
  // Advise NVRTC which name expressions need lowering before compilation.
  for (const auto& [alias, expression] : lowered_) {
    OPENINFER_RETURN_IF_ERROR(internal::NvrtcStatus(
        nvrtcAddNameExpression(program_, expression.c_str()),
        "nvrtcAddNameExpression"));
  }

  NvrtcOptions options;
  options.storage = CompileOptions();
  const std::vector<const char*> option_pointers = options.pointers();
  const nvrtcResult build =
      nvrtcCompileProgram(program_, static_cast<int>(option_pointers.size()),
                          option_pointers.data());
  OPENINFER_ASSIGN_OR_RETURN(std::string build_log, GetProgramLog(program_));
  if (!build_log.empty()) {
    LOG(WARNING) << "NVRTC warnings:\n" << build_log;
  }
  if (build != NVRTC_SUCCESS) {
    return internal::NvrtcStatus(build, "nvrtcCompileProgram", build_log);
  }

  std::size_t cubin_size = 0;
  OPENINFER_RETURN_IF_ERROR(internal::NvrtcStatus(
      nvrtcGetCUBINSize(program_, &cubin_size), "nvrtcGetCUBINSize"));
  std::vector<char> cubin(cubin_size);
  OPENINFER_RETURN_IF_ERROR(internal::NvrtcStatus(
      nvrtcGetCUBIN(program_, cubin.data()), "nvrtcGetCUBIN"));

  // After compilation, and before the program is destroyed, resolve the
  // lowered name of every registered expression.
  std::map<std::string, std::string> lowered;
  for (const auto& [alias, expression] : lowered_) {
    const char* lowered_name = nullptr;
    OPENINFER_RETURN_IF_ERROR(internal::NvrtcStatus(
        nvrtcGetLoweredName(program_, expression.c_str(), &lowered_name),
        "nvrtcGetLoweredName"));
    lowered[std::string(lowered_name)] = alias;
  }

  Destroy();
  return Program(std::move(cubin), std::move(lowered), std::move(build_log));
}

}  // namespace openinfer::cuda
