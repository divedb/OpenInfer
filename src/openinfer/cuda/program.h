#ifndef OPENINFER_CUDA_PROGRAM_H_
#define OPENINFER_CUDA_PROGRAM_H_

#include <nvrtc.h>

#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"

namespace openinfer::cuda {

class ProgBuilder;

/// \brief Target architectures for NVRTC compilation.
enum class NvrtcArch {
  kSm80,
  kSm90a,
  kSm100a,
};

/// \brief Returns the NVRTC spelling of an architecture
/// (`"sm_80"`, `"sm_90a"`, `"sm_100a"`).
[[nodiscard]] std::string_view NvrtcArchName(NvrtcArch arch);

/// \brief Returns the NVRTC target that runs on a device of compute
/// capability `major.minor`.
///
/// Every 8.x device runs `sm_80` code; the architecture-specific `sm_90a`
/// and `sm_100a` targets run only on 9.0 and 10.0 devices.
///
/// \param major The compute capability major version.
/// \param minor The compute capability minor version.
///
/// \return The target, or `Unimplemented` for any other capability.
[[nodiscard]] absl::StatusOr<NvrtcArch> NvrtcArchFor(int major, int minor);

/// \brief The default NVRTC target when a builder names none.
[[nodiscard]] constexpr NvrtcArch DefaultNvrtcArch() {
  return NvrtcArch::kSm90a;
}

/// \brief A header handed to NVRTC as a named in-memory include.
struct NvrtcHeader {
  /// \brief The name the source includes (`"common.h"`).
  std::string name;
  /// \brief The header's contents, without a trailing NUL.
  std::string content;
};

/// \brief A compiled NVRTC program image with its lowered-symbol table.
///
/// The image is a cubin; `Device::LoadProgram` turns it into a `Module`.
/// Programs are device-independent data: they may be compiled once and
/// loaded on many devices.
class Program {
 public:
  /// \brief Returns the compiled cubin image.
  [[nodiscard]] std::span<const char> cubin() const { return cubin_; }

  /// \brief Returns the alias a lowered symbol was filed under, if it was
  /// lowered through `ProgBuilder::LowerSymbol`.
  ///
  /// \param name The lowered symbol name, as the module reports it.
  [[nodiscard]] std::optional<std::string_view> LoweredAlias(
      std::string_view name) const;

  [[nodiscard]] const auto& lowered_names() const { return lowered_; }

  /// \brief Returns the build (warning) log of the compilation.
  [[nodiscard]] std::string_view log() const { return build_log_; }

 private:
  friend class ProgBuilder;
  Program(std::vector<char> cubin, std::map<std::string, std::string> lowered,
          std::string build_log);

  std::vector<char> cubin_;
  std::map<std::string, std::string> lowered_;
  std::string build_log_;
};

/// \brief Builds and compiles an NVRTC program.
///
/// Chain the setters, then call `Compile`. Symbols that are not
/// `extern "C"` must be registered with `LowerSymbol` before compiling so
/// NVRTC lowers their mangled names.
class ProgBuilder {
 public:
  /// \brief Starts a program from CUDA C++ source and in-memory headers.
  ///
  /// \param source The CUDA C++ source, without a trailing NUL.
  /// \param headers Named headers the source can include.
  ///
  /// \return The builder, or `Internal` when NVRTC cannot create the
  ///         program.
  [[nodiscard]] static absl::StatusOr<ProgBuilder> FromCuda(
      std::string_view source, std::span<const NvrtcHeader> headers);

  ProgBuilder(ProgBuilder&& other) noexcept;
  ProgBuilder& operator=(ProgBuilder&& other) noexcept;
  ~ProgBuilder();

  /// \brief Compiles for `arch` instead of the default.
  [[nodiscard]] ProgBuilder&& Arch(NvrtcArch arch) &&;

  /// \brief Adds include directories to search (`-I`).
  ///
  /// \param includes Directories; each entry may hold several
  ///                 `:`-separated directories.
  [[nodiscard]] ProgBuilder&& Include(std::span<const std::string> includes) &&;

  /// \brief Adds a single include directory to search (`-I`).
  [[nodiscard]] ProgBuilder&& Include(std::string_view include) &&;

  /// \brief Adds a preprocessor definition (`--define-macro`).
  [[nodiscard]] ProgBuilder&& Define(std::string_view definition) &&;

  /// \brief Registers `expression` for lowering and files it under
  /// `alias`.
  ///
  /// \param expression The name expression NVRTC must lower
  ///                   (`"vec_add<float>"`).
  /// \param alias      The name the module function is filed under.
  [[nodiscard]] ProgBuilder&& LowerSymbol(std::string_view expression,
                                          std::string_view alias) &&;

  /// \brief Returns the NVRTC option list `Compile` passes, in order.
  [[nodiscard]] std::vector<std::string> CompileOptions() const;

  /// \brief Compiles the program.
  ///
  /// Warnings land in the program log and `LOG(WARNING)`; failures carry
  /// the log in the status.
  ///
  /// \return The compiled program, or `Internal` with the NVRTC error and
  ///         build log.
  [[nodiscard]] absl::StatusOr<Program> Compile() &&;

 private:
  ProgBuilder() = default;

  void Destroy();

  nvrtcProgram program_ = nullptr;
  std::optional<NvrtcArch> arch_;
  std::map<std::string, std::string> lowered_;
  std::vector<std::string> includes_;
  std::vector<std::string> defines_;
};

}  // namespace openinfer::cuda

#endif  // OPENINFER_CUDA_PROGRAM_H_
