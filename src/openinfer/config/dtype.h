#ifndef OPENINFER_CONFIG_DTYPE_H_
#define OPENINFER_CONFIG_DTYPE_H_

#include <cstddef>
#include <optional>
#include <string_view>

namespace openinfer::config {

/// \brief Element types the engine knows, as in the reference's `DType`.
///
/// A model's `torch_dtype` and every weight tensor map onto this set. Only
/// `kBfloat16` models execute; the others exist for weights and host data.
enum class DType {
  kBfloat16,
  kFloat16,
  kFloat32,
  kFloat8E4M3,
  kInt32,
  kUint8,
  kUint32,
  kUint64,
  /// A device-side handle type (a CUDA tensor map). Never produced by a
  /// weight file and without a host byte size; a config may still name it.
  kCustom,
};

/// \brief Returns the bytes per element.
///
/// \param dtype Any value but `kCustom`.
/// \return The element size; nullopt for `kCustom`.
[[nodiscard]] constexpr std::optional<std::size_t> ByteSize(DType dtype) {
  switch (dtype) {
    case DType::kBfloat16:
    case DType::kFloat16:
      return 2;
    case DType::kFloat32:
    case DType::kInt32:
    case DType::kUint32:
      return 4;
    case DType::kFloat8E4M3:
    case DType::kUint8:
      return 1;
    case DType::kUint64:
      return 8;
    case DType::kCustom:
      return std::nullopt;
  }
  return std::nullopt;
}

/// \brief Returns the config spelling (`"bfloat16"`, `"float8e4m3"`, ...).
///
/// \param dtype The type to name.
/// \return The lowercase name a `config.json` uses for it.
[[nodiscard]] std::string_view DTypeConfigName(DType dtype);

/// \brief Returns the reference's Debug spelling (`"Bfloat16"`, ...).
///
/// \param dtype The type to name.
/// \return The variant name as the reference prints it.
[[nodiscard]] std::string_view DTypeDebugName(DType dtype);

/// \brief Parses a config spelling.
///
/// \param name A lowercase name as accepted by the reference.
/// \return The type, or nullopt for an unknown name.
[[nodiscard]] std::optional<DType> ParseDTypeConfigName(std::string_view name);

}  // namespace openinfer::config

#endif  // OPENINFER_CONFIG_DTYPE_H_
