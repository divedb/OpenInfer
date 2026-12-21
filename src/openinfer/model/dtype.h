#ifndef OPENINFER_MODEL_DTYPE_H_
#define OPENINFER_MODEL_DTYPE_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

#include "absl/status/statusor.h"
#include "openinfer/base/bfloat16.h"
#include "openinfer/config/dtype.h"

namespace openinfer::model {

/// \brief Element types a safetensors header may name (safetensors 0.6.0).
///
/// A file may hold any of them; only those with a `config::DType`
/// counterpart can be read as typed data.
enum class SafetensorsDtype {
  kBool,
  kF4,
  kF6E2M3,
  kF6E3M2,
  kU8,
  kI8,
  kF8E5M2,
  kF8E4M3,
  kF8E8M0,
  kI16,
  kU16,
  kF16,
  kBF16,
  kI32,
  kU32,
  kF32,
  kF64,
  kI64,
  kU64,
};

/// \brief Returns the header spelling (`"BF16"`, `"F8_E4M3"`, ...), which is
///        also how the reference prints the type.
///
/// \param dtype The type to name.
/// \return      Its safetensors name.
[[nodiscard]] std::string_view SafetensorsDtypeName(SafetensorsDtype dtype);

/// \brief Parses a header spelling.
///
/// \param name The `dtype` string of a tensor entry.
/// \return     The type, or nullopt for an unknown name.
[[nodiscard]] std::optional<SafetensorsDtype> ParseSafetensorsDtype(
    std::string_view name);

/// \brief Returns the bits per element (4 and 6 for the packed float types).
///
/// \param dtype The type.
/// \return      The element width in bits.
[[nodiscard]] std::size_t BitSize(SafetensorsDtype dtype);

/// \brief Maps a file dtype onto the engine's dtype set.
///
/// \param dtype The type from a header.
/// \return The engine dtype, or `InvalidArgument` (`unsupported safetensors
///         dtype F64`) for the types the reference rejects.
[[nodiscard]] absl::StatusOr<config::DType> ToDType(SafetensorsDtype dtype);

/// \brief The engine dtype of a host element type, for typed tensor reads.
///
/// Specialised for the types the reference implements `DTypeSupport` for
/// and that have a host representation here.
template <typename T>
struct DTypeOf;

template <>
struct DTypeOf<base::BFloat16> {
  static constexpr config::DType kValue = config::DType::kBfloat16;
};
template <>
struct DTypeOf<float> {
  static constexpr config::DType kValue = config::DType::kFloat32;
};
template <>
struct DTypeOf<std::uint64_t> {
  static constexpr config::DType kValue = config::DType::kUint64;
};
template <>
struct DTypeOf<std::uint32_t> {
  static constexpr config::DType kValue = config::DType::kUint32;
};
template <>
struct DTypeOf<std::int32_t> {
  static constexpr config::DType kValue = config::DType::kInt32;
};
template <>
struct DTypeOf<std::uint8_t> {
  static constexpr config::DType kValue = config::DType::kUint8;
};

}  // namespace openinfer::model

#endif  // OPENINFER_MODEL_DTYPE_H_
