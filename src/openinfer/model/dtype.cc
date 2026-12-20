#include "openinfer/model/dtype.h"

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"

namespace openinfer::model {
namespace {

struct Entry {
  SafetensorsDtype dtype;
  std::string_view name;
  std::size_t bits;
  std::optional<config::DType> engine;
};

// In the declaration order of safetensors' `Dtype`.
constexpr std::array<Entry, 19> kEntries = {{
    {SafetensorsDtype::kBool, "BOOL", 8, std::nullopt},
    {SafetensorsDtype::kF4, "F4", 4, std::nullopt},
    {SafetensorsDtype::kF6E2M3, "F6_E2M3", 6, std::nullopt},
    {SafetensorsDtype::kF6E3M2, "F6_E3M2", 6, std::nullopt},
    {SafetensorsDtype::kU8, "U8", 8, config::DType::kUint8},
    {SafetensorsDtype::kI8, "I8", 8, std::nullopt},
    {SafetensorsDtype::kF8E5M2, "F8_E5M2", 8, std::nullopt},
    {SafetensorsDtype::kF8E4M3, "F8_E4M3", 8, config::DType::kFloat8E4M3},
    {SafetensorsDtype::kF8E8M0, "F8_E8M0", 8, std::nullopt},
    {SafetensorsDtype::kI16, "I16", 16, std::nullopt},
    {SafetensorsDtype::kU16, "U16", 16, std::nullopt},
    {SafetensorsDtype::kF16, "F16", 16, config::DType::kFloat16},
    {SafetensorsDtype::kBF16, "BF16", 16, config::DType::kBfloat16},
    {SafetensorsDtype::kI32, "I32", 32, config::DType::kInt32},
    {SafetensorsDtype::kU32, "U32", 32, config::DType::kUint32},
    {SafetensorsDtype::kF32, "F32", 32, config::DType::kFloat32},
    {SafetensorsDtype::kF64, "F64", 64, std::nullopt},
    {SafetensorsDtype::kI64, "I64", 64, std::nullopt},
    {SafetensorsDtype::kU64, "U64", 64, config::DType::kUint64},
}};

const Entry& Find(SafetensorsDtype dtype) {
  return kEntries.at(static_cast<std::size_t>(std::to_underlying(dtype)));
}

}  // namespace

std::string_view SafetensorsDtypeName(SafetensorsDtype dtype) {
  return Find(dtype).name;
}

std::optional<SafetensorsDtype> ParseSafetensorsDtype(std::string_view name) {
  for (const Entry& entry : kEntries) {
    if (entry.name == name) {
      return entry.dtype;
    }
  }
  return std::nullopt;
}

std::size_t BitSize(SafetensorsDtype dtype) { return Find(dtype).bits; }

absl::StatusOr<config::DType> ToDType(SafetensorsDtype dtype) {
  if (const auto& engine = Find(dtype).engine) {
    return *engine;
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "unsupported safetensors dtype ", SafetensorsDtypeName(dtype)));
}

}  // namespace openinfer::model
