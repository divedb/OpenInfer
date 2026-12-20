#include "openinfer/config/dtype.h"

#include <array>
#include <optional>
#include <string_view>
#include <utility>

namespace openinfer::config {
namespace {

struct Names {
  DType dtype;
  std::string_view config;
  std::string_view debug;
};

// In the reference's declaration order, which is also the order its serde
// error messages list the variants in.
constexpr std::array<Names, 9> kNames = {{
    {DType::kBfloat16, "bfloat16", "Bfloat16"},
    {DType::kFloat16, "float16", "Float16"},
    {DType::kFloat32, "float32", "Float32"},
    {DType::kFloat8E4M3, "float8e4m3", "Float8E4M3"},
    {DType::kInt32, "int32", "Int32"},
    {DType::kUint8, "uint8", "Uint8"},
    {DType::kUint32, "uint32", "Uint32"},
    {DType::kUint64, "uint64", "Uint64"},
    {DType::kCustom, "custom", "Custom"},
}};

const Names& Find(DType dtype) {
  return kNames.at(static_cast<std::size_t>(std::to_underlying(dtype)));
}

}  // namespace

std::string_view DTypeConfigName(DType dtype) { return Find(dtype).config; }

std::string_view DTypeDebugName(DType dtype) { return Find(dtype).debug; }

std::optional<DType> ParseDTypeConfigName(std::string_view name) {
  for (const Names& entry : kNames) {
    if (entry.config == name) {
      return entry.dtype;
    }
  }
  return std::nullopt;
}

}  // namespace openinfer::config
