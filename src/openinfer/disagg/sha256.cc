#include "openinfer/disagg/sha256.h"

#include <openssl/sha.h>

#include "absl/log/check.h"

namespace openinfer::disagg {
std::array<std::uint8_t, 32> Sha256(std::span<const std::uint8_t> data) {
  std::array<std::uint8_t, SHA256_DIGEST_LENGTH> digest{};
  CHECK(SHA256(data.data(), data.size(), digest.data()) != nullptr);
  return digest;
}
}  // namespace openinfer::disagg
