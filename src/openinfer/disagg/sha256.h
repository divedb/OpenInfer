#ifndef OPENINFER_DISAGG_SHA256_H_
#define OPENINFER_DISAGG_SHA256_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace openinfer::disagg {

/// \brief The SHA-256 digest of a byte range, FIPS 180-4.
///
/// Uses the system OpenSSL libcrypto implementation.
///
/// \param data The bytes to hash.
/// \return    The 32-byte digest.
[[nodiscard]] std::array<std::uint8_t, 32> Sha256(
    std::span<const std::uint8_t> data);

}  // namespace openinfer::disagg

#endif  // OPENINFER_DISAGG_SHA256_H_
