#ifndef OPENINFER_DISAGG_PROTOCOL_H_
#define OPENINFER_DISAGG_PROTOCOL_H_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/disagg/layout.h"

namespace openinfer::disagg {

/// \brief One destination page: where a logical page must land.
struct DestinationPage {
  bool operator==(const DestinationPage&) const = default;
  std::uint32_t logical_page = 0;
  std::uint32_t physical_page = 0;
  /// `0x`-prefixed lowercase hexadecimal device address.
  std::string address;
  /// Tokens of the prompt this page holds.
  std::uint32_t valid_tokens = 0;
};

/// \brief The pages of one destination rank.
struct DestinationRank {
  bool operator==(const DestinationRank&) const = default;
  std::uint32_t rank = 0;
  std::vector<DestinationPage> pages;
  /// Packed slot, convolution followed by recurrent state. Omitted on
  /// ranks with only full attention layers.
  std::string state_address;
  std::uint64_t state_bytes = 0;
};

/// \brief The Mooncake endpoint and its per-rank page manifests.
struct MooncakeDestination {
  bool operator==(const MooncakeDestination&) const = default;
  std::string endpoint;
  std::vector<DestinationRank> ranks;
};

/// \brief A transfer destination: the prompt identity, the cache layout
/// and the page manifests.
struct Destination {
  bool operator==(const Destination&) const = default;
  std::size_t prompt_token_count = 0;
  std::size_t prefill_token_count = 0;
  /// `sha256:` plus the hex digest of the little-endian token ids.
  std::string prompt_token_digest;
  CacheLayout layout;
  MooncakeDestination mooncake;
};

/// \brief A prefill server's request to attach a destination.
struct AttachDestinationRequest {
  bool operator==(const AttachDestinationRequest&) const = default;
  std::uint32_t version = 1;
  Destination destination;
};

/// \brief The terminal or progress result of one transfer.
struct TransferReceipt {
  std::uint32_t version = 1;
  std::string request_id;
  /// `"ok"`, `"failed"` or `"in_progress"`.
  std::string status;
  std::size_t transferred_tokens = 0;
  std::uint64_t transferred_bytes = 0;
  std::uint32_t first_token = 0;
  bool finished = false;
};

/// \brief Parses a `0x`-prefixed lowercase hexadecimal address.
///
/// \param address The address string.
/// \return        The value, or `InvalidArgument` for a non-canonical
///                spelling (no prefix, uppercase, empty digits, invalid
///                digit or an overflowing value).
[[nodiscard]] absl::StatusOr<std::uint64_t> ParseAddress(
    std::string_view address);

/// \brief Computes the prompt identity digest of a token sequence.
///
/// SHA-256 over the tokens' little-endian `std::uint32_t` encodings,
/// rendered as `sha256:<hex>`.
///
/// \param tokens The prompt token ids.
/// \return       The 71-character digest string.
[[nodiscard]] std::string PromptTokenDigest(
    std::span<const std::uint32_t> tokens);

/// \brief Validates a destination against the prompt and source layout.
///
/// Checks the protocol version, the token counts and digest, the layout
/// against the source's decoded layout (the TP4/PP2 source accepts only
/// a matching TP8/PP1 destination), the endpoint, the rank and logical
/// page ordering with per-page valid-token counts, and that no two page
/// address ranges of a rank overlap.
///
/// \param request        The request to validate.
/// \param prompt_tokens  The prefill request's tokens.
/// \param expected_layout The prefill server's own layout.
/// \return                OK, or `InvalidArgument` with the reference's
///                        message.
[[nodiscard]] absl::Status ValidateAttachDestination(
    const AttachDestinationRequest& request,
    std::span<const std::uint32_t> prompt_tokens,
    const CacheLayout& expected_layout);

/// Checks topology, ranks and ranges again at copy planning time.
[[nodiscard]] absl::Status ValidateManifest(
    const AttachDestinationRequest& request,
    const CacheLayout& expected_layout);

/// \brief Serializes one protocol value to JSON.
///
/// The field names and spellings match the reference's snake_case serde
/// wire format; unknown object members are rejected on parse.
absl::StatusOr<std::string> ToJson(const CacheLayout& value);
absl::StatusOr<std::string> ToJson(const Destination& value);
absl::StatusOr<std::string> ToJson(const AttachDestinationRequest& value);
absl::StatusOr<std::string> ToJson(const TransferReceipt& value);

/// \brief Parses one protocol value from JSON.
absl::StatusOr<CacheLayout> ParseCacheLayout(std::string_view json);
absl::StatusOr<Destination> ParseDestination(std::string_view json);
absl::StatusOr<AttachDestinationRequest> ParseAttachDestinationRequest(
    std::string_view json);
absl::StatusOr<TransferReceipt> ParseTransferReceipt(std::string_view json);

}  // namespace openinfer::disagg

#endif  // OPENINFER_DISAGG_PROTOCOL_H_
