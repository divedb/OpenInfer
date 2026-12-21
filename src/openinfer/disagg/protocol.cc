#include "openinfer/disagg/protocol.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "nlohmann/json.hpp"
#include "openinfer/base/status_macros.h"
#include "openinfer/disagg/sha256.h"

namespace openinfer::disagg {
namespace {

using Json = nlohmann::json;

absl::Status Invalid(std::string_view message) {
  return absl::InvalidArgumentError(std::string(message));
}

// --- JSON codecs. Unknown members are rejected so a wire mismatch
// surfaces as an error, not as silently dropped state.

absl::StatusOr<Json> ParseJson(std::string_view json) {
  Json parsed = Json::parse(json, nullptr, false);
  if (parsed.is_discarded()) {
    return Invalid("invalid protocol JSON");
  }
  return parsed;
}

absl::Status CheckFieldType(std::string_view key, const Json& value) {
  if (key == "state" || key == "layout" || key == "mooncake" ||
      key == "destination" || key == "qwen") {
    if (!value.is_object()) {
      return Invalid("expected protocol object");
    }
  } else if (key == "ranks" || key == "regions" || key == "pages" ||
             key == "stages") {
    if (!value.is_array()) {
      return Invalid("expected protocol array");
    }
    if (key == "stages" && !std::ranges::all_of(value, [](const Json& v) {
          return v.is_string();
        })) {
      return Invalid("invalid layer list");
    }
  } else if (key == "finished") {
    if (!value.is_boolean()) {
      return Invalid("expected boolean");
    }
  } else if (key == "kind" || key == "dtype" || key == "architecture" ||
             key == "cache_dtype" || key == "address" ||
             key == "state_address" || key == "endpoint" ||
             key == "prompt_token_digest" || key == "request_id" ||
             key == "status" || key == "checkpoint") {
    if (!value.is_string()) {
      return Invalid("expected protocol string");
    }
  } else {
    const bool wide = key == "page_bytes" || key == "bytes_per_slot" ||
                      key == "state_bytes" || key == "prompt_token_count" ||
                      key == "prefill_token_count" ||
                      key == "transferred_bytes" || key == "transferred_tokens";
    if (!value.is_number_unsigned() ||
        (!wide && value.get<std::uint64_t>() >
                      std::numeric_limits<std::uint32_t>::max())) {
      return Invalid("expected unsigned protocol integer");
    }
  }

  return absl::OkStatus();
}

absl::Status RequireMembers(const Json& object,
                            std::initializer_list<const char*> names,
                            std::initializer_list<const char*> optional = {}) {
  if (!object.is_object()) {
    return Invalid("protocol value must be an object");
  }
  std::size_t present = 0;
  for (const char* name : names) {
    if (!object.contains(name)) {
      return Invalid(absl::StrCat("missing protocol field ", name));
    }
    ++present;
  }
  for (const char* name : optional) {
    present += object.contains(name) ? std::size_t{1} : 0;
  }
  for (const auto& [key, value] : object.items()) {
    OPENINFER_RETURN_IF_ERROR(CheckFieldType(key, value));
  }
  if (object.size() != present) {
    return Invalid("unknown protocol field");
  }
  return absl::OkStatus();
}

absl::StatusOr<StateRegion> StateRegionFromJson(const Json& json) {
  StateRegion region;
  auto members =
      RequireMembers(json, {"kind", "layer_count", "layer_stride", "dtype"});
  if (!members.ok()) {
    return members;
  }
  region.kind = json.at("kind").get<std::string>();
  region.layer_count = json.at("layer_count").get<std::uint32_t>();
  region.layer_stride = json.at("layer_stride").get<std::uint32_t>();
  region.dtype = json.at("dtype").get<std::string>();
  return region;
}

Json StateRegionToJson(const StateRegion& region) {
  return Json{{"kind", region.kind},
              {"layer_count", region.layer_count},
              {"layer_stride", region.layer_stride},
              {"dtype", region.dtype}};
}

absl::StatusOr<StateLayout> StateLayoutFromJson(const Json& json) {
  StateLayout state;
  auto members = RequireMembers(json, {"version", "regions", "bytes_per_slot"});
  if (!members.ok()) {
    return members;
  }
  state.version = json.at("version").get<std::uint32_t>();
  state.bytes_per_slot = json.at("bytes_per_slot").get<std::uint64_t>();
  for (const Json& region : json.at("regions")) {
    auto parsed = StateRegionFromJson(region);
    if (!parsed.ok()) {
      return parsed.status();
    }
    state.regions.push_back(*parsed);
  }
  return state;
}

Json StateLayoutToJson(const StateLayout& state) {
  Json regions = Json::array();
  for (const StateRegion& region : state.regions) {
    regions.push_back(StateRegionToJson(region));
  }
  return Json{{"version", state.version},
              {"regions", regions},
              {"bytes_per_slot", state.bytes_per_slot}};
}

absl::StatusOr<CacheLayout> CacheLayoutFromJson(const Json& json) {
  CacheLayout layout;
  auto members = RequireMembers(
      json,
      {"protocol_version", "layout_version", "architecture", "cache_dtype",
       "tokens_per_page", "layer_count", "row_width", "row_bytes", "page_bytes",
       "tensor_parallel_size", "pipeline_parallel_size"},
      {"state", "qwen"});
  if (!members.ok()) {
    return members;
  }
  layout.protocol_version = json.at("protocol_version").get<std::uint32_t>();
  layout.layout_version = json.at("layout_version").get<std::uint32_t>();
  layout.architecture = json.at("architecture").get<std::string>();
  const auto dtype = ParseCacheDtype(json.at("cache_dtype").get<std::string>());
  if (!dtype.has_value()) {
    return Invalid("unknown cache dtype");
  }
  layout.cache_dtype = *dtype;
  layout.tokens_per_page = json.at("tokens_per_page").get<std::uint32_t>();
  layout.layer_count = json.at("layer_count").get<std::uint32_t>();
  layout.row_width = json.at("row_width").get<std::uint32_t>();
  layout.row_bytes = json.at("row_bytes").get<std::uint32_t>();
  layout.page_bytes = json.at("page_bytes").get<std::uint64_t>();
  layout.tensor_parallel_size =
      json.at("tensor_parallel_size").get<std::uint32_t>();
  layout.pipeline_parallel_size =
      json.at("pipeline_parallel_size").get<std::uint32_t>();
  // The hybrid state block is optional: pure attention architectures
  // omit it entirely.
  if (json.contains("state")) {
    auto state = StateLayoutFromJson(json.at("state"));
    if (!state.ok()) {
      return state.status();
    }
    layout.state = *state;
  }
  if (json.contains("qwen")) {
    const auto& shape = json.at("qwen");
    OPENINFER_RETURN_IF_ERROR(RequireMembers(
        shape, {"checkpoint", "stages", "head_dim", "key_heads", "value_heads",
                "key_dim", "value_dim", "history"}));
    layout.qwen = QwenLayout{shape.at("checkpoint").get<std::string>(),
                             shape.at("stages").get<std::vector<std::string>>(),
                             shape.at("head_dim").get<std::size_t>(),
                             shape.at("key_heads").get<std::size_t>(),
                             shape.at("value_heads").get<std::size_t>(),
                             shape.at("key_dim").get<std::size_t>(),
                             shape.at("value_dim").get<std::size_t>(),
                             shape.at("history").get<std::size_t>()};
  }
  return layout;
}

Json CacheLayoutToJson(const CacheLayout& layout) {
  Json json{{"protocol_version", layout.protocol_version},
            {"layout_version", layout.layout_version},
            {"architecture", layout.architecture},
            {"cache_dtype", CacheDtypeName(layout.cache_dtype)},
            {"tokens_per_page", layout.tokens_per_page},
            {"layer_count", layout.layer_count},
            {"row_width", layout.row_width},
            {"row_bytes", layout.row_bytes},
            {"page_bytes", layout.page_bytes},
            {"tensor_parallel_size", layout.tensor_parallel_size},
            {"pipeline_parallel_size", layout.pipeline_parallel_size}};
  if (layout.state.has_value()) {
    json["state"] = StateLayoutToJson(*layout.state);
  }
  if (layout.qwen) {
    const auto& q = *layout.qwen;
    json["qwen"] = {{"checkpoint", q.checkpoint},   {"stages", q.stages},
                    {"head_dim", q.head_dim},       {"key_heads", q.key_heads},
                    {"value_heads", q.value_heads}, {"key_dim", q.key_dim},
                    {"value_dim", q.value_dim},     {"history", q.history}};
  }
  return json;
}

}  // namespace

absl::StatusOr<std::uint64_t> ParseAddress(std::string_view address) {
  constexpr std::string_view kPrefix = "0x";
  if (!address.starts_with(kPrefix) || address.size() <= kPrefix.size()) {
    return Invalid(
        "destination address must use 0x-prefixed lowercase hexadecimal");
  }
  const std::string_view digits = address.substr(kPrefix.size());
  std::uint64_t value = 0;
  for (const char digit : digits) {
    unsigned nibble = 0;
    if (digit >= '0' && digit <= '9') {
      nibble = static_cast<unsigned>(digit - '0');
    } else if (digit >= 'a' && digit <= 'f') {
      nibble = static_cast<unsigned>(digit - 'a' + 10);
    } else {
      return Invalid(
          "destination address must use 0x-prefixed lowercase hexadecimal");
    }
    if (value > (std::numeric_limits<std::uint64_t>::max() - nibble) / 16) {
      return Invalid("invalid destination address: value overflows u64");
    }
    value = value * 16 + nibble;
  }
  return value;
}

std::string PromptTokenDigest(std::span<const std::uint32_t> tokens) {
  std::vector<std::uint8_t> bytes;
  bytes.reserve(tokens.size() * 4);
  for (const std::uint32_t token : tokens) {
    bytes.push_back(static_cast<std::uint8_t>(token));
    bytes.push_back(static_cast<std::uint8_t>(token >> 8));
    bytes.push_back(static_cast<std::uint8_t>(token >> 16));
    bytes.push_back(static_cast<std::uint8_t>(token >> 24));
  }
  const std::array<std::uint8_t, 32> digest = Sha256(bytes);

  std::string encoded;
  encoded.reserve(7 + 2 * digest.size());
  encoded += "sha256:";
  for (const std::uint8_t byte : digest) {
    absl::StrAppendFormat(&encoded, "%02x", byte);
  }
  return encoded;
}

absl::Status ValidateAttachDestination(
    const AttachDestinationRequest& request,
    std::span<const std::uint32_t> prompt_tokens,
    const CacheLayout& expected_layout) {
  if (request.version != 1) {
    return Invalid(
        absl::StrCat("unsupported destination version ", request.version));
  }

  const Destination& destination = request.destination;
  const std::size_t prefill_tokens = prompt_tokens.size();
  if (destination.prompt_token_count != prompt_tokens.size() ||
      destination.prefill_token_count != prefill_tokens) {
    return Invalid("destination token counts do not match prefill request");
  }
  if (destination.prompt_token_digest != PromptTokenDigest(prompt_tokens)) {
    return Invalid(
        "destination prompt token digest does not match prefill request");
  }
  return ValidateManifest(request, expected_layout);
}

namespace {
absl::Status CheckOverlaps(
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges,
    std::uint32_t rank) {
  std::sort(ranges.begin(), ranges.end());
  for (std::size_t i = 1; i < ranges.size(); ++i) {
    if (ranges[i - 1].second > ranges[i].first) {
      return Invalid(
          absl::StrCat("destination rank ", rank, " page ranges overlap"));
    }
  }
  return absl::OkStatus();
}

absl::Status ValidateRank(const DestinationRank& rank,
                          const CacheLayout& layout,
                          std::size_t prefill_tokens) {
  const auto geometry = layout.RankGeometry(rank.rank);
  const auto pages_required =
      geometry.page_bytes == 0
          ? 0
          : (prefill_tokens - 1) / layout.tokens_per_page + 1;
  std::set<std::uint32_t> physical;
  if (rank.pages.size() != pages_required) {
    return Invalid(absl::StrCat("destination rank ", rank.rank, " has ",
                                rank.pages.size(), " pages, expected ",
                                pages_required));
  }

  std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
  ranges.reserve(rank.pages.size());
  for (std::size_t logical_page = 0; logical_page < rank.pages.size();
       ++logical_page) {
    const DestinationPage& page = rank.pages[logical_page];
    if (!physical.insert(page.physical_page).second) {
      return Invalid("duplicate physical page");
    }
    if (page.logical_page != logical_page) {
      return Invalid("destination logical pages must be unique and ordered");
    }
    const std::size_t remaining =
        prefill_tokens - logical_page * layout.tokens_per_page;
    const std::uint32_t valid_tokens = static_cast<std::uint32_t>(
        std::min<std::size_t>(remaining, layout.tokens_per_page));
    if (page.valid_tokens != valid_tokens) {
      return Invalid(absl::StrCat("destination rank ", rank.rank, " page ",
                                  logical_page, " has ", page.valid_tokens,
                                  " valid tokens, expected ", valid_tokens));
    }

    const auto start = ParseAddress(page.address);
    if (!start.ok()) {
      return start.status();
    }
    if (*start == 0 || *start > std::numeric_limits<std::uint64_t>::max() -
                                    geometry.page_bytes) {
      return Invalid("destination page address range overflows u64");
    }
    ranges.emplace_back(*start, *start + geometry.page_bytes);
  }
  const auto state_bytes = geometry.conv_bytes + geometry.recurrent_bytes;
  if (rank.state_bytes != state_bytes ||
      rank.state_address.empty() != (state_bytes == 0)) {
    return Invalid("missing or truncated destination state");
  }
  if (state_bytes != 0) {
    OPENINFER_ASSIGN_OR_RETURN(const auto start,
                               ParseAddress(rank.state_address));
    if (start == 0 ||
        start > std::numeric_limits<std::uint64_t>::max() - state_bytes) {
      return Invalid("invalid destination state range");
    }
    ranges.emplace_back(start, start + state_bytes);
  }
  return CheckOverlaps(std::move(ranges), rank.rank);
}
}  // namespace

absl::Status ValidateManifest(const AttachDestinationRequest& request,
                              const CacheLayout& expected_layout) {
  const auto& destination = request.destination;
  if (request.version != 1 || destination.prefill_token_count == 0 ||
      destination.prompt_token_count != destination.prefill_token_count) {
    return Invalid("invalid transfer version or prompt length");
  }
  const auto decoded = expected_layout.DecodedLayout();
  if (!decoded.ok()) {
    return decoded.status();
  }
  if (!(destination.layout == *decoded)) {
    return Invalid("destination cache layout does not match prefill server");
  }
  if (destination.mooncake.endpoint.empty()) {
    return Invalid("destination Mooncake endpoint is empty");
  }

  const auto& ranks = destination.mooncake.ranks;
  if (ranks.size() != std::size_t{decoded->tensor_parallel_size} *
                          decoded->pipeline_parallel_size) {
    return Invalid("destination rank count does not match cache layout");
  }
  for (std::size_t i = 0; i < ranks.size(); ++i) {
    if (ranks[i].rank != i) {
      return Invalid("destination ranks must be unique and ordered");
    }
    OPENINFER_RETURN_IF_ERROR(
        ValidateRank(ranks[i], *decoded, destination.prefill_token_count));
  }
  return absl::OkStatus();
}

absl::StatusOr<std::string> ToJson(const CacheLayout& value) {
  return CacheLayoutToJson(value).dump();
}

absl::StatusOr<std::string> ToJson(const Destination& value) {
  Json json{{"prompt_token_count", value.prompt_token_count},
            {"prefill_token_count", value.prefill_token_count},
            {"prompt_token_digest", value.prompt_token_digest},
            {"layout", CacheLayoutToJson(value.layout)},
            {"mooncake", Json{{"endpoint", value.mooncake.endpoint},
                              {"ranks", Json::array()}}}};
  for (const DestinationRank& rank : value.mooncake.ranks) {
    Json pages = Json::array();
    for (const DestinationPage& page : rank.pages) {
      pages.push_back(Json{{"logical_page", page.logical_page},
                           {"physical_page", page.physical_page},
                           {"address", page.address},
                           {"valid_tokens", page.valid_tokens}});
    }
    Json entry{{"rank", rank.rank}, {"pages", std::move(pages)}};
    if (rank.state_bytes != 0 || !rank.state_address.empty()) {
      entry["state_address"] = rank.state_address;
      entry["state_bytes"] = rank.state_bytes;
    }
    json["mooncake"]["ranks"].push_back(std::move(entry));
  }
  return json.dump();
}

absl::StatusOr<std::string> ToJson(const AttachDestinationRequest& value) {
  Json json{{"version", value.version}};
  const auto destination = ToJson(value.destination);
  if (!destination.ok()) {
    return destination.status();
  }
  json["destination"] = Json::parse(*destination, nullptr, false);
  return json.dump();
}

absl::StatusOr<std::string> ToJson(const TransferReceipt& value) {
  return Json{{"version", value.version},
              {"request_id", value.request_id},
              {"status", value.status},
              {"transferred_tokens", value.transferred_tokens},
              {"transferred_bytes", value.transferred_bytes},
              {"first_token", value.first_token},
              {"finished", value.finished}}
      .dump();
}

absl::StatusOr<CacheLayout> ParseCacheLayout(std::string_view json) {
  const auto parsed = ParseJson(json);
  if (!parsed.ok()) {
    return parsed.status();
  }
  return CacheLayoutFromJson(*parsed);
}

absl::StatusOr<Destination> ParseDestination(std::string_view json) {
  const auto parsed = ParseJson(json);
  if (!parsed.ok()) {
    return parsed.status();
  }
  Destination destination;
  auto members =
      RequireMembers(*parsed, {"prompt_token_count", "prefill_token_count",
                               "prompt_token_digest", "layout", "mooncake"});
  if (!members.ok()) {
    return members;
  }
  destination.prompt_token_count =
      parsed->at("prompt_token_count").get<std::size_t>();
  destination.prefill_token_count =
      parsed->at("prefill_token_count").get<std::size_t>();
  destination.prompt_token_digest =
      parsed->at("prompt_token_digest").get<std::string>();
  const auto layout = CacheLayoutFromJson(parsed->at("layout"));
  if (!layout.ok()) {
    return layout.status();
  }
  destination.layout = *layout;

  const Json& mooncake = parsed->at("mooncake");
  auto mooncake_members = RequireMembers(mooncake, {"endpoint", "ranks"});
  if (!mooncake_members.ok()) {
    return mooncake_members;
  }
  destination.mooncake.endpoint = mooncake.at("endpoint").get<std::string>();
  for (const Json& rank : mooncake.at("ranks")) {
    DestinationRank parsed_rank;
    auto rank_members = RequireMembers(rank, {"rank", "pages"},
                                       {"state_address", "state_bytes"});
    if (!rank_members.ok()) {
      return rank_members;
    }
    if (rank.contains("state_address") != rank.contains("state_bytes")) {
      return Invalid("incomplete state manifest");
    }
    if (rank.contains("state_bytes")) {
      parsed_rank.state_address = rank.at("state_address").get<std::string>();
      parsed_rank.state_bytes = rank.at("state_bytes").get<std::uint64_t>();
    }
    parsed_rank.rank = rank.at("rank").get<std::uint32_t>();
    for (const Json& page : rank.at("pages")) {
      DestinationPage parsed_page;
      auto page_members = RequireMembers(
          page, {"logical_page", "physical_page", "address", "valid_tokens"});
      if (!page_members.ok()) {
        return page_members;
      }
      parsed_page.logical_page = page.at("logical_page").get<std::uint32_t>();
      parsed_page.physical_page = page.at("physical_page").get<std::uint32_t>();
      parsed_page.address = page.at("address").get<std::string>();
      parsed_page.valid_tokens = page.at("valid_tokens").get<std::uint32_t>();
      parsed_rank.pages.push_back(std::move(parsed_page));
    }
    destination.mooncake.ranks.push_back(std::move(parsed_rank));
  }
  return destination;
}

absl::StatusOr<AttachDestinationRequest> ParseAttachDestinationRequest(
    std::string_view json) {
  const auto parsed = ParseJson(json);
  if (!parsed.ok()) {
    return parsed.status();
  }
  AttachDestinationRequest request;
  auto members = RequireMembers(*parsed, {"version", "destination"});
  if (!members.ok()) {
    return members;
  }
  request.version = parsed->at("version").get<std::uint32_t>();
  const auto destination = ParseDestination(parsed->at("destination").dump());
  if (!destination.ok()) {
    return destination.status();
  }
  request.destination = *destination;
  return request;
}

absl::StatusOr<TransferReceipt> ParseTransferReceipt(std::string_view json) {
  const auto parsed = ParseJson(json);
  if (!parsed.ok()) {
    return parsed.status();
  }
  TransferReceipt receipt;
  auto members = RequireMembers(
      *parsed, {"version", "request_id", "status", "transferred_tokens",
                "transferred_bytes", "first_token", "finished"});
  if (!members.ok()) {
    return members;
  }
  receipt.version = parsed->at("version").get<std::uint32_t>();
  receipt.request_id = parsed->at("request_id").get<std::string>();
  receipt.status = parsed->at("status").get<std::string>();
  receipt.transferred_tokens =
      parsed->at("transferred_tokens").get<std::size_t>();
  receipt.transferred_bytes =
      parsed->at("transferred_bytes").get<std::uint64_t>();
  receipt.first_token = parsed->at("first_token").get<std::uint32_t>();
  receipt.finished = parsed->at("finished").get<bool>();
  return receipt;
}

}  // namespace openinfer::disagg
