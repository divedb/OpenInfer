#include "openinfer/model/safetensors.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"
#include "openinfer/base/status_macros.h"

namespace openinfer::model {
namespace {

constexpr std::size_t kLengthBytes = 8;
constexpr std::uint64_t kMaxHeaderSize = 100'000'000;

absl::Status Error(std::string_view message) {
  return absl::InvalidArgumentError(
      absl::StrCat("safetensors error: ", message));
}

// The valid range of the second byte of a UTF-8 sequence led by `lead`, and
// the sequence length; length 0 for a byte that cannot lead.
struct Utf8Lead {
  std::size_t length = 0;
  unsigned min_second = 0x80;
  unsigned max_second = 0xBF;
};

Utf8Lead ClassifyLead(unsigned lead) {
  if (lead >= 0xC2 && lead <= 0xDF) {
    return {.length = 2};
  }
  if (lead >= 0xE0 && lead <= 0xEF) {
    // E0 excludes overlongs, ED excludes surrogates.
    return {.length = 3,
            .min_second = lead == 0xE0 ? 0xA0U : 0x80U,
            .max_second = lead == 0xED ? 0x9FU : 0xBFU};
  }
  if (lead >= 0xF0 && lead <= 0xF4) {
    // F0 excludes overlongs, F4 caps at U+10FFFF.
    return {.length = 4,
            .min_second = lead == 0xF0 ? 0x90U : 0x80U,
            .max_second = lead == 0xF4 ? 0x8FU : 0xBFU};
  }
  return {};
}

// Strict UTF-8 as Rust's str::from_utf8: no overlongs, no surrogates, at
// most U+10FFFF.
bool IsUtf8(std::string_view text) {
  std::size_t i = 0;
  while (i < text.size()) {
    const auto lead = static_cast<unsigned char>(text[i]);
    if (lead < 0x80) {
      ++i;
      continue;
    }
    const Utf8Lead seq = ClassifyLead(lead);
    if (seq.length == 0 || i + seq.length > text.size()) {
      return false;
    }
    for (std::size_t k = 1; k < seq.length; ++k) {
      const auto next = static_cast<unsigned char>(text[i + k]);
      const unsigned low = k == 1 ? seq.min_second : 0x80U;
      const unsigned high = k == 1 ? seq.max_second : 0xBFU;
      if (next < low || next > high) {
        return false;
      }
    }
    i += seq.length;
  }
  return true;
}

absl::StatusOr<std::size_t> ReadUsize(const nlohmann::json& value,
                                      std::string_view what) {
  if (!value.is_number_unsigned()) {
    return Error(absl::StrCat("invalid JSON in header: ", what,
                              " must be an unsigned integer"));
  }
  return static_cast<std::size_t>(value.get<std::uint64_t>());
}

absl::StatusOr<TensorEntry> ReadEntry(const std::string& name,
                                      const nlohmann::json& value) {
  const auto invalid = [&name](std::string_view what) {
    return Error(
        absl::StrCat("invalid JSON in header: tensor `", name, "`: ", what));
  };
  if (!value.is_object()) {
    return invalid("not an object");
  }
  for (const char* field : {"dtype", "shape", "data_offsets"}) {
    if (!value.contains(field)) {
      return invalid(absl::StrCat("missing field `", field, "`"));
    }
  }
  const nlohmann::json& dtype = value.at("dtype");
  const nlohmann::json& shape = value.at("shape");
  const nlohmann::json& offsets = value.at("data_offsets");
  if (!dtype.is_string()) {
    return invalid("dtype is not a string");
  }
  const auto& dtype_name = dtype.get_ref<const std::string&>();
  const auto parsed = ParseSafetensorsDtype(dtype_name);
  if (!parsed.has_value()) {
    return invalid(absl::StrCat("unknown variant `", dtype_name, "`"));
  }
  if (!shape.is_array()) {
    return invalid("shape is not a sequence");
  }
  if (!offsets.is_array() || offsets.size() != 2) {
    return invalid("data_offsets is not a pair");
  }
  TensorEntry entry;
  entry.name = name;
  entry.dtype = *parsed;
  for (const auto& dim : shape) {
    OPENINFER_ASSIGN_OR_RETURN(const std::size_t size,
                               ReadUsize(dim, "a dimension"));
    entry.shape.push_back(size);
  }
  OPENINFER_ASSIGN_OR_RETURN(entry.begin, ReadUsize(offsets[0], "an offset"));
  OPENINFER_ASSIGN_OR_RETURN(entry.end, ReadUsize(offsets[1], "an offset"));
  return entry;
}

// The entries of the header object, `__metadata__` checked and dropped.
absl::StatusOr<std::vector<TensorEntry>> ReadEntries(std::string_view text) {
  nlohmann::json root;
  try {
    root = nlohmann::json::parse(text);
  } catch (const nlohmann::json::parse_error& error) {
    return Error(absl::StrCat("invalid JSON in header: ", error.what()));
  }
  if (!root.is_object()) {
    return Error("invalid JSON in header: expected a map");
  }
  std::vector<TensorEntry> entries;
  entries.reserve(root.size());
  for (const auto& [name, value] : root.items()) {
    if (name != "__metadata__") {
      OPENINFER_ASSIGN_OR_RETURN(TensorEntry entry, ReadEntry(name, value));
      entries.push_back(std::move(entry));
      continue;
    }
    const bool string_map =
        value.is_object() &&
        std::ranges::all_of(value, [](const auto& v) { return v.is_string(); });
    if (!value.is_null() && !string_map) {
      return Error(
          "invalid JSON in header: __metadata__ must map strings to strings");
    }
  }
  return entries;
}

// The byte size of a tensor entry, with safetensors' overflow and sub-byte
// checks.
absl::StatusOr<std::size_t> EntryBytes(const TensorEntry& entry) {
  constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
  const auto overflow = [] {
    return Error(
        "overflow computing buffer size from shape and/or element type");
  };
  std::size_t elements = 1;
  for (const std::size_t dim : entry.shape) {
    if (dim != 0 && elements > kMax / dim) {
      return overflow();
    }
    elements *= dim;
  }
  const std::size_t bits_per_element = BitSize(entry.dtype);
  if (elements > kMax / bits_per_element) {
    return overflow();
  }
  const std::size_t bits = elements * bits_per_element;
  if (bits % 8 != 0) {
    return Error(
        "The slice is slicing for subbytes dtypes, and the slice does not end "
        "up at a byte boundary, this is invalid.");
  }
  return bits / 8;
}

// Checks that the entries, in offset order, tile [0, data_size) exactly.
absl::Status CheckOffsets(const std::vector<TensorEntry>& entries,
                          std::size_t data_size) {
  std::size_t start = 0;
  for (const TensorEntry& entry : entries) {
    if (entry.begin != start || entry.end < entry.begin) {
      return Error(
          absl::StrCat("invalid offset for tensor `", entry.name, "`"));
    }
    start = entry.end;
    OPENINFER_ASSIGN_OR_RETURN(const std::size_t bytes, EntryBytes(entry));
    if (entry.end - entry.begin != bytes) {
      return Error("invalid shape, data type, or offset for tensor");
    }
  }
  if (start != data_size) {
    return Error("incomplete metadata, file not fully covered");
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<SafetensorsHeader> ParseSafetensorsHeader(
    absl::Span<const std::byte> file) {
  if (file.size() < kLengthBytes) {
    return Error("header too small");
  }
  std::uint64_t length = 0;
  for (std::size_t i = 0; i < kLengthBytes; ++i) {
    length |= static_cast<std::uint64_t>(file[i]) << (8 * i);
  }
  if (length > kMaxHeaderSize) {
    return Error("header too large");
  }
  if (length > file.size() - kLengthBytes) {
    return Error("invalid header length");
  }
  const absl::Span<const std::byte> header_bytes =
      file.subspan(kLengthBytes, static_cast<std::size_t>(length));
  // The header is text; the mapping hands it over as bytes.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  const std::string_view text(
      reinterpret_cast<const char*>(header_bytes.data()), header_bytes.size());
  if (!IsUtf8(text)) {
    return Error("invalid UTF-8 in header");
  }

  SafetensorsHeader header;
  header.header_size = static_cast<std::size_t>(length);
  OPENINFER_ASSIGN_OR_RETURN(header.tensors, ReadEntries(text));
  std::ranges::stable_sort(header.tensors, {}, [](const TensorEntry& e) {
    return std::make_tuple(e.begin, e.end);
  });
  OPENINFER_RETURN_IF_ERROR(
      CheckOffsets(header.tensors, file.size() - header.data_offset()));
  return header;
}

absl::StatusOr<std::vector<Tensor>> OpenSafetensorsFile(
    std::string_view path, const base::MmapFile::Options& options) {
  OPENINFER_ASSIGN_OR_RETURN(base::MmapFile file,
                             base::MmapFile::Open(path, options));
  auto shard =
      std::make_shared<const Shard>(std::string(path), std::move(file));
  auto header = ParseSafetensorsHeader(shard->data());
  if (!header.ok()) {
    return base::WithContext(std::move(header).status(), path);
  }
  const absl::Span<const std::byte> data =
      shard->data().subspan(header->data_offset());
  std::vector<Tensor> tensors;
  tensors.reserve(header->tensors.size());
  for (TensorEntry& entry : header->tensors) {
    tensors.emplace_back(
        std::move(entry.name), entry.dtype, std::move(entry.shape),
        data.subspan(entry.begin, entry.end - entry.begin), shard);
  }
  return tensors;
}

}  // namespace openinfer::model
