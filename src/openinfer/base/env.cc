#include "openinfer/base/env.h"

#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include "absl/status/status.h"
#include "absl/strings/match.h"
#include "openinfer/base/status_macros.h"

namespace openinfer::base {
namespace {

struct BoolWord {
  std::string_view word;
  bool value;
};

constexpr std::array<BoolWord, 8> kBoolWords = {{
    {"1", true},
    {"true", true},
    {"on", true},
    {"yes", true},
    {"0", false},
    {"false", false},
    {"off", false},
    {"no", false},
}};

absl::StatusOr<bool> ParseBoolFlag(std::string_view text) {
  for (const auto& [word, value] : kBoolWords) {
    if (absl::EqualsIgnoreCase(text, word)) {
      return value;
    }
  }

  return absl::InvalidArgumentError(
      "expected one of 1, true, on, yes, 0, false, off, no");
}

std::optional<std::string> GetProcessEnv(std::string_view name) {
  // getenv requires a terminated name and returns process-owned storage.
  const std::string key(name);
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  const char* value = std::getenv(key.c_str());

  if (value == nullptr) return std::nullopt;

  return std::string(value);
}

absl::StatusOr<std::uint64_t> ParseUint64(std::string_view text) {
  if (text.starts_with('+')) text.remove_prefix(1);

  if (text.empty()) {
    return absl::InvalidArgumentError("expected decimal digits");
  }

  std::uint64_t number = 0;
  const auto* end = text.data() + text.size();
  const auto [ptr, error] = std::from_chars(text.data(), end, number);

  if (error == std::errc::result_out_of_range) {
    return absl::InvalidArgumentError("value exceeds uint64_t range");
  }

  if (error != std::errc{} || ptr != end) {
    return absl::InvalidArgumentError("expected a nonnegative decimal integer");
  }

  return number;
}

template <typename T>
absl::StatusOr<std::optional<T>> GetParsed(
    const Env& env, std::string_view name,
    absl::StatusOr<T> (*parse)(std::string_view)) {
  OPENINFER_ASSIGN_OR_RETURN(const auto raw, env.Get(name));

  if (!raw) return std::nullopt;

  OPENINFER_ASSIGN_OR_RETURN(const auto parsed, parse(*raw),
                             _.SetPrepend() << "invalid " << name << ": ");

  return std::optional<T>(parsed);
}

}  // namespace

Env::Env(Lookup lookup) : lookup_(std::move(lookup)) {}

Env Env::FromProcess() { return Env(GetProcessEnv); }

Env Env::FromLookup(Lookup lookup) { return Env(std::move(lookup)); }

absl::StatusOr<std::optional<std::string>> Env::Get(
    std::string_view name) const {
  if (name.empty() || name.contains('=') || name.contains('\0')) {
    return absl::InvalidArgumentError("invalid environment variable name");
  }

  if (!lookup_) {
    return absl::InvalidArgumentError("empty environment lookup callback");
  }

  return lookup_(name);
}

absl::StatusOr<std::optional<bool>> Env::GetBool(std::string_view name) const {
  return GetParsed(*this, name, ParseBoolFlag);
}

absl::StatusOr<std::optional<std::uint64_t>> Env::GetUint64(
    std::string_view name) const {
  return GetParsed(*this, name, ParseUint64);
}

absl::StatusOr<bool> Env::GetBoolOr(std::string_view name,
                                    bool fallback) const {
  OPENINFER_ASSIGN_OR_RETURN(const auto value, GetBool(name));

  return value.value_or(fallback);
}

absl::StatusOr<std::uint64_t> Env::GetUint64Or(std::string_view name,
                                               std::uint64_t fallback) const {
  OPENINFER_ASSIGN_OR_RETURN(const auto value, GetUint64(name));

  return value.value_or(fallback);
}

}  // namespace openinfer::base
