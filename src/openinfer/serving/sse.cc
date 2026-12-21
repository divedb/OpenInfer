#include "openinfer/serving/sse.h"

#include <utility>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "openinfer/base/chacha_rng.h"

namespace openinfer::serving::sse {
namespace {

// One pad length drawn as a prefix length of the charset: 0..49, the
// reference's `random_range(0..charset.len())`.
std::size_t PadLength() {
  // The padding is not cryptographic; the project RNG keeps one
  // already-audited, clang-tidy-clean source of entropy. A failed OS seed
  // (getrandom unavailable) keeps the stream reproducible rather than
  // failing the response.
  thread_local base::ChaCha20Rng rng = [] {
    auto seeded = base::ChaCha20Rng::FromOsRng();
    if (seeded.ok()) {
      return *seeded;
    }
    return base::ChaCha20Rng::SeedFromU64(0x5353455041444449ULL);
  }();
  return rng.NextU32() % kPaddingCharset.size();
}

}  // namespace

absl::StatusOr<std::string> Event(const nlohmann::ordered_json& payload) {
  const std::size_t pad = PadLength();
  nlohmann::ordered_json event = payload;
  event["p"] = std::string(kPaddingCharset.substr(0, pad));
  std::string data;
  try {
    data = event.dump();
  } catch (const nlohmann::json::exception& error) {
    return absl::InternalError(
        absl::StrCat("failed to serialize output: ", error.what()));
  }
  return EventRaw(data);
}

std::string EventRaw(std::string_view event) {
  std::string frame;
  frame.reserve(event.size() + 8);
  frame.append("data: ");
  frame.append(event);
  frame.append("\n\n");
  return frame;
}

std::string Done() { return "data: [DONE]\n\n"; }

}  // namespace openinfer::serving::sse
