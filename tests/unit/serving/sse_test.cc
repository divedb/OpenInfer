#include "openinfer/serving/sse.h"

#include <gtest/gtest.h>

#include <string>
#include <string_view>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"

namespace openinfer::serving::sse {
namespace {
using Json = nlohmann::ordered_json;

// The JSON member of one event, without the "data: " prefix and the
// trailing blank line.
Json EventPayload(const std::string& event) {
  const std::string_view json = std::string_view(event).substr(6);
  return Json::parse(json.substr(0, json.size() - 2));
}

// The padding member of one event frame.
std::string EventPadding(const std::string& event) {
  return EventPayload(event).at("p").get<std::string>();
}

TEST(SseEventRawTest, WrapsAsDataFrame) {
  EXPECT_EQ(EventRaw("{\"a\":1}"), "data: {\"a\":1}\n\n");
}

TEST(SseDoneTest, IsTheDoneFrame) { EXPECT_EQ(Done(), "data: [DONE]\n\n"); }

TEST(SseEventTest, AppendsPaddingMember) {
  const auto event = Event(Json{{"response", "hi"}});
  ASSERT_TRUE(event.ok()) << event.status();
  EXPECT_TRUE(event->starts_with("data: "));
  EXPECT_TRUE(event->ends_with("\n\n"));

  const Json parsed = EventPayload(*event);
  ASSERT_TRUE(parsed.contains("p"));
  const std::string padding = EventPadding(*event);
  ASSERT_LE(padding.size(), kPaddingCharset.size());
  EXPECT_EQ(kPaddingCharset.substr(0, padding.size()), padding);
  EXPECT_EQ(parsed.at("response").get<std::string>(), "hi");
  // The padding member is appended after the payload's own members.
  EXPECT_EQ(
      parsed.dump(),
      absl::StrCat("{\"response\":\"hi\",\"p\":", Json(padding).dump(), "}"));
}

TEST(SseEventTest, PaddingStaysACharsetPrefixOverManyEvents) {
  for (int i = 0; i < 200; ++i) {
    const auto event = Event(Json{{"response", "x"}});
    ASSERT_TRUE(event.ok());
    const std::string padding = EventPadding(*event);
    ASSERT_LE(padding.size(), kPaddingCharset.size());
    ASSERT_EQ(kPaddingCharset.substr(0, padding.size()), padding) << i;
  }
}

TEST(SseEventTest, InvalidUtf8IsAStatus) {
  const std::string broken = "caf\xC0";
  const auto event = Event(Json{{"response", broken}});
  ASSERT_FALSE(event.ok());
  EXPECT_EQ(event.status().code(), absl::StatusCode::kInternal);
  EXPECT_TRUE(absl::StrCat(event.status().message())
                  .find("failed to serialize output") != std::string::npos)
      << event.status();
}

}  // namespace
}  // namespace openinfer::serving::sse
