#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "openinfer/engine/kv_page_manager.h"
#include "support/required.h"

namespace openinfer::engine {
namespace {
using ::openinfer::testing::Required;

using Json = nlohmann::json;

Json LoadScenarios() {
  std::ifstream in(std::string(OPENINFER_GOLDEN_DIR) +
                   "/kv_pages/page_manager.json");
  EXPECT_TRUE(in.good());
  return Json::parse(in).at("scenarios");
}

template <class Handle, class Getter>
void CheckReservation(std::vector<std::optional<Handle>>& handles,
                      std::optional<Handle> handle, const Json& expected,
                      const char* key, Getter getter) {
  if (expected.at("handle").is_null()) {
    EXPECT_FALSE(handle.has_value());
    return;
  }
  ASSERT_EQ(expected.at("handle"), handles.size());
  EXPECT_EQ((Required(handle).*getter)(), expected.at(key));
  handles.push_back(std::move(handle));
}

template <class Handle>
void Drop(std::vector<std::optional<Handle>>& handles, const Json& expected) {
  const auto id = expected.at("handle").get<std::size_t>();
  ASSERT_LT(id, handles.size());
  ASSERT_TRUE(handles[id].has_value());
  handles[id].reset();
}

void CheckState(const KvPageManager& manager, const Json& state) {
  EXPECT_EQ(manager.PagesAvailable(), state.at("pages_available"));
  EXPECT_EQ(manager.TotalPages(), state.at("total_pages"));
  EXPECT_EQ(manager.IsEmpty(), state.at("is_empty"));
  EXPECT_EQ(manager.IsFull(), state.at("is_full"));
}

// Replays one scripted scenario against a fresh manager: handles are kept
// in acquisition order so later drops can refer to them.
void ReplayScenario(const Json& scenario) {
  SCOPED_TRACE(scenario.at("name").get<std::string>());
  KvPageManager manager(scenario.at("max_slots").get<std::size_t>(),
                        scenario.at("page_cnt").get<std::size_t>());
  std::vector<std::optional<KvCacheSlot>> slots;
  std::vector<std::optional<KvCachePage>> pages;

  for (const Json& step : scenario.at("trace")) {
    const std::string op = step.at("op");
    const Json& expected = step.at("result");
    const Json& state = step.at("state");

    if (op == "reserve_slot") {
      CheckReservation(slots, manager.ReserveSlot(), expected, "slot",
                       &KvCacheSlot::slot);
    } else if (op == "reserve_page") {
      auto page = manager.ReservePageWithAlignment(
          expected.at("alignment").get<std::size_t>());
      CheckReservation(pages, std::move(page), expected, "page",
                       &KvCachePage::page);
    } else if (op == "drop_slot") {
      Drop(slots, expected);
    } else if (op == "drop_page") {
      Drop(pages, expected);
    } else {
      FAIL() << "unknown op " << op;
    }
    CheckState(manager, state);
  }
}

TEST(KvPageManagerGoldenTest, ReplaysReferenceScenarios) {
  const Json scenarios = LoadScenarios();
  ASSERT_EQ(scenarios.size(), 12U);
  for (const Json& scenario : scenarios) {
    ReplayScenario(scenario);
  }
}

}  // namespace
}  // namespace openinfer::engine
