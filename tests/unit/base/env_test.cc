#include "openinfer/base/env.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"

namespace openinfer::base {
namespace {

// Sets `name` to `value`, or unsets it, and puts back what was there.
class ScopedEnv {
 public:
  ScopedEnv(std::string name, std::optional<std::string_view> value)
      : name_(std::move(name)),
        previous_(Env::FromProcess().Get(name_).value()) {
    Set(value);
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;
  ScopedEnv(ScopedEnv&&) = delete;
  ScopedEnv& operator=(ScopedEnv&&) = delete;
  ~ScopedEnv() { Set(previous_); }

 private:
  // Only this thread touches the environment: GoogleTest runs a binary's
  // cases one at a time.
  void Set(const std::optional<std::string_view>& value) {
    if (value.has_value()) {
      // NOLINTNEXTLINE(concurrency-mt-unsafe)
      CHECK_EQ(setenv(name_.c_str(), std::string(*value).c_str(), 1), 0);
    } else {
      // NOLINTNEXTLINE(concurrency-mt-unsafe)
      CHECK_EQ(unsetenv(name_.c_str()), 0);
    }
  }

  std::string name_;
  std::optional<std::string> previous_;
};

constexpr std::string_view kName = "OPENINFER_TEST_VARIABLE";

Env WithValue(std::string_view text) {
  return Env::FromLookup(
      [value = std::string(text)](std::string_view) { return value; });
}

template <typename T>
void ExpectValue(const absl::StatusOr<T>& result,
                 std::type_identity_t<T> expected) {
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(*result, expected);
}

TEST(EnvTest, ProcessLookupCopiesTheValueAndHonoursViewLength) {
  const Env env = Env::FromProcess();
  const ScopedEnv set(std::string(kName), "first");
  const std::string extended = absl::StrCat(kName, "_EXTRA");
  const auto value =
      env.Get(std::string_view(extended).substr(0, kName.size()));
  const ScopedEnv changed(std::string(kName), "second");
  ExpectValue(value, "first");
  ExpectValue(env.Get(kName), "second");
}

TEST(EnvTest, UnsetIsAbsentUntilTheCallerAppliesADefault) {
  const Env env = Env::FromProcess();
  const ScopedEnv unset(std::string(kName), std::nullopt);
  ExpectValue(env.Get(kName), std::nullopt);
  ExpectValue(env.GetBool(kName), std::nullopt);
  ExpectValue(env.GetUint64(kName), std::nullopt);
  ExpectValue(env.GetBoolOr(kName, false), false);
  ExpectValue(env.GetBoolOr(kName, true), true);
  ExpectValue(env.GetUint64Or(kName, 512), 512U);
}

TEST(EnvTest, EmptyIsPresentAndDoesNotUseDefaults) {
  const Env env = Env::FromProcess();
  const ScopedEnv empty(std::string(kName), "");
  ExpectValue(env.Get(kName), "");
  EXPECT_EQ(env.GetBoolOr(kName, true).status().code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(env.GetUint64Or(kName, 1).status().code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(EnvTest, RejectsInvalidNamesBeforeLookup) {
  const Env env = Env::FromLookup([](std::string_view) {
    ADD_FAILURE() << "unexpected lookup";
    return std::nullopt;
  });
  for (const auto name : {std::string_view{}, std::string_view("A=B"),
                          std::string_view("A\0B", 3)}) {
    EXPECT_EQ(env.Get(name).status().code(),
              absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(env.GetBoolOr(name, true).status().code(),
              absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(env.GetUint64Or(name, 5).status().code(),
              absl::StatusCode::kInvalidArgument);
  }
}

TEST(EnvTest, InjectedSourceIsIsolatedFromTheProcess) {
  const ScopedEnv set(std::string(kName), "17");
  const Env env =
      Env::FromLookup([](std::string_view name) -> std::optional<std::string> {
        if (name == "COUNT") {
          return "42";
        }
        return std::nullopt;
      });
  ExpectValue(env.GetUint64("COUNT"), 42U);
  ExpectValue(env.GetUint64Or(kName, 7), 7U);
  ExpectValue(Env::FromProcess().GetUint64(kName), 17U);
}

TEST(EnvTest, EmptyCallbackDoesNotReadTheProcess) {
  const ScopedEnv set(std::string(kName), "17");
  const auto env = Env::FromLookup({});
  EXPECT_EQ(env.Get(kName).status().code(), absl::StatusCode::kInvalidArgument);
}

TEST(EnvTest, LookupErrorsPropagateThroughEveryGetter) {
  const auto unavailable = [](std::string_view) {
    return absl::UnavailableError("configuration unavailable");
  };
  const auto error = unavailable(kName);
  const Env env = Env::FromLookup(unavailable);
  EXPECT_EQ(env.Get(kName).status(), error);
  EXPECT_EQ(env.GetBool(kName).status(), error);
  EXPECT_EQ(env.GetUint64(kName).status(), error);
  EXPECT_EQ(env.GetBoolOr(kName, false).status(), error);
  EXPECT_EQ(env.GetUint64Or(kName, 8).status(), error);
}

TEST(EnvTest, FalseAndZeroArePresentAndEachCallLooksUpOnce) {
  int calls = 0;
  const Env env = Env::FromLookup([&calls](std::string_view) {
    ++calls;
    return std::optional<std::string>("0");
  });
  ExpectValue(env.GetBool(kName), false);
  ExpectValue(env.GetBoolOr(kName, true), false);
  ExpectValue(env.GetUint64(kName), 0U);
  ExpectValue(env.GetUint64Or(kName, 8), 0U);
  EXPECT_EQ(calls, 4);
}

TEST(EnvTest, InvalidValuesNameTheVariableAndNeverUseDefaults) {
  const auto env = WithValue("invalid");
  const auto flag = env.GetBool(kName);
  const auto number = env.GetUint64(kName);
  EXPECT_EQ(flag.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(number.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_TRUE(flag.status().message().contains(kName));
  EXPECT_TRUE(number.status().message().contains(kName));
  EXPECT_EQ(env.GetBoolOr(kName, true).status(), flag.status());
  EXPECT_EQ(env.GetUint64Or(kName, 8).status(), number.status());
}

TEST(EnvTest, GetBoolAcceptsCaseInsensitiveWordsAndDigits) {
  for (const auto* text : {"1", "true", "ON", "Yes", "TrUe"}) {
    SCOPED_TRACE(text);
    ExpectValue(WithValue(text).GetBool(kName), true);
  }
  for (const auto* text : {"0", "false", "OFF", "No", "FaLsE"}) {
    SCOPED_TRACE(text);
    ExpectValue(WithValue(text).GetBool(kName), false);
  }
}

TEST(EnvTest, GetBoolRejectsOtherSpellings) {
  for (const auto* text :
       {"", "01", "2", "enabled", "y", " 1", "true ", "\xff"}) {
    SCOPED_TRACE(text);
    EXPECT_EQ(WithValue(text).GetBool(kName).status().code(),
              absl::StatusCode::kInvalidArgument);
  }
}

TEST(EnvTest, GetUint64AcceptsDecimalIncludingZeroAndMaximum) {
  ExpectValue(WithValue("0").GetUint64(kName), 0U);
  ExpectValue(WithValue("007").GetUint64(kName), 7U);
  ExpectValue(WithValue("+5").GetUint64(kName), 5U);
  constexpr auto kMax = std::numeric_limits<std::uint64_t>::max();
  ExpectValue(WithValue("18446744073709551615").GetUint64(kName), kMax);
  ExpectValue(WithValue(absl::StrCat(kMax)).GetUint64Or(kName, 8), kMax);
}

TEST(EnvTest, GetUint64RejectsMalformedInputAndOverflow) {
  for (const auto* text :
       {"", "+", "++2", "-1", " 1", "1 ", "1_000", "0x10", "1.0", "1e3", "12x",
        "\u0661\u0662", "18446744073709551616"}) {
    SCOPED_TRACE(text);
    EXPECT_EQ(WithValue(text).GetUint64(kName).status().code(),
              absl::StatusCode::kInvalidArgument);
  }
}

}  // namespace
}  // namespace openinfer::base
