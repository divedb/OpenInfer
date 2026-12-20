#include "openinfer/base/status_macros.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"

namespace openinfer::base {
namespace {

absl::StatusOr<int> ValueAfterCheck(const absl::Status& status) {
  OPENINFER_RETURN_IF_ERROR(status);
  return 42;
}

TEST(ReturnIfErrorTest, ContinuesOnSuccess) {
  const auto result = ValueAfterCheck(absl::OkStatus());

  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(*result, 42);
}

TEST(ReturnIfErrorTest, PropagatesErrorToStatusOr) {
  const auto error = absl::NotFoundError("missing value");

  const auto result = ValueAfterCheck(error);

  EXPECT_EQ(result.status(), error);
}

TEST(ReturnIfErrorTest, AcceptsStatusFromStatusOr) {
  const absl::StatusOr<int> input = absl::FailedPreconditionError("not ready");
  const auto check = [&]() -> absl::Status {
    OPENINFER_RETURN_IF_ERROR(input.status());
    return absl::OkStatus();
  };

  const auto result = check();

  EXPECT_EQ(result, input.status());
}

TEST(ReturnIfErrorTest, EvaluatesExpressionOnce) {
  int calls = 0;
  const auto counted = [&](const absl::Status& input) {
    ++calls;
    return input;
  };
  const auto evaluate = [&](const absl::Status& input) -> absl::Status {
    OPENINFER_RETURN_IF_ERROR(counted(input));
    return absl::OkStatus();
  };

  EXPECT_EQ(evaluate(absl::OkStatus()), absl::OkStatus());
  EXPECT_EQ(calls, 1);

  const auto error = absl::InternalError("failed");
  EXPECT_EQ(evaluate(error), error);
  EXPECT_EQ(calls, 2);
}

TEST(ReturnIfErrorTest, AnnotatesOnlyOnFailure) {
  int annotations = 0;
  const auto check = [&](const absl::Status& input) -> absl::Status {
    OPENINFER_RETURN_IF_ERROR(input) << "attempt " << ++annotations;
    return absl::OkStatus();
  };

  EXPECT_EQ(check(absl::OkStatus()), absl::OkStatus());
  EXPECT_EQ(annotations, 0);

  const auto result = check(absl::NotFoundError("missing value"));
  EXPECT_EQ(result, absl::NotFoundError("missing value; attempt 1"));
  EXPECT_EQ(annotations, 1);
}

TEST(ReturnIfErrorTest, AppendsPropagationSite) {
  const auto error = absl::InternalError("original failure");
  const auto before = error.GetSourceLocations().size();

  const auto result = ValueAfterCheck(error);

  const auto locations = result.status().GetSourceLocations();
  ASSERT_EQ(locations.size(), before + 1);
  EXPECT_STREQ(locations.back().file_name(), __FILE__);
}

absl::StatusOr<int> ReadMoveOnlyValue(
    absl::StatusOr<std::unique_ptr<int>> input) {
  OPENINFER_ASSIGN_OR_RETURN(auto value, std::move(input));
  return *value;
}

TEST(AssignOrReturnTest, MovesNoncopyableValue) {
  const auto result = ReadMoveOnlyValue(std::make_unique<int>(42));

  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(*result, 42);
}

absl::StatusOr<std::string> MakeText() { return std::string("new"); }

TEST(AssignOrReturnTest, BindsConstReferenceToTemporaryResult) {
  const auto read = []() -> absl::StatusOr<std::string> {
    OPENINFER_ASSIGN_OR_RETURN(const std::string& value, MakeText());
    return value;
  };

  const auto result = read();

  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(*result, "new");
}

TEST(AssignOrReturnTest, AssignsExistingVariable) {
  std::string value = "old";
  const auto replace = [&]() -> absl::Status {
    OPENINFER_ASSIGN_OR_RETURN(value, MakeText());
    return absl::OkStatus();
  };

  const auto status = replace();

  ASSERT_TRUE(status.ok()) << status;
  EXPECT_EQ(value, "new");
}

absl::StatusOr<std::pair<int, int>> MakeRange() { return std::make_pair(3, 5); }

TEST(AssignOrReturnTest, AcceptsParenthesizedTypeWithComma) {
  const auto read = []() -> absl::StatusOr<std::pair<int, int>> {
    OPENINFER_ASSIGN_OR_RETURN((std::pair<int, int> range), MakeRange());
    return range;
  };

  const auto result = read();

  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(*result, std::make_pair(3, 5));
}

TEST(AssignOrReturnTest, SupportsStructuredBindings) {
  const auto width = []() -> absl::StatusOr<int> {
    OPENINFER_ASSIGN_OR_RETURN((auto [lo, hi]), MakeRange());
    return hi - lo;
  };

  const auto result = width();

  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(*result, 2);
}

TEST(AssignOrReturnTest, EvaluatesDestinationOnlyOnSuccess) {
  int evaluations = 0;
  int value = 0;
  const auto destination = [&]() -> int& {
    ++evaluations;
    return value;
  };
  const auto assign = [&](const absl::StatusOr<int>& input) -> absl::Status {
    OPENINFER_ASSIGN_OR_RETURN(destination(), input);
    return absl::OkStatus();
  };

  const auto error = absl::FailedPreconditionError("not ready");
  EXPECT_EQ(assign(error), error);
  EXPECT_EQ(evaluations, 0);

  EXPECT_EQ(assign(7), absl::OkStatus());
  EXPECT_EQ(evaluations, 1);
  EXPECT_EQ(value, 7);
}

TEST(AssignOrReturnTest, EvaluatesSourceOnce) {
  int calls = 0;
  const auto source = [&]() -> absl::StatusOr<int> { return ++calls; };
  const auto read = [&]() -> absl::StatusOr<int> {
    OPENINFER_ASSIGN_OR_RETURN(auto value, source());
    return value;
  };

  const auto result = read();

  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(*result, 1);
  EXPECT_EQ(calls, 1);
}

TEST(AssignOrReturnTest, RewritesOnlyErrors) {
  int rewrites = 0;
  const auto annotate = [&](absl::StatusBuilder builder) -> absl::Status {
    ++rewrites;
    return std::move(builder).SetPrepend() << "reading: ";
  };
  const auto read =
      [&](const absl::StatusOr<int>& input) -> absl::StatusOr<int> {
    OPENINFER_ASSIGN_OR_RETURN(const int value, input, annotate(_));
    return value;
  };

  const auto success = read(42);
  ASSERT_TRUE(success.ok()) << success.status();
  EXPECT_EQ(*success, 42);
  EXPECT_EQ(rewrites, 0);

  const auto failure = read(absl::FailedPreconditionError("not ready"));
  EXPECT_EQ(failure.status(),
            absl::FailedPreconditionError("reading: not ready"));
  EXPECT_EQ(rewrites, 1);
}

TEST(WithContextTest, PrefixesMessageAndPreservesCode) {
  const auto error = absl::NotFoundError("missing value");

  const auto result = WithContext(error, "reading");

  EXPECT_EQ(result.code(), absl::StatusCode::kNotFound);
  EXPECT_EQ(result.message(), "reading: missing value");
}

TEST(WithContextTest, OrdersNestedContextsOuterFirst) {
  const auto inner =
      WithContext(absl::NotFoundError("missing value"), "reading");

  const auto result = WithContext(inner, "loading");

  EXPECT_EQ(result.code(), absl::StatusCode::kNotFound);
  EXPECT_EQ(result.message(), "loading: reading: missing value");
}

TEST(WithContextTest, ConcatenatesMixedArgumentTypes) {
  const std::string path = "input.bin";

  const auto result = WithContext(absl::InternalError("failed"), "reading ", 3,
                                  " bytes from ", path);

  EXPECT_EQ(result.code(), absl::StatusCode::kInternal);
  EXPECT_EQ(result.message(), "reading 3 bytes from input.bin: failed");
}

TEST(WithContextTest, PreservesPayload) {
  constexpr std::string_view kType =
      "type.googleapis.com/openinfer.test.Detail";
  auto error = absl::InternalError("original failure");
  error.SetPayload(kType, absl::Cord("detail"));

  const auto result = WithContext(std::move(error), "reading");

  EXPECT_EQ(result.GetPayload(kType), absl::Cord("detail"));
}

TEST(WithContextTest, PreservesSourceLocationChain) {
  const auto propagated =
      ValueAfterCheck(absl::InternalError("original failure"));
  const auto before = propagated.status().GetSourceLocations();
  ASSERT_GE(before.size(), 2U);

  const auto result = WithContext(propagated.status(), "reading");

  const auto after = result.GetSourceLocations();
  ASSERT_EQ(after.size(), before.size());
  for (std::size_t i = 0; i < before.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_STREQ(after[i].file_name(), before[i].file_name());
    EXPECT_EQ(after[i].line(), before[i].line());
  }
}

TEST(WithContextTest, PassesThroughOkStatus) {
  const auto result = WithContext(absl::OkStatus(), "reading");

  EXPECT_EQ(result, absl::OkStatus());
  EXPECT_TRUE(result.message().empty());
}

TEST(WithContextTest, OmitsSeparatorForEmptyMessage) {
  const auto error = absl::InternalError("");

  const auto result = WithContext(error, "reading");

  EXPECT_EQ(result.code(), absl::StatusCode::kInternal);
  EXPECT_EQ(result.message(), "reading");
}

}  // namespace
}  // namespace openinfer::base
