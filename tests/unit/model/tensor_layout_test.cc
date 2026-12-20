#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <string>
#include <utility>

#include "absl/strings/str_cat.h"
#include "support/model_test_files.h"

namespace {

using openinfer::model::testing::ReadTestFile;

// Runs the tensor_layout executable and returns its stdout and exit status.
std::pair<std::string, int> RunTool(const std::string& args) {
  const std::string command =
      absl::StrCat(OPENINFER_TENSOR_LAYOUT, " ", args, " 2>/dev/null");
  // The test runs a fixed command built from compile-time paths.
  // NOLINTNEXTLINE(cert-env33-c)
  FILE* pipe = popen(command.c_str(), "r");
  if (pipe == nullptr) {
    ADD_FAILURE() << "Cannot start tensor_layout";
    return {"", -1};
  }
  std::string out;
  std::array<char, 4096> buffer{};
  std::size_t n = 0;
  while ((n = std::fread(buffer.data(), 1, buffer.size(), pipe)) > 0) {
    out.append(buffer.data(), n);
  }
  return {out, pclose(pipe)};
}

// The expected files are the reference tool's output on the same bundles
// (tools/reference/run_tensor_layout.sh).
TEST(TensorLayoutTest, MatchesReferenceOutputByteForByte) {
  for (const char* bundle :
       {"llama3-mock-bundle", "llama4-mock-bundle", "nested-mock-bundle"}) {
    for (const char* mode : {"shape", "bytes", "mb"}) {
      SCOPED_TRACE(absl::StrCat(bundle, " ", mode));
      const std::string data = OPENINFER_TEST_DATA_DIR;

      const auto [out, status] =
          RunTool(absl::StrCat("--output ", mode, " ", data, "/", bundle));

      EXPECT_EQ(status, 0);
      EXPECT_EQ(out, ReadTestFile(absl::StrCat(data, "/tensor_layout/", bundle,
                                               ".", mode, ".json")));
    }
  }
}

TEST(TensorLayoutTest, FailsOnMissingBundleOrMode) {
  const auto [missing_out, missing_status] =
      RunTool("-o shape /nonexistent/bundle");
  const auto [mode_out, mode_status] =
      RunTool(absl::StrCat(OPENINFER_TEST_DATA_DIR, "/llama3-mock-bundle"));

  EXPECT_NE(missing_status, 0);
  EXPECT_TRUE(missing_out.empty());
  EXPECT_NE(mode_status, 0);
}

}  // namespace
