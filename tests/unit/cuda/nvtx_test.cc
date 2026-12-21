#include "openinfer/cuda/nvtx.h"

#include <gtest/gtest.h>

#include <string>

#include "absl/strings/str_cat.h"
#include "test_support.h"

namespace openinfer::cuda {
namespace {

TEST(NvtxTest, RangePushesAndPops) { const NvtxRange range("unit-test-range"); }

TEST(NvtxTest, NestedRangesStack) {
  const NvtxRange outer("outer");
  { const NvtxRange inner("inner"); }
}

TEST(NvtxTest, RangeAcceptsFormattedNames) {
  const std::string name = absl::StrCat("layer=", 3, " transform=none");
  const NvtxRange range(name);
}

TEST(NvtxTest, ProfilerStartAndStopSucceed) {
  OPENINFER_REQUIRE_GPU();

  // Without a profiler attached both calls are accepted no-ops; with one
  // attached they bracket the collection window.
  ASSERT_TRUE(ProfilerStart().ok());
  ASSERT_TRUE(ProfilerStop().ok());
}

}  // namespace
}  // namespace openinfer::cuda
