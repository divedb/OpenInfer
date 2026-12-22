#include "openinfer/runtime/tensor_view.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <span>
#include <vector>

#include "absl/status/statusor.h"
#include "openinfer/base/bfloat16.h"
#include "openinfer/cuda/device.h"
#include "openinfer/cuda/host_alloc.h"
#include "openinfer/cuda/kernel_call.h"
#include "openinfer/cuda/memory.h"
#include "openinfer/cuda/stream.h"
#include "unit/cuda/test_support.h"

namespace openinfer::runtime {
namespace {

using base::BFloat16;

class TensorViewTest : public ::testing::Test {
 protected:
  void SetUp() override {
    OPENINFER_REQUIRE_GPU();
    device_ = cuda::Device::Get(0).value();
    stream_ = device_.NewStream().value();
  }

  cuda::Device device_;
  cuda::Stream stream_;
};

TEST_F(TensorViewTest, CallocZeroesAndReadsBack) {
  const std::vector<std::uint32_t> input(12, 7);
  const auto view =
      TensorView<std::uint32_t>::calloc(stream_, Shape{3, 4}).value();
  ASSERT_TRUE(stream_.Sync().ok());

  std::vector<std::uint32_t> output(12, 1);
  // Rank-two views read row by row.
  ASSERT_TRUE(view.get(1)
                  .read(stream_, std::span<std::uint32_t>(output.data() + 4, 4))
                  .ok());
  ASSERT_TRUE(stream_.Sync().ok());
  for (std::size_t i = 4; i < 8; ++i) {
    EXPECT_EQ(output[i], 0);
  }
}

TEST_F(TensorViewTest, LoadRoundTrips) {
  const std::vector<float> input = {1, 2, 3, 4, 5, 6};
  const auto view =
      TensorView<float>::load(stream_, input, Shape{2, 3}).value();
  ASSERT_TRUE(stream_.Sync().ok());
  EXPECT_EQ(view.shape(), (Shape{2, 3}));
  EXPECT_TRUE(view.is_contiguous());

  const auto host = view.to_page_locked(stream_).value();
  EXPECT_EQ(std::vector<float>(host.data().begin(), host.data().end()), input);
}

TEST_F(TensorViewTest, WriteAndClear) {
  const auto view = TensorView<float>::calloc(stream_, Shape{8}).value();
  const std::vector<float> input(8, 2.5F);
  ASSERT_TRUE(view.write(stream_, input).ok());
  ASSERT_TRUE(stream_.Sync().ok());

  const auto host = view.to_page_locked(stream_).value();
  for (float value : host.data()) {
    EXPECT_EQ(value, 2.5F);
  }

  ASSERT_TRUE(view.clear(stream_).ok());
  ASSERT_TRUE(stream_.Sync().ok());
  const auto zeroed = view.to_page_locked(stream_).value();
  for (float value : zeroed.data()) {
    EXPECT_EQ(value, 0.0F);
  }
}

TEST_F(TensorViewTest, SliceAddressesTheLeadingDimension) {
  const std::vector<std::uint32_t> input = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  const auto view =
      TensorView<std::uint32_t>::load(stream_, input, Shape{10}).value();
  ASSERT_TRUE(stream_.Sync().ok());

  const TensorView<std::uint32_t> middle = view.slice(3, 7);
  EXPECT_EQ(middle.shape(), (Shape{4}));
  const auto host = middle.to_page_locked(stream_).value();
  EXPECT_EQ(std::vector<std::uint32_t>(host.data().begin(), host.data().end()),
            (std::vector<std::uint32_t>{3, 4, 5, 6}));
}

TEST_F(TensorViewTest, GetAddressesRows) {
  const std::vector<std::uint32_t> input = {10, 11, 12, 20, 21, 22};
  const auto view =
      TensorView<std::uint32_t>::load(stream_, input, Shape{2, 3}).value();
  ASSERT_TRUE(stream_.Sync().ok());

  const TensorView<std::uint32_t> row = view.get(1);
  EXPECT_EQ(row.shape(), (Shape{3}));
  const auto host = row.to_page_locked(stream_).value();
  EXPECT_EQ(std::vector<std::uint32_t>(host.data().begin(), host.data().end()),
            (std::vector<std::uint32_t>{20, 21, 22}));
}

TEST_F(TensorViewTest, SplitAtColDividesTheLastDimension) {
  const std::vector<std::uint32_t> input = {1, 2, 3, 4, 5, 6};
  const auto view =
      TensorView<std::uint32_t>::load(stream_, input, Shape{2, 3}).value();
  ASSERT_TRUE(stream_.Sync().ok());

  const auto [left, right] = view.split_at_col(1);
  EXPECT_EQ(left.shape(), (Shape{2, 1}));
  EXPECT_EQ(right.shape(), (Shape{2, 2}));

  const auto left_host = left.to_page_locked(stream_).value();
  const auto right_host = right.to_page_locked(stream_).value();
  EXPECT_EQ(std::vector<std::uint32_t>(left_host.data().begin(),
                                       left_host.data().end()),
            (std::vector<std::uint32_t>{1, 4}));
  EXPECT_EQ(std::vector<std::uint32_t>(right_host.data().begin(),
                                       right_host.data().end()),
            (std::vector<std::uint32_t>{2, 3, 5, 6}));
}

TEST_F(TensorViewTest, ViewReshapesWithoutCopy) {
  const std::vector<float> input(6, 1.5F);
  const auto view = TensorView<float>::load(stream_, input, Shape{6}).value();
  ASSERT_TRUE(stream_.Sync().ok());

  const TensorView<float> matrix = view.view<float>(Shape{2, 3});
  EXPECT_EQ(matrix.shape(), (Shape{2, 3}));
  EXPECT_TRUE(matrix.is_contiguous());
  EXPECT_EQ(matrix.device_ptr(), view.device_ptr());

  const auto host = matrix.to_page_locked(stream_).value();
  EXPECT_EQ(host.data()[5], 1.5F);
}

TEST_F(TensorViewTest, ViewChangesElementSizeOnContiguousTensors) {
  // bf16 -> f32 halves the element count at the same byte size. A pair of
  // bf16 (0, v) is exactly the f32 v: the pair's bytes are v's bf16 bits
  // above a zeroed low half.
  const std::vector<BFloat16> input = {
      BFloat16::FromFloat(0.0F), BFloat16::FromFloat(1.0F),
      BFloat16::FromFloat(0.0F), BFloat16::FromFloat(2.0F)};
  const auto view =
      TensorView<BFloat16>::load(stream_, input, Shape{4}).value();
  ASSERT_TRUE(stream_.Sync().ok());

  const TensorView<float> widened = view.view<float>(Shape{2});
  const auto host = widened.to_page_locked(stream_).value();
  EXPECT_EQ(host.data()[0], 1.0F);
  EXPECT_EQ(host.data()[1], 2.0F);
}

TEST_F(TensorViewTest, CopyToCopiesBetweenViews) {
  const std::vector<std::uint32_t> input = {9, 8, 7};
  const auto src =
      TensorView<std::uint32_t>::load(stream_, input, Shape{3}).value();
  const auto dst = TensorView<std::uint32_t>::calloc(stream_, Shape{3}).value();
  ASSERT_TRUE(stream_.Sync().ok());

  ASSERT_TRUE(src.copy_to(dst, stream_).ok());
  const auto host = dst.to_page_locked(stream_).value();
  EXPECT_EQ(std::vector<std::uint32_t>(host.data().begin(), host.data().end()),
            input);
}

TEST_F(TensorViewTest, CallocMappedReadsHostSide) {
  const auto view =
      TensorView<std::uint32_t>::calloc_mapped(stream_, Shape{4}).value();
  ASSERT_TRUE(stream_.Sync().ok());
  const std::vector<std::uint32_t> input = {5, 6, 7, 8};
  ASSERT_TRUE(view.write(stream_, input).ok());
  ASSERT_TRUE(stream_.Sync().ok());

  std::vector<std::uint32_t> output(4, 0);
  ASSERT_TRUE(view.read(stream_, output).ok());
  ASSERT_TRUE(stream_.Sync().ok());
  EXPECT_EQ(output, input);
}

TEST_F(TensorViewTest, EnableAccessIsANoOpOnPoolMemory) {
  const auto view = TensorView<float>::calloc(stream_, Shape{2}).value();
  ASSERT_TRUE(view.EnableAccess(device_).ok());
}

TEST_F(TensorViewTest, KernelParamPointsAtTheDevicePointer) {
  const auto view = TensorView<float>::calloc(stream_, Shape{2}).value();
  using cuda::KernelParam;
  ASSERT_EQ(KernelParam(view), view.kernel_param());
  EXPECT_EQ(*static_cast<CUdeviceptr*>(KernelParam(view)), view.device_ptr());
}

TEST_F(TensorViewTest, StridedToPageLockedCopiesRowByRow) {
  // A padded (2, 3) tensor: rows at strides 5, 1 inside a (2, 5) load.
  const std::vector<std::uint32_t> padded = {1, 2, 3, 99, 99, 4, 5, 6, 99, 99};
  const auto padded_view =
      TensorView<std::uint32_t>::load(stream_, padded, Shape{2, 5}).value();
  ASSERT_TRUE(stream_.Sync().ok());
  // View the first three columns of each row: shape (2, 3), strides (5, 1)
  // — non-contiguous.
  const TensorView<std::uint32_t> strided = padded_view.split_at_col(3).first;
  EXPECT_FALSE(strided.is_contiguous());

  const auto host = strided.to_page_locked(stream_).value();
  EXPECT_EQ(std::vector<std::uint32_t>(host.data().begin(), host.data().end()),
            (std::vector<std::uint32_t>{1, 2, 3, 4, 5, 6}));
}

}  // namespace
}  // namespace openinfer::runtime
