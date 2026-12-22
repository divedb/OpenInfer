#include "openinfer/runtime/shape.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <numeric>
#include <optional>
#include <vector>

namespace openinfer::runtime {
namespace {

std::vector<std::size_t> DimsOf(const Shape& shape) {
  return std::vector<std::size_t>(shape.dims().begin(), shape.dims().end());
}

TEST(ShapeTest, ProductCountsElements) {
  EXPECT_EQ(Shape().len(), 1);
  EXPECT_EQ((Shape{5}).len(), 5);
  EXPECT_EQ((Shape{2, 3}).len(), 6);
  EXPECT_EQ((Shape{2, 3, 4}).len(), 24);
  EXPECT_EQ((Shape{1, 1, 1}).len(), 1);
}

TEST(ShapeTest, RankAndIndex) {
  const Shape shape{7, 2, 9};
  EXPECT_EQ(shape.dim(), 3);
  EXPECT_EQ(shape[0], 7);
  EXPECT_EQ(shape[1], 2);
  EXPECT_EQ(shape[2], 9);
  EXPECT_EQ(DimsOf(Shape{4, 1, 3}), (std::vector<std::size_t>{4, 1, 3}));
}

TEST(ShapeTest, ContiguousStrideIsInnermostOne) {
  EXPECT_EQ(DimsOf((Shape{2, 3, 4}).ContiguousStride()),
            (std::vector<std::size_t>{12, 4, 1}));
  EXPECT_EQ(DimsOf((Shape{5}).ContiguousStride()),
            (std::vector<std::size_t>{1}));
}

TEST(ShapeTest, EqualityComparesAllDimensions) {
  EXPECT_EQ((Shape{2, 3}), (Shape{2, 3}));
  EXPECT_NE((Shape{2, 3}), (Shape{3, 2}));
  EXPECT_NE((Shape{2, 3}), (Shape{2, 3, 1}));
}

// The brute-force reshape model: the strides computed by TryViewStride
// must visit the same elements, in the same order, as the source tensor
// under its own strides. For every flat position p (row-major over
// new_shape), the offset under the computed strides equals the offset of
// position p under (old_shape, old_stride).
std::size_t OffsetAt(const Shape& shape, const Shape& stride,
                     std::size_t flat) {
  CHECK_EQ(shape.dim(), stride.dim());
  std::size_t offset = 0;
  for (std::size_t i = 0; i < shape.dim(); ++i) {
    std::size_t divisor = 1;
    for (std::size_t j = i + 1; j < shape.dim(); ++j) {
      divisor *= shape[j];
    }
    const std::size_t index = (flat / divisor) % shape[i];
    offset += index * stride[i];
  }
  return offset;
}

std::vector<std::vector<std::size_t>> OldStridesFor(
    const std::vector<std::size_t>& dims) {
  // A handful of stride patterns: contiguous, transposed 2D, padded.
  std::vector<std::vector<std::size_t>> strides;
  std::vector<std::size_t> contiguous(dims.size(), 1);
  for (std::size_t i = dims.size(); i-- > 0;) {
    contiguous[i] = i + 1 < dims.size() ? contiguous[i + 1] * dims[i + 1] : 1;
  }
  strides.push_back(contiguous);
  if (dims.size() == 2) {
    strides.push_back({1, dims[0]});      // transposed
    strides.push_back({dims[1] + 3, 1});  // row padding
  }
  return strides;
}

std::vector<std::vector<std::size_t>> ShapesWithElementCount(
    std::size_t count) {
  std::vector<std::vector<std::size_t>> shapes;
  shapes.push_back({count});
  for (std::size_t a = 2; a * a <= count; ++a) {
    if (count % a == 0) {
      const std::size_t b = count / a;
      shapes.push_back({a, b});
      shapes.push_back({a, b, 1});
      shapes.push_back({1, a, b});
      if (b % 4 == 0) {
        shapes.push_back({a, b / 4, 4});
      }
    }
  }
  shapes.push_back({1, 1, count});
  return shapes;
}

TEST(TryViewStrideTest, ReshapeVisitsElementsInOrder) {
  const std::vector<std::vector<std::size_t>> old_shapes = {
      {24}, {2, 12}, {4, 6}, {2, 3, 4}, {6, 4}, {1, 24}, {8, 3}};
  for (const std::vector<std::size_t>& old_dims : old_shapes) {
    const Shape old_shape(
        std::span<const std::size_t>(old_dims.data(), old_dims.size()));
    for (const std::vector<std::size_t>& old_stride_dims :
         OldStridesFor(old_dims)) {
      const Shape old_stride(std::span<const std::size_t>(
          old_stride_dims.data(), old_stride_dims.size()));
      for (const std::vector<std::size_t>& new_dims :
           ShapesWithElementCount(old_shape.len())) {
        const Shape new_shape(
            std::span<const std::size_t>(new_dims.data(), new_dims.size()));
        const std::optional<Shape> new_stride =
            TryViewStride(old_shape, old_stride, new_shape);
        if (!new_stride.has_value()) {
          // Failure is only legitimate when the reshape genuinely needs
          // a copy: some non-contiguous source strides make reordering
          // impossible.
          continue;
        }
        for (std::size_t flat = 0; flat < old_shape.len(); ++flat) {
          EXPECT_EQ(OffsetAt(new_shape, *new_stride, flat),
                    OffsetAt(old_shape, old_stride, flat))
              << "reshape " << old_dims.size() << "D->" << new_dims.size()
              << "D at flat " << flat;
        }
      }
    }
  }
}

TEST(TryViewStrideTest, ContiguousSourceNeverFails) {
  const std::vector<std::size_t> old_dims = {2, 3, 4};
  const Shape old_shape(
      std::span<const std::size_t>(old_dims.data(), old_dims.size()));
  const Shape old_stride = old_shape.ContiguousStride();
  for (const std::vector<std::size_t>& new_dims :
       ShapesWithElementCount(old_shape.len())) {
    const Shape new_shape(
        std::span<const std::size_t>(new_dims.data(), new_dims.size()));
    const std::optional<Shape> new_stride =
        TryViewStride(old_shape, old_stride, new_shape);
    ASSERT_TRUE(new_stride.has_value()) << "contiguous reshape failed";
  }
}

TEST(TryViewStrideTest, ElementCountMismatchFails) {
  const Shape old{2, 3};
  const Shape stride = old.ContiguousStride();
  EXPECT_FALSE(TryViewStride(old, stride, (Shape{7})).has_value());
}

TEST(TryViewStrideTest, TransposedSourceReshapesOnlyAlongTranspose) {
  // A (2, 3) tensor with transposed strides can be viewed as (3, 2) with
  // transposed strides, but never as a flat contiguous (6).
  const Shape old{2, 3};
  const Shape transposed{1, 2};
  const Shape contiguous = old.ContiguousStride();

  const std::optional<Shape> same = TryViewStride(old, transposed, old);
  ASSERT_TRUE(same.has_value());
  EXPECT_EQ(DimsOf(*same), DimsOf(transposed));

  const std::optional<Shape> flat = TryViewStride(old, transposed, Shape{6});
  EXPECT_FALSE(flat.has_value());

  const std::optional<Shape> contiguous_reshape =
      TryViewStride(old, contiguous, Shape{6});
  ASSERT_TRUE(contiguous_reshape.has_value());
  EXPECT_EQ(DimsOf(*contiguous_reshape), (std::vector<std::size_t>{1}));
}

}  // namespace
}  // namespace openinfer::runtime
