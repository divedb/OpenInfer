#ifndef OPENINFER_RUNTIME_SHAPE_H_
#define OPENINFER_RUNTIME_SHAPE_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <span>

#include "openinfer/base/logging.h"

namespace openinfer::runtime {

/// \brief A tensor shape of up to five dimensions.
///
/// Dimensions are ordered slowest first, matching the reference. An empty
/// shape has one element (the empty product).
class Shape {
 public:
  Shape() = default;

  /// \brief Builds a shape from dimensions, slowest first.
  ///
  /// \param dims At most five dimensions.
  Shape(std::initializer_list<std::size_t> dims) {
    CHECK_LE(dims.size(), kMaxRank);
    std::size_t i = 0;
    for (std::size_t dim : dims) {
      dims_[i++] = dim;
    }
    rank_ = dims.size();
  }

  /// \brief Builds a shape from dimensions, slowest first.
  Shape(std::span<const std::size_t> dims) {
    CHECK_LE(dims.size(), kMaxRank);
    for (std::size_t i = 0; i < dims.size(); ++i) {
      dims_[i] = dims[i];
    }
    rank_ = dims.size();
  }

  /// \brief Returns the element count, the product of the dimensions.
  [[nodiscard]] std::size_t len() const {
    std::size_t product = 1;
    for (std::size_t i = 0; i < rank_; ++i) {
      product *= dims_[i];
    }
    return product;
  }

  /// \brief Returns the rank.
  [[nodiscard]] std::size_t dim() const { return rank_; }

  /// \brief Returns dimension `index`, slowest first.
  ///
  /// \param index Below `dim()`.
  [[nodiscard]] std::size_t operator[](std::size_t index) const {
    DCHECK_LT(index, rank_);
    return dims_[index];
  }

  /// \brief Returns the dimensions as a span, slowest first.
  [[nodiscard]] std::span<const std::size_t> dims() const {
    return std::span<const std::size_t>(dims_.data(), rank_);
  }

  /// \brief Returns the strides of a contiguous tensor of this shape.
  [[nodiscard]] Shape ContiguousStride() const {
    Shape stride;
    stride.rank_ = rank_;
    std::size_t acc = 1;
    for (std::size_t i = rank_; i-- > 0;) {
      stride.dims_[i] = acc;
      acc *= dims_[i];
    }
    return stride;
  }

  [[nodiscard]] friend bool operator==(const Shape& left, const Shape& right) {
    return left.rank_ == right.rank_ &&
           std::equal(left.dims_.data(), left.dims_.data() + left.rank_,
                      right.dims_.data());
  }

  /// \brief The shape rank limit, as in the reference's `ArrayVec`-backed
  /// shape.
  static constexpr std::size_t kMaxRank = 5;

 private:
  std::array<std::size_t, kMaxRank> dims_ = {};
  std::size_t rank_ = 0;
};

/// \brief Computes the strides under which `new_shape` views the same
/// elements, in the same order, as `old_shape` under `old_stride`.
///
/// The reference's reshape rule: singleton dimensions are dropped, and
/// the remaining runs must pair up so every group of old dimensions that
/// merges into one new dimension is innermost-contiguous. Fails
/// (`nullopt`) when no such strides exist.
///
/// \param old_shape  The source shape.
/// \param old_stride The source strides.
/// \param new_shape  The target shape; must hold the same element count.
///
/// \return The target strides, or `nullopt` when the reshape needs a
///         copy.
[[nodiscard]] std::optional<Shape> TryViewStride(const Shape& old_shape,
                                                 const Shape& old_stride,
                                                 const Shape& new_shape);

}  // namespace openinfer::runtime

#endif  // OPENINFER_RUNTIME_SHAPE_H_
