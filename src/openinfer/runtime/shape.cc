#include "openinfer/runtime/shape.h"

#include <optional>
#include <vector>

#include "openinfer/base/logging.h"

namespace openinfer::runtime {

std::optional<Shape> TryViewStride(const Shape& old_shape,
                                   const Shape& old_stride,
                                   const Shape& new_shape) {
  CHECK_EQ(old_shape.dim(), old_stride.dim());

  // Non-singleton old dimensions with their strides.
  std::vector<std::pair<std::size_t, std::size_t>> old_dims;
  for (std::size_t i = 0; i < old_shape.dim(); ++i) {
    if (old_shape[i] != 1) {
      old_dims.emplace_back(old_shape[i], old_stride[i]);
    }
  }

  // Positions of the non-singleton new dimensions.
  std::vector<std::size_t> new_non1;
  for (std::size_t i = 0; i < new_shape.dim(); ++i) {
    if (new_shape[i] != 1) {
      new_non1.push_back(i);
    }
  }

  std::vector<std::size_t> new_stride(new_shape.dim(), 0);

  std::size_t oi = old_dims.size();
  std::size_t ni = new_non1.size();

  while (oi > 0 && ni > 0) {
    --oi;
    --ni;

    std::size_t old_prod = old_dims[oi].first;
    std::size_t new_prod = new_shape[new_non1[ni]];

    new_stride[new_non1[ni]] = old_dims[oi].second;

    while (old_prod != new_prod) {
      if (old_prod < new_prod) {
        if (oi == 0) {
          return std::nullopt;
        }
        --oi;
        if (old_dims[oi].second !=
            old_dims[oi + 1].second * old_dims[oi + 1].first) {
          return std::nullopt;
        }
        old_prod *= old_dims[oi].first;
      } else {
        if (ni == 0) {
          return std::nullopt;
        }
        --ni;
        new_stride[new_non1[ni]] =
            new_stride[new_non1[ni + 1]] * new_shape[new_non1[ni + 1]];
        new_prod *= new_shape[new_non1[ni]];
      }
    }
  }

  if (oi != 0 || ni != 0) {
    return std::nullopt;
  }

  // Singleton new dimensions take the stride of their inner neighbour.
  for (std::size_t i = new_shape.dim(); i-- > 0;) {
    if (new_shape[i] == 1) {
      new_stride[i] =
          i + 1 < new_shape.dim() ? new_stride[i + 1] * new_shape[i + 1] : 1;
    }
  }

  return Shape(
      std::span<const std::size_t>(new_stride.data(), new_stride.size()));
}

}  // namespace openinfer::runtime
