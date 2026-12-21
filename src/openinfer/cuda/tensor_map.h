#ifndef OPENINFER_CUDA_TENSOR_MAP_H_
#define OPENINFER_CUDA_TENSOR_MAP_H_

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <span>

#include "absl/status/status.h"
#include "openinfer/base/bfloat16.h"
#include "openinfer/base/logging.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/internal/error.h"

namespace openinfer::cuda {

/// \brief Swizzle modes for tensor-map tiles.
enum class TensorMapSwizzle {
  kNone,
  kSwizzle128B,
  kSwizzle64B,
  kSwizzle32B,
};

/// \brief Returns the `CUtensorMapDataType` for `T`.
///
/// Supported element types: `std::uint8_t`, `std::uint32_t`, `float` and
/// `openinfer::base::BFloat16`. Half-float maps arrive with the kernels
/// that use them.
template <typename T>
[[nodiscard]] CUtensorMapDataType TensorMapTypeFor();

template <>
[[nodiscard]] inline CUtensorMapDataType TensorMapTypeFor<std::uint8_t>() {
  return CU_TENSOR_MAP_DATA_TYPE_UINT8;
}

template <>
[[nodiscard]] inline CUtensorMapDataType TensorMapTypeFor<std::uint32_t>() {
  return CU_TENSOR_MAP_DATA_TYPE_UINT32;
}

template <>
[[nodiscard]] inline CUtensorMapDataType TensorMapTypeFor<float>() {
  return CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
}

template <>
[[nodiscard]] inline CUtensorMapDataType TensorMapTypeFor<base::BFloat16>() {
  return CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
}

/// \brief A tile descriptor for Tensor Core operations (`wgmma` and
/// friends).
///
/// The map encodes the dtype, rank, global shape and box shape of a
/// device buffer; kernels receive it by value. The descriptor does not
/// keep the buffer alive: the mapped memory must outlive every launch.
template <typename T>
class TensorMap {
 public:
  TensorMap() = default;

  /// \brief Builds a tiled map over `dptr` with contiguous strides.
  ///
  /// \param dptr         Device pointer of the tensor's first element.
  /// \param tensor_shape Element counts per dimension, fastest last.
  /// \param tile_shape   Box element counts per dimension, fastest last.
  /// \param swizzle      The swizzle mode the kernel's loads expect.
  ///
  /// \return The map, or `Internal` when the driver rejects the layout.
  [[nodiscard]] static absl::StatusOr<TensorMap<T>> Tiled(
      CUdeviceptr dptr, std::span<const std::size_t> tensor_shape,
      std::span<const std::size_t> tile_shape, TensorMapSwizzle swizzle);

  /// \brief Builds a tiled map over `dptr` with explicit element strides.
  ///
  /// \param dptr          Device pointer of the tensor's first element.
  /// \param tensor_shape  Element counts per dimension, fastest last.
  /// \param tensor_stride Elements between consecutive entries per
  ///                      dimension; the innermost stride must be one.
  /// \param tile_shape    Box element counts per dimension, fastest last.
  /// \param swizzle       The swizzle mode the kernel's loads expect.
  ///
  /// \return The map, or `Internal` when the driver rejects the layout.
  [[nodiscard]] static absl::StatusOr<TensorMap<T>> TiledStrided(
      CUdeviceptr dptr, std::span<const std::size_t> tensor_shape,
      std::span<const std::size_t> tensor_stride,
      std::span<const std::size_t> tile_shape, TensorMapSwizzle swizzle);

  /// \brief Reinterprets the map for another element type without
  /// re-encoding it.
  ///
  /// The consumer must use the dtype, rank and layout encoded in the
  /// descriptor rather than infer them from `U`.
  template <typename U>
  [[nodiscard]] TensorMap<U> EraseType() const {
    TensorMap<U> erased;
    erased.map_ = map_;
    return erased;
  }

  /// \brief Returns the address of the descriptor for use as a kernel
  /// parameter; kernels take the 128-byte map by value.
  [[nodiscard]] void* kernel_param() const {
    return const_cast<CUtensorMap*>(&map_);
  }

 private:
  CUtensorMap map_ = {};
};

namespace internal {

/// \brief Converts the swizzle enum to the driver's value.
[[nodiscard]] inline CUtensorMapSwizzle TensorMapSwizzleValue(
    TensorMapSwizzle swizzle) {
  switch (swizzle) {
    case TensorMapSwizzle::kNone:
      return CU_TENSOR_MAP_SWIZZLE_NONE;
    case TensorMapSwizzle::kSwizzle128B:
      return CU_TENSOR_MAP_SWIZZLE_128B;
    case TensorMapSwizzle::kSwizzle64B:
      return CU_TENSOR_MAP_SWIZZLE_64B;
    case TensorMapSwizzle::kSwizzle32B:
      return CU_TENSOR_MAP_SWIZZLE_32B;
  }
  return CU_TENSOR_MAP_SWIZZLE_NONE;
}

}  // namespace internal

template <typename T>
absl::StatusOr<TensorMap<T>> TensorMap<T>::Tiled(
    CUdeviceptr dptr, std::span<const std::size_t> tensor_shape,
    std::span<const std::size_t> tile_shape, TensorMapSwizzle swizzle) {
  // Strides of a contiguous tensor: dimension i has the product of the
  // faster dimensions as its element stride.
  std::size_t tensor_stride[5] = {0, 0, 0, 0, 0};
  std::size_t stride = 1;
  for (std::size_t i = tensor_shape.size(); i-- > 0;) {
    tensor_stride[i] = stride;
    stride *= tensor_shape[i];
  }
  return TiledStrided(
      dptr, tensor_shape,
      std::span<const std::size_t>(tensor_stride, tensor_shape.size()),
      tile_shape, swizzle);
}

template <typename T>
absl::StatusOr<TensorMap<T>> TensorMap<T>::TiledStrided(
    CUdeviceptr dptr, std::span<const std::size_t> tensor_shape,
    std::span<const std::size_t> tensor_stride,
    std::span<const std::size_t> tile_shape, TensorMapSwizzle swizzle) {
  CHECK_EQ(tensor_shape.size(), tile_shape.size());
  CHECK_EQ(tensor_shape.size(), tensor_stride.size());
  CHECK_GT(tensor_shape.size(), 0);
  CHECK_LE(tensor_shape.size(), 5);
  CHECK_EQ(tensor_stride.back(), 1);

  // cuTensorMapEncodeTiled takes the dimensions fastest-first; the spans
  // arrive fastest-last. Strides are byte sizes of the rank-1 slower
  // dimensions; the innermost dimension has no stride entry.
  std::uint64_t global_dim[5] = {0, 0, 0, 0, 0};
  std::uint64_t global_strides[5] = {0, 0, 0, 0, 0};
  std::uint32_t box_dim[5] = {0, 0, 0, 0, 0};
  const std::uint32_t element_strides[5] = {1, 1, 1, 1, 1};
  for (std::size_t i = 0; i < tensor_shape.size(); ++i) {
    const std::size_t reversed = tensor_shape.size() - 1 - i;
    global_dim[i] = static_cast<std::uint64_t>(tensor_shape[reversed]);
    box_dim[i] = static_cast<std::uint32_t>(tile_shape[reversed]);
  }
  for (std::size_t i = 0; i + 1 < tensor_shape.size(); ++i) {
    global_strides[i] = static_cast<std::uint64_t>(
        tensor_stride[tensor_shape.size() - 2 - i] * sizeof(T));
  }

  TensorMap<T> result;
  OPENINFER_RETURN_IF_ERROR(internal::CuStatus(
      cuTensorMapEncodeTiled(&result.map_, TensorMapTypeFor<T>(),
                             static_cast<std::uint32_t>(tensor_shape.size()),
                             reinterpret_cast<void*>(dptr), global_dim,
                             global_strides, box_dim,
                             const_cast<std::uint32_t*>(element_strides),
                             CU_TENSOR_MAP_INTERLEAVE_NONE,
                             internal::TensorMapSwizzleValue(swizzle),
                             CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
      "cuTensorMapEncodeTiled"));
  return result;
}

}  // namespace openinfer::cuda

#endif  // OPENINFER_CUDA_TENSOR_MAP_H_
