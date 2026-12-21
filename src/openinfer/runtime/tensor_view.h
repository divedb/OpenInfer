#ifndef OPENINFER_RUNTIME_TENSOR_VIEW_H_
#define OPENINFER_RUNTIME_TENSOR_VIEW_H_

#include <cuda.h>

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "openinfer/base/bfloat16.h"
#include "openinfer/base/logging.h"
#include "openinfer/base/status_macros.h"
#include "openinfer/cuda/device.h"
#include "openinfer/cuda/host_alloc.h"
#include "openinfer/cuda/mappable.h"
#include "openinfer/cuda/memory.h"
#include "openinfer/cuda/stream.h"
#include "openinfer/cuda/tensor_map.h"
#include "openinfer/runtime/shape.h"

namespace openinfer::runtime {

/// \brief The element types with full GPU-side support (tensor maps;
/// cuBLASLt and NCCL mappings exist for them too).
template <typename T>
concept GpuDType =
    std::same_as<T, std::uint8_t> || std::same_as<T, std::uint32_t> ||
    std::same_as<T, float> || std::same_as<T, base::BFloat16>;

/// \brief The shared device allocation a view points into: pool-backed
/// or VMM-mapped bytes.
class TensorStorage {
 public:
  /// \brief Wraps a pool-backed allocation.
  explicit TensorStorage(cuda::DevBox<std::uint8_t> box)
      : data_(std::move(box)) {}

  /// \brief Wraps a VMM-mapped allocation.
  explicit TensorStorage(cuda::MappedBox<std::uint8_t> box)
      : data_(std::move(box)) {}

  TensorStorage(const TensorStorage&) = delete;
  TensorStorage& operator=(const TensorStorage&) = delete;

  /// \brief Returns the allocation's device address.
  [[nodiscard]] CUdeviceptr device_ptr() const {
    return std::visit([](const auto& box) { return box.device_ptr(); }, data_);
  }

  /// \brief Returns the allocation's element (byte) count.
  [[nodiscard]] std::size_t len() const {
    return std::visit([](const auto& box) { return box.len(); }, data_);
  }

  /// \brief Grants `device` read-write access when the allocation is
  /// VMM-mapped; pool-backed allocations need nothing.
  [[nodiscard]] absl::Status SetAccessForDevice(const cuda::Device& device,
                                                cuda::Access access) const {
    const cuda::MappedBox<std::uint8_t>* mapped =
        std::get_if<cuda::MappedBox<std::uint8_t>>(&data_);
    if (mapped == nullptr) {
      return absl::OkStatus();
    }
    return mapped->SetAccessForDevice(device, access);
  }

 private:
  std::variant<cuda::DevBox<std::uint8_t>, cuda::MappedBox<std::uint8_t>> data_;
};

/// \brief A non-owning typed view of a device allocation, with shape and
/// strides.
///
/// The view keeps its allocation alive through shared ownership. All
/// element access goes through streams; the pointer is valid host- and
/// device-side (kernel parameters take the address of the view's device
/// pointer).
///
/// Thread safety: const access only; the view is copyable and cheap.
template <typename T = base::BFloat16>
  requires std::is_trivially_copyable_v<T>
class TensorView {
 public:
  using value_type = T;

  // Reinterpreting a view through view<D> touches the other element
  // type's private state.
  template <typename U>
    requires std::is_trivially_copyable_v<U>
  friend class TensorView;

  TensorView() = default;

  /// \brief Returns the view's device address.
  [[nodiscard]] CUdeviceptr device_ptr() const { return kptr_; }

  /// \brief Returns the element count, the product of the shape.
  [[nodiscard]] std::size_t len() const { return shape_.len(); }

  /// \brief Returns the view's shape.
  [[nodiscard]] const Shape& shape() const { return shape_; }

  /// \brief Returns the view's strides.
  [[nodiscard]] const Shape& stride() const { return stride_; }

  /// \brief Returns whether the view's strides are the contiguous ones.
  [[nodiscard]] bool is_contiguous() const {
    std::size_t expected_stride = 1;
    for (std::size_t i = shape_.dim(); i-- > 0;) {
      if (stride_[i] != expected_stride) {
        return false;
      }
      expected_stride *= shape_[i];
    }
    return true;
  }

  /// \brief Grants `device` read-write access to the underlying
  /// allocation when it is VMM-mapped.
  [[nodiscard]] absl::Status EnableAccess(const cuda::Device& device) const {
    if (storage_ == nullptr) {
      return absl::OkStatus();
    }
    return storage_->SetAccessForDevice(device, cuda::Access::kReadWrite);
  }

  /// \brief Returns the address of the device pointer for use as a
  /// kernel parameter.
  [[nodiscard]] void* kernel_param() const {
    return const_cast<CUdeviceptr*>(&kptr_);
  }

  /// \brief Drops the leading dimension, addressing row `index`.
  ///
  /// \param index Below the leading dimension.
  ///
  /// \return The row as a view of rank one less.
  [[nodiscard]] TensorView<T> get(std::size_t index) const {
    TensorView<T> row;
    row.storage_ = storage_;
    row.kptr_ =
        kptr_ + static_cast<CUdeviceptr>(index * stride_[0] * sizeof(T));
    // The reference also tracks a byte offset alongside the pointer; the
    // port keeps the pointer alone (the offset had no reader).
    row.shape_ = DropLeadingDim(shape_);
    row.stride_ = DropLeadingDim(stride_);
    return row;
  }

  /// \brief Zeroes a rank-one view's elements on `stream`.
  [[nodiscard]] absl::Status clear(const cuda::Stream& stream) const {
    CHECK_EQ(shape_.dim(), 1);
    OPENINFER_RETURN_IF_ERROR(
        stream.Memzero(kptr_, shape_.len() * sizeof(T)).status());
    return absl::OkStatus();
  }

  /// \brief Copies the view's elements into host memory on `stream`.
  ///
  /// \param stream The stream the copy is ordered on.
  /// \param dst    Destination; at most the view's element count.
  ///
  /// \return The element count read.
  [[nodiscard]] absl::StatusOr<std::size_t> read(const cuda::Stream& stream,
                                                 std::span<T> dst) const {
    CHECK_EQ(shape_.dim(), 1);
    CHECK_LE(dst.size(), shape_.len());
    return stream.Memread<T>(kptr_, dst);
  }

  /// \brief Copies host memory into the view's elements on `stream`.
  ///
  /// \param stream The stream the copy is ordered on.
  /// \param src    Source; at most the view's element count.
  ///
  /// \return The element count written.
  [[nodiscard]] absl::StatusOr<std::size_t> write(
      const cuda::Stream& stream, std::span<const T> src) const {
    CHECK_EQ(shape_.dim(), 1);
    CHECK_LE(src.size(), shape_.len());
    return stream.Memwrite<T>(kptr_, src);
  }

  /// \brief Allocates a zeroed view of `shape` from the stream pool.
  ///
  /// \param stream The stream the allocation is ordered on.
  /// \param shape  The view's shape.
  ///
  /// \return The view.
  [[nodiscard]] static absl::StatusOr<TensorView<T>> calloc(
      const cuda::Stream& stream, Shape shape) {
    OPENINFER_ASSIGN_OR_RETURN(
        cuda::DevBox<std::uint8_t> allocation,
        stream.Calloc<std::uint8_t>(shape.len() * sizeof(T)));
    return FromStorage(std::make_shared<TensorStorage>(std::move(allocation)),
                       std::move(shape));
  }

  /// \brief Allocates a zeroed view of `shape` from plain device memory
  /// (peer-mappable; not the pool).
  [[nodiscard]] static absl::StatusOr<TensorView<T>> calloc_device(
      const cuda::Stream& stream, Shape shape) {
    OPENINFER_ASSIGN_OR_RETURN(
        cuda::DevBox<std::uint8_t> allocation,
        stream.CallocDevice<std::uint8_t>(shape.len() * sizeof(T)));
    return FromStorage(std::make_shared<TensorStorage>(std::move(allocation)),
                       std::move(shape));
  }

  /// \brief Allocates a zeroed VMM-mapped view of `shape`, valid host- and
  /// device-side.
  [[nodiscard]] static absl::StatusOr<TensorView<T>> calloc_mapped(
      const cuda::Stream& stream, Shape shape) {
    OPENINFER_ASSIGN_OR_RETURN(
        cuda::MappedBox<std::uint8_t> allocation,
        stream.CallocMapped<std::uint8_t>(shape.len() * sizeof(T)));
    return FromStorage(std::make_shared<TensorStorage>(std::move(allocation)),
                       std::move(shape));
  }

  /// \brief Allocates a view of `shape` and fills it from host memory on
  /// `stream`.
  ///
  /// \param stream The stream the allocation and copy are ordered on.
  /// \param data   The source elements; exactly the shape's element count.
  /// \param shape  The view's shape.
  ///
  /// \return The view.
  [[nodiscard]] static absl::StatusOr<TensorView<T>> load(
      const cuda::Stream& stream, std::span<const T> data, Shape shape) {
    CHECK_EQ(data.size(), shape.len());
    OPENINFER_ASSIGN_OR_RETURN(
        cuda::DevBox<std::uint8_t> allocation,
        stream.AllocFromSlice<std::uint8_t>(std::span<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t*>(data.data()),
            data.size_bytes())));
    return FromStorage(std::make_shared<TensorStorage>(std::move(allocation)),
                       std::move(shape));
  }

  /// \brief Allocates a view of `shape` from plain device memory (see
  /// `calloc_device`) and fills it from host memory on `stream`.
  [[nodiscard]] static absl::StatusOr<TensorView<T>> load_device(
      const cuda::Stream& stream, std::span<const T> data, Shape shape) {
    CHECK_EQ(data.size(), shape.len());
    OPENINFER_ASSIGN_OR_RETURN(TensorView<T> view,
                               calloc_device(stream, std::move(shape)));
    OPENINFER_RETURN_IF_ERROR(stream.LoadHostSlice(
        view.kptr_, std::span<const std::uint8_t>(
                        reinterpret_cast<const std::uint8_t*>(data.data()),
                        data.size_bytes())));
    return view;
  }

  /// \brief Splits a rank-two-or-more view's last dimension at `col`.
  ///
  /// \param col Below (or at) the last dimension.
  ///
  /// \return `(left, right)` views over the first `col` columns and the
  ///         remaining ones.
  [[nodiscard]] std::pair<TensorView<T>, TensorView<T>> split_at_col(
      std::size_t col) const {
    CHECK_GE(shape_.dim(), 1);
    CHECK_LE(col, shape_[shape_.dim() - 1]);

    TensorView<T> left;
    left.storage_ = storage_;
    left.kptr_ = kptr_;
    left.shape_ = WithLastDim(shape_, col);
    left.stride_ = stride_;

    TensorView<T> right;
    right.storage_ = storage_;
    right.kptr_ = kptr_ + static_cast<CUdeviceptr>(col * sizeof(T));
    right.shape_ = WithLastDim(shape_, shape_[shape_.dim() - 1] - col);
    right.stride_ = stride_;

    return {left, right};
  }

  /// \brief Returns a view of the `[start, end)` element range of the
  /// leading dimension.
  ///
  /// Only a leading dimension slice; the reference supports the full
  /// range-bound set but only ever slices this way.
  ///
  /// \param start The first element (inclusive).
  /// \param end   The last element (exclusive).
  [[nodiscard]] TensorView<T> slice(std::size_t start, std::size_t end) const {
    CHECK_GE(shape_.dim(), 1);
    const std::size_t first_dim = shape_[0];
    const std::size_t leading_stride = stride_[0];
    CHECK_LE(start, end);
    CHECK_LE(end, first_dim);

    TensorView<T> result;
    result.storage_ = storage_;
    result.kptr_ =
        kptr_ + static_cast<CUdeviceptr>(start * leading_stride * sizeof(T));
    result.shape_ = WithLeadingDim(shape_, end - start);
    result.stride_ = stride_;
    return result;
  }

  /// \brief Reinterprets the view under `new_shape`, keeping the element
  /// order.
  ///
  /// Same element size: the reference's reshape rule (see
  /// `TryViewStride`); a non-reshapeable tensor fails a CHECK.
  /// Different element size: requires a contiguous view.
  ///
  /// \tparam D The target element type.
  /// \param new_shape Must match the view's byte size.
  ///
  /// \return The reinterpreted view.
  template <typename D>
  [[nodiscard]] TensorView<D> view(Shape new_shape) const {
    CHECK_EQ(shape_.len() * sizeof(T), new_shape.len() * sizeof(D))
        << "view byte size mismatch: source " << shape_.len() * sizeof(T)
        << " bytes vs target " << new_shape.len() * sizeof(D) << " bytes";

    Shape new_stride;
    if constexpr (sizeof(T) == sizeof(D)) {
      const std::optional<Shape> stride =
          TryViewStride(shape_, stride_, new_shape);
      CHECK(stride.has_value())
          << "view cannot reshape non-contiguous tensor without a copy";
      new_stride = *stride;
    } else {
      CHECK(is_contiguous())
          << "view with different element sizes requires a contiguous "
             "tensor";
      new_stride = new_shape.ContiguousStride();
    }

    TensorView<D> result;
    result.storage_ = storage_;
    result.kptr_ = kptr_;
    result.shape_ = std::move(new_shape);
    result.stride_ = std::move(new_stride);
    return result;
  }

  /// \brief Copies the view's contents into a page-locked host buffer on
  /// `stream`.
  ///
  /// Contiguous views copy in one operation; strided views copy row by
  /// row, recursively.
  ///
  /// \param stream The stream the copies are ordered on; synchronised
  ///               before returning.
  ///
  /// \return The buffer holding the view's elements in row-major order.
  [[nodiscard]] absl::StatusOr<cuda::PageLockedBuffer<T>> to_page_locked(
      const cuda::Stream& stream) const {
    OPENINFER_ASSIGN_OR_RETURN(cuda::PageLockedBuffer<T> result,
                               cuda::PageLockedBuffer<T>::Alloc(shape_.len()));

    if (is_contiguous()) {
      OPENINFER_RETURN_IF_ERROR(
          stream.Memread<T>(kptr_, result.data()).status());
    } else {
      CHECK_GE(shape_.dim(), 2) << "non-contiguous 1D tensor unexpected";

      const std::size_t rows = shape_[0];
      std::size_t cols = 1;
      for (std::size_t i = 1; i < shape_.dim(); ++i) {
        cols *= shape_[i];
      }

      for (std::size_t i = 0; i < rows; ++i) {
        const TensorView<T> row = get(i);
        if (row.is_contiguous()) {
          OPENINFER_RETURN_IF_ERROR(
              stream
                  .Memread<T>(
                      row.kptr_,
                      std::span<T>(result.data().data() + i * cols, cols))
                  .status());
        } else {
          OPENINFER_ASSIGN_OR_RETURN(cuda::PageLockedBuffer<T> sub_data,
                                     row.to_page_locked(stream));
          std::copy(
              sub_data.data().begin(), sub_data.data().end(),
              result.data().begin() + static_cast<std::ptrdiff_t>(i * cols));
        }
      }
    }

    OPENINFER_RETURN_IF_ERROR(stream.Sync());
    return result;
  }

  /// \brief Copies this view's elements into `other` on `stream`.
  ///
  /// \param other The destination view; same element count.
  /// \param stream The stream the copy is ordered on.
  [[nodiscard]] absl::Status copy_to(const TensorView<T>& other,
                                     const cuda::Stream& stream) const {
    return stream.Memcpy<T>(*this, other, shape_.len());
  }

  /// \brief Builds a tensor-map tile of this view (same shape).
  ///
  /// \param tile_shape The box shape, fastest last.
  /// \param swizzle    The swizzle mode the kernel's loads expect.
  template <typename U = T>
    requires GpuDType<U>
  [[nodiscard]] absl::StatusOr<cuda::TensorMap<U>> tile(
      Shape tile_shape, cuda::TensorMapSwizzle swizzle) const {
    return cuda::TensorMap<U>::TiledStrided(
        kptr_, shape_.dims(), stride_.dims(), tile_shape.dims(), swizzle);
  }

  /// \brief Builds a tensor-map tile of this view reshaped to `shape`.
  ///
  /// \param swizzle    The swizzle mode the kernel's loads expect.
  /// \param shape      The target shape; same element count.
  /// \param tile_shape The box shape, fastest last.
  template <typename U = T>
    requires GpuDType<U>
  [[nodiscard]] absl::StatusOr<cuda::TensorMap<U>> tile_reshape(
      cuda::TensorMapSwizzle swizzle, Shape shape, Shape tile_shape) const {
    CHECK_EQ(shape_.len(), shape.len())
        << "tile_reshape element count mismatch";

    const std::optional<Shape> stride = TryViewStride(shape_, stride_, shape);
    CHECK(stride.has_value())
        << "tile_reshape cannot reshape non-contiguous tensor view";
    return cuda::TensorMap<U>::TiledStrided(kptr_, shape.dims(), stride->dims(),
                                            tile_shape.dims(), swizzle);
  }

 private:
  static absl::StatusOr<TensorView<T>> FromStorage(
      std::shared_ptr<TensorStorage> storage, Shape shape) {
    TensorView<T> view;
    view.kptr_ = storage->device_ptr();
    view.storage_ = std::move(storage);
    view.shape_ = std::move(shape);
    view.stride_ = view.shape_.ContiguousStride();
    return view;
  }

  [[nodiscard]] static Shape DropLeadingDim(const Shape& shape) {
    CHECK_GE(shape.dim(), 1);
    return Shape(shape.dims().subspan(1));
  }

  [[nodiscard]] static Shape WithLeadingDim(const Shape& shape,
                                            std::size_t dim) {
    std::array<std::size_t, Shape::kMaxRank> dims = {};
    std::copy(shape.dims().begin(), shape.dims().end(), dims.begin());
    dims[0] = dim;
    return Shape(std::span<const std::size_t>(dims.data(), shape.dim()));
  }

  [[nodiscard]] static Shape WithLastDim(const Shape& shape, std::size_t dim) {
    std::vector<std::size_t> dims(shape.dims().begin(), shape.dims().end());
    dims[dims.size() - 1] = dim;
    return Shape(std::span<const std::size_t>(dims.data(), dims.size()));
  }

  std::shared_ptr<TensorStorage> storage_;
  CUdeviceptr kptr_ = 0;
  Shape shape_;
  Shape stride_;
};

/// \brief Kernel parameters for views pass the address of the device
/// pointer.
template <typename T>
[[nodiscard]] void* KernelParam(const TensorView<T>& view) {
  return view.kernel_param();
}

}  // namespace openinfer::runtime

#endif  // OPENINFER_RUNTIME_TENSOR_VIEW_H_
