#ifndef OPENINFER_RUNTIME_TENSOR_DESCRIPTOR_H_
#define OPENINFER_RUNTIME_TENSOR_DESCRIPTOR_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/hash/hash.h"
#include "openinfer/base/logging.h"
#include "openinfer/config/dtype.h"
#include "openinfer/runtime/shape.h"

namespace openinfer::runtime {

/// \brief A named tensor of the compute arena: name, dtype and shape.
///
/// Equality is keyed on the name alone: two descriptors sharing a name
/// must agree on dtype and shape — a mismatch is a programming error the
/// equality operator catches loudly, as in the reference. The hash
/// follows the key.
class TensorDescriptor {
 public:
  /// \brief Builds a descriptor.
  ///
  /// \param name  The tensor name; must outlive the descriptor.
  /// \param dtype The element type.
  /// \param shape The tensor shape.
  TensorDescriptor(std::string_view name, config::DType dtype, Shape shape)
      : name_(name), dtype_(dtype), shape_(std::move(shape)) {}

  TensorDescriptor() = default;

  /// \brief Returns the tensor name.
  [[nodiscard]] std::string_view name() const { return name_; }

  /// \brief Returns the element type.
  [[nodiscard]] config::DType dtype() const { return dtype_; }

  /// \brief Returns the tensor shape.
  [[nodiscard]] const Shape& shape() const { return shape_; }

  /// \brief Returns the tensor's byte size.
  ///
  /// \return The element count times the element size; `kCustom`
  ///         descriptors have no byte size and fail a CHECK.
  [[nodiscard]] std::size_t byte_len() const {
    const std::optional<std::size_t> byte_size = config::ByteSize(dtype_);
    CHECK(byte_size.has_value())
        << "tensor " << name_ << " has no host byte size";
    return shape_.len() * *byte_size;
  }

  [[nodiscard]] friend bool operator==(const TensorDescriptor& left,
                                       const TensorDescriptor& right) {
    if (left.name_ != right.name_) {
      return false;
    }
    // Equality is keyed on the name; a dtype or shape mismatch for the
    // same name is a programming error to catch loudly.
    CHECK_EQ(left.dtype_, right.dtype_)
        << "tensors with same name and different dtypes: " << left.name_;
    CHECK_EQ(left.shape_, right.shape_)
        << "tensors with same name and different shapes: " << left.name_;
    return true;
  }

  /// \brief Hash functor for name-keyed containers.
  struct HashByname {
    [[nodiscard]] std::size_t operator()(
        const TensorDescriptor& descriptor) const {
      return absl::Hash<std::string_view>{}(descriptor.name_);
    }
  };

 private:
  std::string_view name_;
  config::DType dtype_ = config::DType::kCustom;
  Shape shape_;
};

/// \brief Name-keyed descriptor sets, as the arena packs them.
using TensorDescriptorSet =
    absl::flat_hash_set<TensorDescriptor, TensorDescriptor::HashByname>;

}  // namespace openinfer::runtime

#endif  // OPENINFER_RUNTIME_TENSOR_DESCRIPTOR_H_
