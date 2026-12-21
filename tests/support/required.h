#ifndef OPENINFER_TESTS_SUPPORT_REQUIRED_H_
#define OPENINFER_TESTS_SUPPORT_REQUIRED_H_

#include <optional>
#include <utility>

#include "absl/log/log.h"

namespace openinfer::testing {

// Test setup that requires a populated optional, including move-only handles.
template <typename T>
T& Required(std::optional<T>& value) {
  if (!value) {
    LOG(FATAL) << "required test value is absent";
  }
  return *value;
}

template <typename T>
T Required(std::optional<T>&& value) {
  return std::move(Required(value));
}

}  // namespace openinfer::testing
#endif  // OPENINFER_TESTS_SUPPORT_REQUIRED_H_
