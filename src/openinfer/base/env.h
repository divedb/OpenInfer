#ifndef OPENINFER_BASE_ENV_H_
#define OPENINFER_BASE_ENV_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

#include "absl/status/statusor.h"

namespace openinfer::base {

/// \brief Reads optional values from an explicit environment source.
///
/// Each getter performs at most one lookup. Defaults apply only when a
/// variable is absent. Lookup errors and parse errors propagate to callers.
class Env {
 public:
  /// \brief Returns an owned value, nullopt for absence, or a lookup error.
  using Lookup = std::function<absl::StatusOr<std::optional<std::string>>(
      std::string_view)>;

  /// \brief Creates a reader for the current process environment.
  ///
  /// Avoid concurrent environment changes while reading.
  ///
  /// \return A reader that queries the process on each call.
  [[nodiscard]] static Env FromProcess();

  /// \brief Creates a reader backed exclusively by the supplied source.
  ///
  /// \param lookup Callback with the caller's required thread safety.
  /// \return       A reader that reports InvalidArgument if the callback is
  ///               empty.
  [[nodiscard]] static Env FromLookup(Lookup lookup);

  /// \brief Reads a raw value, preserving an explicitly empty string.
  ///
  /// \param name Nonempty variable name without '=' or NUL.
  /// \return     An owned value, nullopt if unset, InvalidArgument for an
  ///             invalid name, or an error from the source.
  [[nodiscard]] absl::StatusOr<std::optional<std::string>> Get(
      std::string_view name) const;

  /// \brief Reads a boolean, ignoring ASCII case.
  ///
  /// Accepts 1/true/on/yes and 0/false/off/no without surrounding whitespace.
  ///
  /// \param name Variable name as for Get.
  /// \return     The flag, nullopt if unset, or a lookup or parsing error.
  [[nodiscard]] absl::StatusOr<std::optional<bool>> GetBool(
      std::string_view name) const;

  /// \brief Reads a decimal unsigned 64-bit integer.
  ///
  /// Accepts ASCII digits with an optional leading '+'. Rejects whitespace
  /// and overflow.
  ///
  /// \param name Variable name as for Get.
  /// \return     The number, nullopt if unset, or a lookup or parsing error.
  [[nodiscard]] absl::StatusOr<std::optional<std::uint64_t>> GetUint64(
      std::string_view name) const;

  /// \brief Reads a boolean with an explicit default.
  ///
  /// \param name     Variable name as for Get.
  /// \param fallback Value used only when the variable is unset.
  /// \return         The flag, fallback, or an error from GetBool.
  [[nodiscard]] absl::StatusOr<bool> GetBoolOr(std::string_view name,
                                               bool fallback) const;

  /// \brief Reads an unsigned integer with an explicit default.
  ///
  /// \param name     Variable name as for Get.
  /// \param fallback Value used only when the variable is unset.
  /// \return         The number, fallback, or an error from GetUint64.
  [[nodiscard]] absl::StatusOr<std::uint64_t> GetUint64Or(
      std::string_view name, std::uint64_t fallback) const;

 private:
  explicit Env(Lookup lookup);

  Lookup lookup_;
};

}  // namespace openinfer::base

#endif  // OPENINFER_BASE_ENV_H_
