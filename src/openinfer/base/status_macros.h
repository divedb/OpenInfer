#ifndef OPENINFER_BASE_STATUS_MACROS_H_
#define OPENINFER_BASE_STATUS_MACROS_H_

#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"  // IWYU: export
#include "absl/status/statusor.h"       // IWYU: export
#include "absl/strings/str_cat.h"

namespace openinfer::base {

// The two propagation macros are Abseil's own under the project prefix: the
// same semantics (move-only values, comma types in parentheses, error
// expressions), one include point for the tree, and a single place for project
// policy and tests. Do not include <absl/status/status_macros.h> directly.

/// \brief Evaluates a status expression and returns from the enclosing
/// function when it holds an error.
///
/// `expr` must produce an `absl::Status` and is evaluated exactly once. If it
/// is OK, execution continues; otherwise the error is returned from the
/// enclosing function, which must return `absl::Status` or
/// `absl::StatusOr<T>` (in a lambda, spell the return type out). An
/// `absl::StatusOr<T>` is not accepted: pass `.status()` when its value is
/// not needed, and use `OPENINFER_ASSIGN_OR_RETURN` when it is.
///
///     OPENINFER_RETURN_IF_ERROR(LoadConfig(path).status());
///
/// The returned value is an `absl::StatusBuilder`, so the failure can be
/// annotated at the call site; the annotation is evaluated on the error path
/// only, and the call site is appended to the status's source-location chain:
///
///     OPENINFER_RETURN_IF_ERROR(CompileKernel(name)) << "compiling " << name;
///     // failure message: "NVRTC error ...; compiling rmsnorm_reg"
///
/// Expands to an if/else statement: it needs braces as the body of an `if`.
#define OPENINFER_RETURN_IF_ERROR(expr) ABSL_RETURN_IF_ERROR(expr)

/// \brief Unwraps a `absl::StatusOr<T>` into a variable, or returns from the
/// enclosing function when it holds an error.
///
/// `rexpr` must produce an `absl::StatusOr<T>` and is evaluated exactly once.
/// On success its value is moved into `lhs` and execution continues; on
/// failure `lhs` is not evaluated and the error is returned from the
/// enclosing function. Move-only value types work.
///
///     OPENINFER_ASSIGN_OR_RETURN(std::unique_ptr<Model> model,
///     OpenBundle(dir)); OPENINFER_ASSIGN_OR_RETURN(auto pages,
///     PlanPages(config)); OPENINFER_ASSIGN_OR_RETURN((std::pair<int, int>
///     range), Split(text)); OPENINFER_ASSIGN_OR_RETURN((auto [first, second]),
///     Split(text));
///
/// A comma anywhere in the arguments, a template argument list for instance,
/// would split the macro arguments, so such an argument is wrapped in
/// parentheses:
///
///     OPENINFER_ASSIGN_OR_RETURN((std::unique_ptr<int> slot), AcquireSlot());
///     OPENINFER_ASSIGN_OR_RETURN(int fd, (Open<kRetry, kCloseOnExec>(path)));
///
/// The optional `error_expression` produces the returned value and may use an
/// `absl::StatusBuilder` named `_` that holds the error:
///
///     OPENINFER_ASSIGN_OR_RETURN(int fd, Open(path),
///                                _.SetPrepend() << "opening " << path << ":
///                                ");
///
/// Expands to several statements: it needs braces as the body of an `if`.
#define OPENINFER_ASSIGN_OR_RETURN(...) ABSL_ASSIGN_OR_RETURN(__VA_ARGS__)

/// \brief Wraps an error status with a context prefix.
///
/// The result reads "<context>: <original message>", the outer-first order of
/// the reference's `thiserror` variants
/// (`#[error("Compilation error {0}")]`). The context pieces are concatenated
/// like `absl::StrCat`.
///
/// The status code, the payloads and the source-location chain are kept as
/// they are. The propagation macros record their call sites along the way; a
/// function cannot see its caller's, so nothing is appended here. An OK
/// status passes through unchanged. Checks by code and by message suffix keep
/// working.
///
/// Use it when an error crosses a layer boundary and the caller cannot tell
/// where things failed from the message alone (the CUDA wrappers attach the
/// operation and kernel name this way):
///
///     return openinfer::base::WithContext(std::move(status), "loading ",
///     path);
///     // "loading /models/llama/config.json: no such file"
///
/// \param status  The status to wrap; moved from. An OK status is returned
///                unchanged.
/// \param context The context pieces, concatenated in order.
/// \return        The wrapped status: `<context>: <original message>`, with the
///                code, the payloads and the location chain of the input
///                status.
template <typename... Args>
absl::Status WithContext(absl::Status status, const Args&... context) {
  static_assert(sizeof...(Args) > 0, "WithContext needs a context argument");
  if (status.ok()) {
    return status;
  }

  std::string prefix = absl::StrCat(context...);

  if (!status.message().empty()) {
    absl::StrAppend(&prefix, ": ");
  }

  // An empty location: with the default the builder would append this line of
  // the header to the chain, which tells a reader nothing.
  return absl::StatusBuilder(std::move(status), absl::SourceLocation())
             .SetPrepend()
         << prefix;
}

}  // namespace openinfer::base

#endif  // OPENINFER_BASE_STATUS_MACROS_H_
