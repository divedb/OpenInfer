// Resuming a suspended coroutine on the executor it was awaited from, shared
// by the channels in base.
//
// The coroutine types come from async_simple's compatibility header, never
// from <coroutine>: with Clang and libstdc++ that header defines its own
// std::coroutine_handle, which collides with libstdc++'s in the same
// translation unit. With GCC it includes <coroutine> itself.

#ifndef OPENINFER_BASE_INTERNAL_COROUTINE_RESUME_H_
#define OPENINFER_BASE_INTERNAL_COROUTINE_RESUME_H_

#include "async_simple/Executor.h"
#include "async_simple/experimental/coroutine.h"  // IWYU: export

namespace openinfer::base::internal {

/// \brief Resumes `handle` on `executor`, or inline without one.
///
/// Called by the thread that satisfied a wait, after it released every lock.
/// With an executor the coroutine continues on that executor's threads, so
/// a model thread that pushes a token never runs HTTP handler code. Without
/// one (`nullptr`, a coroutine type that does not pass its executor, or an
/// executor that refuses the task because it is shutting down) the coroutine
/// resumes on the calling thread before this returns.
///
/// \param executor The executor the awaiting coroutine ran on, or `nullptr`.
/// \param handle   The suspended coroutine.
inline void ResumeOn(async_simple::Executor* executor,
                     std::coroutine_handle<> handle) {
  if (executor != nullptr &&
      executor->schedule([handle] { handle.resume(); })) {
    return;
  }
  handle.resume();
}

}  // namespace openinfer::base::internal

#endif  // OPENINFER_BASE_INTERNAL_COROUTINE_RESUME_H_
