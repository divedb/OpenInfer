# Coding standard

The rules for the C++ tree (`src/`, `apps/`, `tests/`, `benchmarks/`). The
plan of record is `roadmap.md`; this file is the policy it defers to for
errors, checks and logging. Everything not covered here follows the
[Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html),
which also owns formatting (`.clang-format`).

## Deviations from the Google style guide

| Topic | Google style | Here | Why |
|---|---|---|---|
| Exceptions | Not used | Enabled at build level, never thrown by project code. Third-party code that throws is caught at its adapter boundary | The dependencies need them (nlohmann/json, minja, asio); `-fno-exceptions` is not an option (roadmap §17) |
| Error type | `absl::Status` | Same, through `openinfer/base/status_macros.h` | One vocabulary (ADR-002). `std::expected` is not used: Clang 18 with libstdc++ 13 cannot even include `<expected>` (§14.5) |
| Logging headers | `<absl/log/log.h>`, `<absl/log/check.h>` | `openinfer/base/logging.h`, which re-exports both | One include point, plus the initialisation the tree needs |
| Warnings | — | The project warning set (`cmake/OpeninferWarnings.cmake`), including `-Wshadow`, `-Wconversion`, `-Wsign-conversion` and `-Wold-style-cast`, on every target | C-style casts are rejected; code builds clean with `OPENINFER_WERROR=ON` |
| Names | — | Namespace `openinfer::<module>`, include guards `OPENINFER_<PATH>_H_`, includes as `"openinfer/<module>/<file>.h"` | Settled in M01-T01 (roadmap §9) |
| Documentation comments | No doc format mandated | `///` Doxygen blocks on declarations: `\brief`, then detail paragraphs, then `\param` per parameter and `\return` | The C++ counterpart of the reference's Rust `///` doc comments (summary line, then sections); settled 2026-12-19 in M02-T01 review (roadmap §9) |

## Documentation comments

### File openings

Omit introductory comments that summarise a file, module, test suite or
benchmark. This applies both before and after the includes. Start headers
with their include guard and source files with their includes. Keep required
licence, copyright and attribution notices.

Put API contracts on the declarations they describe. Keep implementation
notes next to the code they explain. For example, document bfloat16 rounding
and conversion guarantees on `BFloat16` itself.

### Public declarations

Public declarations carry `///` Doxygen blocks — the counterpart of the
reference's Rust `///` doc comments, where a summary line is followed by
`# Arguments`, `# Returns` and `# Panics` sections. The Doxygen commands play
those roles: `\brief` is the summary, `\param` and `\return` are the sections.

Structure of a doc comment:

```cpp
/// \brief Parses a `--log-level` value.
///
/// Detail paragraphs in plain sentences, as many as needed. Code spelling
/// goes in backticks.
///
/// \param text The flag value to parse.
///
/// \return The parsed level, or `InvalidArgumentError` naming the rejected
/// value and the accepted spellings.
absl::StatusOr<LogLevel> ParseLogLevel(std::string_view text);
```

Rules:

- **`\brief` first**, a one-line summary in third person ("Parses", not
  "This function parses"). Details follow after a blank `///` line.
- **One `\param name ...` per parameter**, in declaration order. Omit only
  for parameterless functions. Name constraints and units, not types.
- **`\return ...` on every non-void function**, including error behaviour of
  `absl::StatusOr` returns. Void functions omit it.
- **Per-enumerator `///` notes** when a variant is more than its name.
- **Describe the contract, not the implementation**: preconditions, ownership,
  thread safety, error conditions. How it works belongs in the `.cc`, in `//`
  comments.
- **A definition does not repeat the doc comment** of its declaration.
- **Macros use the same `///` blocks**; `\param` does not apply to them, so
  name the arguments in the prose.
- Use `//` for implementation notes and inline comments. Never mix `///`
  and `//` in one block.
- **No roadmap references**: comments in code, tests and build files never
  cite the roadmap — no task IDs, section numbers, ADR/CC/Q/FR identifiers.
  The roadmap is planning metadata; it lives in `roadmap.md` and `docs/`,
  which are free to reference the code, never the other way round.
- Markdown inside doc comments (backticks, lists) as in Rust.

## Errors

A function that can fail for a reason the caller may handle returns
`absl::Status` or `absl::StatusOr<T>`. Error codes follow roadmap §17:

| Code | Use |
|---|---|
| `InvalidArgument` | Bad configuration or request |
| `NotFound` | Missing file, tensor or model |
| `FailedPrecondition` | Unsupported topology, profile or GPU; wrong state for the call |
| `ResourceExhausted` | Memory, KV pages, admission capacity |
| `Internal` | CUDA, NVRTC, cuBLASLt and NCCL failures, with the library error name |
| `Unavailable` | Shutting down |
| `DeadlineExceeded` | Disaggregation timeouts |
| `Cancelled` | Cancelled by the caller |

Rules:

- **Propagate with the macros**, never by inspecting `code()` in order to
  return the same error:
  `OPENINFER_RETURN_IF_ERROR(expr)` and
  `OPENINFER_ASSIGN_OR_RETURN(lhs, expr)`. They evaluate `expr` once, work
  with move-only values and record the call site.
- **Add context when it helps.** While propagating, annotate:
  `OPENINFER_RETURN_IF_ERROR(ReadHeader(path)) << "reading " << path;`.
  When an error crosses a layer boundary, wrap it:
  `WithContext(std::move(status), "loading ", path)` produces
  `loading <path>: <original message>`. The code never changes on the way up.
- **Write for the operator.** Name the thing that failed (file, tensor,
  kernel, operation) and keep the library's own error text intact. Start
  lowercase, no trailing punctuation.
- **Never discard a status.** `absl::Status` is `[[nodiscard]]`. To ignore
  one deliberately, call `.IgnoreError()` and say why in a comment.
- **No other error channels**: no error codes, no `bool` plus out-parameter,
  no `std::optional` for failures, no exceptions. Catch a third-party
  exception where it enters the tree and convert it (`nlohmann::json::parse`
  → `InvalidArgumentError`).
- **Startup failures are statuses** (CC-1): insufficient memory, an invalid
  environment variable or an unsupported model is reported and the process
  exits non-zero. The reference panics on these.

What the reference's Rust becomes:

| Rust (`infire/`) | C++ |
|---|---|
| `Result<T, InfireError>` | `absl::StatusOr<T>` |
| Nested `thiserror` display, `#[error("Compilation error {0}")]` | `WithContext(status, "compiling ", name)` |
| `anyhow` context, `.context("...")` | `OPENINFER_RETURN_IF_ERROR(...) << "..."` |
| `panic!`/`unwrap` on the environment (memory, files, env values, dtype) | `absl::Status`, exit code 1 |
| `assert!` on internal consistency | `CHECK` |
| `debug_assert!` | `DCHECK` |

## CHECK and DCHECK

`CHECK` terminates the process. It is a statement about the code, not about
the world: the condition cannot be false unless the program is wrong.

1. **`CHECK` is for programming errors only**: invariants, the postconditions
   of internal helpers, state-machine consistency. The reference's `assert!`s
   on queue state and arena descriptors land here (roadmap §17).
2. **Never `CHECK` what the environment or the user decides**: files, memory,
   configuration, environment variables, request bodies, GPU state, library
   return codes. Return a `Status`. Kernel launch helpers return a `Status`.
3. **Prefer `CHECK_EQ`, `CHECK_LT` and friends** over `CHECK(a == b)`: they
   print both values.
4. **`CHECK_OK(status)` only when the status cannot fail by contract**, and
   say why in a comment. Otherwise propagate.
5. **`DCHECK` documents invariants** that hold by construction or are costly
   to verify. It is compiled out of release builds, so its condition must
   have no side effects and nothing may depend on it running. Every `DCHECK`
   must also be true as a `CHECK`.
6. **Conditions are pure and cheap.** A `CHECK` condition runs in every
   build. Keep it out of per-token and per-launch loops unless it is a
   predictable branch; use `DCHECK` for the debug-only ones.
7. **A failed `CHECK` is not handled.** Nothing catches it or recovers from
   it. If a path must recover, it is a `Status`.
8. **Do not write `LOG(FATAL)`**; write the `CHECK` instead, so the failure
   names the condition that was violated.

When an invariant is cheap to violate in a test, guard it with
`EXPECT_DEATH` in a test suite whose name ends in `DeathTest`.

## Logging

Include `openinfer/base/logging.h`. No `<iostream>`, `printf` or `std::cerr`
in project code (tests excepted), and no direct `absl::InitializeLog()`: a
second call is fatal in Abseil.

**Initialisation.** `main` calls `InitializeLogging(level)` before anything
logs, with `level` from `ParseLogLevel` on the `--log-level` value.

**Levels.**

| Statement | Use |
|---|---|
| `LOG(INFO)` | Lifecycle: startup progress, the configuration summary, listening, ready, shutdown. The default level |
| `LOG(WARNING)` | Wrong but tolerated: fallbacks, retries, an experimental path switched on |
| `LOG(ERROR)` | A request or operation failed and the process continues |
| `VLOG(n)` | Opt-in detail: 1 per batch or request, 2 per layer or kernel, 3 and up per token or row |
| `DLOG` | Debug-build diagnostics only |

`--log-level` is `info`, `warning`, `error` or `fatal` in any case — one per
`absl::LogSeverity` value. Everything below it is dropped from every sink,
`VLOG` included, but the stream operands are still evaluated: **keep them
cheap and side-effect free**. Guard expensive formatting with
`LOG_IF(INFO, VLOG_IS_ON(1))` or `VLOG`, which do skip. `fatal` is the quiet
mode, not a way to log more: it silences everything except FATAL-severity
messages, each of which — like a failed `CHECK` — still terminates the
process.

**Statements.**

- One event, one statement. Lines from different threads interleave, so an
  event split over two `LOG` calls arrives scrambled.
- Structured fields as `key=value`, separated by single spaces, after a short
  message: `LOG(INFO) << "listening address=" << address << " tp=" << tp;`.
  Quote a value that may contain spaces.
- No `std::endl` and no flushing; each statement is complete when it ends.
- Anything that could fire per request or per step uses `LOG_EVERY_N` or
  `LOG_EVERY_N_SEC`.
- No prompt or completion text at `INFO`; log request ids.

**Startup lines keep the text of the reference** (CC-4), ported verbatim
from its `println!` calls: `Listening on {}`, `Model parsed in {:?}`,
`Execution mode: {:?}`, `Model loaded in {:?};`, `Ready to handle requests`.
They move from stdout to stderr, behind Abseil's prefix:

```text
I1219 21:54:12.345678 1234567 server_main.cc:136] Listening on 0.0.0.0:8080
```

## Coroutines

Coroutine code uses async_simple (bundled with yalantinglibs, linked through
`openinfer::async_simple`): `async_simple::coro::Lazy` for coroutines,
`async_simple::Executor` for where they run.

- **Never `#include <coroutine>`** in a file that also sees async_simple.
  With Clang and libstdc++, async_simple defines `std::coroutine_handle`
  itself and the two definitions collide. Get the coroutine types from
  `openinfer/base/internal/coroutine_resume.h` (which includes
  `async_simple/experimental/coroutine.h`); with GCC that header includes
  `<coroutine>` for you.
- **Custom awaitables implement `coAwait(async_simple::Executor*)`** so a
  `Lazy` hands them its executor, and resume the coroutine through
  `internal::ResumeOn`: on the awaiting executor, never on the thread that
  satisfied the wait (the model thread must not run handler code). Wake-ups
  happen after every lock is released.
- **A suspended awaiter is never destroyed** before it is resumed: closing a
  channel resumes all of its waiters.

## Tests

### Layout and names

- Use GoogleTest. Put unit tests in
  `tests/unit/<module>/<subject>_test.cc`. Register one executable
  per subject with `openinfer_add_unit_test(<subject>_test ...)`
  under the `unit` CTest label. CMake prefixes target and test names with
  `<module>_` to keep them unique.
- Put tests that replay the reference's golden fixtures in
  `tests/differential/<module>_<subject>_golden_test.cc` and register them
  with `openinfer_add_differential_test(...)` under the `differential`
  label. They find `tests/golden` through `OPENINFER_GOLDEN_DIR` and compare
  bit patterns, not printed values. Keep the self-contained behaviour of the
  same subject in its unit test, so a fixture change never hides a
  regression.
- Name suites `<Subject>Test` and cases after the observable behavior in
  PascalCase, e.g. `WithContextTest.PreservesPayload`. Use the
  `DeathTest` suffix for death tests as described above.
- Keep helpers in the test file's anonymous namespace. Extract shared
  support when multiple files need it. If a test runs a helper executable,
  declare the build dependency with `add_dependencies` so building just the
  test also builds the helper.

### Writing a case

- Check one behavior per case. Group the setup, action and assertions
  (Arrange, Act, Assert) with blank lines. Omit empty phases. Use small
  inputs that make the expected result easy to see.
- Use `TEST` for self-contained cases and `TEST_F` for shared setup and
  cleanup. Use `TEST_P` when the same behavior applies to multiple inputs.
  A short table-driven loop with `SCOPED_TRACE` is also fine. Include the
  input in failure diagnostics.
- Give repeated operations a named helper. For macros that return from
  their enclosing function, use a helper with an explicit return type.
  A local lambda works well when the case needs to count evaluations or
  observe a local variable.
- Explain unusual constraints in comments. Keep milestone history in
  the roadmap. Check exact formatting only where the format is part of
  the contract, in a dedicated case.

### Assertions and diagnostics

- Use `ASSERT_*` when later steps depend on success, including before
  dereferencing a result or indexing a sequence. Use `EXPECT_*` for
  independent observations so one failure does not hide the others.
- Print the status when an operation unexpectedly fails. For an expected
  error, check the code and relevant message text. Comparing against the
  original status also works when testing unchanged propagation.
- Use plain assertions for `absl::Status` and `absl::StatusOr`. The build
  excludes Abseil's test-only `StatusIs` and `IsOkAndHolds` matchers.

```cpp
TEST(AssignOrReturnTest, MovesNoncopyableValue) {
  const auto result = ReadMoveOnlyValue(std::make_unique<int>(42));

  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(*result, 42);
}
```

### Isolation

- Each case must run alone, in shuffled order and on repeated runs. To
  check a binary locally, run it with `--gtest_shuffle --gtest_repeat=20`.
  Use `--gtest_filter=SuiteTest.Case` to isolate a case.
- Restore process-wide settings through RAII, including when an assertion
  ends a case early. Run tests of irreversible state such as first-time
  logging initialization in a fresh process. Synchronize concurrent callers
  explicitly and join them before inspecting the final state.
- Register an `absl::LogSink` to inspect dispatched messages and remove it
  before destruction. The build excludes `absl::ScopedMockLog`. Keep checks
  of actual stderr and process exit codes in a separate executable, as in
  `tests/unit/base/logging_stderr_test.cc`.
