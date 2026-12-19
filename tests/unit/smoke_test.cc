#include <exception>
#include <format>
#include <string>

// M01-T01 smoke test: verifies the toolchain really delivers C++23 (language
// mode plus <format> per the compiler baseline, roadmap §14.5) and, through
// tests/unit/CMakeLists.txt, that every host module library links. GoogleTest
// arrives with M01-T03.
//
// GCC 13 reports __cplusplus == 202100L in C++23 mode (202302L only from GCC
// 14); Clang reports 202302L. Both compilers report below 202100L in C++20
// mode, so that is the portable mode check.
static_assert(__cplusplus >= 202100L, "C++23 mode required");
// GCC 13 ships the initial <format> (__cpp_lib_format == 202110L); the ranges
// formatting of 202207L arrives with GCC 14. The baseline needs the former.
static_assert(__cpp_lib_format >= 202110L, "<format> required");
// No <expected> check on purpose (M01-T02 finding): libstdc++ 13 gates it on
// __cpp_concepts >= 202002L and Clang still reports 201907L, so the header
// compiles to nothing under clang++-18. The project's error model is
// absl::Status/StatusOr anyway (ADR-002); see roadmap §14.5.

int main() {
  try {
    const std::string text = std::format("smoke {}", 202302L);
    return text == "smoke 202302" ? 0 : 2;
  } catch (const std::exception&) {
    return 3;  // format_error must not escape main
  }
}
