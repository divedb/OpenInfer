#include <expected>
#include <format>
#include <string>

// M01-T01 smoke test: verifies the toolchain really delivers C++23 (language
// mode plus <format>/<expected> per the compiler baseline, roadmap §14.5) and,
// through tests/unit/CMakeLists.txt, that every host module library links.
// GoogleTest arrives with M01-T03.
//
// GCC 13 reports __cplusplus == 202100L in C++23 mode (202302L only from GCC
// 14); Clang reports 202302L. Both compilers report below 202100L in C++20
// mode, so that is the portable mode check.
static_assert(__cplusplus >= 202100L, "C++23 mode required");
// GCC 13 ships the initial <format> (__cpp_lib_format == 202110L); the ranges
// formatting of 202207L arrives with GCC 14. The baseline needs the former.
static_assert(__cpp_lib_format >= 202110L, "<format> required");
static_assert(__cpp_lib_expected >= 202202L, "<expected> required");

int main() {
  const std::string text = std::format("smoke {}", 202302L);
  if (text != "smoke 202302") {
    return 2;
  }
  const std::expected<int, int> ok = 0;
  if (!ok.has_value()) {
    return 3;
  }
  return 0;
}
