#!/usr/bin/env bash
# CI stage "lint": format, static analysis, frozen reference and submodule
# status. CI-agnostic — the workflow calls this.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"

echo '== clang-format (Google style, 80 cols) =='
# shellcheck disable=SC2046
clang-format-18 --dry-run --Werror $(git ls-files '*.cc' '*.h')

bash tools/ci/check_kernel_sources.sh

echo '== frozen reference =='
status="$(git -C infire status --porcelain)"
if [ -n "$status" ] && [ "$status" != "?? TODO.md" ]; then
    echo "error: infire/ must be clean or have only the pre-existing TODO.md untracked; got:" >&2
    echo "$status" >&2
    exit 1
fi

echo '== submodule status =='
if git submodule status | grep -qE '^[+-U]'; then
    git submodule status | grep -E '^[+-U]' >&2
    echo 'error: modified, uninitialized or conflicted submodules' >&2
    exit 1
fi

echo '== clang-tidy =='
# A configure-only tree has no Ninja-generated .modmap response files.
# The project uses headers, so clang-tidy can read a database without module scans.
cmake --preset host-clang-debug -B build/lint -DCMAKE_CXX_SCAN_FOR_MODULES=OFF >/dev/null
# shellcheck disable=SC2046
clang-tidy-18 -p build/lint \
    $(git ls-files '*.cc')

echo 'lint: OK'
