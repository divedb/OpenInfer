#!/usr/bin/env bash
# CI stage "lint" (roadmap §14.4, M01-T04): format, static analysis, frozen
# reference and submodule status. CI-agnostic — the workflow calls this.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"

echo '== clang-format (Google style, 80 cols) =='
# shellcheck disable=SC2046
clang-format-18 --dry-run --Werror $(git ls-files '*.cc' '*.h')

echo '== frozen reference =='
status="$(git -C infire status --porcelain)"
if [ "$status" != "?? TODO.md" ]; then
    echo "error: infire/ must sit at the pinned fork commit with only the pre-existing TODO.md untracked; got:" >&2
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
cmake --preset host-clang-debug >/dev/null
# shellcheck disable=SC2046
clang-tidy-18 -p "$HOME/.cache/openinfer/build/host-clang-debug" \
    $(git ls-files '*.cc')

echo 'lint: OK'
