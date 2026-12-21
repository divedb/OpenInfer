#!/usr/bin/env bash
# CI stage "host-build-test": GCC and Clang, Debug
# and Release, ctest labels unit|differential. The CUDA platform layer
# builds in every preset; its tests skip on machines without a GPU.
# CI-agnostic — the workflow calls this. Optional arguments select presets
# (the CI matrix passes one per job); without arguments all three run.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"

presets=("$@")
if [ ${#presets[@]} -eq 0 ]; then
    presets=(host-gcc-debug host-gcc-release host-clang-debug)
fi

for preset in "${presets[@]}"; do
    echo "== $preset =="
    cmake --preset "$preset" >/dev/null
    cmake --build --preset "$preset" >/dev/null
    ctest --preset "$preset" >/dev/null
    echo "$preset: OK"
done
