#!/usr/bin/env bash
# CI stage "host-sanitizers" (roadmap §14.4, M01-T04): ASAN+UBSAN+TSAN on the
# host tests. CI-agnostic — the workflow calls this. Optional arguments
# select presets (the CI matrix passes one per job); without arguments all
# three run.
#
# Local WSL2 note: TSAN needs `sudo sysctl vm.mmap_rnd_bits=28` there
# (docs/DEVELOPING.md); plain runners are fine.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"

presets=("$@")
if [ ${#presets[@]} -eq 0 ]; then
    presets=(host-asan host-ubsan host-tsan)
fi

for preset in "${presets[@]}"; do
    echo "== $preset =="
    cmake --preset "$preset" >/dev/null
    cmake --build --preset "$preset" >/dev/null
    ctest --preset "$preset" >/dev/null
    echo "$preset: OK"
done
