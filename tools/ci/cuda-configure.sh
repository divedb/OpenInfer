#!/usr/bin/env bash
# CI stage "cuda-build" (roadmap §14.4, M01-T04), configure-only for now: the
# CUDA-facing modules are still sourceless, so a full compile would prove
# nothing beyond configuration. Runs inside a CUDA 13 container (no GPU
# needed). CI-agnostic — the workflow calls this.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"

cmake --preset cuda-gcc-relwithdebinfo >/dev/null
echo 'cuda-configure: OK'
