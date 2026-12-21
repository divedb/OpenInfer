#!/usr/bin/env bash
# CI stage "cuda-build": configure and build the whole tree inside a CUDA
# 13 container (no GPU needed — kernels compile through NVRTC at runtime
# and the test suite skips without a device). NCCL is not part of the
# image, so the cuda module builds without its NCCL wrappers here; the
# host stages install NCCL and cover them. CI-agnostic — the workflow
# calls this.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"

cmake --preset cuda-gcc-relwithdebinfo >/dev/null
cmake --build --preset cuda-gcc-relwithdebinfo >/dev/null
echo 'cuda-build: OK'
