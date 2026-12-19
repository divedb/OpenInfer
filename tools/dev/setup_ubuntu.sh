#!/usr/bin/env bash
# Ubuntu 24.04 (noble) developer setup for OpenInfer (roadmap M01-T02).
#
# Installs the toolchain the roadmap baselines (§14.3/§14.5): GCC 13 (default
# on noble) and Clang 18 with libstdc++, clang-format/clang-tidy 18, ccache,
# CMake, Ninja and the sanitizer runtime libraries. The Rust toolchain (cargo,
# for third_party/tokenizers-cpp) and the CUDA toolkit are NOT installed here:
# cargo comes from https://rustup.rs into ~/.cargo, and CUDA 13 from NVIDIA's
# repository or a container (M01-T05).
#
# Usage: sudo bash tools/dev/setup_ubuntu.sh
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    echo "error: run with sudo (packages install system-wide)" >&2
    exit 1
fi

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y --no-install-recommends \
    build-essential \
    clang-18 \
    clang-format-18 \
    clang-tidy-18 \
    ccache \
    cmake \
    ninja-build \
    libasan8 \
    libubsan1 \
    libtsan2 \
    libclang-rt-18-dev

echo
echo "Installed:"
for tool in g++ clang++-18 clang-format-18 clang-tidy-18 ccache cmake ninja; do
    printf '  %-16s %s\n' "$tool" "$("$tool" --version | head -1)"
done
echo
echo "Not installed here (see docs/DEVELOPING.md):"
echo "  rust/cargo (rustup, user-local)  — needed by third_party/tokenizers-cpp"
echo "  CUDA 13 toolkit                  — needed by the cuda-* presets"
