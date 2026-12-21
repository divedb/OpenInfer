#!/usr/bin/env bash
# Ubuntu 24.04 (noble) developer setup for OpenInfer.
#
# Installs the baseline toolchain: GCC 13 (default
# on noble) and Clang 18 with libstdc++, clang-format/clang-tidy 18, ccache,
# CMake, Ninja, the sanitizer runtime libraries and the CUDA 13 toolkit
# with NCCL (the CUDA platform layer builds in every preset). The Rust
# toolchain (cargo, for the tokenizer FFI) is NOT installed here: it comes
# from https://rustup.rs into ~/.cargo.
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
    libssl-dev \
    libasan8 \
    libubsan1 \
    libtsan2 \
    libclang-rt-18-dev

# CUDA 13 toolkit + NCCL: the build requires it. WSL machines use the
# wsl-ubuntu repository, plain Ubuntu the ubuntu2404 one.
keyring="$(mktemp --suffix=.deb)"
if grep -qi microsoft /proc/version 2>/dev/null; then
    repo=wsl-ubuntu
else
    repo=ubuntu2404
fi
curl -fsSL -o "$keyring"     "https://developer.download.nvidia.com/compute/cuda/repos/${repo}/x86_64/cuda-keyring_1.1-1_all.deb"
dpkg -i "$keyring"
apt-get update -qq
apt-get install -y --no-install-recommends \
    cuda-cudart-dev-13-3 cuda-nvrtc-dev-13-3 libcublas-dev-13-3 \
    cuda-nvtx-13-3 libnccl-dev
rm -f "$keyring"

# Without a driver (CI, WSL without GPU passthrough): expose the stub
# libcuda under its soname so the built binaries load.
libdir=/usr/local/cuda/targets/x86_64-linux/lib
if [ ! -e "$libdir/libcuda.so.1" ] && [ -e "$libdir/stubs/libcuda.so" ]; then
    ln -sf "$libdir/stubs/libcuda.so" "$libdir/libcuda.so.1"
fi

echo
echo "Installed:"
for tool in g++ clang++-18 clang-format-18 clang-tidy-18 ccache cmake ninja; do
    printf '  %-16s %s\n' "$tool" "$("$tool" --version | head -1)"
done
echo
echo "  CUDA 13.3 toolkit + NCCL"
echo "Not installed here (see docs/DEVELOPING.md):"
echo "  rust/cargo (rustup, user-local)  — needed by the tokenizer FFI"
