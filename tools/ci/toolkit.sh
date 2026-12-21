#!/usr/bin/env bash
# Installs the CUDA 13 toolkit and NCCL that every build needs (the CUDA
# platform layer builds unconditionally). Works on plain Ubuntu 24.04
# machines: no GPU and no driver required — the cuda test suite skips
# through its device probe, and the stub libcuda satisfies the link and
# the load. CI-agnostic — the workflow calls this.
set -euo pipefail

keyring="$(mktemp --suffix=.deb)"
curl -fsSL -o "$keyring" \
    https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i "$keyring"
sudo apt-get update -qq

# The minimal package set for the platform layer: the driver API headers
# and stub, the runtime API (peer-access fallback, profiler), NVRTC,
# cuBLASLt, NVTX3 and NCCL.
sudo apt-get install -y --no-install-recommends \
    cuda-cudart-dev-13-3 cuda-nvrtc-dev-13-3 libcublas-dev-13-3 \
    cuda-nvtx-13-3 libnccl2=2.32.7-1+cuda13.5 libnccl-dev=2.32.7-1+cuda13.5

# Machines without a driver have no libcuda.so.1: expose the toolkit stub
# under its soname so the built binaries load (every stub call returns an
# error, which the device probe turns into a skip).
libdir=/usr/local/cuda/targets/x86_64-linux/lib
if [ ! -e "$libdir/libcuda.so.1" ]; then
    sudo ln -sf "$libdir/stubs/libcuda.so" "$libdir/libcuda.so.1"
fi

echo "toolkit: CUDA 13.3 + NCCL 2.32.7 installed"
