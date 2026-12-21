# Developing OpenInfer

Daily workflow for the C++ tree. The plan of record is `roadmap.md`
(sections 9, 14); this file is the practical companion. The coding rules —
errors, `CHECK`/`DCHECK`, logging — are in `CODING.md`.

## Prerequisites

Ubuntu 24.04 baseline (roadmap §14.5): GCC ≥ 13.3, Clang ≥ 18 with
libstdc++, CMake ≥ 3.28, Ninja, ccache, and the sanitizer runtimes:

```sh
sudo bash tools/dev/setup_ubuntu.sh
```

The setup script and CI install `libssl-dev`. The host PD protocol uses
OpenSSL libcrypto for prompt digests. CMake requires the Crypto component
for all presets.

Not covered by the script:

- **Rust and Cargo** build the private tokenizer bridge (ADR-006).
  Install via <https://rustup.rs>. CMake uses the locked dependencies in
  `third_party/tokenizer-crates.tar.gz` and builds offline, even with an
  empty Cargo cache.
- **CUDA 13 toolkit and NCCL** are hard build requirements: the CUDA
  platform layer (`openinfer_cuda`) builds in every preset, and there is
  no host-only build mode. `tools/ci/toolkit.sh` installs the minimal
  package set from NVIDIA's repository; the full
  `cuda-toolkit-<version>` meta-package works too. No GPU is needed to
  build: the cuda test suite skips cleanly through its device probe, and
  machines without a driver load the toolkit's stub `libcuda.so`.

Reference sources and golden fixtures: after cloning,

```sh
git submodule update --init
```

fetches the pinned `infire/` reference and the C++ dependencies.
The tokenizer source archive ships with the main repository.

## Presets

All build trees live in the repository root's git-ignored `build/`
directory: `build/<preset>`.

| Preset | Compiler | Type | Notes |
|---|---|---|---|
| `host-gcc-debug` | GCC | Debug | needs the toolkit, not a GPU |
| `host-gcc-release` | GCC | Release | |
| `host-clang-debug` | Clang 18 | Debug | libstdc++ |
| `host-asan` / `host-ubsan` / `host-tsan` | Clang 18 | Debug | sanitizers; `host-asan` presets set `ASAN_OPTIONS=protect_shadow_gap=0` (the CUDA driver needs it) |
| `cuda-gcc-relwithdebinfo` | GCC | RelWithDebInfo | needs CUDA 13 |
| `cuda-gcc-release` | GCC | Release | production (SM80 + disagg test profile off) |
| `cuda-dev-sm80` | GCC | RelWithDebInfo | SM80 kernels + disagg test profile on (ADRs 014/015) |
| `cuda-clang-relwithdebinfo` | Clang 18 | RelWithDebInfo | |
| `cuda-asan` | Clang 18 | Debug | `ASAN_OPTIONS=protect_shadow_gap=0` is preset-built-in |
| `full` | GCC | RelWithDebInfo | CUDA + Python |

```sh
cmake --preset host-gcc-debug       # configure
cmake --build --preset host-gcc-debug
ctest --preset host-gcc-debug       # labels: unit | differential on host presets
```

Host test presets select the `unit` and `differential` labels; the GPU
labels (`gpu`, `gpu_sm80`, `multi_gpu`, `model`, `slow`) arrive with their
milestones.

## Quality gates

```sh
# Formatting (Google style, 80 columns; .clang-format)
clang-format-18 --dry-run --Werror $(git ls-files '*.cc' '*.h')

# Static analysis (.clang-tidy) — run against a configured build tree
clang-tidy-18 -p build/host-gcc-debug \
    $(git ls-files '*.cc')
```

Warnings are errors in CI (`OPENINFER_WERROR=ON`); keep local presets
warning-free anyway — the warning set is in `cmake/OpeninferWarnings.cmake`.

### Sanitizers

ASAN+UBSAN run per change on host tests, TSAN on the concurrency-facing
tests (§14.3). The presets set `OPENINFER_SANITIZER`; the flags live in
`cmake/Sanitizers.cmake`.

**WSL2 note:** on kernels with 32-bit ASLR entropy, the sanitizers can abort
at startup with "unexpected memory mapping" / `DEADLYSIGNAL`. The fix is a
one-time `sudo sysctl vm.mmap_rnd_bits=28` (reverts on reboot unless written
to `/etc/sysctl.d/`). CUDA builds use ASAN only — the driver produces TSAN
false positives. The third-party coro_http smoke test also skips under TSAN:
yalantinglibs' coroutine runtime reports races in its own shutdown path
(roadmap M01-T03 note; the M07-T02 spike re-evaluates).

## ccache

Enabled automatically when `ccache` is on `PATH` (see
`cmake/OpeninferOptions.cmake`); opt out with `-DOPENINFER_USE_CCACHE=OFF`.
Statistics: `ccache --show-stats`.

## CI

The pipeline (`.github/workflows/ci.yml`, Q-15: GitHub Actions) is a thin
wrapper over CI-agnostic scripts — run the exact same stages locally:

```sh
bash tools/ci/lint.sh              # format, tidy, frozen reference, submodules
bash tools/ci/host-build-test.sh   # gcc/clang × debug/release + ctest
bash tools/ci/host-sanitizers.sh   # ASAN + UBSAN + TSAN
bash tools/ci/cuda-configure.sh    # configure-only; needs a CUDA 13 toolkit
```

Each build/sanitizer script takes optional preset arguments
(`bash tools/ci/host-build-test.sh host-clang-debug`). GPU stages from
§14.4 activate when self-hosted runners exist.

## Golden fixtures

The C++ tree is validated against `tests/golden` generated from the frozen
Rust reference. Regeneration and self-tests (needs cargo):

```sh
tools/regen_golden.sh          # regenerate tests/golden
tools/regen_golden.sh --check  # verify committed fixtures
tools/regen_golden.sh --test   # harness self-tests
```

See `tests/golden/README.md` for the fixture inventory and the review rule
for regeneration diffs.

### Tokenizer and chat validation

`src/openinfer/tokenizer/ffi` contains the Rust static library and its
private C header. Cargo builds the bridge in release mode for every host
preset. CTest runs its Rust tests as `tokenizer_ffi_test`. The sanitizer
presets instrument the C++ side of the boundary. See
`third_party/VERSIONS.md` for the dependency update procedure.

The C++ tests read model metadata from `$OPENINFER_MODELS_DIR/<name>/`,
defaulting to `~/.cache/openinfer/models/<name>/`. Follow the tokenizer
instructions in `tests/golden/README.md` for Llama and Kimi. Run
`python3 tools/diff_engines/pin.py fetch` for the pinned Qwen metadata.
No model weights are needed. Missing external tokenizers skip the affected
GoogleTest cases. The mock, byte-identity and WordLevel cases run offline.

```sh
ctest --preset host-gcc-debug -V -R '^(tokenizer|chat)_'
cmake --build --preset host-gcc-release --target tokenizer_encode_bench
```

Run `benchmarks/tokenizer_encode_bench` from the release build directory.
The benchmark uses the Llama 3.1 tokenizer on the original haystack and on
three requests with the needle at different positions. It times encoding
after warmup and excludes loading the tokenizer and reading the fixtures.

### Engine and PD protocol validation

After building the host preset, run the engine contract, page manager,
geometry, RoPE, memory planner and transfer tests together.

```sh
ctest --preset host-gcc-debug -R '^(engine|disagg)_' --output-on-failure
```

These tests use the checked-in Rust fixtures, Qwen metadata and a fake
transfer sink. They require no weights, CUDA or Mooncake. Qwen transfers
require the same checkpoint, rank topology and layer mapping at both ends.
The decoder retains its slot and pages until the transfer finishes or
is cancelled. It installs the state only after all writes and the visibility
fence succeed.

## Repository rules

- `infire/` is the reference submodule — pinned to the `openinfer` fork
  branch, no local edits (`git -C infire status` shows only `?? TODO.md`).
- Build artefacts stay under the repository's git-ignored `build/` directory.
- Host-only code never links the CUDA-facing modules; the configure-time
  audit in `cmake/CheckLayering.cmake` enforces the direct edges.
