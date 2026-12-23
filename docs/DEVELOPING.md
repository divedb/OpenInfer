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
false positives. The standalone third-party coro_http smoke test still
skips under TSAN. The M07 HTTP handler tests run under TSAN, including
the disconnect, admission and concurrent client cases. The handler uses
Abseil to generate the HTTP Date header because the pinned cinatra and
easylog versions call `gmtime` and `localtime` on separate threads and
those functions can share a static buffer.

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

## Host HTTP server

The host executable uses a deterministic test executor. Start it from the
repository root with the mock bundle and send requests to port 3000.

```sh
cmake --preset host-gcc-debug -DOPENINFER_WERROR=ON
cmake --build --preset host-gcc-debug
build/host-gcc-debug/apps/openinfer_server \
  --model-path tests/data/llama3-mock-bundle --fake-executor
```

`--chat-template FILE` takes precedence over the bundle template. The mock
mode accepts a missing BOS token and falls back to the first message when
the bundle has no template. SIGINT and SIGTERM stop admission and drain
in-flight requests for up to `--shutdown-timeout` seconds (default 30).

The Python 3 tests bind loopback ports. The paired test starts a standalone
server, a prefill worker, a decode worker and `openinfer_server_router`.
It uses a tiny Qwen hybrid config, `--execution-role prefill` or
`--execution-role decode`, a distinct `--mooncake-peer-name` per worker
and a shared bootstrap port. The test transport needs write access to
`/dev/shm` on one Linux host. It stages cache data in a private file per
reservation and accepts only IPv4 loopback destinations for bootstrap.
It exercises no GPU or RDMA hardware.

The pinned Cinatra reads `is_websocket_` before dispatch on requests with
no Content-Type. UBSan caught an uninitialized read after connection reuse.
`cmake/ThirdParty.cmake` initializes that flag in a build-local copy of the
Cinatra headers. Recheck the workaround on upgrades with the
`MissingContentTypeDoesNotImplyWebSocket` regression test.

```sh
ctest --test-dir build/host-gcc-debug --output-on-failure \
  -R 'serving_|http_diff_test|paired_http_test|server_shutdown_test'
```

The default differential run replays `tests/data/http_corpus.jsonl`.
To check the fixtures and C++ responses against a live Rust service, use
the [harness](../reference/harness/README.md) build environment with the
locked dependencies cached and the CUDA link libraries available.

```sh
CARGO_TARGET_DIR="$PWD/build/http-reference" cargo build \
  --manifest-path reference/harness/Cargo.toml --release --locked --offline \
  --bin http-reference
python3 tests/differential/http_diff_test.py \
  --server build/host-gcc-debug/apps/openinfer_server \
  --reference build/http-reference/release/http-reference
```

Set the CMake cache entry `OPENINFER_HTTP_REFERENCE` to the absolute path
of that binary to repeat the live comparison in CTest. The driver compares
status, content type and body, stripping only the random SSE padding field.
Use `--record` with a live reference to refresh the committed responses
after reviewing a deliberate corpus or reference change.

### Comparing host HTTP throughput

Run the live correctness check first. Use a Release build for timing and
stop competing builds and tests before comparing rates.

```sh
cmake --preset host-gcc-release -DOPENINFER_WERROR=ON
cmake --build --preset host-gcc-release --target openinfer_server
python3 -B tests/differential/http_load.py \
  --server build/host-gcc-release/apps/openinfer_server \
  --reference build/http-reference/release/http-reference
```

The driver measures five-token responses on persistent HTTP/1.1 connections
with one and eight client processes. Each rate is the median of five rounds
of 500 requests per client, alternating server order. Both servers use eight
IO threads and TCP_NODELAY. These end-to-end rates include the client and
loopback stack. They do not isolate per-token serialization cost.

### Scheduler and HTTP measurements

Run from the repository root with the Release build and the offline Rust
environment above. Use the wall-time column for comparison with Rust
`Instant`. The PP1 mocks retain submission traces and exclude incoming
request construction and enqueue time.

```sh
cmake --build --preset host-gcc-release --target scheduler_bench base_chacha_rng_bench
CARGO_TARGET_DIR="$PWD/build/http-reference" cargo bench --locked --offline \
  --manifest-path reference/harness/Cargo.toml --bench scheduler
build/host-gcc-release/benchmarks/scheduler_bench \
  --benchmark_min_time=128x --benchmark_repetitions=5
build/host-gcc-release/benchmarks/base_chacha_rng_bench \
  --benchmark_min_time=0.1s --benchmark_repetitions=5
```

Local GCC Release and Rust release, 2026-12-23. Cells show median µs per
forward [Q1, Q3] for five windows of 128 forwards. Prefill adds eight-token
prompts to one continuing request.

| Workload | OpenInfer | Rust |
|---|---:|---:|
| Decode 1 | 0.098 [0.098, 0.118] | 0.088 [0.087, 0.096] |
| Decode 64 | 2.29 [2.23, 2.31] | 2.75 [2.61, 3.03] |
| Decode 512 | 18.43 [17.71, 20.27] | 22.86 [22.48, 23.09] |
| Decode 1024 | 39.19 [37.60, 39.69] | 43.23 [43.14, 43.27] |
| Decode 1024 with penalties | 62.35 [60.15, 62.54] | 57.81 [57.75, 58.16] |
| Prefill 64 | 45.77 [45.64, 47.94] | 28.19 [27.84, 28.31] |
| Prefill 512 | 402.84 [401.74, 406.43] | 927.04 [921.76, 941.37] |

A prompt now moves into the batcher with a cursor. Adjacent finished tasks
retire together to avoid repeatedly moving the remaining tasks. The 512-task
decode target passes. A single decode, penalties at 1024 and 64 new prompts
remain slower. These timings include each mock's tracing and channel costs.

Sequential sampling took 5.73 ns [5.69, 5.75] per draw. Seeking on each draw
took 232.27 ns [231.32, 232.28]. Full replay rewinds the original request
stream. For `eviction_recomputes_evicted_task` the frozen Rust scheduler
advances on recomputation. The differential test checks 529 differing draw
fields against the first Rust draw at the same position for the same seed.
It compares all other fields directly and leaves the fixture untouched.

The live Rust comparison matched 240 HTTP responses and 64 concurrent
requests. With five tokens and eight clients the median rates in requests/s
were 16,832 [16,390, 16,910] versus Rust 22,168 [21,415, 22,335] for JSON
and 15,951 [15,886, 16,424] versus Rust 19,506 [19,425, 19,664] for SSE.
The concurrent target remains open. Pass `--token-slope` to the HTTP load
driver to compare one and five tokens with one client. The timing difference
was within run-to-run noise, so no per-token parity claim follows.

## Repository rules

- `infire/` is the reference submodule — pinned to the `openinfer` fork
  branch, no local edits (`git -C infire status` shows only `?? TODO.md`).
- Build artefacts stay under the repository's git-ignored `build/` directory.
- Host-only code never links the CUDA-facing modules; the configure-time
  audit in `cmake/CheckLayering.cmake` enforces the direct edges.
