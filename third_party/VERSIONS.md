# Third-party versions

Every submodule under `third_party/` is listed here (roadmap Section 13.2).
Upgrades follow Section 13.6. Licenses are copied under `third_party/LICENSES/`.

| Name | Upstream | Upstream commit | Our branch | License (SPDX) | Purpose | Consumed by | Date | Owner |
|---|---|---|---|---|---|---|---|---|
| tokenizers | https://github.com/huggingface/tokenizers | crate `0.21.2` | Unmodified registry sources | Apache-2.0 | Tokenization and decoding with `onig` | `tokenizer/ffi` (ADR-006) | 2026-12-21 | openinfer |
| abseil-cpp | https://github.com/abseil/abseil-cpp | `2065f4d` (LTS `20260817.0`) | — | Apache-2.0 | Status/StatusOr, synchronisation, containers, logging, strings (ADR-002) | `base` and most modules (M02+) | 2026-12-19 | openinfer |
| googletest | https://github.com/google/googletest | `063de7e` (`v1.18.0`) | — | BSD-3-Clause | Unit/integration tests; the only GoogleTest in the tree | `tests/**` | 2026-12-19 | openinfer |
| benchmark | https://github.com/google/benchmark | `192ef10` (`v1.9.5`) | — | Apache-2.0 | Micro-benchmark suites | `benchmarks/**` | 2026-12-19 | openinfer |
| CLI11 | https://github.com/CLIUtils/CLI11 | `cbd58a3` (`v2.7.2`) | — | BSD-3-Clause | Server command-line parsing | `serving` (M06) | 2026-12-19 | openinfer |
| nlohmann_json | https://github.com/nlohmann/json | `55f9368` (`v3.12.0`) | — | MIT | The one JSON library (config, schemas, chat templates) | `config`, `model`, `chat`, `serving` | 2026-12-19 | openinfer |
| minja | https://github.com/google/minja | `021c229` | Unmodified upstream | MIT | Header-only chat template renderer using the project's nlohmann/json | `chat` (M04) | 2026-12-21 | openinfer |
| yalantinglibs | https://github.com/alibaba/yalantinglibs | `a920fce` (`v0.3.0`) | — | Apache-2.0 (+ NOTICE) | coro_http server/client; consumed header-only through the `openinfer::coro_http` interface target, and its bundled async_simple (executor, `Lazy`) and Asio (`concurrent_channel`) through `openinfer::async_simple` for the `base` channels — the monorepo's top-level CMakeLists builds nothing when consumed as a subdirectory, and coro_http has no compiled sources | `serving` (M07; spike M07-T02 re-evaluates), `base` (async_simple and Asio, M02-T05) | 2026-12-19 | openinfer |

## minja notes

CMake includes `third_party/minja/include` directly. Keep the submodule
at the upstream pin. The chat module handles template differences in
`src/openinfer/chat/`.

- `chat_template.cc` registers filters on each render context, translates
  errors and releases macro bindings after rendering.
- `template_syntax.cc` adapts boolean output, variable binding checks and
  Infire map lookups when compiling a template. It leaves request data,
  literal text and comments untouched.

After an upgrade, replay both the Infire and Qwen template tests and run
ASAN with leak detection enabled before accepting the new pin.

## Tokenizer dependencies

The private Rust bridge in `src/openinfer/tokenizer/ffi` depends directly on
`tokenizers = "=0.21.2"` with default features disabled and `onig` enabled.
Its independent lockfile pins all 75 registry packages to the versions and
checksums in `infire/Cargo.lock`, including `onig 6.5.1` and `onig_sys 69.9.1`.
A bare `"0.21.2"` requirement previously resolved to `0.21.4`.

`third_party/tokenizer-crates.tar.gz` contains the versioned directories
produced by `cargo vendor`, including per-crate checksum and license files.
CMake unpacks the archive into a directory keyed by its SHA-256 under
`build/cargo/` and passes that directory to Cargo for locked, offline builds.

Use the following steps when updating the reference.

1. Set the exact crate version in `src/openinfer/tokenizer/ffi/Cargo.toml`.
   Seed the bridge lockfile from the reviewed reference lockfile, then run
   `cargo tree --manifest-path src/openinfer/tokenizer/ffi/Cargo.toml`.
   Review the resulting versions, checksums and licenses.
2. Run `tools/dev/vendor_tokenizer.sh` with GNU tar and gzip. Add
   `--offline` if all packages are already cached. Review the source archive
   and commit it together with the manifest and lockfile.
3. Build from a fresh checkout with an empty `CARGO_HOME`, run the Rust
   and C++ tokenizer and chat tests, and compare the encode benchmark with
   the same pinned crate. See `docs/DEVELOPING.md`.
