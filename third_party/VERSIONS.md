# Third-party versions

Every submodule under `third_party/` is listed here (roadmap Section 13.2).
Upgrades follow Section 13.6. Licenses are copied under `third_party/LICENSES/`.

| Name | Upstream | Upstream commit | Our branch | License (SPDX) | Purpose | Consumed by | Date | Owner |
|---|---|---|---|---|---|---|---|---|
| tokenizers-cpp | https://github.com/mlc-ai/tokenizers-cpp | `c586c52` (v0.1.1-11-gc586c52) | `openinfer` at `9d14cd8`, pushed to the fork https://github.com/divedb/tokenizers-cpp | Apache-2.0 | C ABI over the HF Rust `tokenizers` crate; `rust/Cargo.toml` pins `tokenizers = 0.21.2, default-features = false, features = ["onig"]` — the same pin as the reference `infire/` workspace, so encode/decode parity holds by construction (ADR-006) | `tokenizer` module (M04-T01); only `libtokenizers_c.a` and `include/tokenizers_c.h` are used | 2026-12-19 | openinfer |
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

## tokenizers-cpp notes

- **Fork branch `openinfer`** (three commits on top of `c586c52`):
  1. `61a32e5` — harden the C ABI: fallible entry points return
     `TOKENIZERS_OK`/`TOKENIZERS_ERR` with the message in
     `tokenizers_last_error_message` (no Rust panic crosses the FFI);
     `tokenizers_new_from_str` returns `NULL` on a malformed
     `tokenizer.json`; `tokenizers_encode` calls `encode_fast` (the
     reference's prompt-encoding call); new
     `tokenizers_set_encode_special_tokens`; the handle is mutex-guarded.
  2. `4b1f956` — committed `rust/Cargo.lock` (the upstream `.gitignore`
     excluded it) so the dependency tree is pinned and `cargo vendor` can
     make builds offline.
  3. `9d14cd8` — vendored the crate registry (`rust/vendor`, 58 MB) plus
     `rust/.cargo/config.toml` redirecting crates-io to it; verified with an
     empty `CARGO_HOME`: `cargo build --release --locked --offline` succeeds
     from a fresh clone (M01-T03 offline acceptance). The vendored crates
     ship their own license texts in `rust/vendor/<crate>/`.
- Fork: https://github.com/divedb/tokenizers-cpp (forked from
  mlc-ai/tokenizers-cpp). Branch `openinfer` (`4b1f956`) pushed 2026-12-19 and
  verified fetchable over HTTPS; the superproject's `.gitmodules` points at the
  fork, so `git submodule update --init` resolves our pinned commits. Pushing
  from this checkout goes through the `fork` SSH remote
  (`git@github.com:divedb/tokenizers-cpp.git`); `origin` still tracks upstream.
- **Nested submodules are not initialised** (`sentencepiece`, `msgpack`):
  they are needed only by the upstream C++ layer, which we do not build. We
  compile the Rust static library with cargo and include `tokenizers_c.h`
  directly (reviewed exception to roadmap Section 13.5).
- Rust dependencies brought in through this crate (tokenizers, onig with its
  bundled Oniguruma C sources, serde, serde_json, ahash and transitive
  crates) are covered by `rust/Cargo.lock`; their license texts are shipped
  with the crate sources and must be collected into the release notices when
  `cargo vendor` lands (M01-T03).
