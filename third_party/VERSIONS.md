# Third-party versions

Every submodule under `third_party/` is listed here (roadmap Section 13.2).
Upgrades follow Section 13.6. Licenses are copied under `third_party/LICENSES/`.

| Name | Upstream | Upstream commit | Our branch | License (SPDX) | Purpose | Consumed by | Date | Owner |
|---|---|---|---|---|---|---|---|---|
| tokenizers-cpp | https://github.com/mlc-ai/tokenizers-cpp | `c586c52` (v0.1.1-11-gc586c52) | `openinfer` at `4b1f956`, pushed to the fork https://github.com/divedb/tokenizers-cpp | Apache-2.0 | C ABI over the HF Rust `tokenizers` crate; `rust/Cargo.toml` pins `tokenizers = 0.21.2, default-features = false, features = ["onig"]` — the same pin as the reference `infire/` workspace, so encode/decode parity holds by construction (ADR-006) | `tokenizer` module (M04-T01); only `libtokenizers_c.a` and `include/tokenizers_c.h` are used | 2026-12-19 | openinfer |

## tokenizers-cpp notes

- **Fork branch `openinfer`** (two commits on top of `c586c52`):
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
