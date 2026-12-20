# Third-party notices

OpenInfer links or consumes the following third-party software. Versions,
pinned commits and upgrade policy live in `third_party/VERSIONS.md`
(roadmap Section 13); license texts are copied under `third_party/LICENSES/`.

| Component | License | Use |
|---|---|---|
| Abseil (`abseil-cpp`) | Apache-2.0 | status/statusor, synchronisation, containers, logging |
| GoogleTest (`googletest`) | BSD-3-Clause | tests |
| Google Benchmark (`benchmark`) | Apache-2.0 | benchmarks |
| CLI11 | BSD-3-Clause | command-line parsing |
| nlohmann/json | MIT | JSON handling |
| minja | MIT | chat-template Jinja engine |
| yalantinglibs | Apache-2.0 (NOTICE included) | coro_http server/client; bundled async_simple coroutines and Asio channels in `base` |
| mlc-ai/tokenizers-cpp (our fork) | Apache-2.0 | tokenizer C ABI |
| Rust crates via tokenizers-cpp | per crate | see `third_party/tokenizers-cpp/rust/vendor/<crate>/` (vendored sources carry their license texts; collected by `cargo vendor`) |

The Rust reference `infire/` (Apache-2.0) is a build-time fixture generator
only — reference code is never linked into OpenInfer binaries; its license is
copied to `third_party/LICENSES/infire-Apache-2.0.txt` for completeness.

CMake, Ninja, the CUDA Toolkit, NCCL, OpenSSL and Mooncake are consumed as
system/vendor packages at build or run time (roadmap Section 12.2) and are
not redistributed here.
