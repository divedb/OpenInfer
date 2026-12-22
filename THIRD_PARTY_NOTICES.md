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
| Hugging Face `tokenizers` | Apache-2.0 | Tokenization and decoding through OpenInfer's C ABI |
| Rust transitive dependencies, including `onig` | per crate | Source distributions and accompanying license files in `third_party/tokenizer-crates.tar.gz`, pinned by `src/openinfer/tokenizer/ffi/Cargo.lock` |

OpenInfer embeds CUDA sources from the Apache-2.0 Infire fork at
`43bb9ec89ecd09c9f4c64a6f7944fdb2b687374f`. The original CUDA entry point
and headers under `kernels/ops/` and `kernels/arch/sm90a/` are used for
comparisons. The files under `kernels/ops/sm90a/` split the dense kernels
by operation. The portable implementations under `kernels/ops/sm80/`
adapt reductions, cache access, attention and sampling for SM 8.x.
The Rust crate itself generates fixtures at build time. See
`third_party/LICENSES/infire-Apache-2.0.txt`.

CMake, Ninja, the CUDA Toolkit, NCCL, OpenSSL and Mooncake are consumed as
system/vendor packages at build or run time (roadmap Section 12.2) and are
not redistributed here.
