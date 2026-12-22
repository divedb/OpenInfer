# OpenInfer C++23 — Infire Architecture and Qwen Implementation Roadmap

> **Status (2026-12-21)** — M00 CPU fixtures and M01–M02 are complete. M03 and M04 have local implementations pending CI and final review. See Section 26.
> **Document owner:** Rewrite lead. This file is the single source of truth for the rewrite.
> **Reference implementation:** `infire/` (Rust + CUDA, submodule of `github.com/divedb/infire`). Since 2026-12-19 it is pinned to our fork branch `openinfer` (`43bb9ec`, a four-line visibility-only diff over upstream `eab0079`: `pub mod rope`, `pub mod arch`, two `pub fn`) so the fixture harness can call the RoPE/KV-geometry code directly (Q-14). Policy: no local edits — reference changes happen only as commits on that branch with a documented diff — and the Rust tree is dropped entirely after final validation in M19.
> **Analysis date:** 2026-12-19.

Evidence labels used throughout this document:

| Label | Meaning |
|---|---|
| **[V]** | Verified by reading the source code in `infire/` (file and symbol cited). |
| **[I]** | Reasonable inference from the code that has not been confirmed by running it. |
| **[P]** | Proposal for the rewrite (design decision, pending approval). |
| **[Q]** | Unresolved question. See Section 25. |

---

## 1. Executive Summary

**Implementation order (2026-12-20).** Start with text inference for the 2026 Qwen mixture-of-experts (MoE) releases. Build Prefill-Decode (PD) disaggregation into the engine, scheduler and server from the outset. Validate the Qwen family in standalone and split deployments before starting Kimi K2. Kimi’s weight footprint makes full-checkpoint testing expensive, so its implementation and hardware requirements are confined to the final phase.

| Phase | Deliverable | Evidence required to advance |
|---|---|---|
| M00–M07 | Infire host contracts, Qwen bundles and the PD control path | Reference traces and two-role tests with a fake transport |
| M08–M11 | Shared CUDA executor and the first 2026 Qwen MoE models | Operator and generation checks, including a complete PD handoff |
| M12–M16 | Distributed Qwen, wider family coverage, reference model validation and production PD | TP/PP tests, Qwen standalone vs RDMA, Rust comparisons for supported models |
| M17–M18 | Qwen and core infrastructure qualification | Correctness, soak, performance and release sign-off |
| M19 | Kimi K2 on the validated system | Full checkpoint, numerical validation and OpenInfer RDMA handoff |

**Architectural reference.** Follow the pinned Rust Infire design for loading, batching, executor ownership, cache management, sampling and serving. Concentrate model differences in kernel operators and the configuration, weight mappings and state layouts they require. Use Transformers for model math, SGLang or vLLM for generation and performance comparisons, and standalone OpenInfer for PD correctness. Exact comparisons to Rust apply to shared deterministic contracts such as scheduler decisions. Production sampling and generated text follow Section 20.3.

**What Infire is [V].** Infire is Cloudflare's LLM inference engine, published as a reference implementation (`infire/README.md`). It is a Rust 2024 Cargo workspace of about **51.5k lines of Rust**, **11.3k lines of CUDA C++** and about 0.7k lines of Python. It serves **Llama 3.1** (and `mistral`, using the same code path), **Llama 4 (experimental)** and **Kimi K2** text models. Requests arrive over an HTTP/1.1 API that is OpenAI-flavoured, with SSE streaming. A Python API is also provided. The engine supports tensor parallelism (TP) and pipeline parallelism (PP) across GPUs in a single process. Infire’s Rust build gates split prefill and decode behind a feature flag. OpenInfer requires this capability in every production build.

**Key architectural facts [V]:**

1. **All GPU kernels are CUDA C++ source**, compiled at runtime with **NVRTC** for `sm_90a` (Hopper: WGMMA/TMA). Kernel templates are specialised by model dimensions through lowered name expressions such as `rmsnorm_reg<1, 4096>` (`infire/src/cuda/kernels/mod.rs`, `cuda-jit/src/program.rs`). The rewrite groups CUDA code by operator and preserves the Hopper algorithms and launch behaviour. See ADR-001.
2. GEMMs use **cuBLASLt** plus a custom decode GEMV. Collectives use **NCCL**, plus custom **peer-memory collectives** used only on the Kimi path.
3. The executor runs a **delayed-retirement pipeline**: the result of a submission is returned `pipeline_depth()` calls later (`infire/src/lib.rs` `ModelExecutor::do_forward`). Decode batches use **CUDA graph capture** with an LRU cache.
4. A single **model thread** owns the executor and the `Batcher`, which is a continuous-batching scheduler with 64-token KV pages and recompute-based eviction. HTTP handlers run on tokio and talk to it through bounded and unbounded channels (`infire-server/src/lib.rs`, `batcher.rs`, `service.rs`).

**Proposed target [P].** A CMake-based C++23 project placed next to the Rust reference. It has 13 modules with a strict dependency direction (Section 8). **Every host-only module can be built and tested without a GPU**: base, config, model bundle, tokenizer, chat template, engine API, scheduler and serving. GPU modules wrap the CUDA Driver API, NVRTC, cuBLASLt and NCCL with RAII types, and select shared or architecture-specific operator implementations at the launcher boundary.

**Proposed dependencies [P]:** Abseil, GoogleTest/GoogleMock, Google Benchmark, CLI11, nlohmann/json, yalantinglibs (coroutine HTTP server and client), Hugging Face `tokenizers` (private C ABI, ADR-006), minja (Jinja chat templates) and nanobind (Python). The CUDA Toolkit 13, NCCL and Mooncake are documented system/vendor exceptions. Folly, fmt and spdlog are **rejected** because they overlap with libraries already chosen.

**Hardware constraint.** The local RTX 4080 SUPER (SM 8.9, 16 GB) can exercise reduced configurations once CUDA 13 is installed. Plan memory from all resident weights, cache, recurrent state and scratch. The number of active experts per token does not determine the weight footprint. See Q-03.

**Cost-reduction strategy (ADR-014 and ADR-015).** The production target stays **H200 + RDMA**, and final correctness and performance sign-off happens only there. To cut development and testing costs, functional validation runs first on cheaper hardware:
- **SM80 functional validation** on A100 (SM 8.0), RTX 3080 Ti (8.6), RTX 4090 and the local RTX 4080 SUPER (8.9). Shared operator contracts exercise the same host stack as SM90a. SM80 is experimental and restricted to development and testing.
- **Mooncake over TCP** exercises the same PD handoff on small test configurations. Production requires Mooncake RDMA on H200. M16 qualifies Qwen on that path. M19 adds the Infire Kimi profile.

See Section 18.3–18.4 for the hardware ladder.

**Next work.** Pin the Qwen inputs in M03-T06 before parsing model-specific fields. Run M00-T03/T04 on Hopper when available, in parallel with Qwen development.

---

## 2. Project Goals and Non-Goals

### 2.1 Goals [P]

| ID | Goal |
|---|---|
| G1 | Deliver the Qwen text family in Section 6.1 first. Preserve Infire HTTP, CLI behaviour, scheduling and TP/PP semantics. Validate Llama 3.1, Mistral and Llama 4 as reference models in M14, Python if selected in M15, and Kimi K2 in M19. |
| G2 | Validate teacher-forced logits, greedy decisions and sampling distributions against pinned baselines. Require reproducible seeded replay within OpenInfer under fixed execution conditions and consistent continuation across PD. |
| G3 | Benchmark throughput, TTFT, TPOT and memory against SGLang or vLLM on matched workloads. Keep Infire measurements for shared operators and host paths. Record comparison conditions and thresholds before tuning (Section 19). |
| G4 | A maintainable modular architecture: explicit ownership, no hidden global state, configuration injected rather than read from env vars deep in kernels, and an engine API with no CUDA dependency so it can be tested on the host. |
| G5 | A reproducible build: CMake + Ninja + presets, pinned git submodules, GCC and Clang, sanitizers, clang-format (Google), clang-tidy, CI. |
| G6 | Test coverage from unit to end-to-end, including differential tests against the reference wherever it can run. |
| G7 | Incremental delivery: every milestone leaves the tree buildable and tested. The Rust reference stays available. |
| G8 | Cost-efficient validation: validate functionality on inexpensive GPUs (SM80) and over Mooncake TCP before using target hardware. Reserve H200 + RDMA time for final correctness and performance sign-off (ADR-014, ADR-015). |
| G9 | Require PD throughout the system. A production release must serve the Qwen matrix with a router, independent prefill and decode processes, and validated GPU-to-GPU state transfer. |

### 2.2 Non-Goals [P]

| ID | Non-goal | Rationale |
|---|---|---|
| NG1 | Changing Hopper algorithms or tuning them before parity. | Extract operators from the frozen reference, preserving arithmetic order, PTX and launch parameters. Add SM80 implementations where required for testing (Section 18). |
| NG2 | A separate Qwen scheduler, executor or serving stack. | Extend the Infire layer plan and operator set. GLM and DeepSeek remain independent backlog items outside this release sequence. |
| NG3 | **Production** support for GPUs other than Hopper (SM90a), or for non-NVIDIA hardware. | The reference compiles only `sm_90a` (`compile_program` in `cuda-jit/src/kernel_module.rs`). The SM80 path (ADR-014) exists only for development and functional validation; it is not tuned, benchmarked or supported for serving. |
| NG4 | Prefix caching, speculative decoding, LoRA, multimodal input, structured output, or new OpenAI endpoints. | Not present in the reference. |
| NG5 | Multi-process / multi-node tensor parallelism. | The reference uses one process with `ncclCommInitAll`. |
| NG6 | A stable C++ ABI for third-party consumers. | Only the HTTP and Python APIs are external contracts. |
| NG7 | C++20 language modules (`import`). | Toolchain and third-party support is not mature enough (Section 14.6). |
| NG8 | Unvalidated PD layouts, arbitrary topology combinations or production TCP transfer. | Admit only tested model, state and rank mappings. Keep the lightweight test profile out of production (ADR-015). |

---

## 3. Existing Infire Codebase Analysis

### 3.1 Workspace layout [V]

| Crate / dir | Lines (Rust) | Role |
|---|---:|---|
| `cuda-jit/` | 4,548 | Safe-ish wrappers over `cudarc` 0.17.8 (CUDA 13 driver, NVRTC, cuBLASLt, NCCL, runtime, dynamic loading) and `nvtx`: devices/contexts, streams, events, memory (async pool, VMM mapped, multicast, pinned host), NVRTC programs, modules/functions, launch builder (`gpu!` macro), CUDA graphs, tensor maps, cuBLASLt, NCCL. |
| `infire/` (crate) | 36,019 | Inference engine: `ModelExecutor` trait, KV page manager, architectures, RoPE, CUDA executor, pipeline, transforms (layers), kernel launchers, CUDA sources (`kernels/*.cu, *.cuh`). |
| `infire-model-bundle/` | 810 | HF model directory loader: `config.json` parsing (`ModelConfig`), safetensors mmap, tokenizer (`tokenizers` crate), chat template discovery, dtypes. |
| `infire-server/` | 9,333 | HTTP server (hyper 1.x + tokio), request schema, chat templates (minijinja), SSE, `Batcher` scheduler, optional disaggregated prefill/decode (Mooncake), router binary. |
| `infire-py/` | 672 | PyO3 0.24 bindings (`abi3-py313`), maturin build, examples, pytest tests. |
| `tools/tensor-layout/` | 82 | CLI that prints model tensor shapes and sizes. |
| `docker/workers-ai/` | — | Production image: Ubuntu 22.04, CUDA 13.0 runtime, NCCL 2.28.3, Mooncake built from source. |
| `docs/` | — | `DEVELOPING.md`, `PYTHON_API.md`, `disagg-pd.md`. |
| `TODO.md` | — | Untracked Chinese-language learning plan for adding models (not reference functionality). |

CUDA sources [V]: `infire/src/cuda/kernels/inference.cu` (5,352 lines, 53 `__global__` kernels) plus headers `ptx.cuh`, `reduce.cuh`, `experts_continuation.cuh`, `tensor_tiles_common.cuh`, `barrier.cuh`, `tma_pipeline.cuh`, `fa3_primitives.cuh`, `fa3_exact.cuh`, `mla_decode.cuh`, `peer_allreduce.cuh`, `wgmma_acc.cuh`, `shared_memory_tile.cuh`. There are **50 `KernelLauncher` implementations** in Rust.

### 3.2 Languages, runtimes, toolchain [V]

- Rust edition 2024. Nightly `rustfmt` is required (`infire/src/cuda/AGENTS.md`). Rust 1.100.1 is installed locally.
- CUDA 13.0+. Kernels are compiled at **runtime** by NVRTC with `-arch=sm_90a -lineinfo -minimal --use_fast_math --split-compile=64 --std=c++20`, include paths `/usr/local/cuda/include` and `/usr/local/cuda/include/cccl`, and define `PAGE_TOKENS=64` (`cuda-jit/src/program.rs::ProgBuilder::compile`, `kernels/mod.rs::KernelCompiler::compile`). **nvcc is not used**, so the host build needs CUDA headers and libraries but not nvcc.
- External runtime libraries: libcuda (driver), libnvrtc, libcublasLt, libnccl, libnvtx. Mooncake `libtransfer_engine` is used only with `disagg-pd`.
- Python ≥ 3.13 through maturin.

### 3.3 Entry points [V]

| Entry point | File | Notes |
|---|---|---|
| `infire-server` binary | `infire-server/src/main.rs` | `#[tokio::main(worker_threads = 8)]` → `openinfer_server::bootstrap::<InfireHttpServer>()`. |
| `infire-server-router` | `infire-server/src/bin/infire-server-router.rs` | `disagg-pd` only. Pairs requests to prefill and decode. |
| Python `infire` module | `infire-py/src/lib.rs` | `LLM`, `GenerationStream`, `SamplingParams`, `ChatResponse`, `Usage`. |
| `tensor-layout` | `tools/tensor-layout/src/main.rs` | Inspects a model bundle. |
| Library API | `infire/src/lib.rs` | `new_cuda_executor`, `ModelExecutor`, `BatchInstruction`, `ContinuationState`, `KVPageManager`, `TOKENS_PER_PAGE=64`. |

### 3.4 Configuration surface [V]

**CLI (clap) with env fallbacks** (`infire-server/src/lib.rs::Args`, `main.rs::HttpServerArgs`):

| Flag | Env | Default |
|---|---|---|
| `--model-path` | `MODEL_PATH` | required |
| `--max-model-len` | `MAX_MODEL_LEN` | config `max_position_embeddings` |
| `--pipeline-parallel-size` | `PIPELINE_PARALLEL_SIZE` | 1 |
| `--tensor-parallel-size` | `TENSOR_PARALLEL_SIZE` | 1 |
| `--execution-mode {prefill,decode}` | `INFIRE_EXECUTION_MODE` | `decode` |
| `--chat-template <file>` | `CHAT_TEMPLATE` | from bundle |
| `--listen-ip` | `GUEST_IP` | `127.0.0.1` |
| `--listen-port` | `CLOUDFLARE_PORT_http` | `3000` |
| `--max-context-window` | — | none |
| `--bootstrap-ip`, `--prefill-port`, `--mooncake-peer-name`, `--mooncake-hca` | — | `disagg-pd` only (`0.0.0.0`, `8998`, none, `ibp0`) |

**Environment variables read at runtime** [V] (all found by searching for `INFIRE_*`):

| Variable | Read in | Semantics |
|---|---|---|
| `INFIRE_MAX_BATCH_TOKENS` | `infire-server/src/lib.rs` | Max tokens per forward (default 4096). |
| `INFIRE_TASK_LIMIT` | same | Max concurrent tasks (default 512). The executor multiplies by TP and caps at 1024. |
| `INFIRE_KV_ADMISSION` | `batcher.rs` | `"1"` enables page-budget admission. |
| `INFIRE_DECODE_DIAGNOSTICS` | `batcher.rs` | `"1"` enables periodic counters. |
| `INFIRE_GRAPH_CAPTURE` | `cuda.rs` | `0/off/false/no` disables CUDA graphs. |
| `INFIRE_GRAPH_CAPTURE_MAX_SIZE` | `cuda.rs` | Max decode batch captured (default `max_batch_size`). |
| `INFIRE_GRAPH_CACHE_MAX_ENTRIES` | `graph_handler.rs` | LRU size per stage (default 256; 0 disables). |
| `INFIRE_CPU_OUTPUT`, `INFIRE_CPU_OUTPUT_THREADS` | `cuda.rs`, `cpu_output.rs` | Host-side LM head and sampling. |
| `INFIRE_SAMPLE_TOPK` | `kernels/sample.rs` | Per-rank candidate count for the TP sampler. |
| `INFIRE_KIMI_FP8_KV_CACHE` | `arch.rs` | Strict `0`/`1`; any other value panics. |
| `INFIRE_MLA_PREFILL_BF16_FA3`, `INFIRE_MLA_PREFILL_FP8_FA3` | Kimi MLA | Prefill attention mode. |
| `INFIRE_MOE_MARLIN_CHUNK`, `INFIRE_MOE_COMPACT_ROUTE` | `kimi_moe.rs` | Kimi MoE scheduling A/B switches. |
| `INFIRE_DEFAULT_TEMPLATE`, `INFIRE_LLAMA_3_TEST_PATH`, `INFIRE_KIMI_TEST_PATH`, `INFIRE_TENSOR_PARALLEL`, `INFIRE_PIPELINE_PARALLEL`, `INFIRE_KIMI_*`, `INFIRE_DISPATCH_BENCH_*`, `INFIRE_BF16_DIRECT_*`, `INFIRE_MLA_BENCH_CASES`, `INFIRE_CONTINUATION_EXPERT_TILING_BENCH`, `PEER_*STRESS_ROWS` | tests/benches | Test and benchmark only. |

### 3.5 Model formats and weight management [V]

- **Bundle** (`infire-model-bundle/src/lib.rs::ModelBundle::open`): scans a directory for `config.json`, `tokenizer.json`, `tokenizer_config.json` (its `chat_template`), `chat_template.jinja` and `*.safetensors`. Shard files are opened in parallel scoped threads. A warning is printed if several chat templates are found. `encode_special_tokens(true)` is set on the main tokenizer.
- **Safetensors** (`safetensors.rs`): `mmap` with a huge-page hint (`MmapOptions::huge(Some(30))`) — **correction 2026-12-20 (M02-T06) [V]:** `memmap2` 0.9.5 applies `huge` to anonymous mappings only ("has no effect on file-backed memory maps"), so the shard mappings are plain `PROT_READ` + `MAP_SHARED` maps with no advice at all (ADR-016). Tensors share an `Arc<TensorDataMmap>`. Optional whole-file page locking. Unmapping runs on a background thread because `munmap` of large files is slow.
- **`ModelConfig`** (`model_config.rs`): `model_type ∈ {llama, llama4_text, mistral, kimi_k2}`. Nested `text_config` is tried first, falling back to a flat config. Kimi fields are parsed from the nested or flat JSON. `eos_token_id` may be a single value or a list. `torch_dtype` has the alias `dtype`. `rope_scaling` is untagged (`Llama3` or `Yarn`). `nope_layer_interval` is hard-coded to 4 for Llama 4.
- **DTypes**: bf16, f16, f32, f8e4m3, i32, u8, u32, u64 and `Custom` for device structs. **Only bf16 models are executed**; other dtypes hit `unimplemented!` (`new_cuda_executor`).
- **Weight naming**: `TENSOR_PREFIX` is `model` (Llama 3) or `language_model.model` (Llama 4, Kimi). The LM head is `lm_head.weight`, or the tied `embed_tokens.weight`, or `language_model.lm_head.weight`. Kimi routed experts are **INT4 pack-quantized** (stored as `i32`, group size 32) and repacked into Marlin layout at load (`transforms/kimi_moe.rs`).

### 3.6 Tokenization and detokenization [V]

- HF `tokenizers` 0.21 with the `onig` feature (Oniguruma regex). The Llama 3/4 mock bundles use **byte-level BPE** with a `Split` pre-tokenizer whose regex contains **`\s+(?!\S)` (negative lookahead), `(?i:...)` and `\p{L}`/`\p{N}`**, plus a `ByteLevel` decoder. RE2 cannot express the lookahead, which affects the library choice.
- Two tokenizer instances: `tokenizer` (special tokens encoded) and `raw_tokenizer` (`set_encode_special_tokens(false)`). Prompts are encoded with `raw_tokenizer.encode_fast(text, false)`.
- Streaming detokenization uses `tokenizers::step_decode_stream(tokenizer, token, skip_special=true, ids, prefix, prefix_index)` (`service.rs::StepDecoder`).

### 3.7 Inference pipeline [V]

- **Plan/load two-phase construction** (`cuda/loader.rs::CudaLoader::load`, `cuda/transforms.rs`). Every layer *builder* implements `TransformLoaderInfo` (`required_kernels`, `required_compute_tensors`). The union of all kernel names is NVRTC-compiled **on a separate thread while weights load** onto the GPUs, with one scoped thread per pipeline stage. Builders then `load()` into `Box<dyn Transform<C>>` objects. Required compute tensors are deduplicated by name and packed into one per-device arena with 128-byte alignment (`compute_tensors.rs`).
- **Per stage**: `MergeParams` → (stage 0) `Embeddings` → N × layer → [output stage] `Output` (final RMSNorm + LM head + TP top-k) → `Sample`.
- **Llama 3 layer** (`transforms/llama3_layer.rs`): RMSNorm → self-attention (QKV GEMM → fused RoPE + KV scatter → flash attention (paged) → o_proj with residual add → reduce) → fused post-attention peer-reduce + RMSNorm → MLP (gate/up GEMM → SiLU → down GEMM with residual → reduce).
- **Llama 4 layer**: chunked attention on RoPE layers and full attention on every 4th (NoPE) layer. Cache layers exist only per NoPE interval (`arch.rs::LLama4`). Optional QK norm, attention temperature tuning, bf16 MoE (`transforms/moe.rs`, `experts.rs`).
- **Kimi K2 layer** (`transforms/kimi_k2_layer.rs`): MLA (absorbed latent: decode uses WGMMA2 MQA over a 576-wide latent cache; prefill uses FA3 exact BF16/FP8 or dense materialisation), dense MLP for `layer < first_k_dense_replace`, else INT4 MoE with a sigmoid+bias top-k router, shared expert, Marlin-chunk scheduling and fused peer allreduce+RMSNorm.
- **Sampling on GPU** (`inference.cu::sample`): argmax when `temperature == 0 || top_k < 2`. Otherwise penalties (from per-slot frequency tables) → counting sort → softmax over top-k with temperature clamp → prefix sum → threshold `rand * top_p`. TP uses a two-stage approximate merge (`sample_topk` per rank → gather → `sample_merged`).

### 3.8 KV cache [V]

- 64-token pages (`TOKENS_PER_PAGE`). A **page** spans all cache layers of a stage: `[page][layer][64][width]`. A device `alloc_map[max_tasks][ceil(max_pos/64)]` maps (slot, logical page) to a physical page and is written by `merge_params` kernels from `PromptParams.page`.
- `KVPageManager` (`cache.rs`) uses `FixedBitSet`s for slots and pages. RAII `KVCacheSlot` and `KVCachePage` release on drop. Pages can be allocated aligned (Llama 4 alignment = 4 below `attention_chunk_size`).
- Geometry per architecture (`arch.rs::KVCacheConfig`): Llama `kv_heads*head_dim` keys and values, head-sharded across TP. Kimi: one 576-wide latent key (`kv_lora 512 + rope 64`), no value cache, **replicated** across TP, optional FP8 E4M3 raw storage. Cache-proportional prefill scratch is folded into the page budget.
- **Cache sizing** (`CudaExecutor::new`, `cuda.rs` around L1500–1620): `95% × free memory − model − arena − 4 GiB comm reserve` per GPU, minimum over stages, aligned to `num_layers / gcd(cache_layers, num_layers)`, capped below `u16::MAX` pages.

### 3.9 Scheduling and batching [V]

`Batcher::forward` (`infire-server/src/batcher.rs` L1039):

1. Retire: on PP1, try `retire_pending_result` first (direct retirement); otherwise pop the oldest `SubmissionRecord`.
2. **Decode first**: walk `pipe[forward_iter].decode_tasks`. Drop tasks that hit EOS, are finished, or whose receiver closed. Skip tasks that are still waiting for a sample. Reserve a page every 64 positions; if no page is available, call `swap_one_task()`, which **evicts by recompute (replay)**. Emit `Continue{slot, position, rand, cache_page, penalty_tokens}`.
3. **Prefill fill**: accept tasks (blocking only when idle), check pages with `PREFILL_PAGE_HEADROOM = 16`, and append whole-page chunks (`append_prefill_tokens`, rows in descending position). The last prompt token becomes a sampled `Token{prefill:false}` and the task moves to decode, which is sorted by **descending position**.
4. Optional `separate_prefill_jobs` (Kimi prefill mode) keeps prefill jobs on separate PP microbatches. Optional KV admission budget (`PageBudget`).
5. Submit: `set_continuation_state` (only if supported), then `do_forward`. Retire the delayed result: tasks whose `pending_sample.generation` matches receive `out_toks[slot]`, check EOS and send the token to the response channel.

Per-task RNG: `ChaCha20Rng::seed_from_u64(seed)` or `from_os_rng()`. One `random_range(0.0..=1.)` is drawn **per token row**, including prefill rows; disagg relies on this exact draw count.

### 3.10 Executor internals [V]

`CudaExecutor` (`cuda.rs`):

- `submit_batch` (L1825) stages `PromptParams`/`PrefillInstruction` in **pinned host buffers**. It groups prefill tokens into `PrefillInstruction` chunks (only if ≥ 64 tokens or forced native prefill, chunked by the kernel's `prefill_batch`), computes `BatchInfo` (max_attn, sample counts, MLA split profile, prefill dense totals) and uploads asynchronously on `param_stream` with events (`params_ready`, `ready_for_params`).
- `forward` (L2551): copy the hidden state to the next PP stage, `wait_results` (output stage: norm/LM head/sample → DtoH tokens on `output_stream`), `submit_batch`, `do_forward` (each stage `CudaPipeStage::forward`), then collect and publish the retired result.
- **CUDA graphs** (`CudaPipeStage::forward`, `graph_handler.rs`): only for non-empty all-`Continue` batches. The key is (slot, prev_slot, size, max_attn, mla_profile). NCCL paths use one multi-device graph with event fork/join. Peer-collective paths use per-rank graphs launched from scoped host threads (bs1 wraps them as parallel child graphs). The LRU evicts only after syncing every context. **Drop-order constraint:** graphs must be destroyed before NCCL communicators (field order in `CudaPipeStage`).
- Streams per GPU (`context.rs`): 4 work streams (`WorkStreamSet`), `param_stream`, `output_stream`, `hs_stream`, plus 9 named events.

### 3.11 Concurrency model [V]

- tokio multi-thread runtime (8 workers) for HTTP.
- One dedicated OS **model thread** runs `Batcher::forward` in an infinite loop (`lib.rs::bootstrap_with_args`).
- Admission channel: `tokio::mpsc::channel(256)`, bounded. Handlers `poll_reserve` (backpressure). Per-request token channel: `unbounded_channel<u32>`.
- Model loading: scoped threads per stage and per TP rank (`CudaContextSet::try_par_map`) and an NVRTC compile thread.
- The executor is `!Send`-ish; `CudaContext` uses `unsafe impl Send/Sync`. `KVPageManager` uses `Rc<RefCell<…>>` and is single-threaded.
- Disagg: a separate control channel (256), a Mooncake worker thread, and tokio tasks for decode orchestration.

### 3.12 Serving interface [V]

`InfireService` (`service.rs`) is a hand-written hyper `Service` future state machine:

- **Any method, any path.** The format is chosen by path suffix: `/v1/chat/completions` → OpenAI chat SSE chunks, `/v1/completions` → OpenAI text SSE chunks. Otherwise `Accept: text/event-stream` → "Cloudflare" legacy SSE, else raw.
- **Non-streaming responses always return** `{"response","usage","tool_calls"}` JSON, **even on the OpenAI paths** [V]. Streaming happens only when `"stream": true`; otherwise tokens are accumulated.
- Request body (`schema.rs::Prompt`): `prompt`+`raw`+`tools` | `messages`+`tools` (untagged), `stream`, `max_tokens=256`, `ignore_eos`, `temperature=0.6`, `top_p`, `top_k`, `seed`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`, plus disagg fields.
- Errors: 400 `text/plain` for empty prompt / `max_tokens == 0`. 400 with `PromptResponse{usage}` JSON when the context window is exceeded (`prompt_len >= max_context_window`). 500 "Internal server error" on tokenizer/template processing errors. Any other error becomes **400 "Bad request"**.
- SSE frames: `data: {json}\n\n` with a random padding field `"p"` (0–49 chars) against length side channels (`sse.rs`). OpenAI streams always emit at least one choice chunk, then a usage chunk, then `data: [DONE]`.
- Request id header `cf-ai-req-id` is used for logging.

### 3.13 Error handling, logging, observability [V]

- Errors: `thiserror` enums (`InfireError`, `CudaJitError`, bundle `Error`) and `anyhow`/`foundations::BootstrapResult` at the server level. **Many invariants are `assert!`/`panic!`/`unwrap`**, including insufficient memory, invalid env values and unsupported model/dtype.
- Logging: `println!`/`eprintln!` only. No log levels, no structured logs.
- Observability: NVTX ranges per layer and stage (`nvtx_range`), plus optional `INFIRE_DECODE_DIAGNOSTICS` counters printed periodically. **No metrics endpoint, tracing or health endpoint.**

### 3.14 Testing and benchmarking [V]

- Unit tests with `#[test]`. The largest suites are `batcher.rs` (45 tests, CPU-only with `MockExecutor`; 24 standalone + 21 compiled only with `disagg-pd`), `kernels/mla.rs` (26), `peer_allreduce.rs` (14), `kimi_moe.rs` (13), `fa3_*` (22), `schema.rs` (7), `disaggregated/*` (14+), `graph_handler.rs` LRU (4), `cuda.rs` batch-profile tests (8), `arch.rs` (3), plus model-bundle tests on mock bundles.
- GPU tests require local models via `INFIRE_LLAMA_3_TEST_PATH`/`INFIRE_KIMI_TEST_PATH` and **must run with `--test-threads 1`**.
- E2E (`infire-server/src/main.rs` tests): golden exact-text prompts at temperature 0, a penalty test (`"leopard"*10`), and a needle-in-haystack test (`"314"` and `"Ivan"` hidden in *The Wizard of Oz*). That last test is the **mandatory gate** for kernel changes according to `AGENTS.md`.
- Benchmarks: `dispatch_bench.rs` (test-only Kimi decode dispatch experiment), `infire-py/examples/benchmark.py` (TTFT/TPS), and env-gated in-test stress benches. **No CI configuration exists in the repo.**

### 3.15 Build and deployment [V]

`cargo build -p infire-server [--features disagg-pd]`, and maturin for Python. The release profile keeps debug info (`[profile.release] debug = true`). The Docker image builds Mooncake from a pinned `mooncake-rs` revision, installs pinned CUDA 13.0 runtime packages and copies the CUDA/CCCL headers that NVRTC needs at runtime.

---

## 4. Current Architecture and Execution Flows

### 4.1 Component view [V]

```mermaid
flowchart LR
  subgraph Clients
    HTTP[HTTP client]
    PY[Python user]
  end
  subgraph infire-server
    SVC[InfireService<br/>service.rs]
    SCH[schema.rs<br/>Prompt / ChatTemplate]
    SSE[sse.rs]
    BAT[Batcher<br/>batcher.rs]
    DIS[disaggregated/*<br/>Mooncake, router]
  end
  subgraph infire-py
    PYB[LLM / GenerationStream]
  end
  subgraph infire
    API[ModelExecutor trait<br/>lib.rs]
    KVM[KVPageManager<br/>cache.rs]
    EXE[CudaExecutor<br/>cuda.rs]
    PIPE[CudaPipeline / CudaPipeStage]
    TR[Transforms<br/>layers]
    KL[KernelLaunchers + inference.cu]
    CT[CudaComputeTensors arena]
  end
  subgraph infire-model-bundle
    MB[ModelBundle<br/>config, safetensors, tokenizer]
  end
  subgraph cuda-jit
    CJ[Device/Stream/Event/Mem/NVRTC/<br/>Graph/cuBLASLt/NCCL]
  end
  HTTP --> SVC --> SCH
  SVC -- bounded mpsc(256) --> BAT
  BAT -- unbounded token chan --> SVC
  SVC --> SSE
  PY --> PYB --> API
  BAT --> API
  API -.impl.-> EXE
  EXE --> KVM
  EXE --> PIPE --> TR --> KL --> CJ
  TR --> CT --> CJ
  EXE --> MB
  BAT --> DIS
```

### 4.2 End-to-end request trace (standalone, streaming) [V]

```mermaid
sequenceDiagram
  participant C as Client
  participant S as InfireService (tokio)
  participant B as Batcher (model thread)
  participant E as CudaExecutor
  participant G as GPU
  C->>S: POST /v1/chat/completions {"messages":..,"stream":true}
  S->>S: buffer body; detect_response_format(path, Accept)
  S->>S: Prompt::tokenize(chat_template.apply → raw_tokenizer.encode_fast)
  S->>B: poll_reserve + send InfireTask{prompt ids, sampling, UnboundedSender<u32>}
  S-->>C: 200 text/event-stream (InfireStreamingBody)
  loop every Batcher::forward
    B->>B: retire previous result (generation match), push tokens
    B->>B: build batch: Continue rows (decode) + Token rows (prefill chunks)
    B->>E: set_continuation_state; do_forward(batch, out_toks)
    E->>G: HtoD params (param_stream); merge_params; embeddings; layers; output; sample
    E->>G: DtoH tokens (output_stream) for submission delayed by pipeline_depth
    E-->>B: sampled extent of the retiring submission
    B-->>S: token via UnboundedSender
    S->>S: StepDecoder.decode_step → SSE chunk {"choices":[{"delta":{"content":..}}],"p":pad}
    S-->>C: data: {...}
  end
  B->>B: EOS / tokens_left==0 → drop sender
  S-->>C: usage chunk, data: [DONE]
```

### 4.3 Executor step (PP = 1) [V]

```mermaid
flowchart TD
  F[CudaExecutor::forward] --> R{queue_state == Pp1PreRetired?}
  R -- yes --> SB1[submit_batch new] --> DF1[do_forward false] --> RET0[return 0]
  R -- no --> CH[copy_hidden_state_to_next_device]
  CH --> WR[wait_results: output stage forward on oldest batch<br/>norm, lm_head, sample, DtoH tokens]
  WR --> SB[submit_batch: stage params in pinned memory,<br/>group prefill, compute BatchInfo, HtoD on param_stream]
  SB --> DF[do_forward: for each stage: merge_params → layers<br/>graph replay if all-Continue and eligible]
  DF --> CR[collect_retired_result: sync output_stream, copy tokens]
  CR --> PUB[publish_retired_result → caller dst]
```

### 4.4 Model load flow [V]

```mermaid
flowchart TD
  O[ModelBundle::open<br/>parallel safetensors mmap] --> N[new_cuda_executor<br/>dispatch on model_type × dtype]
  N --> CX[CudaContext per GPU<br/>CudaContextSet: peer enable, ncclCommInitAll]
  CX --> MEM[memory solve: free mem, model size,<br/>arena estimate, comm reserve → cache_page_cnt]
  MEM --> PL[build layer loaders per PP stage<br/>rchunks: first stage gets fewer layers]
  PL --> KC[collect required kernels]
  PL --> AR[allocate CudaComputeTensors per GPU]
  KC --> TH1[thread: NVRTC compile inference.cu]
  AR --> TH2[threads per stage: load weights to GPU, build Transforms]
  TH1 --> J[join; load module per device; set max smem]
  TH2 --> J
  J --> PEER[eager peer-collective state build<br/>outside graph capture]
  PEER --> RDY[executor ready; Batcher created; HTTP starts]
```

### 4.5 Disaggregated prefill/decode [V]

The flow is documented in `infire/docs/disagg-pd.md`. The router sends the same request to prefill and decode. Decode reserves pages and PUTs a destination descriptor to the prefill bootstrap listener. Prefill computes the KV cache and `y0`, then Mooncake RDMA-writes FP8 KV pages into decode GPU memory. A receipt (`first_token`, `finished`) is returned. Decode installs the page map, skips the RNG draws consumed by prefill, and continues. Constraints: Kimi only, FP8 KV, prefill TP4/PP2, decode TP8/PP1, 300 s timeouts, and an abort if a transfer cannot be drained.

---

## 5. Existing Module Inventory

| # | Module (original) | Key files / symbols | Responsibilities | Interfaces | Dependencies | Ownership / lifetime | Concurrency | Hot path? | Limitations / debt | Must preserve |
|---|---|---|---|---|---|---|---|---|---|---|
| O1 | CUDA bindings | `cuda-jit/src/*`: `Device`, `Stream`, `Event`, `DevBox`, `MappedBox`, `MulticastArena`, `CudaPageLockedBox`, `ProgBuilder`, `Module`, `Function`, `KernelCall`/`gpu!`, `CapturedGraph`/`ExecutableGraph`, `TensorMap`, `CublasLt`, `NcclComm` | RAII over the driver API, NVRTC, cuBLASLt, NCCL; stream-ordered alloc/free; VMM mapping with peer access | Rust structs; `unsafe` launch | `cudarc`, `nvtx`, `allocator-api2` | `DevBox` frees with `cuMemFreeAsync` on its stream; `Device` retains the primary context | Not thread-safe; caller sets the current context | Launch path, memcpy | `unwrap()` in `Drop`; typos (`CubalsLtAlgo`, `hueristic`); hard-coded `/usr/local/cuda` include paths | NVRTC flags; launch semantics (clusters, smem); graph semantics |
| O2 | Engine API | `infire/src/lib.rs`: `ModelExecutor`, `BatchInstruction`, `ContinuationState`, `InfireError`, `KVCacheArena` | Executor contract between scheduler and backend | Trait object `Box<dyn ModelExecutor>` | O3, O1 | Executor owns the page manager; slots and pages hand out RAII guards | Single-threaded | Per step | Complex delayed-retirement contract; side channels; typo `availabe_pages` | Delayed result semantics; extent semantics; EOS |
| O3 | KV page manager | `infire/src/cache.rs`: `KVPageManager`, `KVCacheSlot`, `KVCachePage` | Slot/page bitmaps; aligned page allocation; disagg capacity reservation | Methods + RAII guards | `fixedbitset` | `Rc<RefCell<FixedBitSet>>` shared with guards | Single-threaded | Per page | Linear scans | First-fit semantics; alignment rule |
| O4 | Architectures | `infire/src/arch.rs`: `LLama3`, `LLama4`, `KimiK2`, `KVCacheConfig` | Per-arch KV geometry and page math | Static trait functions | O5 | Stateless | — | Startup | Reads env (`kimi_fp8_cache_enabled`) | All formulas (tests in `arch.rs`) |
| O5 | Model bundle | `infire-model-bundle/src/*` | Config parse, safetensors mmap, tokenizer load, chat template discovery | `ModelBundle`, `Tensor`, `ModelConfig`, `DType` | `safetensors`, `memmap2`, `tokenizers`, `serde_json`, `cuda-jit` (for `TensorMap` dtype) | Tensors borrow the mmap through `Arc`; background unmap | Parallel shard open | Load time | Model-bundle depends on cuda-jit (layering inversion) | Parsing rules, precedence, errors |
| O6 | RoPE | `infire/src/rope.rs` | Inverse frequencies with Llama 3 and YaRN scaling; YaRN concentration | Free functions | O5 | — | — | Startup | — | Bit-level float results |
| O7 | CUDA context & tensors | `cuda/context.rs` (`CudaContext`, `CudaContextSet`), `work_stream_set.rs`, `tensor.rs` (`TensorView`, `Shape`, `try_view_stride`), `compute_tensors.rs` (`CudaComputeTensors`) | Per-GPU streams/events; TP sets with NCCL and peer state; typed views; per-device arena | Structs | O1 | `TensorView` holds `Arc<DevData>` (shared ownership); arena dedup by name | `unsafe impl Send/Sync`; scoped threads | Every kernel launch | Shared `Rc<Event>` pitfall in `split()`; `OnceCell` lazy peer state | Arena packing order (no aliasing between forward and output tensors); allocation kinds |
| O8 | Kernels | `cuda/kernels/*.rs` (50 launchers), `inference.cu`, `*.cuh`, `KernelCompiler`, `CudaKernels::{matmul, matmul_add, matmul_batched}` | NVRTC compile; template-name lowering; launch configs; GEMV vs cuBLASLt dispatch; cuBLASLt heuristic cache | Launcher structs with `unsafe fn launch` | O1, O7 | Module per device | Global `Mutex` heuristic cache | **Yes** | Env reads inside launchers; global peer-disable atomic | Exact kernel names, grids, smem, cluster sizes, arguments |
| O9 | Transforms / layers | `cuda/transforms/*.rs`, `cuda/loader.rs`, `loader/*.rs` | Layer composition per model; two-phase plan/load; weight loading and TP sharding; output and sampling | `TransformLoaderInfo`, `TransformLoader`, `Transform`, `LayerLoader`, `CudaLoader` | O7, O8, O5 | Transforms own weights (`TensorView`s) | Per-rank loops on one thread | **Yes** | Very large files (`kimi_moe.rs` 3.2k, `kimi_mla_attention.rs` 2.6k lines); many runtime mode flags | Layer math order, stream/event choreography, TP sharding layouts |
| O10 | Executor / pipeline | `infire/src/cuda.rs` (`CudaExecutor`, `CudaPipeline`, `CudaPipeStage`, `BatchInfo`, `SampleSlotMap`, `GraphHandler`), `graph_handler.rs` | Submission staging, PP microbatching, graph capture/replay, result retirement, cache sizing | `ModelExecutor` impl; `new_cuda_executor` | O2–O9 | Executor owns the pipeline, page manager and pinned buffers | Per-rank host threads for graph launch | **Yes** (host overhead) | 2.8k-line file; panics on OOM; per-step thread spawns; `HashSet` allocations per step | Delayed-retirement FIFO; graph eligibility; event ordering |
| O11 | Scheduler | `infire-server/src/batcher.rs` | Continuous batching, paging, eviction/replay, admission, retirement, diagnostics | `Batcher::{new, forward}` | O2, tokio channels, `rand_chacha` | Owns the executor (declared last for drop order) | Model thread | Per step | 3.8k lines; `penalty_tokens` cloned per step (O(n²)) | Exact batch construction order, page headroom, RNG draws |
| O12 | Serving | `infire-server/src/{service,schema,sse,lib,main}.rs` | HTTP, format negotiation, tokenization, SSE, bootstrap, CLI | hyper `Service`; `InfireServer` trait | hyper, tokio, minijinja, tokenizers, clap, foundations | `Arc` tokenizer/template shared across connections | tokio tasks | Per token (SSE) | Manual future state machine; no shutdown; no health/metrics | HTTP behaviour (Section 6.2) |
| O13 | Disagg PD | `infire-server/src/disaggregated/*`, `bin/infire-server-router.rs` | Protocol, layouts, Mooncake transfers, router | JSON control API | mooncake-rs, sha2, hyper client | `DisaggState` in `Batcher` | Mooncake worker thread; tokio tasks | Transfer path | Kimi/H200-locked | Protocol schemas, timeouts, abort semantics |
| O14 | Python bindings | `infire-py/src/*` | `LLM.load/generate/chat`, polling stream | PyO3 classes | O2, O5, O12 (schema) | `LLM` owns the executor (`unsendable`) | GIL released during `do_forward` | Per poll | **One active stream at a time**; no batching; prefill drains PP | Python API surface (`docs/PYTHON_API.md`) |
| O15 | Tools | `tools/tensor-layout` | Print tensor layout | CLI | O5 | — | — | — | — | Output format |

---

## 6. Functional Requirements and Compatibility Constraints

### 6.1 Model and runtime compatibility

The proposed Qwen matrix covers text generation only (NG4). Pin revisions, tokenizers, templates, precision and supported TP/PP pairs in M03-T06. The [Qwen release history](https://github.com/AlibabaCloud-Official/Qwen3.6#news) and the model cards define the checkpoint inputs.

| Priority | Initial checkpoints [P] | Operator coverage |
|---|---|---|
| M11 first | [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) and [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | Both 2026 MoEs combine Gated DeltaNet and gated full attention with routed and shared experts. Test each revision independently. |
| M12 scale-out | [Qwen3.5-122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B) | Sharded attention, expert projections, state ownership across ranks and stages |
| M13 family coverage | Qwen3 MoE (30B-A3B, 235B-A22B) and dense (4B, 8B, 14B, 32B) | Full attention with QK normalisation, routed or dense FFNs, checkpoint-specific embeddings and templates |

FR-M1–M8 describe the shared Infire contracts. Compare shared deterministic operations directly and document intentional differences in sampling and configuration (ADR-008 and ADR-018). Use the pinned Qwen configurations and Section 20.3 for additional operators and state.

| ID | Requirement |
|---|---|
| FR-M1 | Load HF model directories exactly as `ModelBundle::open` does, including config variants, chat-template precedence, warnings, and errors for a missing `config.json`, `tokenizer.json` or `*.safetensors`. |
| FR-M2 | Support the Qwen text matrix above, `llama`, `mistral` (Llama 3 path), `llama4_text` and finally `kimi_k2`. Validate BF16 model dtype and reject unsupported configurations clearly. |
| FR-M3 | Map checkpoint names, shapes, tied embeddings and expert shards through the shared loader. Preserve reference repacking for supported models, including Kimi INT4 → Marlin in M19. |
| FR-M4 | Identical KV geometry, page math, alignment and cache sizing formula (Section 3.8), including the 95 % rule, the 4 GiB per-GPU reserve and the u16 page cap. For hybrid Qwen layers budget convolution and recurrent state separately from paged KV. |
| FR-M5 | Match reference NVRTC flags, kernel names and launch configurations on SM90a. Keep host stream/event ordering and operator contracts consistent across architectures (Section 18). |
| FR-M6 | TP (single process, NCCL + peer collectives with the same enablement rules: peer collectives only for Kimi and PP == 1) and PP (same layer partition: `rchunks`, so the first stage gets fewer layers). |
| FR-M7 | CUDA graph policy: default on, eligibility = non-empty all-`Continue`, same key, LRU(256), sync before eviction, per-rank capture when peer collectives are active and batch ≤ 256. |
| FR-M8 | Parse `OPENINFER_*` options once during startup through `base::Env`. The config layer defines names, defaults, bounds and role-specific validation. Report malformed values as `InvalidArgument` with the variable name. Section 3.4 inventories Rust inputs. |

### 6.2 Serving API compatibility [V → requirement]

| ID | Requirement |
|---|---|
| FR-S1 | Accept any method/path. Choose the response format by path suffix and `Accept` header exactly as `detect_response_format` does. |
| FR-S2 | The request JSON schema is `Prompt`, with untagged `PromptKind` (string `prompt` vs `messages`), defaults `max_tokens=256`, `temperature=0.6`, `top_k=u32::MAX`, `top_p=1.0`, and `seed`/penalties optional. |
| FR-S3 | Tokenisation rules (`Prompt::tokenize`): raw prompt → encode without template; chat → template + encode; non-raw prompt without tools → `bos + prompt`; non-raw with tools → single user message through the template; empty result → 400; `max_tokens==0` → 400; `len >= max_context_window` → 400 with a usage body. |
| FR-S4 | Chat template inputs: `bos_token`, `add_generation_prompt=true`, `messages`, `date_string` (`%-d %B %C%y`, local time), `custom_tools` (Llama wraps each tool as `{"type":"function","function":tool}`). Map `.get` method callback semantics. |
| FR-S5 | Tool-call extraction: Llama → a single JSON object; Llama 4 → a JSON array; Mistral/Kimi → none. |
| FR-S6 | Non-streaming response `{"response","usage":{prompt_tokens,completion_tokens,total_tokens},"tool_calls"}` + `\n`, `application/json`, on **all** paths. |
| FR-S7 | SSE event shapes, random `"p"` padding, OpenAI empty-choice rule, usage chunk, `[DONE]`. Content types `text/event-stream` / `text/plain` / `application/json`. |
| FR-S8 | Status codes as in Section 3.12, including the catch-all 400 "Bad request". |
| FR-S9 | Backpressure: the admission queue has capacity 256 and handlers wait for capacity (no rejection). |
| FR-S10 | Cancellation: a closed client connection drops the receiver, and the scheduler removes the task at its next visit. |
| FR-S11 | M19 only — Kimi profile locks (`valid_kimi_profile`, `validate_kimi_h200_profile`, `kimi_execution_policy`). |

### 6.3 Scheduling semantics [V → requirement]

| ID | Requirement |
|---|---|
| FR-B1 | Batch construction order and contents are identical to `Batcher::forward` for the same inputs (decode first, then prefill fill, descending positions, page reservations at 64-token boundaries, `PREFILL_PAGE_HEADROOM=16`, whole-page prefill chunks, recompute eviction). |
| FR-B2 | `tokens_left = min(max_ctx - prompt_len, max_tokens)`. EOS from `config.eos_token_id` unless `ignore_eos`. |
| FR-B3 | Give each request an independent sampling stream. Resolve the seed once from the request or OS entropy. Define the draw position by logical generation step, independent of batch order, prefill chunking and replay. Greedy selection uses argmax. |
| FR-B4 | Delayed retirement and generation matching, PP1 pre-retirement, explicit continuation states for PP > 1, and fail-closed extent validation. |
| FR-B5 | Optional KV admission (`OPENINFER_KV_ADMISSION=1`) and diagnostics (`OPENINFER_DECODE_DIAGNOSTICS=1`). |

### 6.4 Python API compatibility [V → requirement]

FR-P1: `infire.LLM.load(model_path, max_model_len=None, pipeline_parallel_size=None)`, `LLM.generate(prompt, sampling_params=None) -> GenerationStream`, `LLM.chat(prompt, sampling_params=None) -> ChatResponse`, `GenerationStream.{poll, is_done, usage, close, stream_id, __enter__, __exit__}`, and `SamplingParams` fields and defaults as in `infire-py/src/types.rs`. Constants `MAX_TASKS=512`, `MAX_BATCH_SIZE=1536`. Raw text without a chat template.

### 6.5 Required Prefill-Decode disaggregation

| ID | Requirement |
|---|---|
| FR-D1 | Preserve Infire’s router and role boundaries (Section 4.5). Pair requests by ID and seed. Decode reserves capacity and sends `PUT /prefills/{id}/destination`. Verify `prompt_token_digest` over little-endian u32 IDs and validate the destination before transfer. |
| FR-D2 | Prefill computes the prompt once, then transfers its state directly to decode and returns `first_token` and `finished`. Decode checks write visibility, installs the state, resumes at the next logical sampling position (FR-B3) and owns the response stream. Emit the first token once, with no extra forward if finished. |
| FR-D3 | Validate each model’s layout and rank mapping. Hybrid Qwen requires attention KV pages plus per-sequence convolution and recurrent state. Reject missing or incompatible regions. Use Infire’s FP8 layout as the reference for Kimi in M19. |
| FR-D4 | Retain the reference 300 s deadlines, cancellation and drain rules. Never recycle a slot or free registered storage while writes can still arrive. Abort if a transfer cannot be drained safely. |
| FR-D5 | Exercise the protocol in host CI, the GPU path over test TCP and the production Qwen matrix over Mooncake RDMA. Standalone is a supported runtime mode and the comparison baseline. Both modes are required for release. |

### 6.6 Intentional compatibility changes (proposed, need approval) [P]

| ID | Change | Justification | Default |
|---|---|---|---|
| CC-1 | Startup failures (insufficient memory, invalid env value, unsupported model) return error statuses and a non-zero exit instead of a panic/abort. | Same observable outcome (the process fails), with clearer messages. | On |
| CC-2 | Graceful shutdown on SIGTERM/SIGINT: stop accepting, drain in-flight requests up to a timeout, then destroy resources in the safe order. | The reference loops forever and has no shutdown path. | On |
| CC-3 | Optional `GET /health` (and later `/metrics`) on a dedicated path. | No health endpoint exists today. This changes the response for that one path, so it is **off by default** until approved ([Q] Q-09). | Off |
| CC-4 | Structured, levelled logs instead of `println!`. Startup lines keep the same text. | Operability. | On |
| CC-5 | Internal API renames (`availabe_pages` → `available_pages`, etc.). | Internal only. | On |

---

## 7. Identified Technical Debt and Limitations

| ID | Debt / limitation | Evidence [V] | Impact | Rewrite response [P] |
|---|---|---|---|---|
| TD-01 | Global mutable runtime state from env vars and atomics read deep inside launchers and transforms | `cpu_output_enabled()` (`OnceLock`), `GRAPH_CAPTURE_DISABLED`, `peer_allreduce::PEER_DISABLED`, `distributed_sample_top_k` reads `INFIRE_SAMPLE_TOPK`, `kimi_fp8_cache_enabled()` | Hidden coupling; hard to test; order-dependent behaviour | Parse once into an immutable `RuntimeOptions` passed by `const&` |
| TD-02 | Panics for recoverable/operational errors | `panic!("Insufficient memory…")`, `unimplemented!` model types, `parse_kimi_fp8_cache` panics, `unwrap()` in `Drop` | Crashes with poor diagnostics | `absl::Status` everywhere; `CHECK` only for true invariants |
| TD-03 | Complex executor contract (delayed retirement + side channels + PP1-only hook) | `ModelExecutor` docs in `lib.rs` | Easy to misuse; caller and executor are tightly coupled | Keep the semantics (parity) but document them as a state machine, and add contract tests shared by the mock and real executors |
| TD-04 | Very large files mixing concerns | `batcher.rs` 3.8k, `kimi_moe.rs` 3.2k, `cuda.rs` 2.8k, `kimi_mla_attention.rs` 2.6k lines | Low maintainability | Split by responsibility (Section 10) |
| TD-05 | `unsafe impl Send/Sync` and raw-pointer jobs for per-rank graph launch | `context.rs`, `PerRankGraphLaunch` | Soundness relies on convention | Explicit per-rank launcher threads owning their rank resources |
| TD-06 | Per-step scoped thread spawning for per-rank graph launches | `CudaPipeStage::forward` | Thread creation on the decode hot path [I] | Persistent per-rank launch workers with a barrier; benchmark both |
| TD-07 | Per-step heap allocations on the host hot path | `HashSet` in `submit_batch`, `Vec` for prefill groups and penalty histories, `penalty_tokens.clone()` per decode step in the batcher (O(n²) over a generation) | Host overhead at large batch / long outputs [I] | Reusable scratch buffers; pass penalty history by reference/span; measure |
| TD-08 | Layering inversion: model bundle depends on `cuda-jit` | `infire-model-bundle/Cargo.toml` | Host tools pull in the CUDA bindings | `model` module has no CUDA dependency |
| TD-09 | `WorkStreamSet::split()` shares one sync event between children | `AGENTS.md` pitfall | Subtle synchronisation bugs | Separate events per child set; keep the reference behaviour where kernels rely on it |
| TD-10 | NVRTC compile on every startup, no cache | `KernelCompiler::compile` | Slow cold start [I] | Optional on-disk cubin cache keyed by (source hash, kernel set, flags, driver, arch) |
| TD-11 | Logging via stdout/stderr; no metrics, tracing or health endpoint | Section 3.13 | Operability | absl logging; optional metrics later |
| TD-12 | No graceful shutdown; the model thread loops forever | `bootstrap_with_args` | Unclean exits; stale GPU memory (`AGENTS.md` warns about >100 GB leaks) | CC-2 |
| TD-13 | Python binding supports one active stream and no batching | `ACTIVE_STREAM`, `inference.rs` | Poor Python throughput | Keep the API; optionally back it with the scheduler later (post-parity) |
| TD-14 | Kimi/H200-specific policy hard-coded in server bootstrap | `valid_kimi_profile`, `validate_kimi_h200_profile` | Inflexible | Keep as validated "profiles" in config, same defaults |
| TD-15 | Golden-text tests are numerically fragile | `AGENTS.md` notes this | Flaky gates | Compare teacher-forced logits, top-1 decisions and needle tests (Section 20.3) |
| TD-16 | No CI, no formatter/linter configs committed | repo inspection | Regressions | M01-T04 |
| TD-17 | Hard-coded CUDA include paths for NVRTC | `compile_program` | Deployment fragility | Configurable include dirs (default unchanged) |
| TD-18 | Typos in public/internal API names | `availabe_pages`, `pages_avalable`, `hueristic`, `CubalsLtAlgo`, `page_aligment` | Readability | CC-5 |
| TD-19 | Eviction is recompute-only (no host swap) | `swap_one_task` | Latency spikes under memory pressure | Preserve for parity; post-parity candidate |

---

## 8. Proposed C++23 Architecture

### 8.1 Design principles [P]

**Infire is the design baseline (ADR-017).** Keep its two-phase loader, single model thread, continuous batcher, delayed retirement, paged cache, CUDA pipeline and PD ownership rules. Extend `LayerPlan` and the operator registry for Qwen. Expose extra state as typed regions to the shared planner and transfer code. Document and test any required change to shared behaviour against the corresponding Rust contract.

1. **Organise CUDA code by operator.** Share implementations across GPUs where possible. Keep specialised code beside the operator and hardware primitives in `arch/`. Preserve SM90a launch parameters and verify parity against the frozen reference (Sections 18 and 20).
2. **CUDA everywhere, host-only by omission.** The CUDA platform layer builds in every preset: `OPENINFER_ENABLE_CUDA` was removed with M08 (owner decision — CUDA is the default implementation, not an opt-in), and `find_package(CUDAToolkit 13.0)` is unconditional. Everything without GPU work still runs on CPU-only machines: the cuda test suite skips through a device probe, and CI installs the toolkit (no GPU, no driver — the stub `libcuda` satisfies the link). The engine boundary stays CUDA-free (see the next point).
3. **A thin engine boundary.** `engine::ModelExecutor` is a CUDA-free abstract interface. The scheduler, serving layer and Python bindings depend only on it. `runtime::CudaExecutor` implements it.
4. **Explicit ownership and lifetimes.** One owner per resource. Views (`TensorView`, `std::span`) never own. Member declaration order encodes the reference's drop-order constraints, which are documented next to the members.
5. **No hidden globals.** `RuntimeOptions` is parsed once from CLI and env and passed down. Process-wide singletons are limited to logging and the CUDA driver initialisation.
6. **Errors are values.** `absl::Status` / `absl::StatusOr<T>` (Section 17). Project code throws no exceptions; exceptions from third-party code are caught at adapter boundaries.
7. **Composition over inheritance.** Inheritance is used only where heterogeneous runtime composition needs it: `Transform` layers and the `ModelExecutor` interface.
8. **Same threading model as the reference.** One model thread, coroutine-based HTTP I/O threads, bounded admission (Section 16).

### 8.2 Layered view [P]

```mermaid
flowchart TB
  subgraph Apps
    SRV[apps/openinfer_server]
    RTR[apps/openinfer_server_router]
    TL[apps/tensor_layout]
    PYM[python/_infire<br/>optional]
  end
  subgraph Host-only
    SERV[serving<br/>HTTP, SSE, schema, bootstrap]
    SCHED[scheduler<br/>Batcher]
    CHAT[chat<br/>ChatTemplate, prompt tokenize]
    TOK[tokenizer<br/>BPE, stream decode]
    ENG[engine<br/>ModelExecutor API, KV pages,<br/>KV geometry, memory planner, RoPE]
    MODEL[model<br/>safetensors, ModelBundle]
    CFG[config<br/>ModelConfig, RuntimeOptions]
    BASE[base<br/>status, log, bitset, bf16,<br/>Env, queues, mmap]
  end
  subgraph GPU
    RT[runtime<br/>TensorView, arena, contexts,<br/>layers, pipeline, graphs, CudaExecutor]
    KER[kernels<br/>operators, NVRTC, launchers,<br/>matmul dispatch, collectives]
    CUDA[cuda<br/>driver/NVRTC/cuBLASLt/NCCL RAII]
  end
  DIS[disagg<br/>host protocol and router]
  MC[disagg<br/>Mooncake GPU transport]
  SRV --> DIS
  SRV --> MC
  SRV --> SERV
  SRV --> RT
  RTR --> DIS
  TL --> MODEL
  PYM --> RT
  PYM --> TOK
  SERV --> SCHED --> ENG
  SERV --> CHAT --> TOK
  SERV --> CFG
  DIS --> SCHED
  DIS --> SERV
  MC --> DIS
  MC --> RT
  RT --> ENG
  RT --> KER --> CUDA
  RT --> MODEL
  ENG --> CFG
  MODEL --> CFG
  CHAT --> CFG
  CFG --> BASE
  TOK --> BASE
  CUDA --> BASE
  ENG --> BASE
  MODEL --> BASE
```

### 8.3 Key architectural decisions (summary; details in the sections listed) [P]

| ADR | Decision | Section |
|---|---|---|
| ADR-001 | Operator-first CUDA layout with shared implementations, local specialisations and thin NVRTC entry points. Preserve Hopper algorithms and launch behaviour. | 9, 18.2 |
| ADR-002 | Error model: `absl::Status`/`StatusOr`. No exceptions in project code. | 17 |
| ADR-003 | Host-only modules must build with CUDA disabled. | 14 |
| ADR-004 | Engine boundary = abstract `ModelExecutor` with the reference semantics. | 10.6 |
| ADR-005 | Serving on yalantinglibs `coro_http` (C++20 coroutines). The model thread stays synchronous. | 12, 16 |
| ADR-006 | Use the unmodified Hugging Face `tokenizers` crate through OpenInfer’s private C ABI. Keep the streaming decoder in C++. | 12 |
| ADR-007 | Chat templates via `minja` + nlohmann/json, with differential tests against minijinja. | 12 |
| ADR-008 | Keep the sampling contract independent of the RNG algorithm. Retain the existing ChaCha20 implementation for comparison tests. | 6.3, 10.10, 20.3 |
| ADR-009 | No C++20 modules; classic headers. | 14.6 |
| ADR-010 | BF16 model execution with explicit per-operator accumulation and state dtypes. | 10.9 |
| ADR-011 | Git submodules under `third_party/`, pinned. CUDA/NCCL/Mooncake are system exceptions. | 13 |
| ADR-012 | The C++ project lives at the repository root. `infire/` stays as the untouched reference (Q-10 answered 2026-12-19). | 9 |
| ADR-013 | One synchronous model thread, coroutine HTTP I/O. | 16 |
| ADR-014 | SM80 (SM 8.0/8.6/8.9) for experimental functional tests. SM90a remains the production target. | 18.3 |
| ADR-015 | PD is required. Use fake transport in host tests, Mooncake TCP for GPU development and RDMA for production. | 10.12, 18.4 |
| ADR-016 | Match Infire’s shared, read-only file mappings by default. | 15.4 |
| ADR-017 | Keep the Infire system architecture and specialise model operators through the existing layer and launcher boundaries. | 8.1, 18.2 |
| ADR-018 | Use a generic `base::Env` with typed getters. Define product-specific options in `config`. | 6.1, 10.1–10.2 |

---

## 9. Proposed Directory Structure

```text
OpenInfer/                          # repository root (C++ project root) [P]
├── infire/                         # Rust reference (submodule, fork branch `openinfer`; no local edits)
├── reference/                      # Rust harness crates that depend on ../infire/* by path (M00-T02)
│   └── harness/                    #   golden-fixture generators, fake-executor HTTP server
├── CMakeLists.txt
├── CMakePresets.json
├── cmake/                          # OpeninferOptions.cmake, OpeninferWarnings.cmake, Sanitizers.cmake,
│                                   # EmbedFiles.cmake (CUDA source embedding), ThirdParty.cmake
├── .clang-format  .clang-tidy  .gitmodules  .github/workflows/ (or CI equivalent)
├── third_party/                    # git submodules only (Section 13) + VERSIONS.md + LICENSES/
├── src/openinfer/
│   ├── base/        status_macros.h, logging.{h,cc}, dynamic_bitset.{h,cc}, bfloat16.h,
│   │                chacha_rng.{h,cc}, rust_rand.{h,cc}, bounded_queue.h, token_stream.h,
│   │                mmap_file.{h,cc}, env.{h,cc}, scope_exit.h
│   ├── config/      model_config.{h,cc}, runtime_options.{h,cc}, scheduler_options.h, sampling_options.h, disagg_options.h
│   ├── model/       dtype.{h,cc}, safetensors.{h,cc}, tensor.{h,cc}, model_bundle.{h,cc}
│   ├── tokenizer/   hf_tokenizer.{h,cc}, stream_decoder.{h,cc},
│   │                ffi/{Cargo.toml,Cargo.lock,src/lib.rs,tokenizer_ffi.h}
│   ├── chat/        chat_template.{h,cc}, prompt.{h,cc} (tokenize rules), tool_calls.{h,cc}
│   ├── engine/      batch_instruction.h, model_executor.h, kv_page_manager.{h,cc},
│   │                kv_geometry.{h,cc}, memory_planner.{h,cc}, rope.{h,cc}, testing/mock_executor.{h,cc}
│   ├── cuda/        driver.{h,cc}, device.{h,cc}, stream.{h,cc}, event.{h,cc}, memory.{h,cc},
│   │                vmm.{h,cc}, multicast.{h,cc}, pinned.{h,cc}, nvrtc.{h,cc}, module.{h,cc},
│   │                launch.{h,cc}, graph.{h,cc}, tensor_map.{h,cc}, cublaslt.{h,cc}, nccl.{h,cc}, nvtx.h
│   ├── kernels/
│   │   ├── device_abi.h             # PromptParams, PrefillInstruction
│   │   ├── contracts/               # operator inputs, layouts, outputs and side effects
│   │   ├── common/                  # types.cuh, math.cuh, reduce.cuh, kv_layout.cuh
│   │   ├── arch/                    # hardware primitives only
│   │   │   ├── sm80/                # mma.cuh, cp_async.cuh as needed
│   │   │   └── sm90a/               # wgmma.cuh, tma.cuh, barrier.cuh, cluster.cuh
│   │   ├── ops/                     # one directory per operator family
│   │   │   ├── batch/               # merge_params.cuh, merge_params_prefill.cuh
│   │   │   ├── embedding/           # gather_embeddings.cuh
│   │   │   ├── normalization/       # rmsnorm.cuh, peer_reduce_rmsnorm.cuh
│   │   │   ├── activation/          # silu.cuh
│   │   │   ├── positional/          # rope.cuh, temperature_tune.cuh
│   │   │   ├── kv_cache/            # scatter.cuh, rope_scatter_{sm80,sm90a}.cuh
│   │   │   ├── attention/
│   │   │   │   ├── attention.cuh    # shared configuration and indexing
│   │   │   │   ├── sm80/            # decode.cuh, prefill.cuh
│   │   │   │   └── sm90a/           # decode.cuh, prefill.cuh, attention_tile.cuh
│   │   │   ├── gemm/                # gemv_bf16.cuh
│   │   │   ├── sampling/            # penalties.cuh, sample_{sm80,sm90a}.cuh, scatter_tokens.cuh
│   │   │   ├── delta_net/           # causal convolution, chunked prefill and recurrent decode
│   │   │   ├── moe/                 # router, shuffle, unshuffle and specialised expert kernels
│   │   │   ├── mla/                 # latent cache, materialisation and specialised attention
│   │   │   └── collective/          # peer collectives and fused reductions
│   │   ├── modules/                 # thin NVRTC .cu entry points (Section 18.2)
│   │   ├── jit/                     # kernel_compiler.{h,cc}, kernel_registry.{h,cc}
│   │   ├── matmul/                  # matmul.{h,cc}, cuBLASLt heuristic cache
│   │   └── launchers/               # host wrappers and per-operator dispatch (.h/.cc)
│   ├── runtime/     tensor_view.{h,cc}, shape.{h,cc}, compute_arena.{h,cc}, cuda_context.{h,cc},
│   │                work_stream_set.{h,cc}, transform.h, layer_plan.h, weight_loader.{h,cc},
│   │                layers/{embeddings,merge_params,rmsnorm,self_attention,peer_reduce_rms,mlp,moe,
│   │                        experts,qwen_layer,delta_net,kimi_mla_attention,kimi_moe,kimi_k2_layer,llama3_layer,llama4_layer,
│   │                        output,sample,cpu_output,peer_ar_rms}.{h,cc},
│   │                architectures/{qwen,llama3,llama4,kimi_k2}.{h,cc}, pipeline.{h,cc}, graph_cache.{h,cc},
│   │                sample_slot_map.{h,cc}, batch_info.{h,cc}, cuda_executor.{h,cc}, executor_factory.{h,cc}
│   ├── scheduler/   batcher.{h,cc}, task.{h,cc}, page_budget.{h,cc}, diagnostics.{h,cc}
│   ├── serving/     schema.{h,cc}, sse.{h,cc}, response_format.{h,cc}, inference_handler.{h,cc},
│   │                http_server.{h,cc}, model_thread.{h,cc}, server_main.{h,cc}, cli.{h,cc}
│   ├── disagg/      protocol.{h,cc}, layout.{h,cc}, test_profile.{h,cc} (ADR-015), mooncake_manager.{h,cc},
│   │                kv_transfer.{h,cc}, decode_orchestrator.{h,cc}, router.{h,cc}
│   └── python/      (OPENINFER_ENABLE_PYTHON) module.cc, llm.{h,cc}, generation_stream.{h,cc}
├── apps/            openinfer_server.cc, openinfer_server_router.cc, tensor_layout.cc
├── tests/
│   ├── unit/<module>/...           # GoogleTest, host-only unless *_gpu_test.cc
│   ├── gpu/                        # shared operator fixtures and CPU oracles, labels gpu / gpu_sm80
│   ├── integration/                # executor+scheduler, HTTP with fake executor
│   ├── e2e/                        # real model, real server (label: model)
│   ├── differential/               # compare against reference fixtures/harness
│   └── data/                       # small fixtures (copied mock bundles, golden JSON)
├── benchmarks/                     # Google Benchmark (host + GPU), load generator
├── python/                         # pyproject.toml (scikit-build-core), tests/, examples/
├── docker/                         # C++ image (later milestone)
└── docs/                           # architecture notes, ADRs (docs/adr/NNN-*.md), runbooks
```

Namespace: `openinfer::<module>` (for example `openinfer::engine::ModelExecutor`). File names are `snake_case.{h,cc}` and include guards follow `OPENINFER_<PATH>_H_`, both per the Google style guide [P]. Naming settled by M01-T01 (Q-10 answered 2026-12-19, revised from `infire` to `openinfer` on review the same day): repository OpenInfer, `project(openinfer)`, namespace `openinfer::*`.

Documentation comments [P, settled 2026-12-19 in the M02-T01 review, revised twice the same day]: public declarations carry `///` Doxygen blocks — `\brief` first, then detail paragraphs, then one `\param` per parameter and `\return` on every non-void function — plus per-enumerator `///` notes. This is the C++ counterpart of the reference's Rust `///` doc comments (summary line, then `# Arguments` / `# Returns` sections); implementation comments stay `//`, files omit introductory summaries, and definitions do not repeat their declaration's doc comment. Comments in code, tests and build files never carry roadmap content — no task IDs, section numbers or ADR/CC/Q/FR identifiers; the roadmap references the code, never the reverse (enforced by sweep 2026-12-19). The full rules are in `docs/CODING.md`.

---

## 10. Module Responsibilities and Interfaces

Each module entry lists: purpose · scope/non-goals · public interface sketch · implementation strategy · dependencies · ownership/lifetime · thread safety · errors · third-party libraries · original counterpart · tests · performance · acceptance criteria. Interfaces are **sketches for review, not final code** [P].

### 10.1 `base` — foundational utilities

- **Purpose:** Small, dependency-light utilities used everywhere.
- **Scope:** Status helper macros (`OPENINFER_RETURN_IF_ERROR`, `OPENINFER_ASSIGN_OR_RETURN`), a logging facade (absl log), `DynamicBitset` (replaces `fixedbitset`: `FindFirstZero`, `SetRange`, `AnyInRange`, `CountZeroes`), `BFloat16` (bit-exact round-to-nearest-even as in the `half` crate), `ChaCha20Rng` (existing compatibility utility), `BoundedQueue<T>` (bounded admission, coroutine `Send`, `TrySend`, `TryRecv`, blocking `Recv`, explicit `Close`), `TokenStream` (SPSC unbounded, both sides observe closure), `MmapFile` (RAII, huge-page hint, optional async unmap), and `Env` for generic raw and typed environment access.
- **Non-goals:** No CUDA, no JSON, no networking.
- **Interface sketch:**
  ```cpp
  namespace openinfer::base {
  class DynamicBitset { public: explicit DynamicBitset(size_t n);
    std::optional<size_t> FindFirstZero(size_t from = 0) const;
    void Set(size_t i, bool v); void SetRange(size_t b, size_t e, bool v);
    bool AnyInRange(size_t b, size_t e) const; size_t CountZeroes() const; size_t size() const; };
  class Env {
   public:
    using Lookup = std::function<absl::StatusOr<std::optional<std::string>>(
        std::string_view)>;
    static Env FromProcess();
    static Env FromLookup(Lookup lookup);
    absl::StatusOr<std::optional<std::string>> Get(std::string_view name) const;
    absl::StatusOr<std::optional<bool>> GetBool(std::string_view name) const;
    absl::StatusOr<std::optional<std::uint64_t>> GetUint64(std::string_view name) const;
    absl::StatusOr<bool> GetBoolOr(std::string_view name, bool fallback) const;
    absl::StatusOr<std::uint64_t> GetUint64Or(std::string_view name,
                                               std::uint64_t fallback) const;
  };
  template <typename T> class BoundedQueue;   // Asio concurrent_channel
  }
  ```
- **Ownership / thread safety:** Value types are not thread-safe unless documented. `BoundedQueue` and `TokenStream` are thread-safe.
- **Errors:** `absl::Status`. `CHECK` only for programming errors.
- **Third-party:** Abseil (status, log, synchronization, strings), Asio and async_simple (bundled with yalantinglibs).
- **Original:** `fixedbitset`, `half`, `rand`/`rand_chacha`, tokio mpsc semantics, `memmap2`.
- **Environment access** Use `Env::FromProcess()` at startup or `Env::FromLookup(callback)` for a custom source. Each getter queries its source at most once. `Get` returns an owned string, preserving empty values. Invalid names and empty callbacks produce `InvalidArgument`.
- **Missing values and errors** `Get`, `GetBool` and `GetUint64` return `nullopt` for an unset variable. Only `GetBoolOr` and `GetUint64Or` apply defaults, and only for absence. Explicit false and zero survive. Lookup errors propagate unchanged. Typed getters add the variable name to parse errors.
- **Parsing** `GetBool` accepts `1/0`, `true/false`, `on/off` and `yes/no` ignoring ASCII case. `GetUint64` accepts decimal digits with an optional leading `+`. Both reject empty values and whitespace. Reject overflow and trailing junk before applying configuration-specific bounds in M03.
- **Tests** Cover process and injected lookups, owned strings, source errors, typed defaults, boolean spellings and the full unsigned 64-bit range. Keep RNG golden vectors scoped to the existing ChaCha20 helper. Check bitset semantics and run queue tests under TSAN.

### 10.2 `config` — model configuration and runtime options

- **Purpose** Build validated, immutable OpenInfer options at startup.
- **Scope:** `ModelConfig` (all fields of `model_config.rs`, nested/flat detection, Qwen layer types, expert counts and state dimensions, `VecOrSingle` eos, `dtype` alias, untagged rope scaling, defaults `routed_scaling_factor=1.0` and `norm_topk_prob=true`), derived accessors (`head_dim()`, `rotary_dim()`, `nope_layer_interval()`, …). `RuntimeOptions` groups scheduler, sampling, graph, transport and PD role settings. Resolve explicit CLI arguments before `OPENINFER_*` settings and use documented defaults for absent values. Add Kimi policy only in M19.
- **Interface** Pass `const base::Env&` into `RuntimeOptions::FromEnvironment`. Validate option ranges and cross-field constraints in `config` before constructing the engine. Pass typed values to consumers. Keep any future `INFIRE_*` migration aliases here with explicit precedence and tests.
- **Dependencies:** base, nlohmann/json.
- **Thread safety:** Immutable after construction; shared by `const&`.
- **Original:** `infire-model-bundle/src/model_config.rs`, env reads across `infire/` and `infire-server/`.
- **Tests:** Parse pinned Qwen text configs and validate the layer schedule, rotary settings and expert dimensions. Compare Llama fixtures to M00-T02 and add Kimi fixtures in M19. Test env strictness.
- **Acceptance:** Every config fixture parses to values equal to its pinned expectations. Invalid env values produce errors with the variable name.

### 10.3 `model` — safetensors and model bundle

- **Purpose:** Zero-copy access to weights and bundle metadata.
- **Scope:** Safetensors header parsing (8-byte LE length + JSON + data), dtype mapping, `Tensor` (name, dtype, shape, `std::span<const std::byte>`, typed `Data<T>()` with dtype check), `ModelBundle::Open` (directory scan, parallel shard open with `std::jthread`s, chat-template precedence and warnings, tokenizer path discovery), `GetCheckedTensor(name, shape)`, `size()`, optional whole-file page locking through an injected callback (so `model` has no CUDA dependency, which fixes TD-08).
- **Ownership:** `ModelBundle` owns `std::shared_ptr<const MmapFile>` per shard. `Tensor` holds a shared reference to its shard and a span. Shards are unmapped on a detached background thread (matching the reference optimisation) unless disabled.
- **Thread safety:** Read-only after `Open`, so concurrent reads are safe.
- **Errors:** `StatusOr` with the reference error categories (missing file, missing tensor, wrong shape, wrong dtype, unsupported dtype).
- **Third-party:** nlohmann/json (header). simdjson only if header parsing is measured to be a bottleneck (Kimi has on the order of 10^5 tensors [I]).
- **Original:** `infire-model-bundle/src/{lib,safetensors,dtype,error}.rs`.
- **Tests:** The mock bundles (`tests/data/llama3-mock-bundle`, `llama4-mock-bundle`) port `open_model_bundle.rs` assertions (shapes and bytes). Malformed headers, overlapping offsets, truncated files.
- **Performance:** Open time on a Llama-3.1-8B bundle ≤ the reference (benchmark `bundle_open`).
- **Acceptance:** The ported tests pass, and tensor inventories (name, dtype, shape, byte size) are equal to the reference dump for real bundles.

### 10.4 `tokenizer` — Hugging Face tokenizer backend

- **Purpose** Match the reference using `tokenizers = "=0.21.2"` with only the `onig` feature enabled (ADR-006).
- **Scope** `HfTokenizer` loads `tokenizer.json`, calls `encode_fast(text, false)`, decodes with configurable special-token skipping, looks up tokens and IDs, reports vocabulary size and controls special-token matching. `StreamDecoder` ports `step_decode_stream` with per-request pending IDs, prefix and prefix index.
- **Non-goals** Training, offsets, alignments and model-specific tokenizer factories. Kimi K2 uses the converted `tokenizer.json` from `tools/convert_kimi_tiktoken.py`.
- **Implementation** OpenInfer owns the private Rust bridge in `src/openinfer/tokenizer/ffi`. The unmodified crate implements tokenization. The bridge converts failures to status values, catches unwinding panics and provides matching release functions for owned results. C++ translates errors to `absl::Status`.
- **Thread safety** A mutex in `HfTokenizer` serializes calls on each handle. Results and error buffers belong to individual calls.
- **Original:** the `tokenizers` crate usage in `infire-model-bundle/src/lib.rs`, `schema.rs`, `service.rs::StepDecoder`.
- **Tests:** Differential encode/decode against reference fixtures (M00-T02) on the haystack text, the golden prompts, multilingual/emoji/whitespace edge corpora and random byte strings; both `encode_special_tokens` settings; streaming decode sequences token by token; error paths (malformed `tokenizer.json`, non-UTF-8 encode input).
- **Performance:** Encode of the four haystack inputs ≤ 1.2× the reference time. See Section 26 for local measurements.
- **Acceptance:** Exact token IDs and streamed chunks for Qwen and the reference corpus. Reuse the converted Kimi vocabulary in M19.
- **Backend swap:** the interface stays backend-agnostic; a native C++ BPE implementation (the former ADR-006 plan) remains the fallback if the Rust build dependency is ever rejected, validated by the same fixtures.

### 10.5 `chat` — chat templates and prompt tokenisation

- **Purpose:** Reproduce `ChatTemplate` and `Prompt::tokenize`.
- **Scope:** Template rendering with the inputs of FR-S4, `.get` callback semantics, `date_string` formatting (absl time with the local zone), Llama tool wrapping, `ExtractToolCalls`, tokenisation rules and error types (`EmptyPrompt`, `MaxTokensZero`, `ExceededContextWindow(len)`, `Processing(msg)`).
- **Dependencies:** tokenizer, config (for `ModelType`), minja, nlohmann/json, absl time.
- **Thread safety:** `ChatTemplate` is immutable and shared. Rendering is const and reentrant.
- **Original:** `infire-server/src/schema.rs`.
- **Tests:** Compare Qwen renders with the pinned tokenizer templates. Compare Llama 3.1 and Llama 4 templates against minijinja, including tool inputs and `.get` usage. Tokenise-rule unit tests ported from `schema.rs` (7 tests).
- **Acceptance:** Byte-identical renders on all fixtures (the date is injected for determinism).

### 10.6 `engine` — CUDA-free engine API and host-side engine logic

- **Purpose:** The contract between scheduler and backend, plus pure host computations that can be tested without a GPU.
- **Scope:**
  - `BatchInstruction` (`std::variant<TokenRow, ContinueRow>`), `ContinuationState`, `KvCacheArena` (disagg).
  - `ModelExecutor` abstract interface: same methods and semantics as the reference trait, with corrected names.
  - `KvPageManager`, `KvCacheSlot`, `KvCachePage` (move-only RAII handles holding a non-owning pointer to the manager; the manager outlives all handles by construction), and the disagg capacity reservation.
  - `KvGeometry` per architecture (pure functions over `ModelConfig` + options) and `MemoryPlanner` (the cache-sizing solve as a pure function of measured inputs).
  - `ComputeRopeFactors`, `RopeConcentrationFactor`.
  - `testing::MockExecutor` (port of the batcher test double) and a deterministic `FakeExecutor` for HTTP tests.
- **Interface sketch:**
  ```cpp
  namespace openinfer::engine {
  struct TokenRow { uint32_t token, position; bool prefill; float temperature; uint32_t top_k;
    float top_p, rand; uint16_t cache_slot; std::optional<size_t> cache_page;
    std::optional<float> presence_penalty, repetition_penalty, frequency_penalty;
    std::optional<std::vector<uint32_t>> penalty_tokens; };     // see TD-07: later std::span
  struct ContinueRow { uint32_t slot, position; float rand; std::optional<size_t> cache_page;
    std::optional<std::vector<uint32_t>> penalty_tokens; };
  using BatchInstruction = std::variant<TokenRow, ContinueRow>;

  class ModelExecutor {
   public:
    virtual ~ModelExecutor() = default;
    virtual bool SupportsExplicitContinuationState() const { return false; }
    virtual absl::Status SetContinuationState(std::span<const ContinuationState>) { return absl::OkStatus(); }
    virtual absl::StatusOr<std::optional<size_t>> RetirePendingResult(std::span<uint32_t> dst) { return std::nullopt; }
    // Submits `batch`; returns the sampled extent of the submission retiring now
    // (delayed by PipelineDepth() public calls).
    virtual absl::StatusOr<size_t> Forward(std::span<const BatchInstruction> batch, std::span<uint32_t> prev_result) = 0;
    virtual bool IsEos(uint32_t token) const = 0;
    virtual size_t MaxTaskPages() const = 0;  virtual size_t MaxTaskTokens() const = 0;
    virtual size_t MaxBatchSize() const = 0;  virtual size_t PipelineDepth() const = 0;
    virtual std::optional<KvCacheSlot> ReserveSlot() = 0;
    virtual std::optional<KvCachePage> ReservePage(size_t position) = 0;
    virtual size_t PagesRequired(size_t position, size_t remaining_prompt_len) const = 0;
    virtual size_t AvailablePages() const = 0;  virtual size_t TotalPages() const = 0;
    // Required PD hooks for KV pages and per-sequence state regions:
    // CacheArenas, SynchronizeCacheWrites,
    // ValidateCacheImportVisibility, InstallCachePages.
  };
  }
  ```
- **Thread safety:** Executors and the page manager are **thread-compatible, owned by the model thread** (as in the reference).
- **Original:** `infire/src/lib.rs`, `cache.rs`, `arch.rs`, `rope.rs`, the memory solve in `cuda.rs::CudaExecutor::new`, `batcher.rs` `MockExecutor`.
- **Tests:** Port `arch.rs` tests. Page-manager property tests (alignment, release on destruction, no double allocation). RoPE factors bit-equal to reference fixtures. Memory planner table tests (synthetic inputs → page counts verified against the reference formula and against "cache pages N" log lines captured during M00 runs). A **contract test suite** run against MockExecutor, FakeExecutor and (on GPU) CudaExecutor.
- **Acceptance:** All ported and new tests pass. Memory planner page counts equal the reference for the M00 configurations.

### 10.7 `cuda` — CUDA platform RAII layer

- **Purpose:** Safe C++ ownership of driver, NVRTC, cuBLASLt and NCCL objects.
- **Scope:** Driver init, `Device` (primary context retain/release, attributes, peer access, memory info), `Stream`, `Event` (incl. external record/wait for capture), `DeviceBuffer` (stream-ordered `cuMemAllocAsync`/`cuMemFreeAsync`), `DeviceAllocation` (plain `cuMemAlloc`, peer-mappable), `MappedBuffer` (VMM create/map/set-access), `MulticastArena`, `PinnedBuffer<T>` (`cuMemHostAlloc`), host page-lock guard, `NvrtcProgram` (builder with the reference flags; lowered-name map; cubin), `Module`/`Function` (attributes, max dynamic smem, non-portable cluster), `LaunchConfig` + `Launch()` (`cuLaunchKernelEx` with cluster dims), `TensorMap` (`cuTensorMapEncodeTiled`), `Graph`/`GraphExec` (capture, instantiate, launch, parallel children), `CublasLt` (matmul, batched, transform, heuristic), `NcclComm` (InitAll, group, bcast, gather, all-gather, all-reduce, reduce, reduce+broadcast), NVTX scoped ranges.
- **Implementation:** Link the CUDA libraries directly through `find_package(CUDAToolkit)` (`CUDA::cuda_driver`, `CUDA::nvrtc`, `CUDA::cublasLt`, `CUDA::nvtx3`) and NCCL from the system. Dynamic loading (`dlopen`, as cudarc's `dynamic-loading` does) is optional ([Q] Q-12).
- **Ownership:** Each wrapper is move-only and its destructor releases. Destructors never throw or abort. Failures are logged (unlike the reference `unwrap()` in `Drop`).
- **Thread safety:** Objects are thread-compatible. The caller must make the right context current (helper `ScopedContext`).
- **Errors:** `absl::Status` with the CUDA error name and string (`cuGetErrorName`/`cuGetErrorString`, `nvrtcGetErrorString` + log, `cublasLtGetStatusString`, `ncclGetErrorString`).
- **Original:** `cuda-jit/src/*`.
- **Tests:** GPU unit tests: allocation, memcpy, events, graphs, NVRTC compile of a small kernel, cuBLASLt GEMM vs CPU, NCCL all-reduce on ≥ 2 GPUs (skipped when unavailable). Basic tests may run on SM 8.0/8.6/8.9, but `sm_90a` kernels require Hopper.
- **Acceptance:** All wrappers covered. ASAN-clean host side. Verify the reference options on SM90a and the actual device target on SM80 (Section 14.7).

### 10.8 `kernels` — CUDA sources, compilation, launchers

- **Purpose:** Expose one host contract per operator. Resolve the implementation when constructing the launcher for each device.
- **Scope:** `ops/` owns CUDA implementations. `common/` supplies shared utilities and `arch/` supplies hardware primitives. `modules/` and `jit/` assemble and compile the selected operators (Section 18.2). `device_abi.h` checks sizes and offsets against the device definitions. Launchers cover the 50 reference launchers and preserve their name expressions, grids, blocks, shared memory and cluster settings on SM90a. `Matmul` dispatch (decode GEMV when `!add && 0 < bs ≤ 2 && n ≤ 3072 && k%8==0 && lda%8==0 && ldc%8==0 && ldb==k`, else cuBLASLt with a heuristic cache keyed by `(m,n,k,batch)`, behind `absl::Mutex`). Peer collectives (`PeerAllreduce`, `PeerBroadcast`, `PeerGather`, `PeerArRms`, `PeerArRmsPush`, `PeerArRms2sp`). Add Qwen gated attention, causal convolution, DeltaNet updates and expert routing under the same contracts. Kimi peer kernels land in M19.
- **Ownership:** Launchers are small value types built at plan time. Modules are owned per device by the runtime context.
- **Thread safety:** Launch calls are thread-compatible. The heuristic cache is thread-safe.
- **Original:** `infire/src/cuda/kernels/*`.
- **Tests:** Ported kernel unit tests (`rmsnorm`, `rope`, `silu`, `sample` sort/prefix-sum/sparse rows, `merge_params`, `router`, `experts`, `mla`, `fa3_*`, `peer_allreduce`) with the reference tolerances (`compare_vecs_relative`: rel 0.06 / abs 0.002 unless a test specifies otherwise). A **launch-parameter golden test**: for each SM90a launcher and representative model shapes, the (kernel name, grid, block, smem, cluster) tuple must equal a table extracted from the reference source (M00-T02).
- **Performance:** For operators shared with Infire, SM90a per-kernel timings within ±2 % of the reference on the same GPU (CUDA-event microbenchmarks).
- **Acceptance:** Both paths pass the applicable operator contracts. SM90a also passes the ported H100/H200 tests and matches the launch golden entries for the operators in scope at each milestone. CI checks the frozen reference, source mapping and module dependencies (Section 18.2).
- **SM80 (ADR-014):** Use shared operators first. For Hopper-specific operations, provide a functional implementation under the same operator directory. Section 18.3 defines scope and validation.

### 10.9 `runtime` — GPU runtime, layers, pipeline, executor

- **Purpose:** Implement `engine::ModelExecutor` on CUDA.
- **Scope:**
  - `Shape` (inline rank ≤ 5) and `TensorView` (non-owning: device pointer, dtype, shape, stride; `Slice`, `Get`, `View` with the `try_view_stride` algorithm, `SplitAtCol`, `Tile`/tensor-map helpers, async `Read`/`Write`/`CopyTo`/`Clear`).
  - Owners: `DeviceBuffer`/`MappedBuffer`.
  - `ComputeArena` (port of `CudaComputeTensors`: descriptor dedup by name with dtype/shape assertions, shared-then-forward-then-output packing, 128-byte alignment, allocation-kind rules, size estimators).
  - `CudaContext` (device, 4 work streams, `param_stream`, `output_stream`, `hs_stream`, 9 events, arena, kernels) and `ContextSet` (TP set, peer enable **before** allocations, NCCL comms, peer-collective state built eagerly outside capture).
  - `Transform` interface and `LayerPlan` (two-phase plan → load). Architectures: Qwen MoE and dense, Llama 3/Mistral, Llama 4, then Kimi K2.
  - `Pipeline`/`PipelineStage` (graph capture/replay, per-rank launch workers), `GraphCache` (LRU), `BatchInfo` computation (pure, host-testable), `SampleSlotMap`, `CudaExecutor` (submit, forward, retire, PP1 pre-retirement, explicit continuation states, CPU output mode), and `CreateCudaExecutor(bundle, options)`.
- **Ownership:** `CudaExecutor` owns the `Pipeline` → stages → (`GraphCache` declared **after** `ContextSet` so graphs are destroyed first, the reference NCCL constraint), transforms (weights) and arenas. Views point into owners whose lifetime spans the executor. Pinned staging buffers are owned by the executor.
- **Thread safety:** Owned and driven by the model thread. Internal per-rank launch workers are joined in the destructor.
- **Errors:** Status propagation. CUDA errors during a forward are fatal to the executor (the batcher returns the error and the server exits, as in the reference); this is documented.
- **Original:** `infire/src/cuda.rs`, `cuda/{context,work_stream_set,tensor,compute_tensors,graph_handler,loader,transforms}*`.
- **Tests:** Host-only: `BatchInfo` derivation (port of `batch_profile_test`, Qwen state layouts, then `fp8_fa3_prompt_layout_test` and `mla_split_mode_test` in M19), `GraphCache` LRU (port), `try_view_stride` property tests, arena packing. GPU: executor contract tests and model integration (Section 20).
- **Acceptance:** Qwen single-GPU and multi-GPU validation (M11–M13), Llama/Mistral validation (M14), Qwen RDMA qualification (M16) and final Kimi validation (M19).

### 10.10 `scheduler` — continuous batching

- **Purpose:** Port `Batcher` with identical batch construction.
- **Scope:** Task lifecycle (`PrefillTask`, `DecodeTask`, `TaskParams`), admission from `BoundedQueue<InferenceTask>`, decode-first, prefill chunking, page reservation, `swap_one_task` replay eviction, generation queue and retirement validation, PP1 pre-retirement, explicit continuation states, `separate_prefill_jobs`, `PageBudget` (KV admission), diagnostics counters, and PD control handling and transfer completion.
- **Interface:** `class Batcher { public: Batcher(std::unique_ptr<engine::ModelExecutor>, BatcherOptions); absl::Status Forward(AdmissionQueue&); };` plus `InferenceTask{prompt, sampling, seed, max_tokens, ignore_eos, std::shared_ptr<TokenStream> out}`.
- **Ownership:** `Batcher` owns the executor (declared **before task storage** so KV page handles inside tasks are destroyed before the executor, preserving Infire’s lifetime guarantee).
- **Thread safety:** Model thread only. Queues are the only cross-thread surface.
- **Original:** `infire-server/src/batcher.rs`.
- **Sampling** Resolve one seed per request. Use a sampler that can reproduce the draw for a given output position. A counter-based generator such as Philox is a candidate. Select the backend after testing reproducibility, distribution and cost. PD must carry or derive the position after the first sampled token. Eviction and replay must preserve it.
- **Tests** Port all 45 batcher tests including the 21 PD cases. Compare admission, ordering, page reservations, retirements and scripted fake tokens. Exclude backend-specific random words from Rust trace comparisons.
- **Performance:** Scheduling overhead per `Forward` at 512 active tasks ≤ the reference (Google Benchmark vs a Criterion-style harness measurement).
- **Acceptance:** Exact equality of scheduling decisions on the scripted scenarios. All ported tests pass under ASAN/UBSAN.

### 10.11 `serving` — HTTP server and application bootstrap

- **Purpose:** Reproduce the HTTP behaviour (Section 6.2) and the process lifecycle.
- **Scope:** `schema` (JSON ↔ structs with untagged-enum semantics and defaults), `sse` (events with padding), response-format detection, `InferenceHandler` (body accumulation → tokenise → admission with backpressure → stream or accumulate → JSON), the yalantinglibs `coro_http_server` (N I/O threads, default 8), the `ModelThread` (owns `Batcher`, readiness signal, error propagation), CLI (CLI11 with env fallbacks), role and state profile validation, and graceful shutdown (CC-2).
- **Coroutines:** Handlers are `async_simple::coro::Lazy<void>`. The token stream reader awaits `TokenStream` readiness through an executor-posted wake-up.
- **Thread safety:** Handlers share immutable `Tokenizer`/`ChatTemplate` through `std::shared_ptr<const T>`.
- **Errors:** Map to the reference status codes. Internal errors are logged with the `cf-ai-req-id`.
- **Original:** `infire-server/src/{service,schema,sse,lib,main}.rs`.
- **Tests:** Ported `schema.rs` tests. **Differential HTTP tests**: the same requests sent to the reference HTTP stack (harness wiring `InfireService` + `Batcher` + FakeExecutor) and to the C++ stack with the same FakeExecutor. Responses are compared on status, headers (content-type) and body (SSE padding field stripped). Load and backpressure tests. Disconnect/cancellation tests.
- **Performance:** Per-token SSE overhead and request throughput with FakeExecutor ≥ the reference (load generator).
- **Acceptance:** 100 % differential equality on the request corpus. No leaks/races under ASAN/TSAN host builds.

### 10.12 `disagg` — disaggregated prefill/decode (required)

- **Purpose** Keep the router, protocol, layout checks and transfer state machine host-testable. Inject a fake transport in host tests and the Mooncake adapter in the GPU server.
- **Scope:** Protocol types and validation, cache layouts, prompt digest (SHA-256), `MooncakeTransferManager` (worker thread, ≤ 4 in-flight batches, terminal polling, 300 s deadlines, abort on unresolved), batcher hooks (`AdmitPrefill`, `PrepareDecode`, `StartDecode`, `CancelDecode`, `AttachPrefillDestination`, `KvTransferFinished`), decode orchestration, router app.
- **Transports and test profile (ADR-015):**
  - `--mooncake-transport {rdma,tcp}`, default `rdma`; the reference hard-codes `"rdma"` in `disaggregated/mooncake.rs:170`.
  - `tcp` is test-only: it needs Mooncake built with `USE_CUDA=ON` (its TCP transport stages GPU memory through host buffers with a synchronous `cudaMemcpy` on the legacy default stream, upstream issues #917 and #4323). The decode-side GPUDirect RDMA write-ordering check (`cuda.rs:2732`) applies only to `rdma`.
  - **Test profile.** Gate reduced configurations and TCP with `OPENINFER_ENABLE_DISAGG_TEST_PROFILE`. Test the same Qwen state descriptors and completion rules on one or two GPUs. Reject test profiles in production.
  - **Qwen production.** Use versioned layout metadata for KV and any convolution and recurrent regions. Match checkpoint, layer, dtype, shape, stride, destination bounds and rank ownership. Start with matching topologies. Enable other mappings only after explicit tests. Keep state bytes off the router.
  - **Kimi production (M19).** Use the replicated FP8 latent layout and TP4/PP2 → TP8/PP1 mapping. Test OpenInfer roles together. Qualify a mixed Rust/C++ deployment separately only if needed.
- **Third-party:** Mooncake Transfer Engine C++ API (system install, built with CUDA support), OpenSSL libcrypto (SHA-256).
- **Original:** `infire-server/src/disaggregated/*`, `bin/infire-server-router.rs`, `docs/disagg-pd.md`.
- **Tests** Exercise reserve, attach, transfer, visibility, install, cancellation and timeout with a fake engine. Compare GPU handoffs to standalone generation across chunk and page boundaries.
- **Acceptance** Qwen must pass M16 production RDMA tests before release. Require Kimi standalone vs OpenInfer PD in M19. Mixed-engine interoperability is outside these gates.

### 10.13 `python` — bindings (optional)

- **Purpose:** The same Python API (FR-P1) via nanobind, built with scikit-build-core.
- **Scope:** `LLM`, `GenerationStream`, `SamplingParams`, `ChatResponse`, `Usage`. Release the GIL during `Forward`. Single-active-stream semantics kept by default.
- **Original:** `infire-py/*`.
- **Tests:** Port `infire-py/tests/test_infire.py` and `test_integration.py` (GPU + model).
- **Acceptance:** The ported pytest suites pass unchanged (module import name `infire`).

### 10.14 Module summary table

| Module | Depends on | Host-only? | Original counterpart | Primary 3rd-party |
|---|---|---|---|---|
| base | — | ✔ | `half`, `fixedbitset`, `rand*`, `memmap2` | Abseil |
| config | base | ✔ | `model_config.rs`, env reads | nlohmann/json |
| model | base, config | ✔ | `infire-model-bundle` | nlohmann/json |
| tokenizer | base | ✔ | `tokenizers` | HF `tokenizers` via private Rust FFI (ADR-006) |
| chat | base, config, tokenizer | ✔ | `schema.rs` (template part) | minja, nlohmann/json |
| engine | base, config | ✔ | `lib.rs`, `cache.rs`, `arch.rs`, `rope.rs` | Abseil |
| scheduler | base, engine | ✔ | `batcher.rs` | Abseil |
| serving | base, config, model, tokenizer, chat, engine, scheduler | ✔ (with FakeExecutor) | `service.rs`, `schema.rs`, `sse.rs`, `lib.rs`, `main.rs` | yalantinglibs, CLI11 |
| cuda | base | ✗ | `cuda-jit` | CUDA Toolkit, NCCL |
| kernels | base, cuda | ✗ | `ops/`, `common/`, `arch/`, `modules/`, `jit/`, `launchers/` and `matmul/` (ADR-001, ADR-014) | CUDA Toolkit |
| runtime | base, config, model, engine, cuda, kernels | ✗ | `cuda.rs`, `cuda/*` | CUDA Toolkit, NCCL |
| disagg (protocol and router) | serving, scheduler, engine | ✔ | `disaggregated/*`, router | OpenSSL, yalantinglibs |
| disagg (GPU transport) | disagg protocol, runtime | ✗ | `disaggregated/mooncake.rs` | Mooncake |
| python | engine, runtime, model, tokenizer | ✗ | `infire-py` | nanobind |

---

## 11. Module Dependency Graph

Dependencies point downward only. No cycles. Host-only modules never include `cuda/`, `kernels/` or `runtime/` headers, which is enforced by CMake target visibility and a CI include-check script [P].

```mermaid
flowchart BT
  base
  config --> base
  model --> config
  model --> base
  tokenizer --> base
  chat --> tokenizer
  chat --> config
  engine --> config
  engine --> base
  scheduler --> engine
  serving --> scheduler
  serving --> chat
  serving --> model
  cuda --> base
  kernels --> cuda
  runtime --> kernels
  runtime --> engine
  runtime --> model
  disagg --> serving
  disagg --> scheduler
  mooncake[disagg GPU transport] --> disagg
  mooncake --> runtime
  app_server --> mooncake
  python --> runtime
  python --> tokenizer
  app_server[apps/openinfer_server] --> serving
  app_server --> runtime
  app_router[apps/openinfer_server_router] --> disagg
  app_tl[apps/tensor_layout] --> model
```

**Dependency injection point:** `apps/openinfer_server` is the only place that combines `serving` (host) with `runtime` (GPU). It passes a factory `std::function<absl::StatusOr<std::unique_ptr<engine::ModelExecutor>>(model::ModelBundle, const config::RuntimeOptions&)>` to `serving::RunServer`. The HTTP integration tests pass a FakeExecutor factory instead [P].

---

## 12. Third-Party Library Evaluation and Selection

Selection criteria: need (traced to a reference feature), the standard-library alternative, overlap with other choices, runtime overhead, build complexity, binary size, portability, license and maintenance. **Exact versions are chosen at M01-T03** from the latest stable release tags at that time and recorded with commit SHAs in `third_party/VERSIONS.md`. No version numbers are asserted here.

### 12.1 Decision table [P]

| Library | Decision | Used by (modules / APIs) | Why needed (reference feature) | C++23 std alternative & why insufficient | Overhead / build / size | License |
|---|---|---|---|---|---|---|
| **Abseil** | **Vendored** (M01-T03, LTS 20260817.0) | all: `absl::Status/StatusOr`, `absl::Mutex/CondVar/Notification`, `absl::flat_hash_map`, `absl::InlinedVector`, `absl::log`/`CHECK`, `absl::StrCat/StrFormat`, `absl::Time`/`FormatTime` (chat `date_string`), `absl::Cleanup` | Error vocabulary, synchronisation, containers, logging | `std::expected` lacks status codes/payloads and the Google-style macros/matchers; `std::mutex` lacks Clang thread-safety annotations; no std flat hash map until `std::flat_map` (sorted, GCC 15) | Moderate build (CMake, many small targets). Link only what is used | Apache-2.0 |
| **GoogleTest / GoogleMock** | **Vendored** (M01-T03, v1.18.0) | `tests/**` | Unit/integration tests, mocks (`ModelExecutor` mocks) | — | Test-only | BSD-3 |
| **Google Benchmark** | **Vendored** (M01-T03, v1.9.5) | `benchmarks/**` | Host microbenchmarks (scheduler, tokenizer, submit staging); GPU microbenchmarks with manual timing | — | Bench-only | Apache-2.0 |
| **CLI11** | **Vendored** (M01-T03, v2.7.2) | `serving/cli`, apps | clap replacement with env fallbacks (`->envname()`), value enums | No std CLI parsing | Header-only, small | BSD-3 |
| **nlohmann/json** | **Vendored** (M01-T03, v3.12.0) | config, model (safetensors header), chat (minja), serving schema, disagg protocol | `serde_json` replacement | No std JSON | Header-only. Slower than simdjson; adequate for request bodies and configs [I] | MIT |
| **simdjson** | **Defer** | (model) only if the safetensors header parse is measured as a load-time bottleneck | Fast parse of very large headers | — | Second JSON library = overlap; only with evidence | Apache-2.0 |
| **yalantinglibs** (`coro_http`, `async_simple`, bundled standalone asio) | **Vendored** (M01-T03, v0.3.0; serving, disagg) | `serving/http_server`, `serving/inference_handler`, `disagg` (HTTP client for bootstrap PUT and the router) | hyper + tokio replacement: HTTP/1.1 server with streaming (chunked SSE) responses, HTTP client, coroutines | No std networking or executors; `std::generator` is GCC 14+ and not an async I/O framework | Header-only but heavy templates (compile time). Requires C++20 coroutines | Apache-2.0 |
| **Oniguruma** | **Dropped** (ADR-006 revision) | — | The tokenizer backend is now the reference's own pinned crate, which embeds Oniguruma via its `onig` feature; needed again only if the native C++ BPE fallback is ever built | `std::regex`, RE2 | — | BSD-2 |
| **minja** (google/minja) | **Vendored** (M01-T03, reviewed commit) | `chat/chat_template` | minijinja replacement for HF chat templates | — | Header-only; depends on nlohmann/json | MIT |
| **nanobind** | **Adopt** (optional) | `python/` | PyO3 replacement | — | Small; supports the stable ABI on newer Pythons | BSD-3 |
| **OpenSSL libcrypto** (system) | **Adopt** (disagg only) | `disagg/protocol` | `sha2` for `prompt_token_digest` | No std SHA-256 | System library; already a Mooncake dependency | Apache-2.0 |
| **fmt** | **Reject** | — | Formatting | `std::format` (GCC 13, Clang 17) + `absl::StrFormat` cover the needs | Overlaps | — |
| **spdlog** | **Reject** | — | Logging | `absl::log` adequate (levels, `CHECK`, `VLOG`, sinks) | Overlaps Abseil | — |
| **Folly** | **Reject** | — | — | Concurrency needs are a bounded queue, condvars and a few threads | Very heavy transitive dependencies (Boost, glog, gflags, double-conversion, libevent, fmt), poor fit for submodules | — |
| **OpenTelemetry C++** | **Defer** | (future observability) | The reference has no metrics/tracing; NVTX is retained | — | Heavy (gRPC/protobuf for OTLP) | Apache-2.0 |
| **tokenizers** (Hugging Face) | **Vendored** (ADR-006, exact crate pin and locked sources) | tokenizer | The reference uses `0.21.2` with `onig`. A private C ABI exposes the required operations. | Native C++ BPE + Oniguruma | Requires a Rust toolchain at build time | Apache-2.0 |
| **PCRE2** | **Alternative** to Oniguruma | tokenizer | If Oniguruma integration has issues | — | Comparable | BSD-3 |
| **Boost.Beast / drogon / cpp-httplib** | **Alternatives** to yalantinglibs | serving | Considered: Beast (Boost dependency), drogon (framework, ORM baggage), cpp-httplib (thread-per-connection, blocking) | — | — | various |

### 12.2 System / vendor exceptions (not submodules) [P]

| Component | Why not a submodule | How located | Version policy |
|---|---|---|---|
| CUDA Toolkit ≥ 13.0 (driver API headers/libs, NVRTC, cuBLASLt, NVTX3, CCCL headers for NVRTC) | Vendor SDK, redistribution terms, driver coupling | `find_package(CUDAToolkit 13.0 REQUIRED)`, unconditional since M08 | Same as the reference Docker image (CUDA 13.0) |
| NVIDIA driver (`libcuda`) | Kernel-module coupled | Runtime | ≥ the version required by CUDA 13 |
| NCCL | Prebuilt vendor binary (`libnccl2`); building from source is slow and arch-specific | `find_path`/`find_library` (custom `FindNCCL.cmake`) | Same as the reference Docker (2.28.x) |
| Mooncake Transfer Engine | Heavy native deps (ibverbs, glog, gflags, jsoncpp, yaml-cpp, asio, …) built with its own system | `find_library(transfer_engine)` + headers, required for production | Pinned commit documented (the reference pins `mooncake-rs` `0ed79f1…`/`083ef9d…`). Must be built with `USE_CUDA=ON` so the TCP test transport can move GPU memory (ADR-015) |
| OpenSSL | Ubiquitous system library | `find_package(OpenSSL REQUIRED)` for the host protocol | Distro |
| Python dev headers | Toolchain | `find_package(Python 3.13 COMPONENTS Interpreter Development.Module)` | ≥ 3.13 as the reference |

### 12.3 Standard-library usage policy [P]

- **Use std** for `std::span`, `std::optional`, `std::variant`, `std::string_view`, `std::format`, `std::jthread`/`std::stop_token`, `std::chrono`, `std::ranges`/views (`chunk_by`, `zip`, `enumerate` exist in libstdc++ 13), `std::unreachable`, `std::to_underlying`, `std::byteswap`, `std::bit_cast`, `std::move_only_function`.
- **Avoid until the baseline compiler supports it (Section 14.5):** `std::print`, `std::generator`, `std::mdspan`, `std::flat_map`, `std::ranges::to`, deducing-`this`, `<stdfloat>` (`std::bfloat16_t` is not available in libc++).
- `std::expected` is available, but the project uses `absl::StatusOr` for one consistent error vocabulary (ADR-002).

---

## 13. Git Submodule Management Strategy

[P]

1. **Location and naming:** `third_party/<name>` (for example `third_party/abseil-cpp`, `third_party/googletest`, `third_party/benchmark`, `third_party/CLI11`, `third_party/json`, `third_party/yalantinglibs`, `third_party/minja`, `third_party/nanobind`).
2. **Pinning:** Each submodule is checked out at a **release tag commit** (or a reviewed commit for projects without tags, such as minja). `third_party/VERSIONS.md` lists: name, upstream URL, tag, commit SHA, license (SPDX), purpose, consuming modules, date, owner. `third_party/LICENSES/` keeps copies of the licenses. `THIRD_PARTY_NOTICES.md` carries the reference notices (sgl-attn FA3, CUTLASS, Project Gutenberg), because the kernel sources are reused.
3. **Reproducibility:** CMake verifies every required submodule is initialised (checks for a sentinel file) and fails with `git submodule update --init --recursive` instructions. **No FetchContent, ExternalProject downloads, Conan or vcpkg.** CI checks out with `submodules: recursive` and verifies `git submodule status` has no `+`/`-` prefixes.
4. **Target-based integration:** `cmake/ThirdParty.cmake` calls `add_subdirectory(... EXCLUDE_FROM_ALL)` with options set beforehand:
   - Abseil: `ABSL_PROPAGATE_CXX_STD=ON`, `ABSL_USE_EXTERNAL_GOOGLETEST=ON`, `ABSL_BUILD_TESTING=OFF`.
   - GoogleTest: `INSTALL_GTEST=OFF`, `gtest_force_shared_crt` n/a.
   - Benchmark: `BENCHMARK_ENABLE_TESTING=OFF`, `BENCHMARK_ENABLE_GTEST_TESTS=OFF`, `BENCHMARK_USE_BUNDLED_GTEST=OFF`.
   - nlohmann/json: `JSON_BuildTests=OFF`, `JSON_Install=OFF`.
   - CLI11: `CLI11_BUILD_TESTS=OFF`, `CLI11_BUILD_EXAMPLES=OFF`.
   - yalantinglibs: build only the header targets needed (`BUILD_EXAMPLES/BENCHMARK/UNIT_TESTS=OFF`), C++20/23 standard.
   - Hugging Face tokenizers uses a Cargo source archive in `third_party/tokenizer-crates.tar.gz`. The private FFI target links the offline Rust static library. See `third_party/VERSIONS.md` for upgrades.
   - minja: header-only interface target defined in our CMake, linked to `nlohmann_json::nlohmann_json`.
   - nanobind: `nanobind_add_module` only when `OPENINFER_ENABLE_PYTHON=ON`.
   Consumers link namespaced targets (`absl::status`, `GTest::gmock_main`, `benchmark::benchmark`, `CLI11::CLI11`, `nlohmann_json::nlohmann_json`, `yalantinglibs::yalantinglibs` (or its exported names), `onig`), never include paths directly.
5. **Transitive / duplicate dependencies:** One copy of each library across the tree. Benchmark and Abseil are pointed at our GoogleTest. minja is pointed at our nlohmann/json. yalantinglibs' bundled asio/async_simple/iguana are the **only** asio in the tree. A CI script lists `third_party/*/**/CMakeLists.txt` dependency declarations and fails on new nested vendored copies. Recursive nested submodules are disallowed unless reviewed.
6. **Upgrade procedure:** (a) open an "upgrade <lib>" change, (b) bump the submodule to the new tag, (c) update VERSIONS.md (SHA, date, changelog link), (d) full CI including sanitizers, (e) for libraries on the hot path (yalantinglibs, nlohmann, tokenizers) run the differential and performance suites, (f) review the license diff. Quarterly review cadence, plus immediate updates for security advisories.
7. **Removal:** `git submodule deinit`, `git rm`, and remove VERSIONS.md and license entries in the same change.

---

## 14. Build System and Development Toolchain

### 14.1 CMake structure [P]

- `cmake_minimum_required(VERSION 3.28)`. CMake 3.28.3 is installed locally. Generator: Ninja (1.12.1 local).
- `project(openinfer LANGUAGES CXX)`. CUDA is **not** enabled as a CMake language because nvcc is not needed; only `find_package(CUDAToolkit)` is used.
- `set(CMAKE_CXX_STANDARD 23)`, `CMAKE_CXX_STANDARD_REQUIRED ON`, `CMAKE_CXX_EXTENSIONS OFF`, `CMAKE_EXPORT_COMPILE_COMMANDS ON`.
- One static library target per module (`openinfer_base`, `openinfer_config`, …) with `PUBLIC`/`PRIVATE` dependencies mirroring Section 11. Host-only targets must not link CUDA targets (checked by `cmake/CheckLayering.cmake`).
- Options: `OPENINFER_ENABLE_PYTHON` (OFF), `OPENINFER_BUILD_TESTS` (ON), `OPENINFER_BUILD_BENCHMARKS` (ON), `OPENINFER_WERROR` (ON in CI), `OPENINFER_SANITIZER` (`none|address|undefined|thread`), `OPENINFER_NVRTC_INCLUDE_DIRS` (defaults to the reference paths), `OPENINFER_ENABLE_SM80_KERNELS` (ON in dev/CI presets, **OFF in release presets**; ADR-014), `OPENINFER_ENABLE_DISAGG_TEST_PROFILE` (ON in dev/CI presets, **OFF in release presets**; ADR-015).
- **PD build migration (M05-T06, M11-T05).** Retire the current `OPENINFER_ENABLE_DISAGG` switch. Always build the protocol and router in host presets, with a fake transport for tests. Require Mooncake for deployable GPU server builds and fail configuration if unavailable. Only the test profile and TCP are development options.
- Warnings: `-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Wnon-virtual-dtor -Wold-style-cast -Woverloaded-virtual -Wnull-dereference`, applied to project targets only.
- Release flags: `-O3`, plus `-g` kept for `RelWithDebInfo` (the reference keeps debug info in release). LTO is optional (`OPENINFER_LTO`) after measurement.
- Cargo builds `libopeninfer_tokenizer_ffi.a` using `--locked --offline` and the source archive from Section 13. The Rust toolchain is only required in the build stage.
- Kernel source embedding: `cmake/EmbedFiles.cmake` generates `embedded_kernels.cc` with each enabled source and header keyed by its path relative to `kernels/`. Track all inputs as build dependencies. NVRTC receives the matching virtual include names, so two operators may each have a `decode.cuh`.

### 14.2 CMakePresets.json [P]

| Preset | Compiler | Build type | Notes |
|---|---|---|---|
| `host-gcc-debug` | GCC | Debug | needs the toolkit, not a GPU; cuda tests skip without a device |
| `host-gcc-release` | GCC | Release | |
| `host-clang-debug` | Clang | Debug | libstdc++ |
| `host-asan`, `host-ubsan`, `host-tsan` | Clang (GCC fallback) | Debug | sanitizers |
| `cuda-gcc-relwithdebinfo` | GCC | RelWithDebInfo | requires CUDA 13 |
| `cuda-gcc-release` | GCC | Release | production (SM80 kernels and disagg test profile compiled out) |
| `cuda-dev-sm80` | GCC | RelWithDebInfo | CUDA + experimental SM80 kernels + disaggregation test profile for SM 8.0/8.6/8.9 |
| `cuda-clang-relwithdebinfo` | Clang | RelWithDebInfo | |
| `cuda-asan` | Clang | Debug | ASAN with `ASAN_OPTIONS=protect_shadow_gap=0` (required with the CUDA driver) |
| `full` | GCC | RelWithDebInfo | Production GPU server and router plus Python |

Test presets mirror the build presets, with ctest labels `unit`, `gpu`, `multi_gpu`, `model`, `differential`, `slow`.

### 14.3 Code quality tooling [P]

- **clang-format:** `.clang-format` with `BasedOnStyle: Google`. `ColumnLimit: 80` (the Google default). The CI check runs `clang-format --dry-run --Werror`.
- **clang-tidy:** checks `bugprone-*`, `cert-*` (selected), `clang-analyzer-*`, `concurrency-*`, `cppcoreguidelines-*` (curated), `google-*`, `misc-*`, `modernize-*`, `performance-*`, `readability-*` (curated). `WarningsAsErrors` for a vetted subset. It runs on changed files in CI and fully nightly.
- **Static analysis:** clang-tidy + Clang Static Analyzer; optionally `-fanalyzer` (GCC) nightly. Clang thread-safety analysis (`-Wthread-safety`) with Abseil annotations (`ABSL_GUARDED_BY`).
- **Sanitizers:** ASAN+UBSAN on all host tests per change. TSAN on host tests (scheduler, queues, serving). CUDA builds use ASAN only (the CUDA driver produces TSAN false positives [I]); `compute-sanitizer` (memcheck/racecheck/synccheck) runs nightly on GPU kernel tests.
- **Local toolchain gap [V]:** closed 2026-12-19 for the host side by `tools/dev/setup_ubuntu.sh` (M01-T02): clang 18.1.3, clang-format-18, clang-tidy-18, ccache 4.9.1 and the sanitizer runtimes (`libasan8`/`libubsan1`/`libtsan2`, `libclang-rt-18-dev` — Ubuntu splits the clang runtimes into that extra package) are installed alongside GCC 13.3, CMake 3.28.3 and Ninja 1.12.1. The CUDA side was refined in M01-T05 (the WSL driver exposed a 12.4.99 pseudo-toolkit, rejected by the `CUDAToolkit 13.0` gate) and closed 2026-12-21 with M08: the driver now exposes CUDA 13.3 (NVIDIA 610.57), `cuda-toolkit-13-3` and NCCL 2.32.7 are installed locally from NVIDIA's WSL repository, and the RTX 4080 SUPER (SM89) runs the platform-layer tests for real. WSL2 note: TSAN needs `sudo sysctl vm.mmap_rnd_bits=28` (32-bit ASLR entropy otherwise aborts sanitizer startup); documented in `docs/DEVELOPING.md`.

### 14.4 Continuous integration [P]

| Stage | Runner | Content | Gate |
|---|---|---|---|
| lint | CPU | clang-format, clang-tidy (diff), include-layering check, submodule status, frozen reference, operator mapping and module dependency checks | per change |
| host-build-test | CPU | GCC + Clang, Debug + Release, CUDA toolkit installed (no GPU), ctest `unit`, `differential` (fixtures), fake-transport PD | per change |
| host-sanitizers | CPU | ASAN+UBSAN, TSAN | per change |
| cuda-build | CPU with CUDA toolkit (container) | full build with CUDA (no GPU needed to compile, since NVRTC runs at runtime) | per change |
| gpu-unit | self-hosted H100/H200 | `ctest -j1 -L '^gpu$'` (single test at a time, equivalent to `--test-threads 1`) | per merge / nightly |
| gpu-sm80 | self-hosted A100 or listed SM 8.x GPU | `ctest -j1 -L '^gpu_sm80$'`, including architecture selection and operator contracts | when runner available |
| multi-gpu | self-hosted Hopper | `multi_gpu`, `model` (Qwen TP/PP, Llama, Kimi in M19) | nightly / pre-release |
| PD | two H200 nodes with RDMA | Router and role startup, state transfer, generation and fault recovery | required for production qualification |
| perf | dedicated Hopper nodes | benchmark suites vs the stored baseline | nightly, with regression alerts |

### 14.5 Compiler support evaluation [P]

| Feature needed | GCC 13 (local) | GCC 14 | Clang 18/19 + libstdc++ 13/14 | Decision |
|---|---|---|---|---|
| C++23 core (`if consteval`, `auto(x)`, multidimensional `operator[]`) | partial ✔ | ✔ | ✔ | use sparingly |
| `std::expected` | ✔ | ✔ | ✗ with libstdc++ 13 (verified M01-T02: the header is gated on `__cpp_concepts >= 202002L`, clang reports 201907L, so it compiles to nothing) | avoid (ADR-002 uses `absl::Status`/`StatusOr` anyway) |
| `std::format` | ✔ | ✔ | ✔ | use |
| `std::print` | ✗ | ✔ | ✔ with libstdc++ 14 | avoid |
| `views::zip/enumerate/chunk_by` | ✔ | ✔ | ✔ | use |
| `std::ranges::to` | ✗ | ✔ | depends on lib | avoid in the baseline |
| `std::generator`, `std::mdspan`, `std::flat_map` | ✗ | partial | lib-dependent | avoid |
| Coroutines (C++20) | ✔ | ✔ | ✔ | serving only |
| deducing `this` | ✗ | ✔ | ✔ | avoid |

**Recommended baseline:** GCC ≥ 13.3 and Clang ≥ 18, both with libstdc++ ≥ 13. Revisit raising the baseline to GCC 14 at M01 ([Q] Q-01). CUDA 13 has no host-compiler constraint here because nvcc is not used.

**Verified locally (2026-12-19, M01-T01) [V]:** GCC 13.3.0 with `-std=c++23` reports `__cplusplus == 202100L` (GCC ≥ 14 reports `202302L`) and `__cpp_lib_format == 202110L` (the `202207L` ranges formatting needs GCC 14). C++23-mode assertions on this baseline therefore use `__cplusplus >= 202100L` / `__cpp_lib_format >= 202110L` (see `tests/unit/smoke_test.cc`).

**Verified locally (2026-12-19, M01-T02) [V]:** clang++-18 (18.1.3) with libstdc++ 13 **cannot use `<expected>`**: libstdc++ gates the header on `__cpp_concepts >= 202002L` while clang still reports `201907L`, so the include compiles to nothing. The smoke test therefore checks C++23 mode and `<format>` only. TSAN on WSL2 kernels additionally requires `vm.mmap_rnd_bits=28` (see §14.3).

### 14.6 C++20 language modules (separate evaluation) [P]

Not adopted (ADR-009). Reasons: GCC 13 module support is incomplete; CMake module scanning requires CMake ≥ 3.28 plus GCC 14 or Clang 16+ with Ninja ≥ 1.11, and is still fragile. clang-tidy and clangd support is immature. Abseil, nlohmann, yalantinglibs and the CUDA headers are header-based. Re-evaluate once the baseline compilers and tooling mature, as a post-1.0 refactor with no architectural impact.

### 14.7 Hardware-specific configurations [P]

| Device capability | Operator implementation | NVRTC target | Policy |
|---|---|---|---|
| 9.0 (H100/H200) | Shared or `sm90a` | `sm_90a` | Production, reference options |
| 8.0, 8.6, 8.9 | Shared or `sm80` | `sm_80`, `sm_86`, `sm_89` respectively | Experimental, functional tests only |

The directory name identifies the implementation family. Compile for the actual device. Require both `OPENINFER_ENABLE_SM80_KERNELS=ON` and `--dev-sm80-kernels` on SM 8.x and log a startup warning. Reject unsupported capabilities and disabled paths before loading weights. The flag cannot force SM80 on Hopper or bypass the Kimi H200 production profile. SM80 exercises Kimi only through small synthetic configurations.

---

## 15. Memory Management and Ownership Strategy

[P] unless marked.

### 15.1 Principles

- RAII for every resource: device memory, pinned memory, VMM handles and mappings, streams, events, modules, graphs, cuBLASLt handles and descriptors, NCCL comms, mmaps, threads.
- **Single owner, many non-owning views.** Owners: `DeviceBuffer`, `MappedBuffer`, `PinnedBuffer<T>`, `MmapFile`. Views: `TensorView`, `std::span`, `std::string_view`. `std::shared_ptr` only where ownership is genuinely shared: shard mmaps shared by `Tensor`s, immutable `Tokenizer`/`ChatTemplate` shared by HTTP handlers, `TokenStream` shared by handler and batcher.
- The reference `TensorView` holds `Arc<DevData>` [V]. In C++, transforms own their weight buffers, the arena owns scratch, and views are raw. This removes refcount traffic from the launch path and makes lifetimes structural.
- No allocation on the decode hot path in the steady state. Staging buffers, sample-slot tables, prefill-group vectors and penalty-history containers are preallocated (`reserve`) and reused (TD-07).

### 15.2 Device memory classes (preserve the reference choices [V])

| Class | API | Used for | Why |
|---|---|---|---|
| Stream-ordered pool | `cuMemAllocAsync`/`cuMemFreeAsync` | Most tensors and weights (`TensorView::calloc`) | Fast; ordered frees |
| Plain device | `cuMemAlloc` | Peer-mapped buffers when peer collectives are on (hidden states, tokens, arena), registered PD state including Qwen KV and recurrent regions (Mooncake registration) | Peer mapping / RDMA registration need non-pool memory |
| VMM mapped | `cuMemCreate` + `cuMemMap` + `cuMemSetAccess` | Hidden states for PP and the CPU-output arena; `alloc_map` | Cross-device access for PP handoff |
| Multicast | `cuMulticast*` | Peer collectives (when supported) | NVLink multicast |
| Pinned host | `cuMemHostAlloc` | `PromptParams`/`PrefillInstruction`/token staging, sample slots | Async HtoD/DtoH |

### 15.3 Lifetime and destruction-order rules (from the reference [V])

| Rule | Reference evidence | C++ enforcement |
|---|---|---|
| CUDA graphs destroyed **before** NCCL comms | `CudaPipeStage` field order comment | `GraphCache` member declared after `ContextSet` in `PipelineStage`; unit test with a destruction tracer |
| Graph eviction only after all contexts of the stage are synced | `needs_eviction` + `sync` | `GraphCache::EvictLru(SyncToken)` requires a token produced by `SyncAll()` |
| KV page/slot guards released before the executor | `Batcher.executor` declared last | `Batcher` member order; KV handles hold a pointer whose validity is asserted in debug builds |
| Mooncake manager drained before the executor frees registered arenas | `DisaggState` order and docs | `Batcher` owns `DisaggState` declared after the executor (destroyed first) + explicit `Shutdown()` |
| Pinned host staging must not be rewritten until all ranks finished their HtoD | `SampleSlotMap::synchronize_uploads`, `param_stream` waits | Same event protocol, wrapped in `StagingSlot` with `AcquireForWrite()` that waits on the per-rank completion events |
| Executor drop syncs all contexts; abort if disagg imports cannot drain | `Drop for CudaExecutor` | Destructor: `SyncAll()`; on failure with disagg → log + `std::abort()` (same safety semantics) |
| Peer-collective state built eagerly, outside graph capture | `CudaLoader::load` | Built in `ContextSet::Finalize()` before any capture |

### 15.4 Host memory

- Model weights are mmapped read-only and shared (`MAP_SHARED`, as the reference's `memmap2::Mmap::map` does; no huge-page advice, because `memmap2`'s `huge` is a no-op for file maps — ADR-016, corrected 2026-12-20. `MmapFile::Options::huge_pages` can request `MADV_HUGEPAGE` for a measured A/B). Weights are copied directly from the mmap to device. Page locking is optional per the reference.
- Request path: the body buffer is reserved at 512 bytes (as in the reference); token vectors are moved into `InferenceTask`; streams carry `uint32_t` tokens.
- Alignment: arena offsets are 128-byte aligned (reference `ARENA_ALIGNMENT`). Device ABI structs are `alignas` as in CUDA, with `static_assert`s.

---

## 16. Concurrency and Asynchronous Execution Model

### 16.1 Threads [P] (mirrors the reference [V])

```mermaid
flowchart LR
  subgraph IO[HTTP I/O threads x N default 8<br/>yalantinglibs coro_http]
    H1[handler coroutine]
    H2[handler coroutine]
  end
  subgraph MT[Model thread x1]
    B[Batcher::Forward loop]
    E[CudaExecutor]
  end
  subgraph RW[Per-rank launch workers x TP<br/>graph replay only]
    W0[rank0]
    W1[rank1]
  end
  subgraph LD[Startup only]
    NV[NVRTC compile thread]
    SL[stage/rank weight loaders]
  end
  H1 -- BoundedQueue cap 256, awaits capacity --> B
  B -- TokenStream push --> H1
  B --> E --> W0
  E --> W1
  B --> MW[Mooncake transfer worker]
  MW -- completion via control queue --> B
```

- **Model thread:** one `std::jthread` owns the `Batcher` and the executor and makes CUDA contexts current. Synchronous code only, with no coroutines (the GPU pipeline is driven by stream/event ordering, as in the reference).
- **HTTP threads:** a yalantinglibs I/O context pool. Handlers are coroutines. Tokenisation and template rendering run on the I/O thread, as in the reference (CPU-light) [I]. A configurable offload pool can be added if measurements show head-of-line blocking.
- **Startup:** NVRTC compile in parallel with weight loading. One loader thread per stage and per rank (`std::jthread`, joined; errors aggregated as Status).
- **Per-rank launch workers:** persistent threads replacing per-step `thread::scope` spawns (TD-06). A barrier per graph launch. This is benchmarked against the reference pattern before it is adopted as the default.
- **CPU output mode:** a fixed worker pool sized by `OPENINFER_CPU_OUTPUT_THREADS`.
- **PD worker.** Submit and poll transfers off the model thread. Only the model thread installs state or releases reservations after completion.

### 16.2 Cross-thread communication

| Channel | Type | Semantics (reference parity) |
|---|---|---|
| Admission | `BoundedQueue<InferenceTask>` capacity 256 | Handlers await `Send` when full. The batcher uses `TryRecv` when busy and `Recv` when idle. The owner calls `Close` to reject pending and new sends and drain accepted tasks. |
| Tokens | `TokenStream` (SPSC, unbounded) | Batcher `Push(token)` never blocks. Handler awaits. Producer destruction = end of stream. Consumer destruction → `IsClosed()` visible to the batcher (cancellation) |
| Disagg control | `BoundedQueue<ControlCommand>` capacity 256 | Separate queue so controls pass blocked admissions |

Coroutine bridge: `TokenStream` stores a `std::coroutine_handle` waiter plus its executor. `Push` posts a resume onto that executor (no cross-thread resume). This is implemented and tested in M02-T05 / M07-T02.

### 16.3 Cancellation, timeouts, backpressure, shutdown [P]

- **Cancellation:** client disconnect closes the `TokenStream` consumer side and the batcher drops the task at its next visit (FR-S10). Disagg orchestration keeps the reference rules (wait for the transfer before cancelling).
- **Timeouts:** the reference has none for standalone requests; none are added by default. Optional `--request-timeout` (new, off). Disagg keeps its 300 s deadlines.
- **Backpressure:** bounded admission (256). Tokens are unbounded per request (bounded by `max_tokens`).
- **Graceful shutdown (CC-2):** SIGINT/SIGTERM → stop accepting connections → close the admission queue after in-flight requests drain, or after `--shutdown-timeout` (default 30 s, [Q] Q-09) → the batcher finishes active tasks or drops them on timeout → executor `SyncAll()` → destruction in the documented order → exit 0. A second signal forces an immediate exit. PD processes must drain transfers before releasing registered memory, even when the request shutdown timeout expires (FR-D4).

### 16.4 Thread-safety annotations

Shared mutable state uses `absl::Mutex` with `ABSL_GUARDED_BY`. Everything owned by the model thread is documented as "thread-compatible, model-thread-only", with debug-only owner-thread checks (`DCHECK(OnModelThread())`).

---

## 17. Error Handling Strategy

[P] (ADR-002)

| Aspect | Policy |
|---|---|
| Recoverable errors | `absl::Status` / `absl::StatusOr<T>`. Propagate with `OPENINFER_RETURN_IF_ERROR` / `OPENINFER_ASSIGN_OR_RETURN`. Codes: `InvalidArgument` (bad config/request), `NotFound` (tensor/file), `FailedPrecondition` (unsupported topology/profile/GPU), `ResourceExhausted` (memory, pages), `Internal` (CUDA/NVRTC/cuBLASLt/NCCL failures, with the library error name), `Unavailable` (shutdown), `DeadlineExceeded` (disagg timeouts), `Cancelled` |
| Programming errors / invariants | `CHECK`/`DCHECK` (Abseil), mapping the reference `assert!`s that guard internal consistency (e.g. queue-state invariants, arena descriptor conflicts) |
| Exceptions | Project code does not throw (Google style). Third-party code that may throw (nlohmann/json parse, minja render, asio) is wrapped at adapter boundaries with `try/catch` → `Status`. Build with exceptions enabled; `-fno-exceptions` is not used because of the dependencies (documented deviation) |
| Why not `std::expected` | Available in GCC 13, but Abseil is already required. `absl::Status` adds canonical codes, payloads, GoogleTest matchers and matches Google style. Using one vocabulary avoids conversion layers. `std::expected` may be used locally in tight header-only utilities when no status code is meaningful |
| Hot-path cost | The `absl::Status` OK path is a single word with no allocation, acceptable per `Forward` call. Kernel launch helpers return Status. Per-launch overhead is measured in M10 |
| Mapping to HTTP | `chat::PromptError` → 400/500 as in FR-S8. Any other handler error → 400 "Bad request" (reference parity), logged with the request id |
| Mapping to process | Startup errors → log + exit code 1 (CC-1). Executor runtime errors → the batcher returns the error → the server logs and exits non-zero (reference parity: the model thread error ends the server) |
| CUDA error context | Every wrapper call site attaches the operation and kernel name (`absl::Status` message prefixes) |

---

## 18. Hardware Backend and Portability Strategy

### 18.1 Facts [V]

- Kernels target only `sm_90a` (WGMMA, TMA, clusters, `__cluster_dims__`, mbarriers) and rely on Hopper features. The Kimi path additionally assumes H200 and NVLink peer access.
- There is no CPU backend, except the optional host-side LM head and sampling (`INFIRE_CPU_OUTPUT`).

### 18.2 Operator-first CUDA organisation and NVRTC (ADR-001)

**Source ownership.** Keep `infire/` at the frozen commit. In the C++ tree, extract each operator from `inference.cu` and its headers into `kernels/ops/<family>/` (Section 9). Keep reusable implementations such as SiLU with their operator. Put cross-operator utilities such as block reductions in `common/`. Only low-level hardware primitives belong in `arch/<sm>/`. Preserve attribution and third-party notices.

**Specialisation.** Start with one implementation when the same code compiles and passes on both targets. Use a suffix such as `rope_scatter_sm80.cuh` for a small variant. Use local subdirectories such as `ops/attention/{sm80,sm90a}/` when a variant spans files. Keep Hopper-only PTX, cluster helpers and TMA types out of shared headers. Preserve the reference SM90a arithmetic order, synchronisation, PTX, name expressions and launch configuration during extraction.

**Dispatch.** The engine boundary stays `engine::ModelExecutor`. For each required operator the launcher resolves a compatible specialisation or shared implementation at plan time. A missing implementation is a startup error naming the operator and device. The scheduler, executor, arena layout, KV geometry, graph logic and stream/event ordering stay shared. Only launchers translate the tensor views into raw pointers or tensor maps and configure hardware-specific launch attributes.

**Compilation.** Source file boundaries are independent of NVRTC compilation units. Begin with one thin `modules/*.cu` entry point per selected architecture that includes the applicable operator headers. Keep kernel bodies in `ops/`. Compile once per required set of specialisations, with the device target from Section 14.7, `PAGE_TOKENS=64` and the reference SM90a options. Lower peer symbols only when enabled. Measure cold start before splitting compilation into groups such as dense, attention, sampling, MoE, MLA and collectives. Keep a per-device registry mapping each requested name to its module and function.

**Migration checks.** Maintain `kernels/ops/manifest.json` mapping each migrated reference file and symbol to its operator, implementation paths and contract tests. Identify new Qwen operators by checkpoint specification and numerical oracle. Mark new SM80 variants explicitly. CI checks the frozen reference, missing or duplicate mappings, unresolved includes, and SM90a-only dependencies in the SM80 compilation unit. Validate SM90a results against launch fixtures and the reference on Hopper (Section 20). Splitting files can change generated code, so compare register usage and timings when regressions appear. Source and cubin hashes serve as diagnostics across the two trees.

**Optional cache (post-parity, TD-10).** Key each cubin by virtual source paths and transitive contents, requested names, defines, compiler options, NVRTC and driver versions, and target architecture. Test cache hits against a fresh compilation of the same inputs.

**Device setup.** Select GPUs by ordinal `p*tp + t` within `CUDA_VISIBLE_DEVICES`. Follow the reference memory reserve policy and enable peer access before allocation where applicable. Log device names, compute capabilities, selected implementations, memory, peer matrix and NCCL version at startup.

**Platform.** Linux x86-64 is the primary target. Building on aarch64 (Grace-Hopper) with system CUDA remains unverified [I].

### 18.3 SM80 functional validation (ADR-014)

SM80 is an experimental implementation for T1/T2. It exercises the production host stack before Hopper access is available. Section 14.7 defines the build and runtime switches. Only Hopper runs count towards reference parity and performance.

Each operator contract in `kernels/contracts/` describes input and output shapes, strides, aliasing, scratch space, numerical tolerances and side effects. Both implementations use the same `PromptParams`, `PrefillInstruction` and KV page layouts. Tests check integer fields, page writes and sampled slots exactly, and compare floating-point values with a CPU fp32 oracle (Section 20.3).

| Stage | Operator family | SM80 implementation |
|---|---|---|
| M10 shared | Batch, embedding, activation, GEMV, sampling | Extract and test `merge_params_prefill`, `gather_embeddings`, `silu`, `gemv_decode_bf16`, RoPE helpers and `scatter_sampled_tokens`. Use cuBLASLt for dense projections, residual accumulation and LM head. |
| M10 single GPU | `merge_params` | Preserve predecessor reads before writes when slots alias. Use staged updates if needed. Test continuations, token relay and page assignment. |
| M10 single GPU | `rmsnorm`, `rmsnorm_reg`, `peer_reduce_rmsnorm` | Use block reductions with fp32 accumulation. A single rank still writes both the residual and normalised outputs. |
| M10 single GPU | `rope_scatter_fused` | Rotate Q in place and K on write. Store K/V through raw pointers using the existing page table, layer offsets and strides. Llama 3 selects this fused path. |
| M10 single GPU | Paged attention | Share an online softmax implementation across decode and causal prefill. Handle GQA, non-contiguous pages, variable lengths, nonzero prefixes and mixed batches. |
| M10 single GPU | `sample` | Start with greedy argmax and deterministic ties, then temperature, penalties, top-k, top-p and seeded draws. Respect `skip_sampling` and update both tokens and `params.token`. |
| M10 Qwen MoE | Gated attention, DeltaNet, routing and shared experts | Compare chunked and recurrent updates to a scalar oracle. Test top-k routing and weighted recombination with per-expert BF16 GEMMs. |
| M12 multi-GPU | Distributed sampling and reductions | Implement `sample_topk` and `sample_merged`. Use NCCL for collectives and separate RMSNorm when needed. |
| M14 synthetic Llama 4 | Chunked attention, NoPE, QK norm, MoE | Add standalone K/V scatter, chunk boundaries and temperature tuning. Test shared routing and shuffle helpers. Run BF16 GEMMs per expert. |
| M19 synthetic Kimi | MLA, INT4 MoE, FP8 | Use a single latent decode path, materialise K/V for prefill and dequantise INT4 for BF16 GEMMs. Emulate E4M3 conversion on SM 8.0/8.6 when testing FP8 formats. |

Validate WGMMA/TMA kernels, MLA split profiles, Marlin schedules, FP8 FA3 and peer/multicast optimisations on Hopper. Keep unsupported production profiles disabled on SM80.

### 18.4 Hardware tiers and validation ladder [P]

| Tier | Hardware (examples) | Kernels | Disagg transport | Used for | Not used for |
|---|---|---|---|---|---|
| T0 | CPU only (local) | — (mock/fake executors) | Fake engine | Host modules, scheduler, serving, protocol logic | Anything on a GPU |
| T1 | Local RTX 4080 SUPER (SM 8.9, 16 GB) | SM80 | TCP (loopback, 2 processes on one GPU) | Functional GPU validation; reduced Qwen MoE and small dense checkpoints that fit; test-profile disaggregation | Parity with the reference, performance |
| T2 | Rented RTX 3080 Ti / 4090 (×1–2) or A100 40/80 GB (×1–2) | SM80 | TCP (2 GPUs or 2 hosts) | Qwen operator and state checks, TP2/PP2 + NCCL, two-device disaggregation | Parity with the reference, performance |
| T3 | 1–4× H100/H200 | SM90a | (optional) RDMA, test profile | Qwen generation and sharding checks, Llama 3/4 numerical checks; kernel tests; first performance baselines | Kimi production profiles |
| T4 (target) | H200 nodes sized per checkpoint, two nodes for PD | SM90a | RDMA | Qwen release qualification and production PD, then the Kimi profile in M19 | — |

Promotion rule: a feature moves to the next tier only after its tests pass on the current tier where applicable. Bugs found on T3/T4 that a T1/T2 test could have caught get a regression test at the lowest tier able to reproduce them.

---

## 19. Performance and Optimization Strategy

### 19.1 Performance-sensitive components (identified) [V/I]

| Component | Why sensitive | Reference evidence | Rewrite approach |
|---|---|---|---|
| GPU kernels (attention, GEMM, MoE, sampling, collectives) | > 95 % of step time at load [I] | `kernels/ops/`, cuBLASLt | Check SM90a launch parameters and measure each extracted operator against the reference |
| Decode step host overhead (submit, graph lookup/launch, retirement) | Bounds TPOT at small batch | Comments on `cuGraphLaunch` costing ~0.5–2 ms per 1.6k-node graph and per-rank threads (`CudaPipeStage::forward`) | Preallocated staging, persistent launch workers, no per-step heap allocation |
| CUDA graph capture/replay | Removes the launch-latency floor | `graph_handler.rs` | Same keys and policy |
| Scheduler `Forward` | Per step, O(active tasks) | `batcher.rs` | Same algorithm; avoid `penalty_tokens` clones (TD-07) |
| Prefill chunking / batch tokens | TTFT vs TPOT trade-off | `MAX_BATCH_TOKENS=4096` comment (302.9 vs 254.4 tok/s) | Same default; configurable |
| Memory planner / KV capacity | Concurrency limit | Cache sizing in `CudaExecutor::new` | Identical formula |
| Tokenisation / detokenisation | Request admission latency; per-token streaming | `encode_fast`, `step_decode_stream` | Native BPE with caching; benchmark vs HF |
| SSE serialisation | Per-token CPU on I/O threads | `sse.rs` | Pre-sized buffers; avoid JSON DOM per token (direct `std::format` with JSON string escaping) |
| Model load and NVRTC compile | Cold start | parallel loaders + compile thread | Same parallelism; optional cubin cache |
| Host↔device transfers | Params HtoD, tokens DtoH, PP handoff | pinned buffers, `hs_stream` | Same streams/events; zero-copy pinned staging |

### 19.2 Metrics [P]

End-to-end latency, TTFT, TPOT, inter-token latency (ITL), output tokens/s, requests/s, P50/P95/P99 of TTFT/ITL/E2E, GPU SM utilisation and memory (DCGM / `nvidia-smi dmon`), host CPU utilisation per thread, host RSS, device memory (model / arena / KV pages, from the startup log), allocations per step (heap profiler in benchmarks), step-time breakdown (NVTX + Nsight Systems), graph cache hit rate, scheduler time per step, batch composition (diagnostics counters). For PD record transfer bytes by state type, reservation wait, handoff latency, time to first streamed token and outstanding transfers after drain.

### 19.3 Baseline-first methodology [P]

1. **Baselines** Pin a compatible SGLang or vLLM version and run the same prompts on each supported checkpoint. Match hardware, precision, topology, decoding settings and load. Record TTFT, TPOT, throughput and peak memory. Compare OpenInfer PD to standalone with the GPU allocation of each role reported. Use M00-T04 for Infire paths that can run on the same hardware.
2. **Hopper environments.** E1 covers Llama-3.1-8B TP1 and E2 covers Llama-4-Scout TP4 and PP4. E3 covers the Qwen matrix on H200, including two RDMA-connected nodes for PD. Reserve E4 for Kimi in M19 after verifying the checkpoint fits its locked profiles. Record driver, CUDA, NCCL, clocks and topology. SM80 timings do not qualify for release.
3. **Workloads** (fixed seeds, generated once, stored as JSONL fixtures):
   - W1 single-stream latency: prompt 128 / output 256, temperature 0.
   - W2 throughput sweep: concurrency {1, 8, 32, 64, 128, 256, 512}, prompt 1024 / output 256.
   - W3 long-context prefill: 8k, 32k, (128k if supported) prompt / output 64.
   - W4 mixed realistic: ShareGPT-like length distribution, Poisson arrivals at several QPS.
   - W5 correctness-under-load: needle-in-haystack at three needle positions with concurrency 32.
   - W6 PD handoff under load, with short and long prompts, page boundaries and cancellations. Compare with standalone W1–W5. Repeat for Kimi only in M19.
4. **Procedure:** clean GPU state (no stale servers), warm-up (graph capture and NVRTC excluded from measurements), ≥ 5 repetitions, report median and IQR, keep raw records (`bench/results/`, gitignored as in the reference). Compare completed-request throughput and validated steady-decode metrics, never internal enqueue timings (reference `AGENTS.md` rule).
5. **Levels:** (a) kernel microbenchmarks (CUDA events; C++ vs the reference test harness numbers), (b) executor step benchmarks (direct `Forward` loop with synthetic batches; C++ vs the Rust harness calling `new_cuda_executor`), (c) scheduler/host benchmarks (CPU-only, Google Benchmark vs the Rust harness), (d) end-to-end HTTP (a shared load generator against both servers).

### 19.4 Acceptance thresholds (proposed, [Q] Q-13) [P]

The reference ratios below apply to comparable Infire workloads. For model serving, compare with SGLang or vLLM and freeze per-profile throughput, TTFT, TPOT, ITL, handoff latency and memory budgets before the M17 campaign (Q-13). Require every agreed budget to pass for standalone and PD. Report the cross-engine measurements separately.

| Metric | Parity gate (before any optimisation claim) |
|---|---|
| Output tokens/s (W2, each concurrency) | ≥ 98 % of the reference median |
| TTFT P50 / P99 (W1, W4) | ≤ 102 % / ≤ 105 % of the reference |
| ITL P50 / P99 | ≤ 102 % / ≤ 105 % |
| Peak device memory / KV page count | KV pages ≥ the reference; total ≤ the reference + 1 % |
| Cold start (load + compile) | ≤ 110 % of the reference (≤ 100 % with the cubin cache, if adopted) |
| Host CPU per decode step (scheduler + submit) | ≤ the reference |

### 19.5 Optimisation backlog (post-parity, each needs a benchmark proving benefit) [P]

Persistent per-rank launch workers (TD-06). Removal of per-step allocations (TD-07). Cubin cache (TD-10). SSE serialisation without a DOM. Tokenizer word cache tuning. NUMA pinning of the model thread and I/O threads. `cudaGraphExecUpdate` for near-miss decode shapes (the reference has `CapturedGraph::update` but does not use it [V]). Optional host-swap eviction (TD-19, behaviour change; requires approval).

---

## 20. Testing and Validation Strategy

### 20.1 Test pyramid and labels [P]

| Level | Framework | Label | Runs on | Examples |
|---|---|---|---|---|
| Unit (host) | GoogleTest/GMock | `unit` | any CPU (CI, local) | bitset, RNG, config, safetensors, tokenizer, chat, page manager, KV geometry, memory planner, BatchInfo, GraphCache LRU, batcher, schema, SSE |
| Unit (GPU) | GoogleTest | `gpu` | SM90 | CUDA wrappers, kernel launchers vs CPU references, arena |
| Unit and integration (SM80) | GoogleTest | `gpu_sm80` | SM 8.0/8.6/8.9 | Shared operator contracts, CPU oracles, CUDA wrappers, executor, graphs, TP/PP where available |
| Integration (host) | GoogleTest | `integration` | CPU | Batcher + MockExecutor; HTTP server + FakeExecutor |
| Integration (GPU) | GoogleTest | `gpu`, `multi_gpu` | 1–8 Hopper | executor contract suite; layer/stage tests; TP/PP |
| End-to-end | GoogleTest + scripts | `model` | Hopper + checkpoints | golden prompts, penalties, needle-in-haystack (ported from `infire-server/src/main.rs`), Python tests |
| End-to-end (SM80) | GoogleTest + scripts | `model_sm80` | SM 8.x + checkpoints | Teacher-forced logits vs Hugging Face Transformers and needle tests |
| Differential | GoogleTest + Rust harness | `differential` | CPU (fixtures) / GPU (live) | tokenizer, chat render, RNG, config, schema, batch traces, HTTP responses, greedy token streams |
| Stress / soak | custom | `slow` | CPU/GPU | 24 h load with random disconnects; memory leak checks (device free memory before = after) |
| Performance | Google Benchmark + load generator | `perf` | CPU / Hopper | Section 19 |

GPU tests run one at a time (e.g. `ctest -j1 -L '^gpu$'` on Hopper or `ctest -j1 -L '^gpu_sm80$'` on A100), mirroring the reference's mandatory `--test-threads 1`.

### 20.2 Reference-driven differential testing [P]

**Reference harness** (`reference/harness/`, a new Rust workspace outside `infire/` that depends on the reference crates by path; the reference source is not modified):

1. **Fixture generators (CPU):** `tokenizer` (encode/decode/stream-decode on corpora), `chat` (minijinja renders with a fixed date), `rng` (ChaCha20 + `random_range` vectors), `config` (`ModelConfig` debug dumps), `rope` (`compute_rope_factors` requires crate-private access → reimplement as a doc-referenced copy **or** compare through the f32 values logged by the reference; [Q] Q-14), `schema` (parse/serialize round-trips), `batch_traces` (drive `openinfer_server::batcher::Batcher` with a scripted executor implementing the public `ModelExecutor` trait; record every submitted batch and every emitted token).
2. **Fake-executor HTTP server (CPU):** wire `openinfer_server::service::InfireService` + `Batcher` + a deterministic fake executor (the token is a hash of (prompt, step)), as `main.rs` does. The C++ server runs with the same fake algorithm, and both receive the same request corpus.
3. **Rust comparisons** Preserve exact assertions for deterministic shared operators, scheduler decisions and protocol fixtures. Keep Rust token streams for diagnosis. Cross-engine text and RNG sequence equality are outside release criteria.
4. **Model comparisons** Use `tools/diff_engines/` with pinned Transformers fixtures for layer outputs, routing and prompt IDs, and SGLang or vLLM for generation. Fix templates, token IDs, precision, decoding settings, stop rules and context length. Record versions, checkpoint hashes and the first differing token. Feed identical prefixes to both implementations when investigating drift.

### 20.3 Numerical correctness and tolerances [P]

| Test | Comparison | Tolerance |
|---|---|---|
| Kernel unit tests | GPU vs CPU reference (as in the reference tests) | The reference `compare_vecs_relative`: rel ≤ 0.06 **or** abs < 0.002 (per-test overrides as in the reference) |
| Same-kernel parity (C++ vs Rust launch, same inputs) | Device buffer bytes | **Bit-exact** for deterministic SM90a kernels with the same launch and inputs. Investigate differences even if cubin hashes differ |
| RoPE factors, YaRN concentration | f32 | Bit-exact |
| Teacher-forced decoding vs Transformers | Per-step logits and top-1 on the same prompt and continuation IDs | Primary numerical check. Set error bounds and top-1 thresholds per checkpoint and dtype before the run. Inspect near ties and the first divergent step. |
| Greedy generation vs SGLang or vLLM | Top-1 agreement, matching prefixes, finish reasons and semantic checks | Report sequence agreement and explain discrepancies against the teacher-forced baseline. Require the numerical and semantic checks to pass. |
| Stochastic sampling | Fixed logits and independently computed probabilities after temperature, penalties, top-k and top-p | Check legal support and empirical frequencies over many seeds with a predeclared sample count and statistical tolerance. Compare distributions across engines. |
| Seeded OpenInfer replay | Same inputs, seed, backend, precision and execution conditions | Exact token IDs and sampling positions. Test request isolation and replay after eviction. |
| Semantic checks | Needle retrieval and fixed prompt suite | Check expected facts and stop behaviour. |
| CPU output mode | Host projection and sampling | Apply the same logits, greedy and distribution tests. |
| SM80 operator contracts | GPU vs CPU fp32 oracle | Use the kernel tolerances above. Verify discrete outputs and side effects exactly on deterministic fixtures. |
| SM80, small real model (e.g. Llama-3.2-1B/3B) | vs HF transformers (bf16) | Per-step top-1 agreement ≥ 99 % over the prompt set during teacher-forced decoding; logits max-abs error within a documented bound; needle test passes |
| SM80 vs SM90a, same host code | Token IDs | Not required to match (different kernels); both must meet their own oracle |
| PD vs standalone, identical numerics and schedule | State at handoff, logical sampling position, token IDs, finish status and usage | Exact for deterministic fixtures, including seeded sampling. For different reduction orders, also compare each topology to its model oracle. |

### 20.4 Concurrency, memory-safety and lifetime tests [P]

- TSAN host builds for `BoundedQueue`, `TokenStream`, the coroutine bridge, the HTTP server with concurrent clients, and the model thread start/stop.
- ASAN/UBSAN for all host tests. `compute-sanitizer` nightly on GPU unit tests.
- Lifetime tests: a destruction-order tracer for `PipelineStage` (graphs before comms) and for `Batcher` (KV handles before the executor). Device free memory after creating and destroying an executor equals the value before (± the driver pool watermark, after `cuMemPoolTrimTo`).
- Leak/soak: a 24 h FakeExecutor HTTP soak (stable RSS) and a GPU soak with random disconnects (stable KV page count when idle).

### 20.5 Error handling and failure-recovery tests [P]

Malformed JSON → 400. Empty prompt → 400. `max_tokens=0` → 400. Context exceeded → 400 with a usage body. Template render error → 500. Admission queue full → backpressure (latency, not errors). Client disconnect mid-stream → task removed and pages freed. Executor `Forward` error → server exits non-zero with a logged status. Missing tensor / wrong shape → startup error message. Invalid env var → startup error naming the variable. Disagg: the timeout, cancel and abort paths (ported tests).

### 20.6 Golden and regression assets [P]

- `tests/data/`: copies of the mock bundles, the `chat_template_llama3.jinja`, the haystack text (with its Gutenberg license note), and the request corpus.
- `tests/golden/`: JSON fixtures produced by the harness, versioned with the reference commit hash. A regeneration script and a review rule (fixture changes require a stated reason).
- Golden texts for the reference e2e prompts (exact strings in `infire-server/src/main.rs` tests).

### 20.8 Hardware validation ladder [P]

1. **T0 (CPU).** Exercise the host contracts, including paired requests, state layouts and failed transfers.
2. **T1/T2 (SM80):** kernel contract tests, executor contract suite, small-model end-to-end tests against HF, multi-GPU functional tests, test-profile disaggregation over TCP. **Exit gate for spending Hopper time** on the same feature.
3. **T3 (Hopper).** Verify Qwen operators and generation, shared launch fixtures and shared deterministic Rust contracts.
4. **T4 (H200 + RDMA).** Require production PD and performance sign-off for Qwen in M16–M18. Repeat the Kimi-specific standalone and PD checks in M19.

### 20.7 Per-module acceptance (summary) [P]

Every module's acceptance criteria are in Section 10. Global rules: zero failing tests in its label set, sanitizer-clean, clang-tidy-clean, coverage ≥ 85 % lines for host modules (measured with `gcov`/`llvm-cov`; GPU modules are exempt), and documentation of the public headers.

---

## 21. Step-by-Step Implementation Roadmap

### 21.1 Ordering rationale [P]

1. **M00–M07, host foundations.** Use the pinned Rust fixtures for shared behaviour. Start M03 with Qwen metadata and profiles. Exercise PD reservation, transfer and cancellation in the same engine, scheduler and HTTP tests as standalone inference.
2. **M08–M11, first model.** Bring up the 2026 Qwen MoE operators and single-GPU executor. Require a real GPU handoff in M11. Run the separate Rust GPU baseline work when hardware is available.
3. **M12–M16, scale and compatibility.** Scale the 2026 MoE path first, then cover Qwen3 MoE and dense. Qualify Qwen RDMA directly after M13, in parallel with Infire model validation (M14) and optional Python work (M15).
4. **M17–M18, Qwen and infrastructure acceptance.** Require both the family test matrix and production PD. Close the release checklist before any Kimi implementation.
5. **M19, final phase.** Add Kimi-specific operators, state layout and locked profiles. Repeat numerical and performance validation with full weights in standalone and disaggregated OpenInfer deployments.

Every task leaves the tree building and its tests green (global DoD, Section 24).

### 21.2 Task template

Each task lists: **Objective · Scope · Prerequisites · Original refs · New files · Approach · 3rd-party · Deliverables · Tests · Performance · Acceptance · Risks/Mitigation · DoD**. "Global DoD" refers to Section 24.2.

---

### M00 — Baseline and Reference Harness

#### M00-T01 — Freeze the reference and run its CPU-only test suites
- **Objective:** Establish an immutable, reproducible reference and confirm which reference tests pass without a GPU.
- **Scope:** Record the reference commit (`eab0079`), `Cargo.lock`, toolchain (`rustc 1.100.1`), and the untracked `TODO.md`. Run `cargo test` for the CPU-only tests: `infire-server` batcher/schema/lib tests, `infire` `arch`/`graph_handler`/batch-profile/`mla_split_mode` tests, `infire-model-bundle` tests.
- **Prerequisites:** User approval of this roadmap. Network access for `cargo fetch` (this downloads crates into `~/.cargo`, which requires approval because it installs dependencies).
- **Original refs:** `infire/Cargo.toml`, `Cargo.lock`, the test modules listed in Section 3.14.
- **New files:** `docs/reference/BASELINE.md` (commands, versions, pass/fail list), `tools/reference/run_cpu_baseline.sh` (reproduction script).
- **Approach:** Build in a separate `CARGO_TARGET_DIR` outside `infire/` so the reference tree stays untouched. Run with `--test-threads 1`. Tests that need CUDA libraries at link/load time are listed as GPU-only.
- **3rd-party:** None (Cargo).
- **Deliverables:** BASELINE.md with the exact commands and results.
- **Tests:** n/a (observational).
- **Performance:** n/a.
- **Acceptance:** Every CPU-only reference test result is recorded. `git -C infire status` shows no changes other than the pre-existing untracked `TODO.md`.
- **Risks/Mitigation:** Crates that link CUDA (`cudarc` dynamic loading) may need CUDA at build time → use `dynamic-loading` (already enabled) or a CUDA container.
- **DoD:** Global DoD + BASELINE.md reviewed.

#### M00-T02 — Reference harness for CPU golden fixtures
- **Objective:** Generate golden fixtures from the reference for differential testing of host modules.
- **Scope:** `reference/harness` Rust workspace with path dependencies to `../infire/*`. Subcommands: `tokenizer`, `chat`, `rng`, `config`, `schema`, `batch-traces`, `kernel-launch-table` (static extraction of launch tuples from the reference source for representative shapes; documentation-backed where private).
- **Prerequisites:** M00-T01.
- **Original refs:** `tokenizers` usage, `schema.rs`, `rand_chacha`, `model_config.rs`, `batcher.rs` (public `Batcher`), `lib.rs` (`ModelExecutor` trait).
- **New files:** `reference/harness/{Cargo.toml,src/*.rs}`, `tests/golden/**/*.json`, `tools/regen_golden.sh`.
- **Approach:** Use only public APIs. Wherever a private function is needed (`compute_rope_factors`, `mla_split_profile`), test through observable behaviour or port the reference unit-test expectations literally ([Q] Q-14).
- **3rd-party:** Rust crates already in `Cargo.lock`.
- **Deliverables:** Fixtures for: RNG (≥ 10 seeds × 10k draws, plus `seed_from_u64` state words), tokenizer encodes for the corpora (haystack, golden prompts, unicode edge cases, random bytes) for every available tokenizer, stream-decode chunk sequences, chat renders (fixed date injected), config dumps for the mock bundles and synthetic Llama 3.1/4/Kimi configs, schema parse results, and ≥ 30 scripted batcher scenarios (traces).
- **Tests:** Harness self-tests: determinism, so regenerating twice gives identical bytes.
- **Performance:** n/a.
- **Acceptance:** The fixtures are committed, deterministic and documented with the reference commit hash.
- **Risks/Mitigation:** Date-dependent templates → inject a fixed `date_string` through the template context in both implementations. The tokenizer for Kimi may be unavailable without the checkpoint → mark as pending ([Q] Q-04).
- **DoD:** Global DoD + fixture README.

#### M00-T03 — GPU golden outputs from the reference
- **Objective** Capture reproducible Infire behaviour for debugging shared paths. Use Section 20.3 for model acceptance.
- **Scope:** Greedy and seeded token streams for a 50-prompt set (golden prompts, haystack variants, multilingual, long contexts) on Llama-3.1-8B TP1. Llama-4-Scout TP4 and PP4. Capture Llama 3 TP/PP and Mistral cases for M14. Kimi GPU fixtures belong to M19. Startup log lines (memory, "cache pages N"). Run the reference e2e suite (`e2e_llama3_basic`, `e2e_llama3_penalties`, `e2e_llama3_needle_in_haystack`) and record the results.
- **Prerequisites:** M00-T01, Hopper access ([Q] Q-03), model checkpoints ([Q] Q-05).
- **Original refs:** `infire/tests/inference.rs`, `infire-server/src/main.rs` tests.
- **New files:** `reference/harness/src/gpu_golden.rs`, `tests/golden/gpu/<model>/<topology>/*.jsonl`.
- **Approach:** Use the harness with `new_cuda_executor` + `Batcher`. Keep concurrency patterns deterministic (scripted admission order).
- **Deliverables:** Token-stream fixtures + environment manifest (GPU, driver, CUDA, NCCL, checkpoint hashes).
- **Tests:** Run twice to confirm determinism of the greedy streams on the same node.
- **Acceptance:** Two runs are identical. Every configuration has a recorded manifest.
- **Risks/Mitigation:** Non-determinism under TP (NCCL reduction order) → record repeat-run variability and use exact comparison only where it is stable.
- **DoD:** Global DoD + manifest committed.

#### M00-T04 — Performance baseline of the reference
- **Objective:** Reproducible performance numbers for Section 19 comparisons.
- **Scope:** Workloads W1–W5 on E1–E2. A load generator (C++ or Python, shared by both implementations) and a raw-results format.
- **Prerequisites:** M00-T03.
- **Original refs:** `infire-py/examples/benchmark.py`, `AGENTS.md` benchmark rules.
- **New files:** `benchmarks/loadgen/` (tool), `benchmarks/workloads/*.jsonl`, `docs/perf/BASELINE.md`.
- **Approach:** Section 19.3 procedure. Nsight Systems traces for one decode-heavy and one prefill-heavy run.
- **Deliverables:** Baseline tables (median/IQR), raw records (outside git), traces.
- **Tests:** Repeat-run coefficient of variation < 3 % for throughput metrics (otherwise investigate the noise sources).
- **Performance:** This task *is* the baseline.
- **Acceptance:** Baseline document reviewed and the thresholds in Section 19.4 confirmed ([Q] Q-13).
- **Risks/Mitigation:** Shared or noisy machines → dedicated nodes, locked clocks.
- **DoD:** Global DoD + reviewed BASELINE.md.

---

### M01 — Build Foundation

#### M01-T01 — Repository layout and top-level CMake
- **Objective:** A minimal buildable C++23 project skeleton next to the reference.
- **Scope:** Root `CMakeLists.txt`, `cmake/` modules (options, warnings, layering check), the directory tree from Section 9 with empty module libraries, one trivial smoke test.
- **Prerequisites:** Roadmap approval. Q-10 (location/naming) resolved.
- **Original refs:** n/a.
- **New files:** `CMakeLists.txt`, `cmake/OpeninferOptions.cmake`, `cmake/OpeninferWarnings.cmake`, `cmake/CheckLayering.cmake`, `src/openinfer/*/CMakeLists.txt`, `tests/CMakeLists.txt`.
- **Approach:** Target-per-module, `OPENINFER_ENABLE_CUDA` auto-detection, standard C++23 without extensions.
- **3rd-party:** None yet (the smoke test uses plain `main`, or waits for M01-T03).
- **Deliverables:** `cmake --preset host-gcc-debug && cmake --build && ctest` succeeds locally.
- **Tests:** Smoke test.
- **Acceptance:** Builds with GCC 13.3 locally, without CUDA.
- **Risks/Mitigation:** Directory naming conflicts with `infire/` → resolved by Q-10.
- **DoD:** Global DoD.

#### M01-T02 — Toolchain, presets, formatting, static analysis, sanitizers
- **Objective:** A uniform developer experience and quality gates.
- **Scope:** `CMakePresets.json` (Section 14.2), `.clang-format` (Google), `.clang-tidy`, `cmake/Sanitizers.cmake`, a ccache hook, a dev container / setup script listing the required packages (clang-18+, clang-format, clang-tidy, CUDA 13 toolkit for CUDA presets).
- **Prerequisites:** M01-T01. Approval to install the toolchain packages.
- **New files:** `CMakePresets.json`, `.clang-format`, `.clang-tidy`, `cmake/Sanitizers.cmake`, `tools/dev/setup_ubuntu.sh`, `docs/DEVELOPING.md`.
- **Approach:** Presets for host/cuda × gcc/clang × build types; sanitizer presets host-only.
- **Deliverables:** All host presets configure and build.
- **Tests:** The smoke test under ASAN/UBSAN/TSAN presets.
- **Acceptance:** `clang-format --dry-run --Werror` and clang-tidy pass on the skeleton.
- **Risks/Mitigation:** clang is missing locally → document the install step. GCC-only presets keep working meanwhile.
- **DoD:** Global DoD.

#### M01-T03 — Third-party submodules (approved set)
- **Objective:** Vendor the approved dependencies reproducibly.
- **Scope:** Add submodules (Abseil, GoogleTest, Benchmark, CLI11, nlohmann/json, minja, yalantinglibs; the tokenizer uses an offline Cargo source archive; nanobind later in M15; Oniguruma dropped by the ADR-006 revision), `third_party/VERSIONS.md`, `third_party/LICENSES/`, `cmake/ThirdParty.cmake` per Section 13, and the submodule-initialised check. Use the tokenizer bridge lockfile and `cargo vendor` to prepare the offline source archive.
- **Prerequisites:** M01-T01. Library decisions in Section 12 approved.
- **New files:** `.gitmodules`, `third_party/*`, `cmake/ThirdParty.cmake`, `THIRD_PARTY_NOTICES.md` (including the reference notices).
- **Approach:** Pin to release-tag commits; disable upstream tests/installs; check for a single GoogleTest and a single JSON library.
- **Deliverables:** Libraries link in a test target (`absl::status`, `GTest::gtest_main`, …).
- **Tests:** A "third-party smoke" test that uses each library once.
- **Performance:** Measure the clean-build time impact (record it).
- **Acceptance:** Clean clone + `git submodule update --init --recursive` + build works offline afterwards. VERSIONS.md complete.
- **Risks/Mitigation:** yalantinglibs CMake exports and C++ standard flags → isolate in an interface target. minja has no tags → pin a reviewed commit.
- **DoD:** Global DoD + license review.

#### M01-T04 — Continuous integration pipeline
- **Objective:** Automated gates per change.
- **Scope:** The CI stages from Section 14.4 (host stages now; GPU stages defined but enabled when runners exist). Frozen reference, operator manifest and module dependency checks (active from M10).
- **Prerequisites:** M01-T02, M01-T03.
- **New files:** `.github/workflows/*.yml` (or the chosen CI system), `tools/ci/*.sh`.
- **Deliverables:** Green pipeline on the skeleton.
- **Tests:** Deliberately failing format/tidy/test changes are blocked.
- **Acceptance:** All host stages run in < 20 min.
- **Risks/Mitigation:** CI system unknown → [Q] Q-15. Scripts stay CI-agnostic.
- **DoD:** Global DoD.

#### M01-T05 — CUDA toolkit discovery and the host-only build mode
- **Objective:** Clean separation of GPU and host builds.
- **Scope:** `find_package(CUDAToolkit 13.0)`, `FindNCCL.cmake`, an `OPENINFER_ENABLE_CUDA` gate, and the layering check that host targets never link CUDA.
- **Prerequisites:** M01-T01.
- **New files:** `cmake/FindNCCL.cmake`, `cmake/Cuda.cmake`.
- **Deliverables:** `host-*` presets build without CUDA. `cuda-*` presets configure in a CUDA 13 container.
- **Tests:** A configure test in both modes (CI).
- **Acceptance:** The layering check fails if a host target links `CUDA::*`.
- **Risks/Mitigation:** None significant.
- **DoD:** Global DoD.

---

### M02 — Base Utilities

#### M02-T01 — Status macros, logging and CHECK policy
- **Objective:** The error and logging foundation (ADR-002, CC-4).
- **Scope:** `OPENINFER_RETURN_IF_ERROR`, `OPENINFER_ASSIGN_OR_RETURN`, a status-with-context helper, logging initialisation (absl log, stderr sink, level flag), and the `CHECK`/`DCHECK` guidelines in `docs/CODING.md`.
- **Prerequisites:** M01-T03.
- **Original refs:** `InfireError`, `CudaJitError`, `println!` usage.
- **New files:** `src/openinfer/base/status_macros.h`, `logging.{h,cc}`, `docs/CODING.md`.
- **Tests:** Macro behaviour (propagation, move-only values) and log-level filtering.
- **Acceptance:** Used by all subsequent modules. No exceptions thrown.
- **Risks/Mitigation:** None.
- **DoD:** Global DoD.

#### M02-T02 — DynamicBitset
- **Objective:** Replace `fixedbitset` for the KV page manager.
- **Scope:** `FindFirstZero`, `Set`, `SetRange`, `AnyInRange`, `CountZeroes`, `IsFull`, `IsClear`.
- **Prerequisites:** M02-T01.
- **Original refs:** `cache.rs` usage (`zeroes().next()`, `contains_any_in_range`, `set_range`, `count_zeroes`).
- **New files:** `src/openinfer/base/dynamic_bitset.{h,cc}`, tests.
- **Tests:** Property tests against a `std::vector<bool>` model. Edge sizes (0, 1, 63, 64, 65, 65535).
- **Performance:** `FindFirstZero` uses word-level scanning (`std::countr_one`). Microbenchmark.
- **Acceptance:** Property tests over 10^5 random operations.
- **DoD:** Global DoD.

#### M02-T03 — BFloat16 host type
- **Objective:** Host bf16 for the CPU output path and tests.
- **Scope:** Bit-exact conversions (round-to-nearest-even, NaN handling as in the `half` crate), comparison, `ToFloat`.
- **Prerequisites:** M02-T01.
- **Original refs:** `half::bf16` usage (`cpu_output.rs`, `test_utils`).
- **New files:** `src/openinfer/base/bfloat16.h`, tests.
- **Tests:** Exhaustive over all 2^16 bf16 → f32 → bf16 round-trips. Golden f32 → bf16 vectors from the harness.
- **Acceptance:** Exhaustive equality.
- **DoD:** Global DoD.

#### M02-T04 — Rust-compatible ChaCha20 RNG and float sampling (completed compatibility work)
- **Original objective** Reproduce reference draws and skip-ahead for fixture comparisons. This implementation remains available. ADR-008 supersedes the original production requirement and leaves backend selection to M06.
- **Scope:** ChaCha20 block function (20 rounds), the `rand_chacha` buffer/word semantics, `seed_from_u64` (the `rand_core` PCG32-based seed expansion), `from_os_rng` (getrandom), the `random_range(0.0..=1.0)` f32 algorithm from `rand 0.9`, and word skipping (`rng_after_prefill`).
- **Prerequisites:** M02-T01, M00-T02 (RNG fixtures).
- **Original refs:** `batcher.rs` (`ChaCha20Rng::seed_from_u64`, `random_range`), `disaggregated/kv_transfer.rs::rng_after_prefill`.
- **New files:** `src/openinfer/base/chacha_rng.{h,cc}`, `rust_rand.{h,cc}`, tests.
- **Tests:** 100 % equality with the fixtures (≥ 10 seeds × 10k draws). Skip-ahead equality.
- **Performance:** ≥ 100M words/s on the host (benchmark; informational).
- **Acceptance:** All fixture vectors match.
- **Risks/Mitigation:** Subtle algorithm details of `rand` (inclusive-range float sampling) → derive from the exact crate versions in `Cargo.lock`. The fixtures detect any mismatch.
- **DoD:** Global DoD.

#### M02-T05 — Concurrency primitives: BoundedQueue and TokenStream
- **Objective:** Cross-thread admission with backpressure and per-request token streaming.
- **Scope:** `BoundedQueue<T>` (Asio `experimental::concurrent_channel`, coroutine `Send`, `TrySend`, `TryRecv`, blocking `Recv`, `Close` and `IsClosed`). `TokenStream` (unbounded SPSC, `Push`, awaitable `Next`, producer/consumer closure flags, executor-posted wake-ups).
- **Prerequisites:** M02-T01, M01-T03 (async_simple available for the awaitable interface).
- **Original refs:** tokio `mpsc::channel(256)`, `unbounded_channel`, `PollSender`.
- **New files:** `src/openinfer/base/bounded_queue.h`, `token_stream.{h,cc}`, tests.
- **Tests:** TSAN stress tests (multiple producers, close races, consumer drop while producing). A coroutine await test with a single-threaded executor.
- **Performance:** Push/pop latency microbenchmark.
- **Acceptance:** TSAN-clean. Semantics table (closed/empty/full cases) verified by tests.
- **Risks/Mitigation:** Coroutine wake-up races → one mutex-protected state machine with a documented protocol.
- **DoD:** Global DoD.

#### M02-T06 — Memory-mapped files and strict env parsing
- **Objective:** `MmapFile` RAII and env helpers.
- **Scope** Use read-only shared file mappings with optional huge-page advice and background unmapping (ADR-016). Expose environment lookup and missing-value defaults through `Env`. Keep scalar parsing internal to `env.cc` (ADR-018).
- **Prerequisites:** M02-T01.
- **Original refs:** `safetensors.rs::TensorDataMmap`, the env reads listed in Section 3.4.
- **New files:** `src/openinfer/base/mmap_file.{h,cc}`, `env.{h,cc}`, tests.
- **Tests** Map/unmap, missing files, owned environment values, absent vs empty, boolean spellings, decimal bounds and overflow. Include a false default for an absent PD override.
- **Acceptance** The Env tests pass with process and injected lookups. Keep the differences from Rust’s strict `0/1` fixture explicit in differential tests.
- **DoD:** Global DoD.

---

### M03 — Configuration and Model Bundle

#### M03-T06 — Pin Qwen fixtures and cross-engine comparisons
- **Prerequisites** M00-T02 and M02. Start here before M03-T01.
- **Scope** Record Section 6.1 revisions, config and weight index hashes, tokenizer, chat template, state dtypes and supported topology pairs. Build `tools/diff_engines/` for reproducible runs against pinned Transformers and SGLang or vLLM. Collect small CPU fixtures first and generate full GPU outputs alongside M11–M13.
- **Acceptance** Reproduce pinned prompt IDs and model metadata offline. Store per-checkpoint tolerances, a fixed continuation corpus, teacher-forced logits, greedy differences and sampling statistics separately from Rust fixtures. Generate GPU evidence in M11–M13.
- Apply the global definition of done (Section 24.2).

#### M03-T01 — ModelConfig parsing
- **Objective** Extend Infire’s config parser to describe Qwen dense and MoE text layers.
- **Scope:** Struct fields, nested `text_config` first then flat fallback, Qwen layer types, partial rotary dimensions, linear attention heads, convolution width, routed and shared expert sizes, top-k, `VecOrSingle` eos, `dtype` alias, untagged `RopeScalingConfig`, defaults, derived accessors (`head_dim`, `rotary_dim`, `nope_layer_interval`, `use_qk_norm`, `num_local_experts`, `num_experts_per_tok`, `intermediate_size_mlp`, `tie_word_embeddings`, `is_eos`).
- **Prerequisites:** M03-T06, M02-T01, M00-T02 (config fixtures).
- **Original refs:** `infire-model-bundle/src/model_config.rs`.
- **New files:** `src/openinfer/config/model_config.{h,cc}`, tests.
- **Approach:** nlohmann/json with explicit field extraction. Untagged enums are emulated by trying alternatives in the reference order, and unknown fields are ignored as serde does.
- **Tests:** The mock bundle configs, synthetic configs, and error cases (missing required fields).
- **Acceptance** Match pinned Qwen configs and applicable Rust dumps. Reject incompatible layer counts, head dimensions and routing parameters.
- **Risks/Mitigation:** serde edge behaviours (e.g. flatten with Option) → covered by fixtures that include the edge cases.
- **DoD:** Global DoD.

#### M03-T02 — RuntimeOptions and CLI-independent option model
- **Objective:** Centralise all configuration (TD-01).
- **Scope** Read `OPENINFER_*` through `base::Env`, assemble `RuntimeOptions` and validate scheduler limits, sampling defaults, execution roles, transport and Qwen PD layouts. Keep the engine and kernels independent of process environment access.
- **Prerequisites:** M02-T06, M03-T01.
- **Original refs:** `infire-server/src/lib.rs` (policy, profiles), env reads in `infire/`.
- **New files:** `src/openinfer/config/runtime_options.{h,cc}`, tests.
- **Tests** Inject option sets for standalone, prefill and decode, including unset overrides, CLI precedence, invalid text, option-specific zero handling and incompatible topologies.
- **Acceptance** Fail early with the offending option name. Verify that a missing override cannot enable a conflicting mode.
- **DoD:** Global DoD.

#### M03-T03 — Safetensors parser and Tensor
- **Objective:** Zero-copy weight access.
- **Scope:** Header parse and validation (offsets in bounds and non-overlapping, dtype mapping to the reference `DType` set, `__metadata__` ignored), `Tensor` (name, dtype, shape, span, typed `Data<T>()` with dtype check, `byte_size`), optional page-lock callback.
- **Prerequisites:** M02-T06.
- **Original refs:** `infire-model-bundle/src/{safetensors,dtype,error}.rs`.
- **New files:** `src/openinfer/model/{dtype,safetensors,tensor}.{h,cc}`, tests.
- **Tests:** The mock bundle shards, malformed/truncated files, the unsupported-dtype error.
- **Performance:** Header parse time for a synthetic 200k-tensor header (benchmark). This decides the simdjson question.
- **Acceptance:** The ported `open_model_bundle.rs` byte assertions pass.
- **DoD:** Global DoD.

#### M03-T04 — ModelBundle::Open
- **Objective:** Bundle discovery identical to the reference.
- **Scope:** Directory scan, parallel shard opening, chat-template precedence and warnings, tokenizer file location (actual tokenizer construction comes in M04), `GetCheckedTensor`, `size()`, `config_mut()` (for the `max_position_embeddings` override).
- **Prerequisites:** M03-T01, M03-T03.
- **Original refs:** `infire-model-bundle/src/lib.rs`.
- **New files:** `src/openinfer/model/model_bundle.{h,cc}`, tests, `tests/data/*-mock-bundle/` (copied).
- **Tests:** Ported `open_llama3_bundle`/`open_llama4_bundle`; missing-file errors. Check Qwen manifests and mock shards for missing experts, wrong shapes and tied embeddings.
- **Performance:** Open time vs the reference on real checkpoints (M00 environment, later).
- **Acceptance:** Tensor inventory equality with the pinned inventory for each checkpoint.
- **DoD:** Global DoD.

#### M03-T05 — tensor-layout tool
- **Objective:** Port the tool, which also serves as an early user of `model`.
- **Scope:** CLI11, output modes `shape`/`bytes`/`mb`, JSON output identical to the reference.
- **Prerequisites:** M03-T04.
- **Original refs:** `tools/tensor-layout/src/main.rs`.
- **New files:** `apps/tensor_layout.cc`.
- **Tests:** Golden output on the mock bundles vs the reference tool output. Note: the reference tool only builds together with `infire-server` (clap `std` comes from feature unification, see `docs/reference/BASELINE.md` §6).
- **Acceptance:** Byte-identical output.
- **DoD:** Global DoD.

---

### M04 — Tokenizer and Chat

#### M04-T01 — Hugging Face tokenizer backend
- **Objective** Match the reference through the pinned Hugging Face crate and an OpenInfer-owned C ABI (ADR-006).
- **Scope** Implement the `HfTokenizer` API in Section 10.4 and the offline Cargo build.
- **Prerequisites** M03-T06, M02-T01, M01-T03 and M00-T02.
- **Original refs** `infire-model-bundle/src/lib.rs` (tokenizer flags), `schema.rs` (prompt encoding) and `infire/Cargo.lock` (versions).
- **New files** `src/openinfer/tokenizer/hf_tokenizer.{h,cc}`, `src/openinfer/tokenizer/ffi/`, `tools/dev/vendor_tokenizer.sh` and tests.
- **Approach** The C++ wrapper owns the tokenizer and serializes access. The decode-side instance enables `encode_special_tokens` and the prompt-side instance disables it. Rust returns length-delimited data and errors owned by each call.
- **Tests:** Differential vs the fixtures (100 % ID equality, both `encode_special_tokens` settings; `decode` with both `skip_special_tokens` values). Unit tests of the status mapping (malformed JSON, non-UTF-8 input, unknown ids).
- **Performance:** Encode throughput benchmark vs the reference numbers (harness timing); the handle mutex is per call and off the token hot path.
- **Acceptance** 100% token ID equality for pinned Qwen and Llama fixtures, including special tokens. M19 reuses the converted Kimi vocabulary (Q-04).
- **Risks and mitigation** Review the locked dependency tree and source archive on upgrades. Verify offline builds with an empty Cargo cache, check the FFI with native and Rust tests and gate changes on differential replay.
- **DoD:** Global DoD.

#### M04-T02 — Decoding and streaming decoder
- **Objective:** Reproduce `decode` and `step_decode_stream`.
- **Scope:** `Decode(ids, skip_special)` and `IdToToken` (backend calls), and `StreamDecoder` — the C++ port of the crate's `step_decode_stream` — with `ids`/`prefix`/`prefix_index` semantics (emit text only when it extends the prefix validly; handle incomplete UTF-8).
- **Prerequisites:** M04-T01.
- **Original refs:** `service.rs::StepDecoder`, `tokenizers::step_decode_stream`.
- **New files:** `src/openinfer/tokenizer/stream_decoder.{h,cc}`, tests.
- **Tests:** Stream-decode fixtures (chunk-by-chunk equality, including emoji and CJK split across tokens).
- **Acceptance:** 100 % chunk-sequence equality.
- **DoD:** Global DoD.

#### M04-T03 — Chat template rendering
- **Objective:** Byte-identical renders to the pinned Qwen renderer or Infire minijinja for the supported templates.
- **Scope:** minja integration, the context object (FR-S4), `.get` method semantics on maps, the date string, Llama tool wrapping, error mapping.
- **Prerequisites:** M01-T03 (minja, json), M03-T01 (`ModelType`), M00-T02 (chat fixtures).
- **Original refs:** `schema.rs::ChatTemplate::{new, apply}`.
- **New files:** `src/openinfer/chat/chat_template.{h,cc}`, tests.
- **Tests:** Qwen chat prompts with fixed template flags and special tokens. Reference renders (llama3 testdata template, the real bundle templates, tools / no tools, system/user/assistant/ipython/tool roles).
- **Acceptance:** Byte-identical renders.
- **Risks/Mitigation:** minja vs minijinja semantic gaps (whitespace control, filters, `loop` variables) → differential tests. Keep minja at its upstream pin and document chat adapter behavior in VERSIONS.md. Fallback: a constrained in-house renderer for the needed subset ([Q] Q-07).
- **DoD:** Global DoD.

#### M04-T04 — Prompt tokenisation rules and tool-call extraction
- **Objective:** Port `Prompt::tokenize` and `extract_tool_calls`.
- **Scope:** Rules FR-S3, the error enum, `ExtractToolCalls` per model type.
- **Prerequisites:** M04-T01, M04-T03.
- **Original refs:** `schema.rs`.
- **New files:** `src/openinfer/chat/{prompt,tool_calls}.{h,cc}`, tests.
- **Tests:** The ported `schema.rs` tokenise tests. Differential tokenise results on the request corpus.
- **Acceptance:** All ported tests pass and the differential results are equal.
- **DoD:** Global DoD.

---

### M05 — Engine API (host-only)

#### M05-T01 — BatchInstruction, ContinuationState, ModelExecutor interface, test doubles
- **Objective:** A CUDA-free engine contract with the reference semantics (ADR-004).
- **Scope:** Types and interface from Section 10.6. `MockExecutor` (port of the batcher test double incl. delayed results, pre-retirement and the explicit-state validation). `FakeExecutor` (deterministic tokens for HTTP tests). A contract test suite.
- **Prerequisites:** M02-T01.
- **Original refs:** `infire/src/lib.rs`, `batcher.rs` `mod test::{MockExecutor, DelayedResult}`.
- **New files:** `src/openinfer/engine/{batch_instruction.h,model_executor.h}`, `engine/testing/{mock_executor,fake_executor}.{h,cc}`, `tests/unit/engine/executor_contract_test.cc`.
- **Tests:** The contract suite passes for MockExecutor and FakeExecutor (delayed retirement by `PipelineDepth()`, extent semantics, PP1 pre-retirement, side-channel validation fail-closed).
- **Acceptance:** Contract suite green. The interface is reviewed against the reference doc comments.
- **Risks/Mitigation:** Misreading the delayed-retirement semantics → the contract tests are derived from the reference doc comments and the `pp1_*`/`pp2_*` batcher tests.
- **DoD:** Global DoD.

#### M05-T02 — KvPageManager and RAII handles
- **Objective:** Port `cache.rs`.
- **Scope:** Slot/page reservation (first-fit, aligned pages), handles releasing on destruction, `PagesAvailable`, `TotalPages`, `IsEmpty`/`IsFull`, PD reservations covering both pages and sequence state.
- **Prerequisites:** M02-T02.
- **Original refs:** `infire/src/cache.rs`.
- **New files:** `src/openinfer/engine/kv_page_manager.{h,cc}`, tests.
- **Tests:** Alignment cases (Llama 4 alignment 4), exhaustion, release order, move semantics, property tests vs a model.
- **Acceptance:** Same allocation sequence as the reference on scripted scenarios (fixture from the harness via `ModelExecutor` traces or a direct crate use).
- **DoD:** Global DoD.

#### M05-T03 — KV geometry per architecture
- **Objective:** Port `arch.rs`.
- **Scope** Compute paged KV geometry for full-attention layers and per-slot convolution and recurrent state for Qwen hybrid layers. Account for rank sharding, page alignment, tensor dtype and scratch. Keep Llama 3 and 4 page math identical to Infire.
- **Prerequisites:** M03-T01, M03-T02.
- **Original refs:** `infire/src/arch.rs`.
- **New files:** `src/openinfer/engine/kv_geometry.{h,cc}`, tests.
- **Tests** Compare Qwen shapes and byte counts with M03-T06, including adjacent slots and uneven pipeline partitions. Port Llama geometry and page tests.
- **Acceptance:** Ported tests pass.
- **DoD:** Global DoD.

#### M05-T04 — RoPE factor computation
- **Objective:** Bit-exact inverse frequencies.
- **Scope:** Qwen partial rotary application, base frequencies, Llama 3 scaling (low/medium/high speed with smoothing), YaRN (correction range, linear ramp), concentration factor.
- **Prerequisites:** M03-T01.
- **Original refs:** `infire/src/rope.rs`.
- **New files:** `src/openinfer/engine/rope.{h,cc}`, tests.
- **Approach:** Same f32 operation order. Compile with `-ffp-contract=off` for this TU to avoid FMA differences ([I] the Rust code does not fuse unless explicitly asked).
- **Tests** Compare Qwen rotary dimensions and factors to pinned fixtures and Llama 3.1/4 to Rust dumps.
- **Acceptance:** Bit-exact.
- **Risks/Mitigation:** `powf`/`ln` libm differences between Rust (system libm) and C++ → both call glibc `powf`/`logf` on Linux [I]; verify with the fixtures.
- **DoD:** Global DoD.

#### M05-T05 — Memory planner (pure)
- **Objective:** Port the cache-sizing solve as a pure, testable function.
- **Scope:** Inputs: per-GPU free memory, an optional memory limit, model sizes per stage (computed from tensor names/sizes, including embed/lm_head/norm placement and the CPU-output adjustments), the arena estimate, the output tensor estimate, the cache geometry, TP/PP. Outputs: `cache_page_cnt`, a per-stage breakdown and diagnostic strings identical to the reference log line.
- **Prerequisites:** M05-T03, M03-T04.
- **Original refs:** `cuda.rs::CudaExecutor::{new, estimate_stage_model_size, estimate_gpu_output_tensor_size, estimate_forward_arena_scratch}`.
- **New files:** `src/openinfer/engine/memory_planner.{h,cc}`, tests.
- **Approach:** Arena estimates come from `LayerPlan` descriptor sums in the runtime (M09), injected as numbers, so the planner stays host-only.
- **Tests:** Hand-computed table tests. Comparison with the "cache pages N" lines captured in M00-T03. Include all resident experts, fixed per-slot state and outstanding PD reservations. Reject configurations that cannot fit before loading weights.
- **Acceptance:** Page counts equal the reference for every M00 configuration (once the runtime arena estimates exist; until then, the formula tests).
- **DoD:** Global DoD.

#### M05-T06 — PD protocol and executor state transfer
- **Prerequisites** M05-T01–T03 and M03-T06.
- **Scope** Retire the module-wide PD switch (Section 14.1). Port Infire’s `CacheLayout`, `Destination`, `AttachDestinationRequest`, `TransferReceipt` and prompt digest into the host protocol. Describe Qwen state ranges and expose the Section 10.6 export, synchronisation, visibility and import hooks to all executors.
- **Tests** Round-trip JSON, validate layer and rank mappings and reject incompatible shapes, truncated regions and invalid addresses. Simulate partial writes and cancellation with a fake transport.
- **Acceptance** Host CI proves that incomplete state cannot become visible and reservations survive until a terminal transfer result. No CUDA or Mooncake installation is needed.
- Apply the global definition of done (Section 24.2).

---

### M06 — Scheduler

#### M06-T01 — Shared standalone and PD batcher
- **Objective** Preserve `Batcher` ordering and retirement semantics in all roles.
- **Scope:** Task structures, admission (blocking `Recv` when idle, `TryRecv` otherwise, deferred task), validation drops, `tokens_left`, KV admission budget, decode loop, page reservation and `swap_one_task`, prefill fill and `append_prefill_tokens`, `separate_prefill_jobs`, generation queue, `retire_submission` validation, PP1 pre-retirement, explicit continuation states, diagnostics. Port `DisaggState`, its control queue, cleanup tick, prefill admission, destination attachment, decode preparation, start, cancellation and transfer completion. Keep the model thread responsible for state changes. Select a request-local sampling backend using FR-B3. Evaluate reproducibility and cost, with a counter-based generator as one candidate.
- **Prerequisites:** M05-T01, M05-T02, M05-T06, M02-T05.
- **Original refs** `infire-server/src/batcher.rs` and `disaggregated/{kv_transfer,decode,prefill}.rs`.
- **New files:** `src/openinfer/scheduler/{batcher,task,page_budget,diagnostics}.{h,cc}`.
- **Approach:** Keep the control flow structurally parallel to the reference for reviewability. Annotate each block with the reference function name in a comment. Avoid per-step allocations where this does not change behaviour (penalty history passed by span, TD-07).
- **Tests:** See M06-T02.
- **Performance:** See M06-T03.
- **Acceptance:** M06-T02 green.
- **Risks/Mitigation:** Subtle ordering differences (binary-search insertion, reverse extension of prefill rows) → trace differential tests.
- **DoD:** Global DoD.

#### M06-T02 — Batcher test port and trace differential
- **Objective:** Prove behavioural equivalence.
- **Scope** Port all 45 batcher tests (24 standalone and 21 PD) and replay the ≥ 30 harness traces. Check RNG continuation, first-token EOS, duplicate completion, timeout, cancellation under backpressure and safe slot reuse.
- **Prerequisites:** M06-T01, M00-T02.
- **New files:** `tests/unit/scheduler/batcher_test.cc`, `tests/differential/batch_trace_test.cc`.
- **Tests:** As listed. Run under ASAN/UBSAN.
- **Acceptance** All scheduler and PD cases pass. Compare only the shared trace fields in Section 10.10. Verify seeded continuation independently on OpenInfer.
- **DoD:** Global DoD.

#### M06-T03 — Scheduler host benchmarks
- **Objective:** Quantify host scheduling overhead.
- **Scope:** Google Benchmark of `Forward` with MockExecutor (zero-latency) at 1/64/512/1024 active tasks, prefill-heavy and decode-heavy mixes, with/without penalties. A Rust counterpart in the harness for comparison.
- **Prerequisites:** M06-T01.
- **New files:** `benchmarks/scheduler_bench.cc`, `reference/harness/benches/scheduler.rs`.
- **Performance:** C++ ≤ the reference per-`Forward` time (target), recorded.
- **Acceptance:** Results documented. Any regression is explained or fixed.
- **DoD:** Global DoD.

---

### M07 — Serving (host-only with FakeExecutor)

#### M07-T01 — Request/response schema and SSE
- **Objective:** Port `schema.rs` (serde parts) and `sse.rs`.
- **Scope:** `Prompt` parsing (untagged `PromptKind`, defaults, ignored unknown fields, PD control fields), `Usage`, `PromptResponse`, `ToolCall`/`Tool`/`Message`/`Role` (lowercase), SSE event and `[DONE]` with padding.
- **Prerequisites:** M04-T04.
- **Original refs:** `infire-server/src/{schema,sse}.rs`.
- **New files:** `src/openinfer/serving/{schema,sse}.{h,cc}`, tests.
- **Tests:** Ported schema tests. Parse fixtures vs the harness (serde results). SSE padding length distribution 0..49.
- **Acceptance:** Equality on all fixtures (JSON key order as serde emits it: struct field order).
- **DoD:** Global DoD.

#### M07-T02 — HTTP inference handler on yalantinglibs
- **Objective:** HTTP behaviour equal to `InfireService` (FR-S1..S10).
- **Scope:** Route-all handler, response-format detection, `cf-ai-req-id`, body accumulation, tokenisation, admission with backpressure, streaming body state machine (OpenAI chat/text chunks, legacy chunks, empty-choice rule, usage, `[DONE]`), non-streaming accumulation and JSON, error responses, cancellation on disconnect.
- **Prerequisites:** M07-T01, M06-T01, M02-T05.
- **Original refs:** `infire-server/src/service.rs`.
- **New files:** `src/openinfer/serving/{http_server,inference_handler,response_format}.{h,cc}`.
- **Approach:** One coroutine per request. Chunked transfer encoding for SSE (verify that yalantinglibs supports streaming chunked writes with flush per event; otherwise fall back per ADR-005 / [Q] Q-08).
- **Tests:** Handler unit tests with an in-process client. The disconnect test (the server observes the closed stream and the batcher removes the task).
- **Acceptance:** M07-T04 differential tests pass.
- **Risks/Mitigation:** Library maturity, chunked streaming API gaps → an early spike (first day of the task) to validate SSE streaming, client-disconnect detection and backpressure; fallback candidates in Section 12.
- **DoD:** Global DoD.

#### M07-T03 — Server bootstrap, CLI, model thread, graceful shutdown
- **Objective:** The process lifecycle equal to `bootstrap_with_args`, plus CC-1/CC-2.
- **Scope:** CLI11 args with typed environment fallbacks (Section 10.2), bundle open, tokenizer pair, chat template selection (`--chat-template` file, else bundle), `max_context_window` computation, `OPENINFER_MAX_BATCH_TOKENS`/`OPENINFER_TASK_LIMIT`, role and PD layout validation, the executor-factory injection, the model thread with readiness signalling and error propagation, signal handling and shutdown ordering, startup log lines.
- **Prerequisites:** M07-T02, M03-T02, M03-T04.
- **Original refs:** `infire-server/src/{lib,main}.rs`.
- **New files:** `src/openinfer/serving/{cli,model_thread,server_main}.{h,cc}`, `apps/openinfer_server.cc`.
- **Tests:** CLI parsing tests. The "model thread error → bootstrap error" test (port of `panicking_model_thread_returns_bootstrap_error`). Shutdown tests with FakeExecutor (in-flight requests complete; new connections refused).
- **Acceptance:** Tests pass. Running `openinfer_server --model-path tests/data/llama3-mock-bundle --fake-executor` (test-only flag) serves requests.
- **DoD:** Global DoD.

#### M07-T04 — HTTP differential tests (CPU)
- **Objective:** Prove HTTP parity without a GPU.
- **Scope:** The harness fake-executor Rust server vs the C++ server with the same fake algorithm and bundle (mock bundle + real tokenizer files when available). A corpus of ≥ 200 requests (all formats, streaming/non-streaming, errors, tools, penalties, seeds, context overflow).
- **Prerequisites:** M07-T03, M04-T02, M00-T02.
- **New files:** `tests/differential/http_diff_test.cc` (or a Python/C++ driver), `tests/data/http_corpus.jsonl`.
- **Tests:** Compare status, content-type and body (SSE `"p"` field stripped). Concurrency test with 64 parallel clients.
- **Acceptance:** 100 % equality.
- **DoD:** Global DoD.

#### M07-T05 — Router and paired host execution
- **Prerequisites** M07-T03, M06-T02 and M05-T06.
- **Scope** Port `infire-server-router`, the bootstrap listener and decode orchestration. Pair requests, enforce control fields, supply a common seed and connect two FakeExecutors through the test transport.
- **Tests** Compare standalone and PD token streams, usage and finish status. Cover one-token prompts, disconnects, stale destinations, prompt digest mismatch, failed writes and shutdown during transfer.
- **Acceptance** The router forwards a single response from decode. All FR-D1–D4 host tests pass with no leaked reservations or premature reuse.
- Apply the global definition of done (Section 24.2).

---

### M08 — CUDA Platform Layer

#### M08-T01 — Driver, device, context, stream, event
- **Objective:** RAII core of the CUDA platform.
- **Scope:** `cuInit`, device enumeration/attributes (name, CC, SM count, smem limits, GPUDirect RDMA ordering), primary context retain/release, `ScopedContext`, streams (create/sync/capture state), events (record/wait/external variants/sync/elapsed), the error-to-Status mapping.
- **Prerequisites:** M01-T05, M02-T01. A GPU machine with the CUDA 13 toolkit.
- **Original refs:** `cuda-jit/src/{device,stream,event}.rs`.
- **New files:** `src/openinfer/cuda/{driver,device,stream,event}.{h,cc}`, `tests/gpu/cuda/*`.
- **Tests:** Create/destroy loops (no leaks), event timing, error mapping for invalid handles. Basic tests can run on SM89 locally once a CUDA toolkit is installed.
- **Acceptance:** Tests pass on Hopper and on SM89.
- **DoD:** Global DoD.

#### M08-T02 — Memory: pool, device, VMM, multicast, pinned, page-lock
- **Objective:** All reference memory classes (Section 15.2).
- **Scope:** `DeviceBuffer` (async alloc/free on a stream), `DeviceAllocation` (`cuMemAlloc`), `MappedBuffer` (VMM + access per device), `MulticastArena`, `PinnedBuffer<T>`, `HostPageLock`, memcpy/memset/memzero helpers (`memset_d16`).
- **Prerequisites:** M08-T01.
- **Original refs:** `cuda-jit/src/mem/*`, `stream.rs` memory helpers.
- **New files:** `src/openinfer/cuda/{memory,vmm,multicast,pinned}.{h,cc}`, tests.
- **Tests:** Alloc/copy/verify, peer access on multi-GPU (skip if unavailable), multicast (skip if unsupported).
- **Acceptance:** Tests pass. ASAN-clean host side.
- **DoD:** Global DoD.

#### M08-T03 — NVRTC, modules, functions, launches
- **Objective:** Runtime compilation and kernel launch with reference parity.
- **Scope:** `NvrtcProgram` builder (headers, include dirs, defines, name expressions, Section 3.2 options with the target from Section 14.7, log capture, cubin), module load from cubin, function enumeration, attributes, `SetMaxDynamicSmem`, `SetNonPortableClusterSize`, occupancy query, `LaunchConfig` + `cuLaunchKernelEx` with an optional cluster dimension attribute, a kernel argument packer.
- **Prerequisites:** M08-T01.
- **Original refs:** `cuda-jit/src/{program,module,function,kernel_module}.rs`.
- **New files:** `src/openinfer/cuda/{nvrtc,module,launch}.{h,cc}`, tests.
- **Tests:** Compile and run a vector-add (SM89 OK). An option-list golden test. Name-expression lowering of a templated kernel.
- **Acceptance:** SM90a option list matches the reference. SM80 builds target each supported device without cluster attributes. Launches verified on the applicable devices.
- **DoD:** Global DoD.

#### M08-T04 — Tensor maps and CUDA graphs
- **Objective:** TMA descriptors and graph capture/replay.
- **Scope:** `TensorMap` (tiled, strided, swizzle modes, dtype mapping), `Graph` capture (begin/end on a stream, relaxed/global modes as in the reference), instantiate, launch, `ParallelChildren`, `Update`.
- **Prerequisites:** M08-T03.
- **Original refs:** `cuda-jit/src/{tensor_map,graph}.rs`.
- **New files:** `src/openinfer/cuda/{tensor_map,graph}.{h,cc}`, tests.
- **Tests:** Capture a small multi-kernel sequence, replay and verify. Multi-device capture with event fork/join (multi-GPU).
- **Acceptance:** Graph tests pass on SM80 and SM90a. Tensor map tests require Hopper and do not block SM80 graph validation.
- **DoD:** Global DoD.

#### M08-T05 — cuBLASLt, NCCL, NVTX
- **Objective:** Library wrappers.
- **Scope:** `CublasLt` (matmul with row-major conventions as in the reference, optional add/accumulate, batched strided, transform, heuristic query returning an optional algo, `ReductionSchemeNone` discipline), `NcclComm` (InitAll over ordinals, group start/end, broadcast, gather (via send/recv as in the reference), all-gather, all-reduce in place, reduce, reduce+broadcast), NVTX scoped ranges.
- **Prerequisites:** M08-T02.
- **Original refs:** `cuda-jit/src/{cublaslt,nccl}.rs`, `lib.rs::nvtx_range`.
- **New files:** `src/openinfer/cuda/{cublaslt,nccl,nvtx}.{h,cc}`, tests.
- **Tests:** GEMM vs a CPU reference (bf16 tolerance). NCCL collectives on 2/4/8 GPUs (port `cuda-jit/tests/*` and the `nccl.rs` tests).
- **Acceptance:** Tests pass. On the same Hopper hardware and library versions, heuristic algos equal to the reference for the same shapes (compare algo IDs where exposed).
- **DoD:** Global DoD.

---

### M09 — Runtime Core

#### M09-T01 — Shape and TensorView
- **Objective:** Non-owning typed tensor views with reference reshape semantics.
- **Scope:** `Shape` (rank ≤ 5), `TensorView` (pointer, dtype, shape, stride), `Get`, `Slice`, `View` (port `try_view_stride` exactly), `SplitAtCol`, `IsContiguous`, `Tile`/tensor-map helpers, async read/write/copy/clear.
- **Prerequisites:** M08-T02 (host-only parts can start after M02).
- **Original refs:** `infire/src/cuda/tensor.rs`.
- **New files:** `src/openinfer/runtime/{shape,tensor_view}.{h,cc}`, tests.
- **Tests:** Host property tests for `try_view_stride` (compare against a brute-force reshape model). GPU copy tests.
- **Acceptance:** Property tests pass. API covers every reference use.
- **DoD:** Global DoD.

#### M09-T02 — Device ABI structs
- **Objective:** Host/device struct layout parity.
- **Scope:** `PromptParams`, `PrefillInstruction` (with the `encode_len`/`decode_len` semantics, `MAX_LEN = 65536`), `static_assert` on size, alignment and offsets, and a GPU test that writes from the host and reads in a kernel.
- **Prerequisites:** M08-T03.
- **Original refs:** `kernels/mod.rs` (`#[repr(C)]` structs), `inference.cu` struct definitions.
- **New files:** `src/openinfer/kernels/device_abi.h`, tests.
- **Tests:** The layout round-trip kernel test.
- **Acceptance:** Offsets equal those computed from the `.cu` (via an NVRTC-compiled `offsetof` probe kernel).
- **DoD:** Global DoD.

#### M09-T03 — ComputeArena
- **Objective:** Port `CudaComputeTensors`.
- **Scope:** `TensorDescriptor` (name-keyed equality with dtype/shape conflict CHECK), packing order (shared → forward → output), 128-byte alignment, allocation-kind selection (mapped when CPU output, device when peer + PP1, pool otherwise), fixed tensors (params ×PP, prefill params, sample slots, params_in, frequencies, hidden states ×4 with device/mapped choice, compact buffers, `alloc_map`, tokens, rope frequencies, cache tensors), `estimate_size`/`estimate_per_gpu_size`.
- **Prerequisites:** M09-T01, M09-T02, M05-T04.
- **Original refs:** `infire/src/cuda/compute_tensors.rs`.
- **New files:** `src/openinfer/runtime/compute_arena.{h,cc}`, tests.
- **Tests:** Host packing tests (offsets for descriptor sets). GPU allocation tests.
- **Acceptance:** Offsets and sizes equal the reference algorithm on fixtures.
- **DoD:** Global DoD.

#### M09-T04 — CudaContext, ContextSet, WorkStreamSet
- **Objective:** Per-GPU execution context and TP sets.
- **Scope:** Streams and events as in Section 3.10, `ContextSet` (single/parallel, peer enable before allocation, NCCL comms, lazily or eagerly built peer state cells, parallel map for loading), `WorkStreamSet` with split (separate sync events per child; document the deviation from the shared event, TD-09, and verify no kernel path relies on the sharing [Q] Q-16).
- **Prerequisites:** M08-T05, M09-T03.
- **Original refs:** `cuda/context.rs`, `work_stream_set.rs`.
- **New files:** `src/openinfer/runtime/{cuda_context,work_stream_set}.{h,cc}`, tests.
- **Tests:** Multi-GPU set creation, the parallel map with error aggregation.
- **Acceptance:** Tests pass on 1 and ≥ 2 GPUs.
- **DoD:** Global DoD.

---

### M10 — Kernel Layer

#### M10-T01 — Operator manifest, source embedding and NVRTC dispatch
- **Objective:** Compile just the selected implementations from the operator tree in Section 9.
- **Scope:** Implement Section 18.2. Embed headers by path, select a thin entry point and collect sorted unique name expressions, conditional peer symbols, `PAGE_TOKENS` and `prefill_batch`. Register functions per device with the required shared memory and optional cluster settings.
- **Prerequisites:** M08-T03.
- **Original refs:** `kernels/mod.rs::{KernelCompiler, CudaKernels}`.
- **New files:** `src/openinfer/kernels/{common,arch,ops,modules}/`, `kernels/ops/manifest.json`, `kernels/jit/{kernel_compiler,kernel_registry}.{h,cc}`, `cmake/EmbedFiles.cmake`, `tools/ci/check_kernel_sources.sh`.
- **Tests:** Validate nested virtual includes and target selection. Reject missing implementations, duplicate names and Hopper-only dependencies in SM80. Compile and launch one shared operator on the available target.
- **Acceptance:** CI checks the reference and manifest. The registry resolves all requested names in the smoke test. Full dense compilation is verified in T04/T05.
- **DoD:** Global DoD.

#### M10-T02 — Shared attention and dense contracts, launchers and matmul
- **Objective:** Define one launcher contract per operation and extract shared code before adding specialisations.
- **Scope:** Define dense operator contracts (Section 18.3) and launchers. Extract shared operators from the reference with their attribution. Implement GEMV dispatch and cuBLASLt with the heuristic cache. Reserve distributed sampling for M12 and the separate scatter and temperature paths for M14 on SM80.
- **Prerequisites:** M10-T01, M09-T01, M09-T02, M08-T05.
- **Original refs:** `kernels/{merge_params,gather_embeddings,rmsnorm,rope,rope_scatter,scatter_key,scatter_value,attention,silu,gemv,sample}.rs`, `kernels/mod.rs::do_matmul`.
- **New files:** `src/openinfer/kernels/{contracts,ops,launchers}/` and `kernels/matmul/matmul.{h,cc}`.
- **Tests:** Check strides, aliasing, plan-time dispatch, GEMV boundaries and GEMM accumulation. Compare shared operators with CPU fixtures.
- **Acceptance:** Shared operator tests pass. Runtime layers use the same launcher interfaces for both targets.
- **DoD:** Global DoD.

#### M10-T03 — Dense operator test suite
- **Objective:** Run the same contract fixtures against every applicable implementation.
- **Scope:** Port the `#[test]`s from `rmsnorm.rs`, `rope.rs`, `silu.rs`, `merge_params.rs`, `sample.rs` (sort, prefix sum, sparse sampled rows, PP2 sample-slot upload ordering), and the attention tests. Add CPU fp32 oracles and exact checks for state updates. Keep tests of Hopper-specific helpers in the SM90a suite.
- **Prerequisites:** M10-T02.
- **New files:** `tests/gpu/kernels/*_test.cc`.
- **Acceptance:** CPU fixtures and shared operators pass. T04 and T05 run the suite against their respective specialised implementations.
- **DoD:** Global DoD.

#### M10-T04 — SM80 single-GPU shared operator implementations
- **Objective:** Run the shared BF16 single-GPU operator set on A100 or another supported SM 8.x device.
- **Prerequisites:** M10-T02 for implementation, M10-T03 for validation.
- **Scope:** Implement the M10 single-GPU rows of Section 18.3 under `ops/`. Bring up greedy decoding first, then complete stochastic sampling. Use the same paged KV layout as the reference.
- **Tests:** Run `gpu_sm80`. Include aliased continuations, ragged batches, page crossings, mixed prefill/decode, sparse sample slots, tie-breaking and fixed random inputs.
- **Acceptance:** All required names resolve for the dense plan. Operator results and side effects pass Section 20.3 without Hopper dependencies.
- **DoD:** Global DoD.

#### M10-T05 — SM90a extraction and parity
- **Objective:** Verify the reorganised Hopper code against the frozen reference.
- **Prerequisites:** M10-T02 for extraction, M10-T03 and M00-T02 for validation.
- **Scope:** Extract the remaining dense path into the corresponding `ops/` families, including standalone RoPE, K/V scatter, fused scatter, both attention variants, sampling and their helper routines. Move WGMMA, TMA and cluster primitives to `arch/sm90a/`.
- **Tests:** Compile the shared operator set using Llama 3 launch fixtures. Compare lowered names and launch tuples to M00-T02, run the ported numerical tests, and investigate differences in generated code.
- **Acceptance:** The applicable shared launch table matches 100 %. The Hopper tests pass and per-kernel CUDA-event timings are within ±2 % of the reference on the same GPU.
- **DoD:** Global DoD.

#### M10-T06 — 2026 Qwen hybrid attention and MoE kernels
- **Prerequisites** M10-T02 and M03-T06. Develop alongside the shared operator suite.
- **Scope** Implement gated full attention with QK normalisation and partial RoPE, causal convolution, chunked Gated DeltaNet prefill and recurrent decode. Adapt Infire’s `transforms/{moe,experts}.rs` routing and shuffle contracts for Qwen top-k selection, grouped expert GEMMs, weighted combination and the gated shared expert.
- **Tests** Check routing indices, ties, empty experts, normalisation, mixed batches and state after every chunk. Compare one-shot prefill to chunked prefill followed by single-token recurrence, including slot reset and replay.
- **Acceptance** Both target implementations pass Section 20.3 against pinned fixtures. Keep model arithmetic in `kernels/ops/` and reuse the existing launcher and stream/event contracts.
- Apply the global definition of done (Section 24.2).

---

### M11 — 2026 Qwen MoE executor and PD handoff

Exercise reduced Qwen configs on SM80. Qualify both 35B-A3B checkpoints on Hopper with enough memory per role. M11 does not depend on Llama or Kimi execution.

#### M11-T01 — Transform interface, plan/load and Qwen layers
- **Objective** Assemble both hybrid MoEs through the Infire loader and layer plan.
- **Scope:** `Transform` (Forward, PrepareSampledOutput, FinishOutput, SetPenaltyHistories), `LayerPlan` (required kernels and tensors), weight loading with `TENSOR_PREFIX` and TP sharding helpers, layers: `MergeParams`, `Embeddings`, `RMSNorm`, `SelfAttention` (with `attention_output_project_reduce`), `FusedPostAttentionPeerReduceRms`, `Mlp`, `Output`, `Sample`. `QwenArchitecture` selects the pinned layer sequence, maps text weights and composes gated attention or DeltaNet with MoE and the shared output path.
- **Prerequisites:** M10-T06, M09-T04, M03-T04 and the applicable operator set (M10-T04 for SM80, M10-T05 for SM90a).
- **Original refs:** `cuda/transforms.rs`, `transforms/{merge_params,embeddings,rmsnorm,self_attention,peer_reduce_rms,mlp,output,sample,llama3_layer}.rs`, `loader.rs`, `loader/llama3.rs`.
- **New files:** `src/openinfer/runtime/{transform.h,layer_plan.h,weight_loader.{h,cc}}`, `runtime/layers/*.{h,cc}`, `runtime/architectures/qwen.{h,cc}`.
- **Tests** Compare synthetic layer outputs, routing and state updates with M03-T06 fixtures. Reject missing expert weights and inconsistent layer schedules.
- **Acceptance** Layer outputs pass the numerical bounds and all required tensors are mapped once per intended shard.
- **Risks/Mitigation:** Stream/event choreography mismatches cause races or numeric drift → port the code paths 1:1 and run compute-sanitizer racecheck.
- **DoD:** Global DoD.

#### M11-T02 — Pipeline stage and CudaExecutor (PP = 1)
- **Objective:** Implement `ModelExecutor` on CUDA for one GPU.
- **Scope:** `CreateCudaExecutor` (model-type dispatch, peer-disable rule, max-position override), contexts, memory planner integration (arena estimate via LayerPlan), pipeline load (parallel compile + load), `BatchInfo` derivation (port + host tests), `SampleSlotMap`, `submit_batch` (prefill grouping rules, sorting, staging, uploads, events), `wait_results`, `Forward`, retirement and publication, PP1 pre-retirement, `Drop`/destructor sync.
- **Prerequisites:** M11-T01, M05-T05.
- **Original refs:** `infire/src/cuda.rs` (L1–2827 minus graph/PP specifics).
- **New files:** `src/openinfer/runtime/{pipeline,batch_info,sample_slot_map,cuda_executor,executor_factory}.{h,cc}`.
- **Tests** Run the executor contract suite and `batch_profile_test`. Exercise prefill chunking, state export/import, slot reuse, eviction and replay on reduced Qwen models.
- **Acceptance** Verify correct delayed retirement and deterministic synthetic outputs before and after state import.
- **DoD:** Global DoD.

#### M11-T03 — CUDA graph capture/replay and GraphCache
- **Objective:** Decode-graph parity (FR-M7).
- **Scope:** Eligibility, `GraphCache` (LRU, captured → executable lifecycle, eviction after sync), capture modes (single graph; multi-device fork/join prepared for M12), replay-after-capture, the disable switches.
- **Prerequisites:** M11-T02, M08-T04.
- **Original refs:** `cuda.rs::CudaPipeStage::forward`, `graph_handler.rs`.
- **New files:** `src/openinfer/runtime/graph_cache.{h,cc}`.
- **Tests:** Ported LRU tests (host). Graph on/off parity (identical tokens). Eviction under a small cache (`OPENINFER_GRAPH_CACHE_MAX_ENTRIES=2`).
- **Performance:** On SM90a, decode step latency with graphs vs eager execution.
- **Acceptance:** Tokens are identical with graphs on and off, and the cache semantics tests pass.
- **DoD:** Global DoD.

#### M11-T04 — Qwen MoE end-to-end generation
- **Prerequisites** M11-T03, M07-T04 and M03-T06.
- **Scope** Serve Qwen3.5-35B-A3B first, then Qwen3.6-35B-A3B. Use the shared HTTP server and executor. Exercise chat, raw prompts, streaming, penalties, long contexts and deterministic sampling.
- **Tests** Compare prompt IDs, teacher-forced logits and greedy outputs against the pinned engines. Bisect drift with reduced-layer bundles. Record W1/W2 as the standalone comparison for PD.
- **Acceptance** Both full checkpoints pass Section 20.3, including reproducibility and needle tests, on Hopper.
- Apply the global definition of done (Section 24.2).

#### M11-T05 — Mooncake transport and GPU handoff
- **Prerequisites** M11-T02 and M07-T05. Complete alongside M11-T04.
- **Scope** Implement `MooncakeTransferManager` with arena registration, HCA selection, ≤ 4 in-flight batches, polling, deadlines and safe drain. Use the same state descriptors with TCP in development and RDMA in production. Require the server and router in the GPU build.
- **Tests** Run two processes over TCP on a reduced model, then transfer the full 35B models on appropriately sized GPUs. Verify every region, first-token handling, RNG continuation, disconnects and forced failures.
- **Acceptance** Standalone and split results meet Section 20.3. No prompt recomputation, stale state or undrained writes. Production RDMA qualification follows in M16.
- Apply the global definition of done and review the milestone.

---

### M12 — Distributed Qwen MoE and CPU output

For M12–M14, the SM80 cases in Section 18.3 are functional tests. They can start as soon as the relevant shared interfaces and SM80 prerequisites are available. The parity and hardware requirements below govern milestone completion on SM90a.

#### M12-T01 — Tensor parallelism with NCCL
- **Objective** Scale Qwen across ranks with the Infire NCCL path.
- **Scope:** Head/column/row sharding in loaders. o_proj partial + residual on rank 0 + reduce (NCCL all-reduce in place / fixed-root reduce+broadcast). MLP reduce. Multi-device graph capture with event fork/join. Distributed sampler (per-rank top-k, gather, merge; `OPENINFER_SAMPLE_TOPK`). Task limit scaling (`task_limit * tp`, cap 1024).
- **Prerequisites:** M11-T04, M11-T05, M08-T05.
- **Original refs:** `transforms.rs::attention_output_project_reduce`, `transforms/{mlp,output,sample}.rs`, `kernels/sample.rs`, `cuda.rs` capture code.
- **New files:** Extensions to `runtime/layers/*`, `runtime/pipeline.cc` and `src/openinfer/kernels/ops/{sampling,normalization}/`.
- **Tests** Validate Qwen TP on supported head and expert partitions, including graph on/off equality.
- **Acceptance** All pinned TP layouts meet Section 20.3. Unsupported layouts fail at startup.
- **DoD:** Global DoD.

#### M12-T02 — Sharded experts and hybrid state
- **Prerequisites** M12-T01.
- **Scope** Shard routed and shared expert projections. Map attention heads, convolution buffers and recurrent matrices to their owning ranks. Reuse Infire’s collective ordering and overlap rules.
- **Tests** Compare routed outputs, state and handoff results under skewed expert selection and rank-local empty batches. Run Qwen3.5-122B-A10B and the two 35B checkpoints.
- **Acceptance** The full 2026 MoE set passes the pinned TP configurations and PD state checks.
- Apply the global definition of done (Section 24.2).

#### M12-T03 — Pipeline parallelism
- **Objective:** PP parity.
- **Scope:** Layer partition (`rchunks`: the first stage gets fewer layers). Per-stage contexts. VMM-mapped `hidden_state_in/out` with adjacent-device access. Hidden-state handoff (`hs_stream`, events). Entry broadcast for TP×PP. Output stage index (stage 0 for GPU output, the last stage for CPU output). Per-batch-slot params tables. Explicit continuation states (PP > 1). Delayed retirement across stages. Separate prefill jobs.
- **Prerequisites:** M12-T02.
- **Original refs:** `cuda.rs` (PP logic, `copy_hidden_state_to_next_device`, `hidden_state_in_to_hidden_state`, `validate_continuation_states`), `loader.rs`.
- **Tests** Run Qwen PP and TP×PP, including uneven partitions, PD ownership across stages and the ported `pp2_*` tests on the real executor.
- **Acceptance** Each supported layout passes Section 20.3 with no lost or duplicated layer state.
- **DoD:** Global DoD.

#### M12-T04 — CPU output mode
- **Objective:** Port `OPENINFER_CPU_OUTPUT`.
- **Scope:** Host RMSNorm + LM head projection + sampling with worker threads, mapped arena reading, the penalty-history plumbing, `finish_output` semantics.
- **Prerequisites:** M12-T03.
- **Original refs:** `transforms/cpu_output.rs`.
- **New files:** `src/openinfer/runtime/layers/cpu_output.{h,cc}`.
- **Tests** Compare host projection and sampling against CPU fixtures. Run the Infire token comparison in M14.
- **Acceptance** Host outputs and token selection pass the CPU fixtures.
- **DoD:** Global DoD.

---

### M13 — Qwen family coverage

#### M13-T01 — Qwen3 MoE
- **Prerequisites** M12-T04.
- **Scope** Map Qwen3-30B-A3B and Qwen3-235B-A22B onto the shared attention, routing, sharding and sampling paths. Select QK normalisation and expert weighting from their configs. Transfer only the state these layers produce.
- **Acceptance** Both checkpoints pass Section 20.3 in standalone and split mode on the selected topologies.
- Apply the global definition of done (Section 24.2).

#### M13-T02 — Qwen3 dense
- **Prerequisites** M13-T01.
- **Scope** Reuse the Qwen text loader and attention operators. Select dense MLP layers and validate embedding and LM-head tying per checkpoint.
- **Acceptance** The dense matrix passes the same prompt, generation, streaming and PD checks.
- Apply the global definition of done (Section 24.2).

#### M13-T03 — Qwen family regression suite
- **Prerequisites** M13-T02.
- **Scope** Run all Section 6.1 Qwen revisions with standalone and split execution. Record state sizes, layer and expert tests, prompt IDs, numerical results and long-context behaviour per supported topology.
- **Acceptance** Every matrix entry passes Section 20.3 on its full checkpoint. Reduced models count only for development. M16 repeats the handoff on production RDMA.
- Apply the global definition of done (Section 24.2).

---

### M14 — Infire reference model compatibility

#### M14-T01 — Llama 3 and Mistral validation
- **Prerequisites** M13-T03 and M00-T03/T04.
- **Scope** Compose `Llama3Architecture` from the shared transforms, including tied embeddings and the Mistral path. Run synthetic and real-model comparisons using the same loader, pipeline and serving stack as Qwen.
- **Tests** Check Llama-3.1-8B TP1, TP2/TP4, PP2/PP4, CPU output and Mistral using pinned model baselines and shared Infire fixtures. Run penalties, needle, graph on/off and the 50-prompt greedy suite. Compare W1/W2 on E1.
- **Acceptance** Pass Section 20.3 and preserve shared operator and scheduler contracts. Report differences from Rust greedy output for diagnosis.
- Apply the global definition of done (Section 24.2).

#### M14-T02 — Chunked attention, NoPE layers, cache mapping
- **Objective:** Llama 4 attention parity.
- **Scope:** `AttentionKind::Chunked` launchers, the NoPE layer cache-layer mapping (the "ugly hack" formula reproduced exactly), page alignment below `attention_chunk_size`, QK norm (`KqNormStyle::WithRmsNormEps`), temperature tuning.
- **Prerequisites:** M14-T01, M12-T01 (TP), M10-T02.
- **Original refs:** `transforms/llama4_layer.rs`, `kernels/{attention,temperature_tune,rope}.rs`, `arch.rs::LLama4`.
- **New files:** `src/openinfer/runtime/architectures/llama4.{h,cc}`, layer extensions and `src/openinfer/kernels/ops/{attention,kv_cache,positional}/`.
- **Tests:** Synthetic Llama 4 parity. The cache mapping table test.
- **Acceptance:** Parity on the synthetic model.
- **DoD:** Global DoD.

#### M14-T03 — bf16 MoE (router, shuffle, grouped experts, unshuffle)
- **Objective:** Llama 4 MoE parity.
- **Scope:** Reuse the M10/M12 operators for the Llama 4 router, expert count/prefix/sort kernels, shuffle/unshuffle, grouped expert GEMMs, shared expert, interleaving per `interleave_moe_layer_step`, TP expert sharding along the intermediate dimension, `expert_route_ready` event choreography.
- **Prerequisites:** M14-T02.
- **Original refs:** `transforms/{moe,experts}.rs`, `kernels/{experts,router,shuffle_for_experts,unshuffle_for_experts}.rs`.
- **New files:** `src/openinfer/runtime/layers/{moe,experts}.{h,cc}`, launchers and `src/openinfer/kernels/ops/moe/`.
- **Tests:** Ported `experts.rs`/`router.rs`/`unshuffle` tests. Synthetic parity.
- **Acceptance:** Tests pass. Parity.
- **DoD:** Global DoD.

#### M14-T04 — Llama-4-Scout validation
- **Objective** Validate Llama 4 on the full checkpoint.
- **Scope:** TP4, PP4 and the needle test (the reference AGENTS commands), Section 20.3 model comparisons and M00 diagnostics, performance on E2.
- **Prerequisites:** M14-T03, M12-T03.
- **Acceptance** Pass teacher-forced, greedy, sampling and needle tests.
- **DoD:** Global DoD.

---

### M15 — Python Bindings (optional)

#### M15-T01 — nanobind module with API parity
- **Objective:** The same Python API (FR-P1).
- **Scope:** `LLM.load/generate/chat`, `GenerationStream` (poll, prefill handling incl. the empty-forward drains for explicit-continuation executors, EOS, usage, close, context manager, stream id), `SamplingParams` defaults, `ChatResponse`, `Usage`, single-active-stream guard, GIL release, error mapping to `RuntimeError`/`ValueError`. Build with scikit-build-core + nanobind (submodule added here).
- **Prerequisites:** M14-T01.
- **Original refs:** `infire-py/src/*`, `docs/PYTHON_API.md`.
- **New files:** `src/openinfer/python/*`, `python/pyproject.toml`, `third_party/nanobind`.
- **Tests:** Port `infire-py/tests/*.py` unchanged (GPU + model).
- **Acceptance:** The pytest suites pass unchanged.
- **DoD:** Global DoD.

---

### M16 — Required production PD qualification

M05–M07 implement the control path and M11–M13 exercise GPU transfers. Start production qualification as soon as the Qwen matrix passes. The Rust implementation supports a different model profile, so compare Qwen roles against standalone OpenInfer and the external Qwen oracle.

#### M16-T01 — Production RDMA startup and visibility
- **Prerequisites** M13-T03 and two RDMA-connected H200 nodes (Q-03).
- **Scope** Validate HCA selection, registered memory lifetimes, GPUDirect write ordering, profile negotiation and region mappings. Reject test profiles in release builds.
- **Acceptance** Transfer known data for every state region and verify visibility before the first decode read. Invalid profiles fail before writes start.
- Apply the global definition of done (Section 24.2).

#### M16-T02 — Qwen handoff across the production matrix
- **Prerequisites** M16-T01.
- **Scope** Run both roles and the router on the pinned Qwen matrix, covering ragged batches, chunk boundaries, EOS on the first token, streaming, seeds and long contexts.
- **Acceptance** FR-D1–D5 and Section 20.3 pass. Record per-profile transfer sizes, latency and state checks.
- Apply the global definition of done (Section 24.2).

#### M16-T03 — Failure recovery and drain
- **Prerequisites** M16-T02.
- **Scope** Inject late receipts, cancellation, peer loss, transfer timeouts and shutdown under load. Exercise the undrainable-write abort in an isolated process.
- **Acceptance** No stale writes, duplicate tokens, leaked reservations or reuse before completion. Recovery tests and the RDMA report are required by M17.
- Apply the global definition of done (Section 24.2).

---

### M17 — Parity and Performance Campaign

#### M17-T01 — Full functional parity sweep
- **Objective:** Confirm G1/G2 across the whole matrix.
- **Scope** Run the Qwen matrix, reference compatibility suites, standalone and PD failure tests, and a 24 h soak with disconnects. Repeat model-specific qualification for Kimi separately in M19.
- **Prerequisites** M13-T03, M14-T04, M16-T03, M00-T04 and M15-T01 if Python ships.
- **Deliverables:** A parity report (`docs/reports/PARITY.md`).
- **Acceptance:** 100 % of the gates in Section 20.3 pass. Deviations are documented and approved.
- **DoD:** Global DoD.

#### M17-T02 — Performance parity measurement
- **Objective:** Evaluate the Section 19.4 gates.
- **Scope** W1–W5 on E1–E2 and W1–W6 on E3, including paired Qwen standalone and PD measurements, Nsight comparisons and host overhead.
- **Prerequisites:** M17-T01.
- **Deliverables:** `docs/reports/PERF_PARITY.md` with paired measurements.
- **Acceptance** Meet all applicable Section 19.4 gates. Fix regressions and repeat affected measurements before qualification.
- **DoD:** Global DoD.

#### M17-T03 — Measured optimisations (backlog in Section 19.5)
- **Objective:** Improve performance with evidence.
- **Scope:** One optimisation per change. Each one includes a hypothesis, a benchmark before and after, and a parity re-check.
- **Prerequisites:** M17-T02.
- **Acceptance:** Every merged optimisation shows a statistically significant improvement and no parity regression.
- **DoD:** Global DoD.

---

### M18 — Production Readiness

#### M18-T01 — Documentation and runbooks
- **Scope:** Architecture docs, ADRs, developer guide, configuration reference (CLI/env), operations runbook (startup log interpretation, memory planning, shutdown, troubleshooting), migration guide from the Rust server.
- **Prerequisites:** M17-T01.
- **Acceptance:** Docs reviewed. Every config option is documented.
- **DoD:** Global DoD.

#### M18-T02 — Container image and deployment parity
- **Scope:** A C++ Dockerfile equivalent to `docker/workers-ai/Dockerfile` (pinned CUDA 13.0 runtime packages, NCCL, NVRTC headers copied for runtime compilation, Mooncake, router and both PD roles). Image size comparison.
- **Prerequisites:** M17-T01.
- **Acceptance** The image passes standalone and two-node RDMA end-to-end tests on Hopper.
- **DoD:** Global DoD.

#### M18-T03 — Observability (scope per [Q] Q-15)
- **Scope:** Levelled structured logs (done in M02), optional `/health` and `/metrics` (CC-3) behind flags, NVTX coverage parity, diagnostics counters exported.
- **Prerequisites:** M07-T03.
- **Acceptance:** Agreed scope delivered. Defaults keep reference HTTP behaviour.
- **DoD:** Global DoD.

#### M18-T04 — Release qualification
- **Scope** Complete sanitizer and static analysis checks, license audit, version tagging and rollback drills for standalone, router and both PD roles.
- **Prerequisites:** M18-T01..T03, M17-T02.
- **Acceptance** Sign off the full Qwen matrix and all shared infrastructure under Section 24.1, including M16 production PD evidence. Any missing result blocks M19.
- **DoD:** Global DoD.

---

### M19 — Final phase, Kimi K2

**Entry condition.** Begin only after M18-T04 signs off Qwen and the core inference infrastructure. Kimi’s large weight footprint makes validation costly. Check the actual shard sizes, packed expert format, per-rank memory and cache headroom before reserving hardware. Keep synthetic tests for debugging only. If the full checkpoint cannot be validated, leave M19 open.

#### M19-T01 — Checkpoint preparation and MLA attention
- **Objective** Port Kimi MLA (absorbed latent).
- **Model preparation** Pin the full checkpoint and capture its Rust GPU and performance baselines using the M00 procedure. Add Kimi nested/flat config fields, the converted tokenizer (Q-04), templates, YaRN fixtures, latent cache geometry and the original FP8 PD layout. Port the Kimi profile and batch layout tests.
- **Scope:** QKV down-projection + norms + scatter (`mla_qkv_norm_scatter`), query RoPE, absorbed weights precomputation (`w_uk_t`, `kv_up_proj`, `w_uv`), WGMMA2 decode with split profiles (`mla_split_profile`, dominant prefix, adaptive, single row), `flash_attention_mla_reduce`, latent gather/overlay, dense materialisation for prefill, FA3 exact BF16 and FP8 prefill paths and their env switches, FP8 KV cache (`INFIRE_KIMI_FP8_KV_CACHE`), cache-proportional scratch.
- **Prerequisites:** M18-T04, M10-T01.
- **Original refs:** `transforms/kimi_mla_attention.rs` (2.6k), `kernels/{mla,materialize_mla_kv,fa3_exact,fa3_fp8}.rs`, `mla_decode.cuh`, `fa3_*.cuh`.
- **New files:** `src/openinfer/runtime/layers/kimi_mla_attention*.{h,cc}` (split into decode/prefill/weights files), launchers and `src/openinfer/kernels/ops/mla/`.
- **Tests:** Ported `mla.rs` (26), `fa3_*` (22), `materialize_mla_kv.rs` (6), `kimi_mla_attention.rs` (8) tests.
- **Acceptance:** All ported tests pass on H200.
- **Risks/Mitigation:** The highest complexity in the codebase → split into sub-tasks per path (decode, BF16 prefill, FP8 prefill) during execution. Each must pass its tests before the next.
- **DoD:** Global DoD.

#### M19-T02 — INT4 MoE
- **Objective:** Port Kimi MoE.
- **Scope:** INT4 pack-quantized loading (`weight_packed` i32 → u32, scales), Marlin repack, sigmoid top-k router (warp, count variants, bias, `routed_scaling_factor`, `norm_topk_prob`), the grouped WGMMA int4 GEMMs, decode-direct variants, Marlin chunk scheduling (`OPENINFER_MOE_MARLIN_CHUNK`), compact routing (`OPENINFER_MOE_COMPACT_ROUTE`), expert continuation kernels, the fused shared-expert + router GEMM, and the dense MLP for the first-k layers.
- **Prerequisites:** M19-T01 (shared infrastructure), M14-T03.
- **Original refs:** `transforms/kimi_moe.rs` (3.2k), `kernels/{experts,experts_continuation,router}.rs`, `experts_continuation.cuh`.
- **New files:** `src/openinfer/runtime/layers/kimi_moe*.{h,cc}`, launchers and `src/openinfer/kernels/ops/moe/`.
- **Tests:** Ported `kimi_moe.rs` (13), `experts.rs` (11), `router.rs` (4) tests.
- **Acceptance:** Tests pass.
- **DoD:** Global DoD.

#### M19-T03 — Peer collectives
- **Objective:** Port the peer-memory collectives (used by Kimi).
- **Scope:** Peer enablement probing, `PeerAllreduce`, `PeerBroadcast`, `PeerGather`, `PeerArRms`, `PeerArRmsPush`, `PeerArRms2sp` (state build, pointer tables, barrier flags), eager build outside capture, per-rank graph capture and per-rank launch workers, the bs1 parallel-children graph.
- **Prerequisites:** M19-T01.
- **Original refs:** `kernels/peer_allreduce.rs` (2.5k lines), `peer_allreduce.cuh`, `context.rs` peer cells, `transforms/peer_ar_rms.rs`.
- **New files:** `src/openinfer/kernels/launchers/peer_allreduce.{h,cc}`, `runtime/layers/peer_ar_rms.{h,cc}`, `runtime/rank_launch_workers.{h,cc}` and `src/openinfer/kernels/ops/collective/`.
- **Tests:** Ported `peer_allreduce.rs` tests (14) on 8 GPUs. The stress tests (`PEER_*STRESS_ROWS`).
- **Performance:** Per-rank launch-worker design vs scoped-thread spawning (benchmark; the default is chosen by measurement).
- **Acceptance:** Ported tests pass. Collective results are bit-equal to the reference kernels on the same inputs.
- **DoD:** Global DoD.

#### M19-T04 — Kimi layer, execution policy, H200 profile
- **Objective:** Kimi model assembly and the server-policy parity.
- **Scope:** `KimiK2Layer` (plain/fused pre-attention norm, fused post-attention, dense/MoE FFN), the peer fused AR+RMS paths with parity A/B residual buffers, the Kimi execution policy and profile validation in serving, `validate_kimi_h200_profile`, `separate_prefill_jobs`.
- **Prerequisites:** M19-T02, M19-T03, M07-T03.
- **Original refs:** `transforms/kimi_k2_layer.rs`, `loader/kimi_k2.rs`, `infire-server/src/lib.rs`.
- **Tests:** Synthetic small Kimi parity on 8 GPUs, if feasible ([Q] Q-17: synthetic configs must satisfy the kernel constraints, e.g. heads ≤ 64 per rank).
- **Acceptance:** Profile locks, negative tests and model assembly pass. Full-model parity is required in M19-T05.
- **DoD:** Global DoD.

#### M19-T05 — Kimi K2 validation on 8×H200 per role
- **Objective** Validate full-checkpoint generation, PD and performance.
- **Scope:** Decode TP8/PP1 (`OPENINFER_MAX_BATCH_TOKENS=4096`), prefill TP8/PP1 (49152/50176) and TP4/PP2 (16384/32768), the BF16 and FP8 cache variants, the needle test, E4 W1–W6 performance and the production FP8 PD profile.
- **Prerequisites:** M19-T04 and the Kimi baseline captured in M19-T01.
- **Acceptance** Pass Section 20.3 model checks, needle tests and Section 19.4 performance gates. Validate OpenInfer prefill and decode over Mooncake RDMA against standalone generation. Re-run Qwen, PD and release regression checks.
- **DoD:** Global DoD + milestone review.

---

## 22. Milestones and Task Dependencies

### 22.1 Milestone overview

| Milestone | Name | Hardware needed | Depends on | Exit criterion |
|---|---|---|---|---|
| M00 | Baseline & reference harness | CPU (T01, T02); Hopper (T03, T04) | — | Fixtures + perf baseline committed |
| M01 | Build foundation | CPU | approval | Host presets green in CI |
| M02 | Base utilities | CPU | M01 | RNG/bitset/bf16/queues tested |
| M03 | Qwen configuration and bundles | CPU | M02, M00-T02 | Pinned inputs, state profiles and tensor inventories |
| M04 | Tokenizer & chat | CPU | M02, M03, M00-T02 | 100 % tokenizer/template parity |
| M05 | Engine API and PD protocol | CPU | M02, M03 | State geometry, planner, import and reservation tests |
| M06 | Scheduler | CPU | M05, M00-T02 | 45 batcher tests and matching scheduling decisions |
| M07 | Serving and PD router | CPU | M04, M06 | HTTP parity and paired fake-role tests |
| M08 | CUDA platform | SM 8.x + CUDA 13, Hopper for full coverage | M01 | Wrapper tests green |
| M09 | Runtime core | SM 8.x or Hopper | M08, M05 | Arena/contexts tested |
| M10 | Shared and Qwen MoE kernels | SM 8.x and Hopper | M03, M08, M09, M00-T02 | Operator contracts and applicable launch parity |
| M11 | 2026 Qwen MoE executor | SM 8.x, Hopper | M07, M10 | Both 35B checkpoints and PD handoff |
| M12 | Distributed Qwen MoE | Multi-GPU Hopper | M11 | TP/PP, 122B checkpoint and state sharding |
| M13 | Qwen family coverage | Hopper | M12 | Full MoE and dense matrix, standalone and split |
| M14 | Llama and Mistral compatibility | E1–E2 | M13, M00-T03/T04 | Model checks and needle tests |
| M15 | Python (optional) | Hopper | M14-T01 | pytest suites green |
| M16 | Production PD qualification | E3, H200 + RDMA | M13 | Qwen RDMA matrix and failure recovery |
| M17 | Correctness and performance | E1–E3 | M13, M14, M16, M00-T04, M15 if shipped | Sections 19–20 and 24 h soak |
| M18 | Qwen and core release | E1–E3 | M17 | Standalone and PD release sign-off |
| M19 | Kimi K2 (final) | E4, H200 + RDMA | M18-T04 | Full-weight validation, performance and OpenInfer RDMA handoff |

### 22.2 Task dependency graph

Edges show implementation prerequisites. Run M11 with M10-T04 on SM80 or M10-T05 on Hopper. Completion requires the applicable results from both tiers.

```mermaid
flowchart LR
  M00T01[M00-T01] --> M00T02[M00-T02] --> M00T03[M00-T03] --> M00T04[M00-T04]
  M01T01[M01-T01] --> M01T02[M01-T02] --> M01T04[M01-T04]
  M01T01 --> M01T03[M01-T03] --> M01T04
  M01T01 --> M01T05[M01-T05]
  M01T03 --> M02T01[M02-T01]
  M02T01 --> M02T02[M02-T02] & M02T03[M02-T03] & M02T06[M02-T06] & M02T05[M02-T05]
  M02T01 --> M02T04[M02-T04]
  M00T02 --> M02T04
  M00T02 & M02T06 --> M03T06[M03-T06] --> M03T01[M03-T01]
  M02T06 --> M03T02[M03-T02]
  M03T01 --> M03T02
  M02T06 --> M03T03[M03-T03]
  M03T01 & M03T03 --> M03T04[M03-T04] --> M03T05[M03-T05]
  M00T02 & M03T06 --> M04T01[M04-T01] --> M04T02[M04-T02]
  M04T01 & M03T01 --> M04T03[M04-T03] --> M04T04[M04-T04]
  M02T01 --> M05T01[M05-T01]
  M02T02 --> M05T02[M05-T02]
  M03T02 --> M05T03[M05-T03] --> M05T05[M05-T05]
  M03T01 --> M05T04[M05-T04]
  M03T04 --> M05T05
  M05T01 & M05T02 & M05T03 --> M05T06[M05-T06]
  M05T06 & M02T05 --> M06T01[M06-T01] --> M06T02[M06-T02]
  M06T01 --> M06T03[M06-T03]
  M04T04 --> M07T01[M07-T01] --> M07T02[M07-T02] --> M07T03[M07-T03] --> M07T04[M07-T04]
  M06T01 --> M07T02
  M03T04 & M03T02 --> M07T03
  M04T02 --> M07T04
  M07T03 & M06T02 & M05T06 --> M07T05[M07-T05]
  M01T05 --> M08T01[M08-T01] --> M08T02[M08-T02] --> M08T05[M08-T05]
  M08T01 --> M08T03[M08-T03] --> M08T04[M08-T04]
  M08T02 --> M09T01[M09-T01]
  M08T03 --> M09T02[M09-T02]
  M09T01 & M09T02 & M05T04 --> M09T03[M09-T03] --> M09T04[M09-T04]
  M08T05 --> M09T04
  M08T03 --> M10T01[M10-T01]
  M10T01 & M09T01 & M09T02 & M08T05 --> M10T02[M10-T02] --> M10T03[M10-T03]
  M10T03 --> M10T04[M10-T04 SM80]
  M10T03 & M00T02 --> M10T05[M10-T05 SM90a]
  M10T02 & M03T06 --> M10T06[M10-T06]
  M10T04 --> target{Per GPU target}
  M10T05 --> target
  target & M10T06 & M09T04 & M03T04 --> M11T01[M11-T01] --> M11T02[M11-T02] --> M11T03[M11-T03] --> M11T04[M11-T04]
  M05T05 --> M11T02
  M08T04 --> M11T03
  M07T04 --> M11T04
  M11T02 & M07T05 --> M11T05[M11-T05]
  M11T04 & M11T05 & M08T05 --> M12T01[M12-T01] --> M12T02[M12-T02] --> M12T03[M12-T03] --> M12T04[M12-T04]
  M12T04 --> M13T01[M13-T01] --> M13T02[M13-T02] --> M13T03[M13-T03]
  M13T03 & M00T04 --> M14T01[M14-T01] --> M14T02[M14-T02] --> M14T03[M14-T03] --> M14T04[M14-T04]
  M14T01 --> M15T01[M15-T01 optional]
  M13T03 --> M16T01[M16-T01] --> M16T02[M16-T02] --> M16T03[M16-T03]
  M15T01 -. if shipped .-> M17T01
  M14T04 & M16T03 --> M17T01[M17-T01] --> M17T02[M17-T02] --> M17T03[M17-T03]
  M17T01 --> M18T01[M18-T01] & M18T02[M18-T02]
  M07T03 --> M18T03[M18-T03]
  M18T01 & M18T02 & M18T03 & M17T02 --> M18T04[M18-T04]
  M18T04 --> M19T01[M19-T01] --> M19T02[M19-T02]
  M19T01 --> M19T03[M19-T03]
  M19T02 & M19T03 --> M19T04[M19-T04] --> M19T05[M19-T05]
```

### 22.3 Parallelisable tracks

- **Host.** Pin Qwen inputs in M03 and run the PD protocol, scheduler and paired server tests through M07 with fake executors.
- **GPU.** Develop shared operators and the Qwen-specific kernels in parallel. Start reduced M11 tests as soon as the SM80 path works. Collect M00-T03/T04 separately for M14.
- **Qualification.** M14 and M16 run independently after M13. M17 requires both. No Kimi work starts before M18-T04.

---

## 23. Risk Assessment and Mitigation

| ID | Risk | Likelihood | Impact | Mitigation | Owner milestone |
|---|---|---|---|---|---|
| R-01 | **No Hopper hardware available** | High (currently true) | Blocks M00-T03/T04, M10-T05 validation and final parity | Run SM80 functional tests while arranging E1–E3 access ([Q] Q-03) | M00, M08+ |
| R-02 | Numerical drift from operator extraction or host-side differences (launch params, stream ordering, buffer aliasing, batch composition) | Medium | High | Preserve SM90a arithmetic and PTX, compare launch fixtures and operator outputs, 1:1 port of stream/event choreography; compute-sanitizer racecheck; synthetic-weight parity; layer-bisect tooling | M10–M14, M19 |
| R-03 | Tokenizer parity gaps (regex Unicode tables, added-token handling, Qwen special tokens and template defaults) | Low–Medium | High (changes prompts) | ADR-006 pins the reference crate and its dependencies. Differential tests cover the bridge and prompt rules. | M04 |
| R-04 | Jinja semantic differences (minja vs minijinja) | Medium | Medium–High | Differential renders on all bundled templates and compatibility handling in `chat` ([Q] Q-07) | M04 |
| R-05 | yalantinglibs maturity/API gaps (chunked SSE streaming, disconnect detection, backpressure) | Medium | Medium | Day-1 spike in M07-T02; alternatives listed (Section 12); the serving layer is isolated behind a small interface | M07 |
| R-06 | RNG position drift on replay or PD handoff | Medium | Changes seeded results | Test request isolation, first-token handling, chunking, eviction and replay with deterministic OpenInfer fixtures | M06, M11, M16 |
| R-07 | Kimi weight footprint and specialised MLA, INT4 and peer kernels | High | High for M19 | Verify packed weights and per-rank capacity before allocation. Use synthetic fixtures for debugging and require full-checkpoint evidence for completion. | M19 |
| R-08 | CUDA graph capture constraints (no allocation or HtoD during capture, peer state init) | Medium | Medium | Eager initialisation as in the reference; capture tests; graph on/off parity | M11–M12 |
| R-09 | Memory planner mismatch → OOM or fewer KV pages | Medium | Medium | Pure-function port with table tests; compare with the "cache pages" log lines | M05, M11 |
| R-10 | Device ABI struct layout mismatch | Low | High (silent corruption) | `static_assert`s + NVRTC `offsetof` probe test | M09 |
| R-11 | Compiler/library feature gaps (GCC 13 lacks some C++23 library parts) | Medium | Low | Feature policy in Section 14.5; Q-01 on raising the baseline | M01 |
| R-12 | Dependency bloat / compile times (yalantinglibs, Abseil) | Medium | Low–Medium | Limit includes to `.cc` files; precompiled headers optional; measure in M01-T03 | M01 |
| R-13 | Missing RDMA hardware or incompatible transfer layout | High | Blocks production qualification | Schedule two H200 nodes early. Run fake and TCP tests continuously, then require RDMA results for the release matrix. | M05–M07, M11–M16 |
| R-14 | Scope creep (new models from `TODO.md`, new endpoints) | Medium | Medium | Non-goals NG2/NG4; change control through this roadmap | all |
| R-15 | Reference behaviour that is buggy or unintentional (e.g. any-path routing, 400 for internal errors) | Medium | Low | Preserve by default; document; change only via approved CC entries ([Q] Q-09) | M07 |
| R-16 | Long-run resource leaks (graphs, pinned memory, NCCL) on restart/shutdown paths | Medium | Medium | Destruction-order tests; device free-memory before/after checks; soak tests | M11, M17 |
| R-17 | NVRTC/driver version differences between environments change the generated code | Low–Medium | Medium | Pin CUDA versions in environments; record versions in manifests; compare cubin hashes | M10 |
| R-18 | Hybrid Qwen loses recurrent state at handoff or replay | Medium | Silent generation drift | Compare state at chunk boundaries, poison recycled slots and check deterministic continuation against standalone. | M05, M10–M16 |

---

## 24. Acceptance Criteria and Definition of Done

### 24.1 Project-level acceptance criteria [P]

**M18-T04 is the entry gate for M19.** Require all of the following for the Qwen and core release.

1. Pass all applicable Section 6 requirements, including 100% HTTP differential equality on shared fixtures and Python tests if shipped.
2. Validate every Qwen checkpoint and topology, plus Llama and Mistral, against Section 20.3. Require teacher-forced numerical checks, greedy and sampling reports, needle retrieval and deterministic OpenInfer replay.
3. Pass standalone and production PD on the Qwen matrix, including state integrity, first-token and RNG checks, cancellation, safe drain and the 24 h soak. Attach the M16 RDMA report.
4. Meet Section 19.4 on E1–E3 with paired measurements.
5. Require clean sanitizers and clang-tidy, ≥ 85% host-module line coverage, documented public headers and reproducible offline builds with pinned, licensed dependencies.
6. Verify shutdown, startup diagnostics, runbooks, rollback and the deployment image for both roles and the router.

**M19 completes the roadmap.** Repeat the applicable gates for Kimi on E4, including full-weight numerical and performance validation, profile locks and OpenInfer PD on RDMA. Keep the Qwen regression suite green.

### 24.2 Global Definition of Done (applies to every task) [P]

- [ ] Code follows the Google C++ Style Guide (deviations documented in `docs/CODING.md`). clang-format clean.
- [ ] clang-tidy has no new findings. GCC and Clang build with `-Werror`.
- [ ] Unit tests were added or updated. All tests in the affected labels pass locally and in CI.
- [ ] Host code is ASAN/UBSAN clean (and TSAN clean where concurrency is involved).
- [ ] Differential/golden tests updated where applicable. Fixture changes are justified.
- [ ] No new global mutable state. Configuration flows through `RuntimeOptions`.
- [ ] Ownership, lifetime and thread-safety are documented in the headers.
- [ ] Performance validated for host and SM90a hot paths with measurements in the PR description. SM80 functional work uses Section 20.3.
- [ ] The `infire` submodule is at the pinned `openinfer` fork commit (visibility-only diff over upstream `eab0079`, pushed to `divedb/infire`) and its working tree is unchanged (`git -C infire status --porcelain` shows only the pre-existing `?? TODO.md`).
- [ ] `roadmap.md` progress tracker updated (Section 26), and new decisions recorded as ADRs.
- [ ] The tree builds and tests green at the end of the task (no broken intermediate states).

---

## 25. Open Questions and Architectural Decisions

### 25.1 Open questions (need answers before or during the indicated milestone)

| ID | Question | Why it matters | Needed by |
|---|---|---|---|
| Q-01 | Is GCC 13.3 + Clang 18 an acceptable minimum, or should the baseline be GCC 14+ (more C++23 library features)? | Feature policy, CI images | M01 |
| Q-02 | **Resolved 2026-12-20.** Start with 2026 Qwen MoE, then the wider Qwen family and Infire reference checks. M18 qualifies Qwen and core infrastructure. Kimi follows in M19. | Release scope | M03 |
| Q-03 | When can we secure Hopper for Rust baselines and full Qwen checkpoints, and two H200 nodes for RDMA? The local RTX 4080 SUPER covers reduced SM80 tests. The 2026-12-19 cost decision leaves target hardware access unresolved. Size Kimi separately at M19 entry. | GPU validation and release | M00-T03, M11, M16, M19 |
| Q-04 | What tokenizer type does the deployed Kimi K2 checkpoint use (`tokenizer.json` BPE vs tiktoken-style)? Are any other tokenizer components needed? **Answered (2026-12-19):** tiktoken-style — Kimi K2 ships `tiktoken.model` (163 584 mergeable ranks) + `tokenization_kimi.py` and **no** HF `tokenizer.json`; serving with the reference therefore requires a converted file. `tools/convert_kimi_tiktoken.py` produces one (all-split merge table in rank order, the `pat_str` `Split` + `ByteLevel` pre-tokenizer, 256 added tokens) and is validated id-for-id against tiktoken over the fixture corpus (378 texts × both special settings, 0 mismatches). No other components needed (plain BPE, no normalizer). | Tokenizer scope | M19 |
| Q-05 | M03-T06 pins the Qwen matrix. Which exact Infire checkpoints/revisions are the parity references (Llama-3.1-8B-Instruct, Llama-4-Scout-17B-16E-Instruct, Kimi K2.7 Code)? **Partially answered (2026-12-19):** tokenizer/config/chat-template files obtained from ModelScope (`LLM-Research/Meta-Llama-3.1-8B-Instruct`, `LLM-Research/Llama-4-Scout-17B-16E-Instruct`, `moonshotai/Kimi-K2-Instruct`; digests pinned in `tests/golden`) and the CPU fixtures regenerated from them. The weight checkpoints for the GPU tasks are still to be fetched (paths in `tests/golden/README.md`). | Fixture reproducibility | M00-T03 |
| Q-06 | **PD resolved 2026-12-20.** Required in the core architecture and release. Hardware availability remains in Q-03. Should the optional Python bindings ship? | Python packaging | M15 |
| Q-07 | Is a small in-house Jinja subset acceptable as a fallback if minja diverges? | Chat parity risk | M04 |
| Q-08 | Confirm yalantinglibs for serving (vs Boost.Beast/drogon) after the M07-T02 spike | Serving stack | M07 |
| Q-09 | Should reference quirks be preserved exactly (any method/path accepted; non-streaming OpenAI paths return the raw `PromptResponse`; catch-all 400)? Approve CC-1…CC-5 and the shutdown timeout default | API compatibility | M07 |
| Q-10 | Project location and naming: C++ at the repository root with `infire/` as the reference (proposed), or a subdirectory? Project/namespace name `infire` vs `openinfer`? **Answered 2026-12-19 (M01-T01, revised on review the same day):** C++ at the repository root, `infire/` as the untouched reference; `project(openinfer)`, namespace `openinfer::*`, repository/org name OpenInfer. The skeleton first landed with the `infire` namespace; renamed to `openinfer` on review so the port's identifiers never collide with the reference's. | Layout | M01-T01 |
| Q-11 | **Revised 2026-12-20.** Qwen is the first implementation target. Prioritise the 2026 MoEs in Section 6.1. Keep GLM and DeepSeek on the optional backlog outside this sequence. Kimi is the final phase because of weight size. | Model order and validation | M03 |
| Q-12 | Link CUDA libraries directly (proposed) or `dlopen` them at runtime like cudarc's `dynamic-loading`? | Deployment flexibility | M08 |
| Q-13 | Confirm the performance parity thresholds and set Qwen standalone and PD budgets per profile (Section 19.4) | Acceptance | M00-T04 |
| Q-14 | How should crate-private reference functions (e.g. `compute_rope_factors`, `mla_split_profile`) be covered by fixtures without modifying `infire/`? Options: port the reference unit-test expectations literally, or copy the function into the harness with attribution. **Answered 2026-12-19 (owner decision):** neither — make them public in our reference fork instead. `infire` is pinned to branch `openinfer` on `divedb/infire` (`43bb9ec`, a four-line visibility-only diff over upstream `eab0079` that publishes `mod rope`/`mod arch` and the two RoPE functions); the harness calls the reference crate directly, the verbatim-copy machinery was deleted, and the affected fixtures now carry `"provenance": "public_api"`. Justification: this is a full C++ rewrite and the Rust tree is scaffolding that gets dropped at parity, so a fork-tracked, documented visibility diff costs less than copy machinery. `mla_split_profile` (in the large private `cuda` module) gets the same treatment when the Kimi kernel fixtures land (M19); the kernel-launch anchor blocks in the harness remain verbatim text comparisons, which is curation evidence, not execution. | Fixture coverage | M00-T02 |
| Q-15 | Which CI system and observability requirements (Prometheus metrics, OpenTelemetry)? **Partially answered 2026-12-19 (M01-T04):** CI = GitHub Actions (`.github/workflows/ci.yml`, thin wrapper over CI-agnostic `tools/ci/*.sh` so the system stays swappable; the repository is hosted on GitHub under the owner's account). The observability half (Prometheus/OpenTelemetry) stays open for M18-T03. | M01-T04, M18-T03 | M01 |
| Q-16 | Does any reference code path rely on the shared `sync` event between `WorkStreamSet::split()` children (TD-09), or can children use separate events? | Correctness of the TD-09 fix | M09-T04 |
| Q-17 | Which synthetic Kimi configurations meet the kernel constraints for lower-cost debugging? Full-checkpoint validation remains necessary. | Kimi test strategy | M19 |

### 25.2 Architectural Decision Records

| ADR | Title | Status | Decision | Alternatives considered | Consequences |
|---|---|---|---|---|---|
| ADR-001 | Operator-first CUDA layout | Approved | Group CUDA code under `ops/<family>/` with local specialisations. Keep primitives in `arch/` and NVRTC entry points in `modules/`. | Monolithic source, separate copies of the operator tree per architecture | Share implementations and validate SM90a extraction against the frozen reference (Section 18.2). |
| ADR-002 | Error model | Proposed | `absl::Status`/`StatusOr`; no exceptions in project code | `std::expected<T, E>`; exceptions | One vocabulary, Google style, test matchers. Adapters catch third-party exceptions |
| ADR-003 | Host-only build | Proposed | CUDA optional; host modules CUDA-free | Single CUDA-required build | Local and CI development without GPUs |
| ADR-004 | Engine boundary | Proposed | Abstract `ModelExecutor` with the reference semantics | Templates/concepts (static polymorphism) | Testability via mock/fake executors. One virtual call per step (negligible) |
| ADR-005 | Serving library | Proposed | yalantinglibs `coro_http` | Boost.Beast, drogon, cpp-httplib | Coroutines, server + client in one library. Maturity risk (R-05) |
| ADR-006 | Tokenizer | Revised 2026-12-21 | Use the official `tokenizers` crate through a small private Rust FFI in OpenInfer, with C++ streaming decode | External C wrapper fork, native C++ BPE + Oniguruma | Exact pins and offline builds preserve the reference dependency versions. The bridge exposes fallible operations, `encode_fast` and `set_encode_special_tokens` without modifying dependencies. |
| ADR-007 | Chat templates | Implemented locally, pending review | Unmodified upstream minja + nlohmann/json with compatibility handling in `chat` | Jinja2Cpp (Boost), inja (incomplete Jinja2) | Pinned Qwen and Infire templates pass the render comparisons |
| ADR-008 | Request-local sampling | Revised 2026-12-20 | Require seeded reproducibility, correct distributions and PD continuation by logical position. Select the generator in M06. | Mandate the Rust RNG stream | Retain the tested ChaCha20 helper for differential work. Cross-engine sampling tests compare probabilities and frequencies. |
| ADR-009 | No C++20 modules | Proposed | Headers | Modules | Re-evaluate later |
| ADR-010 | BF16 runtime | Proposed | Keep BF16 model execution. Describe recurrent state, accumulation and cache formats explicitly in operator contracts. | Template the engine over dtype | Preserve the precision required by the pinned checkpoint and its state transfer layout. |
| ADR-011 | Dependency management | Proposed | Git submodules; system exceptions for CUDA/NCCL/Mooncake/OpenSSL | Conan/vcpkg/FetchContent (disallowed) | Reproducible, offline builds |
| ADR-012 | Repository layout | Approved (2026-12-19, revised the same day) | C++ at the root, `infire/` as the reference; `project(openinfer)`, namespace `openinfer::*`, repo OpenInfer | Subdirectory `cpp/`; `infire` as the port's namespace | Q-10 answered 2026-12-19; naming revised `infire` → `openinfer` on review |
| ADR-013 | Threading | Proposed | One synchronous model thread; coroutine HTTP I/O; persistent per-rank launch workers (benchmarked) | Fully async engine; per-step thread spawns | Matches the reference behaviour; lower host overhead [I] |
| ADR-014 | SM80 functional validation | Approved | Compile shared and SM80 operators for the actual SM 8.0/8.6/8.9 target under the development switches in Section 14.7. | Hopper-only testing | Exercise the shared host stack earlier. Production and final parity remain on Hopper. |
| ADR-015 | Required PD | Revised 2026-12-20 | Carry Infire role and state ownership through host contracts, GPU execution and release. Require Mooncake RDMA for production. | Standalone-only build | Fake and TCP tests provide early coverage. M16 blocks release until Qwen PD passes. |
| ADR-016 | Huge-page advice on weight mappings | Proposed (2026-12-20) | `MmapFile` maps shards exactly as the reference does: `PROT_READ`/`MAP_SHARED` and no `madvise`. `Options::huge_pages` requests `MADV_HUGEPAGE` as an opt-in, best-effort advice (refused → warning, mapping kept) for a measured A/B under G3 | Advise `MADV_HUGEPAGE` by default, as §3.5 and §15.4 assumed the reference did | Memory behaviour of the port equals the reference's by default. Finding: `memmap2` 0.9.5's `MmapOptions::huge` applies to anonymous mappings only, so the reference's `huge(Some(30))` on a file map does nothing. Enabling THP for weights is an optimisation to measure, not one inherited |
| ADR-017 | Infire architecture, Qwen first | Adopted 2026-12-20 | Keep one Infire-style runtime. Specialise operators and describe weights and state through model plans. | Per-model engine stacks | Use Rust for shared semantics and independent numerical checks for Qwen. Validate the core before Kimi. |
| ADR-018 | Environment configuration | Adopted 2026-12-20 | Keep `Env` generic. Define `OPENINFER_*` settings, CLI precedence and model policies in `config`. | Individual parsers for Infire flags in `base` | Typed getters reject invalid values consistently. Callers choose missing-value defaults. |
| ADR-019 | Sampling semantics | Implemented locally 2026-12-22 | Use the portable top-k and renormalized top-p sampler for standard single-GPU draws on both architectures. Retain Infire’s cluster draw in the parity family. | Use the original draw for generation | The original inclusive-prefix index selects only the first candidate at top-k two. See [regression](bugs/M10-sampling.md). |

---

## 26. Implementation Progress Tracker

Only check a box after its acceptance criteria and the Global DoD are independently verified. Historical entries keep their original milestone IDs. Use Sections 21–22 for the current sequence and dependencies.

### M00 — Baseline and Reference Harness
- [x] M00-T01: Freeze the reference and run its CPU-only test suites — 2026-12-19, see `docs/reference/BASELINE.md`
- [x] M00-T02: Reference harness for CPU golden fixtures — 2026-12-19, real-tokenizer fixtures added same day. `reference/harness` (9 generators, public API only), 79 fixtures in `tests/golden` from reference `eab0079` (35 MB, byte-identical on regeneration), `tools/regen_golden.sh`; `--check` and `--test` (9 self-tests) pass. Fixtures committed in the repository's first commit (`a894c21`). Q-04/Q-05 answered for the tokenizer side (ModelScope files, Kimi tiktoken conversion); Q-14 first resolved by verbatim copies, then same-day revised to public modules in the reference fork (harness calls `infire::rope`/`infire::arch` directly; rope and kv-geometry fixtures carry `public_api` provenance).
- [ ] M00-T03: GPU golden outputs from the reference
- [ ] M00-T04: Performance baseline of the reference

### M01 — Build Foundation
- [x] M01-T01: Repository layout and top-level CMake — 2026-12-19. Root `CMakeLists.txt` (CMake 3.28, C++23, Ninja, `compile_commands.json`), `cmake/{OpeninferOptions,OpeninferWarnings,OpeninferModules,CheckLayering}.cmake`, all 13 module directories from §9 as empty `openinfer_<mod>` STATIC libraries with the §11 dependency edges (CMake 3.28 refuses sourceless STATIC libraries, so an empty placeholder TU is generated in the build tree), `apps/openinfer_server.cc` stub, `tests/unit/smoke_test.cc` (plain main — GoogleTest comes with M01-T03 — linking every host module and asserting C++23 mode plus `<format>`/`<expected>`), and a minimal `CMakePresets.json` (`host-gcc-debug`/`host-gcc-release`; the full matrix arrives with M01-T02) whose build trees live under `~/.cache/openinfer/build/`. Both presets configure, build and pass ctest on GCC 13.3 without CUDA; the layering audit was negative-tested (a host module linking `openinfer_kernels` fails the configure). Q-10/ADR-012 answered by implementation; on review the C++ identifiers were renamed `infire` → `openinfer` the same day (targets, options, `src/openinfer/`, include-guard prefix; the reference env vars and crates keep `infire`).
- [x] M01-T02: Toolchain, presets, formatting, static analysis, sanitizers — 2026-12-19. `tools/dev/setup_ubuntu.sh` installs clang 18.1.3/format/tidy, ccache and the sanitizer runtimes (incl. `libclang-rt-18-dev`). Full `CMakePresets.json` matrix from §14.2 (host×6 incl. asan/ubsan/tsan, cuda×5, `full`) with build trees outside the repo; `cmake/Sanitizers.cmake` implements `OPENINFER_SANITIZER` per target; ccache auto-detected via `OPENINFER_USE_CCACHE`. `.clang-format` (Google/80) and curated `.clang-tidy`. `docs/DEVELOPING.md`. Verified: all six host presets configure+build+ctest green; smoke passes under ASAN/UBSAN/TSAN (TSAN needs WSL `vm.mmap_rnd_bits=28`); `clang-format-18 --dry-run --Werror` and `clang-tidy-18` clean on the skeleton (one real fix: `bugprone-exception-escape` in the smoke test). Finding recorded in §14.5: clang-18+libstdc++-13 cannot use `<expected>`.
- [x] M01-T03: Third-party submodules (approved set) — 2026-12-19. Seven submodules pinned to release tags (abseil-cpp LTS 20260817.0, googletest v1.18.0, benchmark v1.9.5, CLI11 v2.7.2, nlohmann_json v3.12.0, yalantinglibs v0.3.0, minja at reviewed commit 021c229 — it has no tags); `cmake/ThirdParty.cmake` adds each with tests/installs off, `EXCLUDE_FROM_ALL` **and SYSTEM** (the SYSTEM flag is mandatory: cross-directory interface includes are not system by default and abseil's headers poured 122 warnings into our TU before it); coro_http and minja are consumed header-only through `openinfer::coro_http`/`openinfer::minja` interface targets (yalantinglibs' top-level CMakeLists builds nothing when consumed as a subdirectory). `tests/unit/third_party_smoke_test.cc` uses each library once (absl StatusOr, nlohmann, CLI11, minja render, coro_http localhost round-trip); `benchmarks/third_party_bench` links Google Benchmark. `cargo vendor` landed in the tokenizers-cpp fork (`9d14cd8`, pushed): empty-`CARGO_HOME` offline build verified. Licenses in `third_party/LICENSES/` (incl. yalantinglibs NOTICE and the infire reference), `THIRD_PARTY_NOTICES.md`, VERSIONS.md rows complete. All six host presets 100% green; the coro_http test skips under TSAN (third-party runtime races in its own shutdown; M07-T02 re-evaluates); clang-format/tidy clean after curation (`-misc-include-cleaner`, `-clang-analyzer-optin.core.EnumCastOutOfRange`). Clean cold build (ccache cleared): 30.6 s vs ~3 s skeleton — the one-time third-party cost; warm ccache makes the other presets nearly free.
- [x] M01-T04: Continuous integration pipeline — 2026-12-19. Q-15 (CI half) answered: GitHub Actions. `.github/workflows/ci.yml` is a thin wrapper over CI-agnostic `tools/ci/{lint,host-build-test,host-sanitizers,cuda-configure}.sh` (per-preset argument mode for the matrix jobs): lint = clang-format --dry-run --Werror + clang-tidy over tracked sources + frozen-reference check (`infire` shows only `?? TODO.md`) + submodule-status check; host-build-test = gcc/clang × debug/release with ctest `unit|differential`; host-sanitizers = ASAN+UBSAN+TSAN (installing `libclang-rt-18-dev`, the M01-T02 lesson); cuda-configure = configure-only in `nvidia/cuda:13.0.0-devel-ubuntu24.04` (image tag verified on Docker Hub). Every stage verified locally: lint 1m32s (incl. full tidy), build-test and all three sanitizers green; the lint gate negative-tested (a real format violation exits 1). First live run on GitHub happens once the superproject remote exists; the <20 min budget holds in the local numbers with ample margin. GPU stages from §14.4 stay defined-but-disabled until runners exist.
- [x] M01-T05: CUDA toolkit discovery and the host-only build mode — 2026-12-19. `cmake/Cuda.cmake`: `find_package(CUDAToolkit 13.0 REQUIRED)` whenever `OPENINFER_ENABLE_CUDA` is on, plus a soft NCCL probe; `cmake/FindNCCL.cmake` (version from nccl.h MAJOR/MINOR/PATCH, imported target `NCCL::NCCL`). Layering audit extended: host targets may not link `CUDA::*`/`NCCL::*` either — negative-tested with a fake imported `CUDA::fake` target (configure fails with the §11 message). Verified both modes: `host-*` presets untouched (green), the cuda preset fails loudly here because the WSL driver exposes only a 12.4.99 toolkit (§14.3 updated). Known gap documented in CheckLayering.cmake: with CUDA OFF, gated module targets do not exist, so a module-name link degrades to a bare `-l` flag caught at link time instead of configure time.

### M02 — Base Utilities
- [x] M02-T01: Status macros, logging and CHECK policy — 2026-12-19. `src/openinfer/base/status_macros.h`: `OPENINFER_RETURN_IF_ERROR` / `OPENINFER_ASSIGN_OR_RETURN` are Abseil's macros under the project prefix (one include point, a single place for policy and tests), plus `WithContext(status, …)`, the status-with-context helper: `<context>: <message>`, the outer-first order of the reference's `thiserror` display, with the code, the payloads and the location chain kept. `logging.{h,cc}`: `ParseLogLevel` (`info|warning|error|fatal`, case-insensitive — one per `absl::LogSeverity` value; anything else is `InvalidArgument` naming the value), `InitializeLogging(LogLevel)` (`absl::InitializeLog()` behind a once-flag, `MinLogLevel` and `StderrThreshold` both set to the level; idempotent, thread-safe) and `IsLoggingInitialized`. `docs/CODING.md`: style deviations, error rules and the Rust → C++ mapping, the CHECK/DCHECK policy, logging rules. Tests in `tests/unit/base/` (the `tests/unit/<module>/` layout and the new `openinfer_add_unit_test` helper): 22 macro/context tests and 14 logging tests, including an 8-thread `InitializeLogging` race and a child-process probe (`logging_probe.cc`) that asserts the real stderr output per level. All six host presets green, zero clang-tidy findings, clean with `OPENINFER_WERROR=ON`. Abseil findings (LTS 20260817) recorded for later milestones: a second `absl::InitializeLog()` is fatal; after initialisation Abseil keeps only ERROR and above on stderr, so the threshold must be lowered or the startup lines that replace `println!` vanish; the runtime level filter drops messages *after* formatting, so `LOG` operands are still evaluated; `ABSL_RETURN_IF_ERROR` takes a `Status` only (`.status()` for a `StatusOr`); `absl::status_matchers` and `ScopedMockLog` are test-only Abseil targets that the tree does not build, so tests use plain assertions and `absl::LogSink` until test helpers are wanted (M05). The public headers use the `///` Doxygen comment style (`\brief` / `\param` / `\return`), settled in this task's review and recorded in §9 and `docs/CODING.md`.
- [x] M02-T02: DynamicBitset — 2026-12-20. `src/openinfer/base/dynamic_bitset.{h,cc}`: a runtime-sized `std::uint64_t`-word bitset with the operations `cache.rs` uses from `fixedbitset` 0.5.7 — `Set`, `SetRange`, `FindFirstZero` (`zeroes().next()`), `AnyInRange` (`contains_any_in_range`), `CountZeroes` (`count_zeroes(..)`), `IsFull`, `IsClear` — plus `Test` and `size()`. Semantics follow the crate: half-open ranges, an empty set is both full and clear, an out-of-range index or range fails a `CHECK` where the crate panics (death-tested). Invariant: bits past `size()` in the last word stay zero, so `FindFirstZero` is a word scan with `std::countr_one` and `IsFull` falls out of it. Copyable value type; thread safety documented (concurrent `const` only). Tests (`tests/unit/base/dynamic_bitset_test.cc`, 47 cases): edge sizes 0, 1, 63, 64, 65, 127, 128, 129 and 65535 as a parameterized suite; 10^5 random operations per size against a `std::vector<bool>` model (whole-set queries compared every step up to 1024 bits, every 1000th step above); the reference's aligned page search written against the bitset. A boundary-mask mutation was caught by three cases. `benchmarks/base_dynamic_bitset_bench` (GCC release, informational): worst-case `FindFirstZero` 188 ns over 65 536 bits (~0.18 ns/word), `AnyInRange` ~2 ns for 1–128-bit runs, reserve+release 103 ns at half occupancy, `CountZeroes` 1.0 µs over 65 536 bits (software popcount: the x86-64 baseline has no `popcnt`; fine for `pages_available`). All six host presets green, `--gtest_shuffle --gtest_repeat=20` green, format/tidy clean (header checked explicitly), `OPENINFER_WERROR=ON` clean for every target except a pre-existing GCC-release `-Wnull-dereference` in yalantinglibs' bundled asio (`third_party_smoke_test`, reproduced without this change). Two tooling gaps found: `.clang-tidy`'s `HeaderFilterRegex` is relative, so clang-tidy never reports on project headers (enabling it shows one existing finding, `performance-enum-size` on `LogLevel`); and `tools/ci/lint.sh` only sees tracked files, so new files must be staged before the local lint run counts.
- [x] M02-T03: BFloat16 host type — 2026-12-20. `src/openinfer/base/bfloat16.h` (header-only, all `constexpr`): `BFloat16` with `FromBits`/`ToBits`, `FromFloat` (round to nearest even; overflow to infinity; NaN keeps sign and upper payload and gains the quiet bit 0x40) and `ToFloat` (exact; NaN quieted), `IsNan`, and IEEE `==`/`<=>` (`std::partial_ordering`: NaN unordered, ±0 equal) — `half::bf16` 2.6.0 semantics, read from `half/src/bfloat/convert.rs` and its `PartialEq`/`PartialOrd`. Two bytes, trivially copyable and standard-layout (static-asserted), so bf16 device buffers copy straight into it; no arithmetic (widen with `ToFloat`). New harness generator `bf16` → `tests/golden/bf16/half_bf16.json` (1.1 MB, `public_api` of `half`): 20 608 f32 → bf16 vectors (edge values, tie/overflow neighbourhoods of 16 bases, 16 384 random patterns, 4 096 random values in [−8, 8)), the widening and the round trip of all 2^16 patterns, and a 20 × 20 `partial_cmp` matrix; the harness asserts the documented rules (`bits << 16`, identity round trips, NaN quieting, operators agreeing with `partial_cmp`). Fixture set now 80 files; `--check` and the 8 harness self-tests green (the determinism test lists `bf16/`). Tests: `tests/unit/base/bfloat16_test.cc` (13 cases: exhaustive widening, round trip and `IsNan` over 2^16 patterns, ties, overflow, subnormals, NaN payloads, compile-time conversion, comparisons) and the first differential test, `tests/differential/base_bfloat16_golden_test.cc` (`differential` label, new `openinfer_add_differential_test` helper with `OPENINFER_GOLDEN_DIR`; exhaustive equality with the fixture). Mutation-checked: round-half-up and dropping NaN quieting each fail both tests. All six host presets green (the differential test included under ASAN/UBSAN/TSAN), format/tidy clean (header checked explicitly). Layout rule for differential tests recorded in `docs/CODING.md`; fixture catalogue in `tests/golden/README.md`.
- [x] M02-T04: Rust-compatible ChaCha20 RNG and float sampling (compatibility helper, see ADR-008) — 2026-12-20. `src/openinfer/base/chacha_rng.{h,cc}`: `ChaCha20Rng` with `FromSeed`, `SeedFromU64` (rand_core 0.9.3 PCG32 key expansion), `FromOsRng` (`getrandom(2)`, EINTR-retried; returns `absl::StatusOr` where the reference panics), `NextU32`, `NextU64`, `FillBytes`, `GetWordPos`/`SetWordPos` (`absl::uint128`), `GetSeed` and `==` (key + word position, rand_chacha's abstract-state `PartialEq`). Semantics derived from the pinned crate sources: 20-round ChaCha with a 64-bit block counter and zero 64-bit stream id, a four-block (64-word) buffer, `BlockRng::next_u64` joining words low-first including the refill straddle, `fill_bytes` discarding the tail of the last word, `get_word_pos` computed from the post-refill block counter (wrapping to 0 before the first refill) and `set_word_pos` regenerating at the containing block. Stream ids (`set_stream`) are not ported — the reference never calls them. `src/openinfer/base/rust_rand.{h,cc}`: `RandomRangeInclusiveF32(rng, low, high)` = rand 0.9.1 `UniformFloat<f32>::sample_single_inclusive` — one word, `(bits((w >> 9) | 0x3f800000) − 1) · (high − low) + low`, multiply and add in separate statements so FP contraction can never fuse them; non-finite bounds, an empty range or an overflowing width fail a `CHECK` (rand panics). Tests: `tests/differential/base_chacha_rng_golden_test.cc` replays all of `rng/chacha20.json` — 16 seeds × (seed expansion, 10 000 sampler draws, 256 words, 128 u64 values, word positions), 48 skip-ahead cases, 14 `fill_bytes` lengths, 4 explicit keys: 68 cases, 100 % equal on the first build. `tests/unit/base/chacha_rng_test.cc` (20 cases): the RFC 7539 A.1 zero-key keystream (blocks 0 and 1) as an oracle independent of the fixtures, word counting across refills, skip = draw, backwards and 2^40 seeks, `NextU64` across the refill at an odd offset, `FillBytes` byte order and tail, copies, equality, OS seeding, the float formula, one word per draw, range containment and the three death cases. Mutation check: an offset error in the float formula fails both suites; swapping the halves of the straddling `NextU64` is caught **only by the unit test** — the fixture's `raw_u64` reads start word-aligned and never straddle a refill (not on the reference's sampling path, so the fixture was left unchanged). `benchmarks/base_chacha_rng_bench` (GCC release, scalar code): `NextU32` 198 M words/s (target ≥ 100 M), sampler draw 169 M/s, `SeedFromU64` 25 ns, `SetWordPos` 234 ns (one four-block refill). All six host presets green, shuffle/repeat green, format/tidy clean (headers checked explicitly; `std::array` runtime indexing replaced by fixed-index quarter rounds and `std::span` views for `cppcoreguidelines-pro-bounds-constant-array-index`).
- [x] M02-T05: Concurrency primitives: BoundedQueue and TokenStream — 2026-12-20. The original queue implementation and measurements below refer to `src/openinfer/base/legacy/bounded_queue.h`. The active Asio queue is described in §16.2. Original implementation: tokio 1.46 `mpsc::channel` semantics through handles — `BoundedQueue<T>::Create(capacity)` returns a copyable `Sender` (one per producer; the last one gone = disconnect) and a move-only `Receiver`. Sender: `TrySend` (`ResourceExhausted` when full, `Unavailable` when closed), `BlockingSend`, `BlockingReserve`, coroutine `co_await Reserve()` → `absl::StatusOr<Permit>` (`PollSender::poll_reserve`), `IsClosed`, `MaxCapacity`; `Permit::Send` cannot fail, an unused permit returns its slot and keeps the channel connected. Receiver: `TryRecv`/`Recv` → `std::optional<T>`, `IsDisconnected()` (race-free after an empty `TryRecv`), `Close()` (sends and waiters fail `Unavailable`, queued and permitted values still drain), destruction drops queued values. Slots are handed to waiters in FIFO order (no barging by `TrySend`); a preallocated ring, so steady-state sends never allocate. `src/openinfer/base/token_stream.{h,cc}`: the per-request `unbounded_channel` for token ids (`uint32_t`, so a non-template `.cc`) — move-only `Sender` (`Push` never waits, `Unavailable` once the consumer is gone; `Close`; `IsClosed` = the reference's `response_sender.is_closed()`) and `Receiver` (`co_await Next()` → `std::optional<uint32_t>`, `TryNext`, `IsFinished`, `Close`); a second pending `Next` fails a `CHECK`. Coroutines: awaitables implement async_simple's `coAwait(Executor*)` hook, and `internal::ResumeOn` posts the resumption to the awaiting executor after every lock is released — the model thread never runs handler code; without an executor the coroutine resumes inline. One `absl::Mutex` per channel with `absl::Condition` waits (no condition variables), intrusive waiter nodes in the coroutine frame or on the blocked thread's stack. New interface target `openinfer::async_simple` (async_simple headers only, from the pinned yalantinglibs; VERSIONS/NOTICES updated). **Deviation from the §10.1/§10.10 sketches:** handles instead of one `BoundedQueue` object and `std::shared_ptr<TokenStream>` — disconnection is the handles' lifetime, as in tokio; `InferenceTask` will hold a `TokenStream::Sender`. Not ported yet: a receive with timeout (the disagg batcher's `CleanupTick` select) — M16 adds it if needed. Tests (42 cases): `base_bounded_queue_test` (28: one per semantics-table row, permits, blocking waits and wake-ups, coroutine reserve with executor-posted / inline / FIFO / close wake-ups, death tests, and four TSAN stress runs — 8 blocking producers × 2000 with per-producer order, mixed try/blocking/permit senders, 50 rounds of close racing blocked senders, receiver destroyed while producing, coroutine producers on two executor threads) and `base_token_stream_test` (14: order, unbounded, both closure directions, move-assignment, executor-posted and inline wake-ups, single-consumer death test, 50 000-token producer-thread → consumer-coroutine run, consumer drop while producing), on two test executors in `tests/unit/base/test_executors.h`. TSAN-clean over 5 shuffled repeats; 20 shuffled repeats in release. Mutation-checked: inline instead of executor-posted wake-ups fails both executor tests; ignoring permits in the disconnect rule fails three; dropping the closed check of reservations deadlocks a stress test — so unit and differential tests now carry a CTest `TIMEOUT 120`. `benchmarks/base_channels_bench` (GCC release): `TrySend`+`TryRecv` 25 ns, `Push`+`TryNext` 25 ns, a blocking round trip between two threads 22 µs real time (two futex wake-ups under WSL; negligible against a decode step). Findings: (1) **with Clang and libstdc++, async_simple defines `std::coroutine_handle` itself** and collides with `<coroutine>` in the same TU — project code takes coroutine types from `internal/coroutine_resume.h`, rule in `docs/CODING.md` (new *Coroutines* section); (2) **TSAN needs Abseil instrumented**: `absl::Mutex` synchronizes in `mutex.cc`, which the per-target sanitizer flags did not cover, so every protected access was reported as a race — `cmake/ThirdParty.cmake` now builds Abseil with `-fsanitize=thread` under the TSAN preset (scoped with `block()`); (3) this Abseil (20260817) deprecates `MutexLock(Mutex*)` and `Mutex::Unlock()` — reference and `MutexLock(mu, Condition)` forms used. All six host presets green, format/tidy clean (headers checked explicitly).
- [x] M02-T06: Memory-mapped files and strict env parsing — 2026-12-20. `src/openinfer/base/mmap_file.{h,cc}`: `MmapFile`, a move-only read-only mapping of a whole file that does what the reference's `memmap2` 0.9.5 does for a shard — `PROT_READ` + `MAP_SHARED` from offset 0, the descriptor closed as soon as the mapping exists, an empty file mapped as an empty span (a one-byte mapping, the shortest `mmap` accepts). `Options::background_unmap` is on, as in the reference: `munmap` runs on a detached thread named `MmapFile::kUnmapThreadName` (`openinfer-unmap`); if no thread can be started it unmaps on the calling thread and warns (the reference panics). `Options::huge_pages` is off by default; on, it advises `MADV_HUGEPAGE`, and a refused advice warns and keeps the mapping. OS failures are `absl::ErrnoToStatus` statuses (`opening <path>: …`, `mapping <path>: …`); an errno Abseil has no code for becomes `Internal`. **Finding, ADR-016 (§3.5 and §15.4 corrected):** `MmapOptions::huge` applies to anonymous mappings only in `memmap2`, so the reference's shard mappings carry no huge-page advice, and they are `MAP_SHARED`, not the `MAP_PRIVATE` §15.4 had. The port follows the reference; the advice is an opt-in for a measured A/B. `src/openinfer/base/env.{h,cc}` now exposes the generic `Env` API (ADR-018). The config layer owns model settings and defaults. The revised tests cover source errors, absence, explicit false and zero, injected and process access, the shared Rust fixture cases, the intentional acceptance of `true`, and a false fallback for an absent PD override. The original per-variable tests and coverage figures below describe the earlier implementation. For M03-T03, release the page-lock guard before destroying the mapping.

<details>
<summary>Original M02-T06 environment parser and validation notes (superseded)</summary>

`src/openinfer/base/env.{h,cc}`: `GetEnvVar`; `ParseUsize` with the grammar of Rust's `usize::from_str` (optional `+`, ASCII digits, the reference's three `ParseIntError` texts; checked against a `rustc` probe); strict `ParseEnvUsize` (`invalid <name>="<value>": <reason>`) and `ParseEnvBool01` (`<name> must be 0 or 1, got "<value>"`); lenient `ParseEnvUsizeOr` and `ParseEnvBool(value, rule)`; and one function per runtime variable of §3.4 that pins its rule. The three sketched helpers cover only part of the reference: its 15 runtime variables use six rules, and one variable is read with two. Exactly `1`: `KV_ADMISSION`, `DECODE_DIAGNOSTICS`, `MLA_PREFILL_BF16_FA3` in the attention transform. `off|0|false|no` turns off: `GRAPH_CAPTURE`. `1|on|true|yes`: `CPU_OUTPUT`. Anything but `0`: `MLA_PREFILL_FP8_FA3`, `MOE_MARLIN_CHUNK`, `MOE_COMPACT_ROUTE` and the disagg check's reading of `MLA_PREFILL_BF16_FA3` (`ParseEnvMlaPrefillBf16Fa3ForDisagg`). Strict `usize`: `MAX_BATCH_TOKENS`, `TASK_LIMIT`. Lenient `usize`: `GRAPH_CAPTURE_MAX_SIZE`, `GRAPH_CACHE_MAX_ENTRIES` (`0` is passed on), `SAMPLE_TOPK`, `CPU_OUTPUT_THREADS` (`0` means unset). Strict `0|1`: `KIMI_FP8_KV_CACHE`. Values are bytes, so non-UTF-8 takes the same path as in Rust; the defaults stay with the callers (M03-T02 owns the constants). `EnvValue` owns its bytes — as a `string_view` alias it let `EnvValue v = GetEnvVar(..)` dangle, which ASAN caught in the golden test. Tests: `base_mmap_file_test` (15 cases: content, `r--s` and the path in `/proc/self/smaps`, page alignment, empty file, missing file `NotFound`, directory rejected, no descriptor left open, moves incl. self-move, synchronous release seen with `mincore`, the background release seen by its thread name right after the destructor returns and then finishing, advice absent by default and present as `hg` in `VmFlags` when asked for) and `base_env_test` (32 cases: `GetEnvVar`, the `usize` grammar, each rule over 14 spellings, every variable against its rule, the error texts). `base_env_golden_test` replays `kv_pages/kimi_fp8_cache_env.json`: all 8 cases equal in value and message, the reference's panics becoming `InvalidArgument`. The background-release test maps an 8 GiB sparse file on `/dev/shm` and reads one byte every 2 MiB (one page table per read, about 16 MiB and 2 ms of `munmap` in all) and skips without a usable `/dev/shm`; the thread is found by name because a thread count is not a signal under TSAN, whose runtime starts threads of its own. Mutation-checked, 24 mutations, none survived: the `usize` grammar (lone `+`, whitespace, overflow), strict turned lenient, every lenient rule and the strict `0|1` rule altered, four variables moved to another rule, the error naming the wrong variable, release always synchronous / always in the background, `MAP_PRIVATE`, an empty file rejected, a descriptor leak, a move assignment that does not release, an unnamed thread, advice on by default / never given / fatal when refused. Six host presets green, 20 shuffled repeats under ASAN, TSAN, release and Clang debug; `tools/ci/lint.sh` green; format and tidy clean with the headers checked; `OPENINFER_WERROR=ON` clean on the GCC and Clang debug trees. For M03-T03: the page-lock guard has to be released before the `MmapFile` goes away, as the reference does in `Drop`; `OsError` in `mmap_file.cc` is the errno → status pattern until a second module needs it lifted.

</details>

### M03 — Configuration and Model Bundle

All six tasks have local implementations. Keep the boxes open until CI and the remaining §24.2 checks are complete. The nine Qwen fixtures cover model metadata, topology, weight inventories and 28 fixed teacher-forced continuations per checkpoint. Engine versions are pinned in `tools/diff_engines/checkpoints.json`. Full GPU comparisons belong to M11–M13.

- [ ] M03-T06: Pin Qwen fixtures and cross-engine comparisons (start here)
- [ ] M03-T01: ModelConfig parsing for Qwen and Infire fixtures
- [ ] M03-T02: RuntimeOptions and option model with PD roles and profiles
- [ ] M03-T03: Safetensors parser and Tensor
- [ ] M03-T04: ModelBundle::Open
- [ ] M03-T05: tensor-layout tool

### M04 — Tokenizer and Chat

All four tasks have local implementations. Keep the boxes open until CI and the remaining §24.2 checks are complete.

- The golden tests replay both special-token settings, 1,364 stream sequences, 1,297 render cases (including errors), 84 request parses, 735 prompt tokenizations and 240 tokenized chat cases. Tool extraction follows Infire's Llama 3 and Llama 4 formats.
- All nine Qwen checkpoints passed locally, including 72 byte-for-byte chat renders. The tests check each stream step against a full prefix decode. A separate local comparison with Rust `tokenizers 0.21.2::step_decode_stream` matched 15,390 steps over 702 sequences, including steps without output. See `docs/DEVELOPING.md` for the external files required to run the checkpoint tests.
- GCC Release `tokenizer_encode_bench` on Llama 3.1 measured median encode times of 39.8, 38.6, 38.1 and 37.6 ms on the original haystack and insertions at lines 0, 2000 and 4000. A local Rust driver calling `tokenizers 0.21.2` via `encode_fast(text, false)` on the same inputs measured 40.5, 39.7, 36.2 and 36.8 ms. These are warmed CPU timings excluding input loading and serving.
- The private FFI builds offline from an empty Cargo cache and target directory. The 84 C++ cases and two Rust tests pass locally. ASAN, UBSAN and TSAN instrument the C++ side of the bridge.

- [ ] M04-T01: Offline tokenizer FFI build and HfTokenizer
- [ ] M04-T02: Decoding and streaming decoder
- [ ] M04-T03: Chat template rendering
- [ ] M04-T04: Prompt tokenisation rules and tool-call extraction

### M05 — Engine API (host-only)

All six tasks have local implementations. Keep the boxes open until CI and the remaining §24.2 checks are complete.

- The 11 engine and disagg test targets cover 110 cases across all six host presets. Geometry checks cover 108 topologies for nine Qwen checkpoints. RoPE checks compare the f32 bit patterns with the Rust fixtures and the Qwen fixture generated from glibc `powf`.
- The pure planner checks stage placement, CPU output, per-slot state, reservations and overflow. Runtime arena estimates and the M00 GPU log comparison remain pending as described in M05-T05.
- Host transfers validate the checkpoint, layout and reserved ranges before writing. Tests exercise partial writes, cancellation, both fences and state installation. Qwen uses matching TP and PP on both sides. Kimi also supports TP4/PP2 to TP8/PP1.
- GCC Release local microbenchmark (median of five runs) measured 16.2 ns to reserve and release a slot and four aligned pages in an empty pool, and 169.5 ns for a single-stage cache plan including its diagnostic.

- [ ] M05-T01: BatchInstruction, ContinuationState, ModelExecutor interface, test doubles
- [ ] M05-T02: KvPageManager and RAII handles
- [ ] M05-T03: KV geometry per architecture
- [ ] M05-T04: RoPE factor computation
- [ ] M05-T05: Memory planner (pure)
- [ ] M05-T06: PD protocol and executor state transfer

### M06 — Scheduler

The host batcher passes 47 scheduler tests and all 41 reference traces across six host presets. The [trace timeout investigation](bugs/M06-batch-trace-timeout.md) records the waiting cycle and regression checks. The host implementation uses a request-local ChaCha20 stream. CI, the sampling backend cost comparison, the Rust benchmark comparison and the remaining §24.2 checks are pending. The affected translation units have 23 clang-tidy cognitive complexity warnings.

- GCC Release on 2026-12-21, PP1 mock, median CPU time per forward over three runs with `--benchmark_min_time=0.03s`: 0.11, 2.97, 22.71 and 46.45 µs at 1, 64, 512 and 1,024 active requests. Penalties raised the 1,024-request time to 68.69 µs.
- One continuing decode plus 64 or 512 new eight-token prompts measured 78.88 µs and 1.83 ms respectively. The timer excludes request creation and queueing.

- [ ] M06-T01: Shared standalone and PD batcher and sampling backend selection
- [ ] M06-T02: Batcher test port and trace differential
- [ ] M06-T03: Scheduler host benchmarks

### M07 — Serving (host-only)

All five tasks have local host implementations. The [server checks](docs/DEVELOPING.md#host-http-server) compare 240 requests with the Rust service and replay 64 requests concurrently. Paired tests cover Qwen hybrid cache transfer, rejected destinations, disconnects and shutdown with outstanding requests. The fake transport uses same-host staging in `/dev/shm`. All 56 CTest entries passed locally in each of six host presets. The three process tests passed eight consecutive runs under Clang Debug. CI, nonfatal clang-tidy findings and the remaining §24.2 checks are pending.

The [host HTTP load test](docs/DEVELOPING.md#comparing-host-http-throughput) on 2026-12-22 used GCC Release and the Rust release harness with eight IO workers, TCP_NODELAY and the same five-token response. Each number is the median requests per second over five rounds of 500 requests per client. These measurements include client overhead.

| Clients | Format | OpenInfer | Rust |
| ---: | --- | ---: | ---: |
| 1 | JSON | 3,164 | 3,490 |
| 1 | SSE | 3,709 | 3,603 |
| 8 | JSON | 15,370 | 19,835 |
| 8 | SSE | 14,844 | 18,348 |

The eight-client results fall short of §10.11. Profile scheduler wakeups and HTTP writes separately before closing the milestone. The single-client SSE result does not establish per-token cost.

- [ ] M07-T01: Request/response schema and SSE
- [ ] M07-T02: HTTP inference handler on yalantinglibs
- [ ] M07-T03: Server bootstrap, CLI, model thread, graceful shutdown
- [ ] M07-T04: HTTP differential tests (CPU)
- [ ] M07-T05: Router and paired host execution

### M08 — CUDA Platform Layer
- [x] M08-T01: Driver, device, context, stream, event — 2026-12-21. `src/openinfer/cuda/{device.h,device.cc,stream.h,event.h}` on `internal/{context.h,error.h}`: the port of `cuda-jit`'s `device.rs`/`stream.rs`/`event.rs`. `Device::Get` retains the primary context with `CU_CTX_SCHED_BLOCKING_SYNC` and caches the eleven attributes the reference reads; `CudaVersion`, `Count`, `GetMem`, `Sync`, `CanAccessPeer`, `EnablePeerAccess`, the runtime-API fallback `EnablePeerAccessRuntime` (links `CUDA::cudart` for `cudaDeviceEnablePeerAccess` on virtualised hosts) and `PeerAccessAttributesFor` (renamed from the reference's `peer_access_atributes`: C++ rejects a member named like its result struct). `Stream`: move-only RAII handle, non-blocking, thread-local capture begin/end, `IsCapturing`, and the full memory-helper surface of `stream.rs` (`AllocFromSlice`, `Calloc`, `CallocDevice`, `Write`, `Read`, `Memcpy`, `Memset`, `Memzero`, `MemsetD16`, `Memread`, `Memwrite`, `LoadHostSlice`); the Rust `BoxLike<T>` trait became a concept over `device_ptr()`/`len()` with `value_type` tie-in. `Event` with and without timing, `RecordOn`/`WaitedBy` plus the external pair used inside graph captures (their only legal use, as in `merge_params.rs`); `TimeSince` returns `std::chrono::nanoseconds`. Errors map through `CuStatus` (`cuGetErrorName`/`cuGetErrorString`, `Internal`); destructors log and never fail. Not ported: `gpudirect_rdma_writes_ordering` (disagg-pd feature gate in the reference; lands with the RDMA milestones).
- [x] M08-T02: Memory: pool, device, VMM, multicast, pinned, page-lock — 2026-12-21. `src/openinfer/cuda/memory.h` (`DevBox`, `DevSlice`, `PageLockGuard`), `host_alloc.h` (`PageLockedBuffer`, `ManagedBuffer`), `mappable.h` (`MappedBox` + `Access`), `multicast.h` (`MulticastArena`). `DevBox` keeps the reference's two backings: stream-ordered pool (`cuMemAllocAsync`) by default and plain `cuMemAlloc` through `WithBacking(..., sync_backed)` for peer-mappable allocations; the destructor frees on a fresh stream of the context, as in the reference (their "TODO: why does it panic?" note included). `PageLockGuard` registers `PORTABLE|READ_ONLY` host ranges; the second registration of a range fails and unregistration makes it lockable again. The reference's allocator_api2 `Box`/`Vec` pairs became explicit RAII buffers (`PageLockedBuffer`/`ManagedBuffer`, `absl::StatusOr` factories) — the C++ allocator interface has no error channel, and the reference only ever uses them as staging buffers. `MappedBox` does the VMM dance (reserve/create/map/set-access, unmap→free→release on destruction, access re-permissioning per device). `MulticastArena::New` returns `nullopt` when any team member lacks `CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED` (the RTX 4080 host) and otherwise creates the team object, per-device physical allocations with local mappings and the multicast VA.
- [x] M08-T03: NVRTC, modules, functions, launches — 2026-12-21. `src/openinfer/cuda/{program.h,program.cc,module.h,module.cc,kernel_call.h,kernel_call.cc}`. `ProgBuilder` (from CUDA source + named in-memory headers): `Arch` (`sm_80`/`sm_90a`/`sm_100a`, default `sm_90a` as in the reference), `Include` (entries may be `:`-joined), `Define`, `LowerSymbol`; `Compile` passes the reference's option list (`-arch`, `-I=`, `--define-macro=`, `-lineinfo`, `-minimal`, `--use_fast_math`, `--split-compile=64`, `--std=c++20`), resolves lowered names after compilation and returns the cubin (`nvrtcGetCUBIN`; the Rust `ptx()` accessor was renamed `cubin()` to say what it holds). `Program::LoweredAlias` maps lowered symbol → alias, and `Device::LoadProgram` enumerates every `CUfunction` (`cuModuleGetFunctionCount`/`cuModuleEnumerateFunctions`), loads each (`cuFuncLoad`, name, max-threads/shared/regs attributes) and files lowered symbols under their aliases; a cubin with zero functions fails with `CUDA_ERROR_INVALID_PTX` as in the reference. `Module::Get` returns `NotFound` ("no such kernel: …"). `Function::Launch` goes through `cuLaunchKernelEx` with the optional cluster-dimension attribute; `SetMaxDynamicSmem`, `SetNonPortableClusterSize`, `Load`, `Occupancy`. `KernelCall` is the `gpu!` equivalent: `Gpu(module, name, args...)` packs kernel parameters through `KernelParam` overloads (scalars pass their address, `DevBox`/`DevSlice`/`MappedBox`/`ManagedBuffer`/`TensorMap` pass the address of their device pointer), and `CallIn` annotates launch failures with the kernel name per the error rules. `CompileProgram` adds the build-time NVRTC default include directories (the toolkit headers and CCCL, `OPENINFER_NVRTC_DEFAULT_INCLUDES`, `:`-separated) — verified by compiling a source that includes `cuda_fp16.h`. A real bug found by the tests: NVRTC option strings must be collected before their C-string pointers are taken (SSO strings inside a growing vector move; the dangling pointers surfaced as mangled options like `AGMA_SUPPORT__=1`).
- [x] M08-T04: Tensor maps and CUDA graphs — 2026-12-21. `src/openinfer/cuda/{tensor_map.h,graph.h}`. `TensorMap<T>`: `Tiled`/`TiledStrided` with the dims fastest-last as spans, reversed into `cuTensorMapEncodeTiled`'s fastest-first arrays, rank 1..5 `CHECK`ed (the reference panics), dtype mappings for `u8`/`u32`/`f32`/bf16 (f16 arrives with the kernels that use it), swizzle enum, `EraseType` re-interpretation, `kernel_param()`. The WSL driver rejects every encode with `CUDA_ERROR_NOT_SUPPORTED` (verified with a standalone driver-API probe), so the tests gate on a supported-probe and skip there — the wrapper's parameter handling is still exercised by the invalid-stride error case on hosts that support encode. `GraphCapture` (stream begin/end), `CapturedGraph::ParallelChildren` (parent graph with child-graph nodes), `Instantiate`, `Update` (`cuGraphExecUpdate_v2`), `ExecutableGraph::Launch`; capture, parallel children, replay and update are tested with real captures on the SM89 host.
- [x] M08-T05: cuBLASLt, NCCL, NVTX — 2026-12-21. `src/openinfer/cuda/{cublas_lt.h,cublas_lt.cc,nccl.h,nccl.cc,nvtx.h}`. `CublasLt::Matmul<T, W>` keeps the reference's row-major convention (the product is issued swapped so row-major results fall out; `alpha`/accumulate, strided batch, `Transpose` through `cublasLtMatrixTransform`); `Heuristic` asks for one algorithm under `CUBLASLT_REDUCTION_SCHEME_NONE` — the deterministic choice — and `CallIn` accepts the algorithm or `nullopt`. Layouts/descriptors live in `internal/cublas_raw.h`-declared RAII helpers; the typed builders are header templates so consumers instantiate freely. `NcclComm::ForOrdinals`/`ForDevices` (`ncclCommInitAll`), `GroupStart`/`GroupEnd`, typed collectives (`Broadcast`, `Gather`, `AllGather`, `AllReduceSum`, `ReduceSum`) over a `NcclBuffer` view, and the grouped `AllReduceSumInPlace`/`ReduceSumBroadcast` (separate groups for reduce and broadcast, the root-range check as `InvalidArgument` with the reference's message text); destruction through `ncclCommDestroy`. NCCL 2.18 (Ubuntu's) lacks `ncclGather`/`ncclScatter`, so the machine now runs NCCL 2.32.7 from NVIDIA's repository — the version the reference targets; the wrappers stay compile-time-gated on `OPENINFER_HAVE_NCCL` so a toolkit-only build still configures and builds (the multi-GPU runtime makes NCCL a hard requirement when it links it, as before). NVTX: `NvtxRange` (RAII `nvtxRangePushA`/`PopA` through the header-only NVTX3 C API) and `ProfilerStart`/`ProfilerStop` — the driver API lost `cuProfilerStart` in CUDA 13, so the pair wraps the runtime API. Single-rank collectives validate the NCCL paths on the one GPU here; the 2/4/8-GPU ports of the reference's `nccl.rs` tests land with the first multi-GPU milestone. Sanitizer findings: the cuda tests under ASAN need `ASAN_OPTIONS=protect_shadow_gap=0` in every preset that touches the driver (`host-asan` gained the environment the `cuda-asan` preset already had), and LeakSanitizer sees the driver's and NCCL's one-time exit-time allocations — suppressed by `leak:libcuda` through a generated suppression file (`tests/unit/cuda/CMakeLists.txt`), with the NCCL test alone disabling the exit scan (its allocations have unresolvable stacks). Four `readability-function-cognitive-complexity` warnings remain (`Device::Get`, `ReadDeviceAttributes`, `MakeMatmulLayouts`, `ProgBuilder::Compile`), the linear error-checked-call chains the M06 entries also carry.

Hopper validation (2026-12-22, 2×H20 SM90, driver R580, CUDA 13.0, NCCL 2.32.7, GCC 13.4). The full suite passes in `cuda-gcc-release` with `OPENINFER_WERROR=ON` and in `cuda-asan` (68/68, no sanitizer reports, ten repeated runs green). The run found and fixed:

- `DevBox` freed pool memory with `cuMemFreeAsync` on a fresh stream, unordered against work still queued on the allocating stream; dropping a box right after an async fill raised `CUDA_ERROR_ILLEGAL_ADDRESS` on every run. Pool boxes now keep their allocating stream alive and free on it (`MemoryTest.DroppingABoxRightAfterAsyncWorkIsSafe`). This was the intermittent `tensor_map_test` failure.
- `MulticastArena` released the multicast address without unmapping it first. The driver rejects single-device teams on multicast hardware, so `New` returns `nullopt` for fewer than two devices.
- Stream helpers (`AllocFromSlice`, `Calloc`, `Write`, `Memread`, `Memset`, …) used whatever context was current; they now bind their stream's context like the `Device`, `Event`, graph and NCCL calls, so multi-device code needs no `SetCurrent` dance.
- Tests: kernels compile for the device's target through `NvrtcArchFor` (an `sm_80` cubin does not load on SM90), the peer-attribute test queries device 0 against device 1, and the option list has a golden test through `ProgBuilder::CompileOptions` (the reference order). New two-device coverage: `TwoRankNcclTest` (broadcast, all-gather, gather, all-reduce, reduce, grouped in-place and fixed-root, BF16, single-graph capture of both reductions, the ports of the reference `nccl.rs` tests), `MultiGpuTest` (peer reads, VMM access grants, one capture forked and joined across devices), the NVLS `ld_reduce`/`multimem.st` probe and an SM90a cluster launch.
- cuBLASLt: the heuristic algorithm descriptors for twelve shapes (bf16/f32, decode, prefill, accumulate, strided batch) are byte-identical between `CublasLt::Heuristic` and the reference `hueristic` on the same H20 and cuBLASLt 13.0. The reference gathers through `ncclGather`, as the port does; the T05 scope's send/recv wording predates it.

### M09 — Runtime Core
- [x] M09-T01: Shape and TensorView — 2026-12-21. `src/openinfer/runtime/{shape.h,shape.cc,tensor_view.h}`: the port of `tensor.rs`. `Shape` (rank ≤ 5, `ArrayVec` semantics; the empty shape keeps the empty product, one element), `ContiguousStride`; `TryViewStride` is the exact port of `try_view_stride` (singleton-dropping, run-merging reshape rule) and carries the brute-force property test: every flat position under the computed strides must land at the same offset as under the source strides. `TensorStorage` is the `DevData` enum (pool `DevBox<u8>` or VMM `MappedBox<u8>` behind shared ownership); `TensorView<T>` (default `BFloat16`, trivially-copyable constraint where the reference requires `Copy`) holds the storage, the device pointer and shape/strides. The full method surface of the reference: `get`, `clear`, `read`/`write` (rank-one `CHECK`s), `calloc`/`calloc_device`/`calloc_mapped`/`load`/`load_device`, `split_at_col`, `slice` (half-open leading-dimension range; the reference's range-bound set reduces to this in every use), `view<D>` (same-size reshape through `TryViewStride`, cross-size requires contiguity), `to_page_locked` (contiguous fast path, recursive row walk otherwise), `copy_to`, `tile`/`tile_reshape` over the M08 tensor maps, `EnableAccess`, and `KernelParam` for kernel launches. The reference's vestigial `offset` field (never read) is dropped, noted here; `BoxLike` is satisfied structurally so the M08 stream helpers take views directly. The M08 `Stream`/`Event`/`Device` gained default (empty) constructors for the moved-from state.
- [x] M09-T02: Device ABI structs — 2026-12-21. `src/openinfer/kernels/device_abi.h`: `PromptParams` (48 bytes, `alignas(4)`, the sixteen fields in the kernel source's order) and `PrefillInstruction` (12 bytes; the kernel source spells the first field `cache_slot`, the runtime `slot` — the same slot), with `static_assert`s on size, alignment and every offset, and `kPrefillMaxLen`/`EncodePrefillLen`/`DecodePrefillLen` (`len` stores count−1, `MAX_LEN = 65536`). The acceptance probe compiles a kernel through the M08 NVRTC path that mirrors the `.cu` struct definitions and writes every field to its own output slot: the host-written struct round-trips through the kernel field by field, and the kernel's `sizeof` agrees (NVRTC has no stdint headers — the probe spells the fixed-width types through the built-in ones, as the kernel tree does).
- [x] M09-T03: ComputeArena — 2026-12-21. `src/openinfer/runtime/{tensor_descriptor.h,compute_arena.h}` (plus `kernels/peer_allreduce.{h,cc}`: the peer-collective gate — `PeerAllreduceEnabled`/`DisablePeerAllreduce` — and the pairwise `EnablePeers`, so the allocation-kind selection has its reference home). `TensorDescriptor`: name-keyed equality with the loud dtype/shape `CHECK`s, `ByteLen` through `config::ByteSize`, hash by name. `ComputeArena<C>` packs shared-then-forward-then-output (the no-aliasing rule documented on the class; insertion order is the caller's, deterministic where the reference's hash-set iteration is process-random), 128-byte alignment, and the allocation-kind selection (mapped when CPU output, plain device when peers and single-stage, pool otherwise) — the reference's `cfg!(disagg-pd)` raw-cache branch stays out until the RDMA milestones. All the fixed tensors of the reference (params/prefill/params_in/prefill_in ×pipeline_depth, sample slots, frequencies, hidden-state quartet with the device/mapped split, compact scratch pair, `alloc_map`, tokens, rope frequencies through the M05 `engine::ComputeRopeFactors`, cache tensors with the one-element clamps). The reference consults the CPU-output process global for `hs_device`; the port uses the caller-resolved option (ADR-018's explicit options). `GetTensor` checks the dtype, `NotFound`s unknown names. `EstimatePerGpuSize`/`EstimateSize` port the admission-planning formulas. A degenerate empty arena now clamps its allocation to one byte (CUDA rejects zero bytes; the reference clamps the caches for exactly this reason).
- [x] M09-T04: CudaContext, ContextSet, WorkStreamSet — 2026-12-21. `src/openinfer/runtime/{work_stream_set.h,work_stream_set.cc,cuda_context.h,cuda_context.cc}`. `WorkStreamSet`: four streams (stream zero owned or borrowed from the caller), the shared sync event, `Sync`/`SyncOnOtherSet` through it, and `Split` into two two-stream children that borrow the parent's streams and share the event (the reference's shared-event split kept; the empty child slots fail the slot `CHECK` loudly). `CudaContextCore` is the reference's `CudaContext<(), ()>`: the device, the work-stream set, the param/output/hs streams and the nine lifecycle events (`ready_for_params`, `params_ready`, `ready_for_output`, `output_ready`, `ready_for_hs_in`, `hs_in_ready`, `hs_out_ready`, `ready_for_hs_out`, `expert_route_ready`). The typed `CudaContext<T, K>` takes a moved-in core plus tensors and kernels — the reference's `with_tensors`/`with_kernels` type-state dance becomes move construction. `CudaContextSet<T, K>::New` enables peer access before any shared allocation and creates the NCCL communicators per rank (compiled only when NCCL is present; a parallel set without NCCL configures to `FailedPrecondition`); the lazily-built device-side peer-collective cells arrive with the kernel layer's peer kernels. `TryParMap` runs one scoped thread per rank with its device current (inline for a single rank), joins every rank before returning, and aggregates failures first-error (the shared failure slot is mutex-guarded; the trailing return type computes through `std::invoke_result_t` — member names are not in scope there). Two cognitive-complexity tidy warnings carried (`CudaContextCore::New`, `TryViewStride`), the linear creation and algorithm-port shapes the M06/M08 entries also carry.

### M10 — Kernel Layer
- [x] M10-T01: Operator manifest, source embedding and NVRTC dispatch — 2026-12-22. The kernel tree `kernels/` with the manifest-driven families: the reference sources extracted verbatim under attribution (`kernels/ops/` — `inference.cu` and its twelve headers, infire @ the pinned fork commit) and the SM80 family's own thin entry (`kernels/ops/sm80/{entry.cu,defs.cuh,shared.cuh}` — the arch-neutral operators, cluster attribute dropped). `kernels/manifest.json` names both families (sources, virtual include names, target archs); `cmake/EmbedFiles.cmake` generates the embedded byte-array registry (`EmbeddedKernelSources()`, configure-time); `tools/ci/check_kernel_sources.sh` validates the manifest against the tree (missing files, duplicate virtual names, SM90-only sources in the SM80 family — the block reduce is the one shared header). The dispatch in `src/openinfer/kernels/jit/`: `KernelSpec`/`KernelLauncher` (name expression + smem + cluster size + prefill batch), `KernelFamily` (manifest-loaded through nlohmann), `KernelCompiler` (sorted deduplicated specs, entry and headers from the registry, conditional peer symbols — gated on the family actually compiling the peer sources, `PAGE_TOKENS` from the family, the CCCL default includes). Bring-up findings: the family must own its strings (string_views into temporaries dangled — garbage entry names), and NVRTC rejects cluster-group types even in `if constexpr` dead branches at sm_80, so the SM80 rmsnorm calls `block_reduce_sum` directly (the reference's `cluster_reduce_sum<T, 1>` is exactly that).
- [x] M10-T02: Shared attention and dense contracts, launchers and matmul — 2026-12-22. The loaded kernel set `src/openinfer/runtime/cuda_kernels.{h,cc}`: module + cuBLASLt + prefill batch, `CudaKernels::Load` applying every spec's smem ceiling, non-portable cluster allowance and first prefill batch. The GEMM dispatch ports the reference's `do_matmul` exactly: decode-sized batches (batch <= 2, n <= 3072, k/a_ld/c_ld multiples of 8, b contiguous) take the dense bf16 GEMV, everything else cuBLASLt with the deterministic `ReductionSchemeNone` heuristic cached per full shape (mutex-guarded map; the failure propagates without caching); `MatmulBatched` follows the same discipline. The launchers (`src/openinfer/runtime/kernel_launchers/`): RMSNorm (the reference template signature `rmsnorm<1, hidden>` shared by both families), Silu, Rope (with the Kq-norm variant), MergeParams (single-block, <= 1024 rows — the SM80 barrier-free redesign the reference notes the need for) and the decode GEMV, each with the reference's stride and alignment checks. A launch-argument bug found by compute-sanitizer: `KernelParam`'s scalar template bound const TensorViews and passed the object address (the driver then read the shared_ptr field as the device pointer) — the fix made KernelParam const-correct (primary on `const T&`, buffer and view types forwarding to `kernel_param()`), verified with memcheck.
- [x] M10-T03: Dense operator test suite — 2026-12-22. `tests/gpu/kernels/` under the new `gpu` ctest label (the `openinfer_add_gpu_test` helper; the host presets select unit|differential, the label runs on GPU machines and the self-hosted CI stages): the shared operator suite against CPU oracles — rmsnorm (the reference's relative tolerances), silu (single-rounding tolerance), rope (per-head complex rotation), merge_params (continuation carries, new-prompt page assignment), GEMV (f32-accumulation tolerance); the compiler suite (registry carries manifest and sources, family loading, spec sorting and deduplication, SM80 and reference-family compiles — the reference family compiles for sm_90a as the extraction check, name resolution on the loaded module, unknown family and missing-kernel rejection — NVRTC's name-expression lookup is the loud guard); the matmul dispatch suite (GEMV small-batch path, cuBLASLt large-batch path, accumulation). All green on the RTX 4080 SUPER host.
- [x] M10-T04: Portable dense operators and standard sampling. Verified on SM 8.9 and Hopper, including in-place continuations, non-contiguous paged KV, mixed batches and fixed draws.
- [x] M10-T05: SM90a extraction and parity. All 18 dense launch records matched. CUDA-event medians on H20 were within 2% of the frozen CUDA entry under the same C++ driver.
- [x] M10-T06: Qwen full attention, causal convolution, chunked and recurrent Gated DeltaNet, routing, grouped BF16 expert GEMMs and gated shared expert. Both pinned 35B configurations exercised on both targets with synthetic tensors.

2026-12-22 local implementation and GPU validation. See [M10 contracts and evidence](docs/M10.md) and the [sampling regression](bugs/M10-sampling.md). Global CI and review remain open.

### M11 — 2026 Qwen MoE executor and PD handoff
- [ ] M11-T01: Transform interface, plan/load and Qwen layers
- [ ] M11-T02: Pipeline stage and CudaExecutor (PP = 1)
- [ ] M11-T03: CUDA graph capture/replay and GraphCache
- [ ] M11-T04: Qwen MoE end-to-end generation
- [ ] M11-T05: Mooncake transport and GPU handoff

### M12 — Distributed Qwen MoE and CPU output
- [ ] M12-T01: Tensor parallelism with NCCL
- [ ] M12-T02: Sharded experts and hybrid state
- [ ] M12-T03: Pipeline parallelism
- [ ] M12-T04: CPU output mode

### M13 — Qwen family coverage
- [ ] M13-T01: Qwen3 MoE
- [ ] M13-T02: Qwen3 dense
- [ ] M13-T03: Qwen family regression suite

### M14 — Infire reference model compatibility
- [ ] M14-T01: Llama 3 and Mistral validation
- [ ] M14-T02: Chunked attention, NoPE layers, cache mapping
- [ ] M14-T03: bf16 MoE (router, shuffle, grouped experts, unshuffle)
- [ ] M14-T04: Llama-4-Scout validation

### M15 — Python Bindings (optional)
- [ ] M15-T01: nanobind module with API parity

### M16 — Required production PD qualification
- [ ] M16-T01: Production RDMA startup and visibility
- [ ] M16-T02: Qwen handoff across the production matrix
- [ ] M16-T03: Failure recovery and drain

### M17 — Parity and Performance Campaign
- [ ] M17-T01: Full functional parity sweep
- [ ] M17-T02: Performance parity measurement
- [ ] M17-T03: Measured optimisations (backlog in Section 19.5)

### M18 — Production Readiness
- [ ] M18-T01: Documentation and runbooks
- [ ] M18-T02: Container image and deployment parity
- [ ] M18-T03: Observability (scope per [Q] Q-15)
- [ ] M18-T04: Release qualification

### M19 — Final phase, Kimi K2
- [ ] M19-T01: Checkpoint preparation and MLA attention
- [ ] M19-T02: INT4 MoE
- [ ] M19-T03: Peer collectives
- [ ] M19-T04: Kimi layer, execution policy, H200 profile
- [ ] M19-T05: Kimi K2 validation on 8×H200 per role

### Milestone status

| Milestone | Status | Started | Completed | Notes |
|---|---|---|---|---|
| M00 | In progress | 2026-12-19 | — | CPU baseline and fixtures complete. T03/T04 require Hopper (Q-03). |
| M01 | Complete | 2026-12-19 | 2026-12-19 | T01–T05 recorded above. |
| M02 | Complete | 2026-12-19 | 2026-12-20 | T01–T06 recorded above, including memory mapping and env parsing. |
| M03 | In progress | 2026-12-20 | — | Host implementation and offline checks complete. CI and final review pending. |
| M04 | In progress | 2026-12-20 | — | Tokenizer, streaming decode, chat and prompt rules verified locally. CI and final review pending. |
| M05 | In progress | 2026-12-21 | — | All six host tasks verified locally. CI and final review pending. |
| M06 | In progress | 2026-12-21 | — | Host tests, trace replay and C++ benchmarks verified locally. Reference timings and final review pending. |
| M07 | In progress | 2026-12-21 | — | All five host tasks tested locally. Concurrent throughput remains below the Rust reference. CI and final review pending. |
| M08 | In progress | 2026-12-21 | — | T01–T05 green on the SM89 host and on 2×H20 (SM90, release and ASAN): tensor maps, multicast/NVLS, cluster launches, two-rank NCCL and multi-device capture run for real; cuBLASLt heuristics byte-identical to the reference on the same H20. Pending: CI, 4/8-GPU NCCL groups, final review. Carried tidy findings: cognitive complexity only. |
| M09 | In progress | 2026-12-21 | — | T01–T04 implemented and green on the SM89 host (real GPU work; parallel-set paths compile, needing ≥2 GPUs); CI and final review pending. |
| M10 | In progress | 2026-12-22 | — | T01–T06 implemented locally. 28 applicable tests on SM 8.9, 42 on each H20. [GPU evidence](docs/M10.md). Global CI and review pending. |
| M11 | Not started | — | — | 2026 Qwen MoE and GPU handoff. |
| M12 | Not started | — | — | Distributed Qwen MoE. |
| M13 | Not started | — | — | Qwen family matrix. |
| M14 | Not started | — | — | Infire compatibility. |
| M15 | Not started | — | — | Optional (Q-06) |
| M16 | Not started | — | — | Required Qwen PD qualification. |
| M17 | Not started | — | — | |
| M18 | Not started | — | — | Qwen and core sign-off. |
| M19 | Not started | — | — | Final phase. Requires M18-T04 sign-off. |

### Change log

| Date | Change |
|---|---|
| 2026-12-19 | Initial roadmap created from the analysis of the reference at commit `eab0079`. |
| 2026-12-19 | M00-T01 completed: reference frozen, CPU baseline recorded in `docs/reference/BASELINE.md`, reproduction script `tools/reference/run_cpu_baseline.sh`. Corrected the batcher test counts (24 standalone + 21 `disagg-pd`). |
| 2026-12-19 | Adopted operator-first CUDA organisation (ADR-001), named the experimental implementation SM80 (ADR-014), and separated functional validation from SM90a parity in M10–M11. |
| 2026-12-19 | Real-tokenizer fixtures landed: Llama 3.1 8B and Llama 4 Scout `tokenizer.json` downloaded from ModelScope; Kimi K2 has none (tiktoken-style, Q-04 answered) and was converted by the new `tools/convert_kimi_tiktoken.py` — validated id-for-id against tiktoken (378 texts × 2 settings, 0 mismatches). `tests/golden` regenerated (79 files, 35 MB, `pending` now empty) and re-verified: byte-identical regeneration, `--check`, 9 self-tests. The patched tokenizers-cpp C ABI replayed all 2 268 fixture cases (ids + both decode settings, three tokenizers) with 0 mismatches. Model tokenizer files live under `~/.cache/openinfer/models/` and are pinned by digest in the fixtures. |
| 2026-12-19 | ADR-006 revised and approved: the tokenizer wraps mlc-ai/tokenizers-cpp (submodule `third_party/tokenizers-cpp`, upstream `c586c52` + fork branch `openinfer`: FFI status codes instead of panics, `encode_fast`, `set_encode_special_tokens`, mutex-guarded handle, committed `Cargo.lock`) instead of a native C++ BPE; parity by construction via the reference's own `tokenizers` 0.21.2 + `onig` pin. Oniguruma dropped from the dependency plan; `step_decode_stream` still ported in C++; §10.4 and M04-T01/M01-T03 updated. |
| 2026-12-19 | M00-T02 implemented: `reference/harness` generates 64 CPU golden fixtures (`tests/golden`, 10 MB, byte-identical on regeneration) from reference `eab0079` through the public API only; `tools/regen_golden.sh` regenerates and checks; 9 harness self-tests. Q-14: verbatim copies of private reference code, compared with the reference on every run (proposal, awaiting approval). Fixtures record reference quirks the port must decide on (scheduler shutdown and headroom stalls, lenient chat templates, unknown-token dropping); see `tests/golden/README.md`. Pending: real tokenizer fixtures (Q-04, Q-05). |
| 2026-12-19 | M01-T01 implemented: C++23/CMake 3.28 skeleton — root `CMakeLists.txt`, `cmake/{OpeninferOptions,OpeninferWarnings,OpeninferModules,CheckLayering}.cmake`, 13 empty module libraries with the §11 edges, `apps/openinfer_server.cc` stub, smoke test, minimal presets (`host-gcc-debug`/`host-gcc-release`, build trees outside the repository). Q-10 answered / ADR-012 approved (C++ at the root, `project(openinfer)`, namespace `openinfer::*`, repo OpenInfer). GCC 13 C++23 facts recorded in §14.5 (`__cplusplus == 202100L`, `__cpp_lib_format == 202110L`). Build lessons: CMake 3.28 rejects sourceless STATIC libraries (placeholder TU generated in the build tree); `add_test` needs top-level `enable_testing()`; the configure-time layering audit must read `LINK_LIBRARIES` (`LINK_LIBS` is generate-time only) — negative-tested. |
| 2026-12-19 | Repository initialised: first commit `a894c21` (roadmap, harness, 79 fixtures, tools, tokenizers-cpp submodule, M01-T01 skeleton); `infire/` registered as a submodule (github.com/divedb/infire @ `eab0079`). Q-10 revised on review: the port's C++ identifiers take `openinfer` — namespace `openinfer::*`, targets `openinfer_<module>`, options `OPENINFER_*`, `project(openinfer)`, `src/openinfer/`, include guards `OPENINFER_<PATH>_H_`, `apps/openinfer_server.cc`. The reference's own names keep `infire` (submodule path, Rust crates, `INFIRE_*` env vars). Both presets re-verified green after the rename; layering audit re-negative-tested. |
| 2026-12-19 | tokenizers-cpp fork branch `openinfer` pushed to github.com/divedb/tokenizers-cpp (verified fetchable over HTTPS: `4b1f956`); `.gitmodules` now points at the fork so fresh clones resolve the pinned commit. Fork URL recorded in `third_party/VERSIONS.md`. |
| 2026-12-19 | Q-14 answered (owner decision, replaces the verbatim-copy proposal): the reference is now our fork — `infire` submodule pinned to branch `openinfer` on `divedb/infire` (`43bb9ec`, four-line visibility-only diff over `eab0079` publishing `rope`/`arch`). The harness calls `infire::rope`/`infire::arch` directly, the copy machinery is deleted, and `rope/rope_factors.json` + `kv_pages/kv_geometry.json` carry `public_api` provenance (numerical content verified unchanged; only those two lines and the manifest reference commit differ). `mla_split_profile` follows the same pattern when Kimi kernel fixtures land. Freeze policy updated accordingly (header, §9, Global DoD); regen `--check` green, 8 self-tests green. |
| 2026-12-19 | M01-T02 implemented: `tools/dev/setup_ubuntu.sh` (clang 18.1.3, format/tidy, ccache, sanitizer runtimes incl. `libclang-rt-18-dev`), the full §14.2 preset matrix (12 configure presets; host test presets select `unit|differential`), `cmake/Sanitizers.cmake` (`OPENINFER_SANITIZER` per target), ccache auto-detection, `.clang-format`/`.clang-tidy`, `docs/DEVELOPING.md`. Acceptance: all six host presets green (GCC debug/release, Clang debug, ASAN/UBSAN/TSAN — TSAN needs the WSL `vm.mmap_rnd_bits=28` sysctl, documented); clang-format/tidy clean on the skeleton after fixing a real `bugprone-exception-escape`. Compatibility correction in §14.5: clang-18 + libstdc++-13 cannot use `<expected>` (gated on `__cpp_concepts ≥ 202002L`, clang reports 201907L) — moot under ADR-002 (`absl::Status`). |
| 2026-12-19 | M01-T03 implemented: seven release-tagged submodules (abseil 20260817.0, googletest 1.18.0, benchmark 1.9.5, CLI11 2.7.2, nlohmann/json 3.12.0, yalantinglibs 0.3.0, minja @ reviewed 021c229) + `cmake/ThirdParty.cmake` (EXCLUDE_FROM_ALL **SYSTEM**, upstream tests/installs off; coro_http/minja via header-only interface targets) + `tests/unit/third_party_smoke_test.cc` (one use per library incl. a coro_http localhost round-trip) + `benchmarks/third_party_bench` + `THIRD_PARTY_NOTICES.md` + LICENSES/VERSIONS complete. tokenizers-cpp fork: `cargo vendor` (9d14cd8, pushed) — empty-CARGO_HOME offline build verified. Findings recorded: cross-directory includes need the SYSTEM subdirectory flag (122-warning abseil flood otherwise); CLI11's vector parse overload strips no argv[0]; yalantinglibs' coroutine runtime trips TSAN internally (test skips there, M07-T02 revisits). All six host presets 100%; cold build 30.6 s. |
| 2026-12-19 | Scope decision (owner): **Kimi K2 implementation deferred** (M14 marked DEFERRED — bf16 validation ≈ 1.9 TB → 24×H20 / fp8 ≈ 0.95 TB → 16×H20, unaffordable; also flagged: the §10.12 "TP8/PP1 on 8×H200" profile cannot hold bf16 weights given §3.5's bf16-only gate — checkpoint dtype to verify on revival). Q-11 answered: Qwen (dense, then MoE) + GLM/DeepSeek-V3.1 become a **beyond-parity extension track, new milestone M19**, with SGLang/vLLM cross-engine comparison as the oracle (weaker than reference fixtures, labelled as such). M00-T03 drops its Kimi part; M16/M17 prerequisites rescoped onto Llama 3/4; Q-17 deferred with M14. Q-03 partially answered: near-term GPU work rides the local RTX 4080 SUPER (SM80 track, ADR-014); an 8×H20 rental stays the Hopper fallback. |
| 2026-12-19 | M01-T04 + M01-T05 implemented. CI: Q-15's CI half answered (GitHub Actions); `.github/workflows/ci.yml` wraps CI-agnostic `tools/ci/*.sh` — lint (format+tidy+frozen-reference+submodule status, negative-tested), host-build-test (3 presets, per-preset matrix mode), host-sanitizers (ASAN/UBSAN/TSAN), cuda-configure in `nvidia/cuda:13.0.0-devel-ubuntu24.04` (tag verified). CUDA split: `cmake/Cuda.cmake` requires CUDAToolkit 13.0 when enabled, `cmake/FindNCCL.cmake` with `NCCL::NCCL`; layering audit now rejects `CUDA::*`/`NCCL::*` on host targets (fake-imported-target negative test). Local discovery: the WSL driver exposes a 12.4.99 toolkit, correctly rejected by the 13.0 gate (§14.3 updated). All stages green locally: lint 1m32s, sanitizers 5.5s warm. First live CI run awaits the GitHub remote. |
| 2026-12-19 | M02-T01 implemented: the error and logging foundation (ADR-002, CC-4). `src/openinfer/base/status_macros.h` (project-prefixed `OPENINFER_RETURN_IF_ERROR` / `OPENINFER_ASSIGN_OR_RETURN` plus `WithContext`, the outer-first `<context>: <message>` wrapper), `logging.{h,cc}` (`ParseLogLevel`, `InitializeLogging` — idempotent and thread-safe —, `IsLoggingInitialized`), `docs/CODING.md` (deviations from the Google style, error rules with the Rust → C++ mapping, CHECK/DCHECK policy, logging rules). 36 unit tests in the new `tests/unit/base/`; `openinfer_add_module_library` now takes real sources and `openinfer_add_unit_test` registers tests. Six host presets green, tidy-clean, `OPENINFER_WERROR` clean. Five Abseil behaviours that shape the coding rules are recorded in the M02-T01 tracker entry; among them: stderr keeps only ERROR and above after `InitializeLog()` unless the threshold is lowered, and the runtime level filter does not skip `LOG` operand evaluation. The `--log-level` CLI wiring itself lands with M07-T03. |
| 2026-12-19 | Documentation-comment style settled (M02-T01 review): public declarations carry `///` Doxygen blocks — `\brief`, then detail paragraphs, then `\param` per parameter and `\return` on non-void functions — plus `/// \file` header blocks and per-enumerator notes; the C++ counterpart of the reference's Rust `///` docs. Implementation comments stay `//`. Recorded in §9 and `docs/CODING.md`; the two M02-T01 public headers converted and re-verified (all host presets, format, tidy). |
| 2026-12-19 | M02-T01 review follow-ups: (1) `LogLevel` now maps one-to-one onto `absl::LogSeverity` — a fourth value, `kFatal`, joins `ParseLogLevel`/`InitializeLogging`; as a level it is the quiet mode (only FATAL-severity messages, each still terminating the process, and failed `CHECK`s). (2) The `/// \file` header blocks are dropped: file-top comments are plain `//` notes, `///` is reserved for declarations (§9, `docs/CODING.md`, tracker entry updated; tests extended — fatal round-trip, quiet-mode sink and probe cases, 38 unit tests total). |
| 2026-12-19 | Roadmap references removed from code, tests and build files (M02-T01 review rule): comments no longer cite task IDs, §-numbers or ADR/CC/Q/FR identifiers anywhere under `src/`, `apps/`, `tests/`, `benchmarks/`, `cmake/`, `tools/`, `.github/` or the presets (38 files swept; technical content kept, only the roadmap citations dropped — including the layering FATAL message and preset descriptions). The roadmap and `docs/` remain the only places that talk in roadmap terms; rule recorded in §9 and `docs/CODING.md`. |
| 2026-12-20 | M02-T02 implemented: `openinfer::base::DynamicBitset` (`src/openinfer/base/dynamic_bitset.{h,cc}`), the `fixedbitset` replacement for the KV page manager — `Set`/`SetRange`/`FindFirstZero`/`AnyInRange`/`CountZeroes`/`IsFull`/`IsClear` with the crate's semantics (half-open ranges, empty set full and clear, `CHECK` where the crate panics). 47 test cases incl. 10^5-operation `std::vector<bool>` model comparison at nine edge sizes; `benchmarks/base_dynamic_bitset_bench`. Six host presets green, tidy/format clean. Found: clang-tidy never checks project headers (relative `HeaderFilterRegex`); GCC-release `-Werror` trips on yalantinglibs' asio in `third_party_smoke_test` (pre-existing). |
| 2026-12-20 | M02-T03 implemented: `openinfer::base::BFloat16` (`src/openinfer/base/bfloat16.h`, header-only, `constexpr`), bit-identical to `half::bf16` 2.6.0 — round-to-nearest-even `FromFloat`, exact `ToFloat`, NaN quieting, IEEE comparisons. New harness generator `bf16` and fixture `tests/golden/bf16/half_bf16.json` (f32 vectors, all 2^16 widenings and round trips, comparison matrix; 80 fixture files). First `differential`-label test and the `openinfer_add_differential_test` helper (`OPENINFER_GOLDEN_DIR`); `docs/CODING.md` gains the differential-test layout rule. Six host presets green, `regen_golden.sh --check --test` green. |
| 2026-12-20 | M02-T04 implemented: `openinfer::base::ChaCha20Rng` (`chacha_rng.{h,cc}`) and `RandomRangeInclusiveF32` (`rust_rand.{h,cc}`), word-for-word compatible with rand_chacha 0.9.0 / rand_core 0.9.3 / rand 0.9.1 — seed expansion, four-block buffer, `next_u64`/`fill_bytes` edge semantics, word-position seek (`rng_after_prefill`), OS seeding as a status. All 68 `rng/chacha20.json` cases equal; 20 unit cases incl. the RFC 7539 keystream; 198 M words/s. Fixture gap noted: `raw_u64` never straddles a buffer refill (covered by the unit test). |
| 2026-12-20 | Initial M02-T05 implementation (queue now in `legacy/`): `BoundedQueue<T>` (tokio bounded mpsc: copyable `Sender`, `Receiver`, permits, FIFO blocking and coroutine reservations, close/disconnect) and `TokenStream` (unbounded token-id stream, awaitable `Next`), resumed on the awaiting async_simple executor. Handles replace the §10.1/§10.10 sketch objects. 42 test cases, TSAN-clean. New target `openinfer::async_simple`; Abseil instrumented under TSAN (absl::Mutex was invisible to the sanitizer); `<coroutine>` must not be included next to async_simple with Clang + libstdc++ (`docs/CODING.md`); unit/differential tests get a 120 s CTest timeout. |
| 2026-12-20 | M02-T06 implemented: `MmapFile` (`mmap_file.{h,cc}`: a read-only `MAP_SHARED` whole-file mapping exactly as the reference's `memmap2` makes it, descriptor closed once mapped, `munmap` on a detached named thread, opt-in `MADV_HUGEPAGE`) and the environment parsers (`env.{h,cc}`: Rust's `usize` grammar, strict and lenient rules, one function per runtime variable). Finding, ADR-016: `memmap2`'s `huge` is a no-op for file maps, so the reference carries no huge-page advice and maps `MAP_SHARED` — §3.5 and §15.4 corrected. The 15 runtime variables use six rules, and `INFIRE_MLA_PREFILL_BF16_FA3` is read with two of them. 47 unit cases plus the 8-case env golden test (`kv_pages/kimi_fp8_cache_env.json`); 24 mutations killed; six host presets green; `EnvValue` owns its bytes after ASAN caught a dangling `string_view`. |
| 2026-12-20 | Revised priorities supersede the 2026-12-19 sequencing. M11–M13 deliver Qwen, starting with the 2026 MoEs. PD starts in the host stack and requires production RDMA validation in M16. M14 now covers Infire model compatibility. Kimi moves to M19 after M18-T04. See ADR-015 and ADR-017. |
| 2026-12-20 | Revised ADR-008 and added ADR-018. The Rust implementation remains the architecture reference. Model validation uses Transformers, SGLang or vLLM and reproducible OpenInfer PD comparisons. Replaced per-variable environment parsers with `base::Env`. An omitted PD override now respects an explicit false default. |
| 2026-12-20 | Refined ADR-018 with explicit process and injected factories, optional typed results, separate defaulting getters and internal boolean and uint64 parsers. Lookup failures propagate through all getters. |
| 2026-12-20 | M02-T05 now uses the Asio queue in `base/bounded_queue.h`. The owner explicitly closes the queue. Coroutine sends wait for capacity without exposing permits. Unit test filenames omit the module prefix and CMake retains it on targets. |
| 2026-12-20 | M03 added Qwen configuration and PD profiles, safetensors, model bundles, tensor-layout and offline comparisons. ASan builds instrument Abseil to match the Swiss table layout in OpenInfer. |
| 2026-12-21 | M04 implemented ADR-006 and ADR-007 locally. OpenInfer uses upstream minja at `021c229` directly and keeps template compatibility code in `chat`. Section 26 records differential coverage and host encode measurements. |
| 2026-12-21 | ADR-006 revised. Replaced the tokenizers-cpp fork with OpenInfer’s private Rust bridge. The fork resolved `tokenizers` to 0.21.4. The new lockfile matches the reference version 0.21.2 and all 75 registry checksums. |
| 2026-12-21 | Owner decision: **CUDA is the default implementation**. `OPENINFER_ENABLE_CUDA` is deleted; `find_package(CUDAToolkit 13.0)` is unconditional, the `cuda`/`kernels`/`runtime` module targets always exist, and every preset (host and sanitizer included) builds the CUDA platform layer. The cuda test suite skips through a device probe on GPU-less machines, and CI installs the toolkit without a driver (`tools/ci/toolkit.sh`, stub `libcuda` under its soname). §2, §14.1–§14.4 and `docs/DEVELOPING.md` updated; the host-only build mode that M01-T05 introduced is retired.
| 2026-12-21 | M08 implemented (T01–T05): the `cuda-jit` platform layer ported to `src/openinfer/cuda` — driver/device/context/stream/event, the memory family (pool + sync-backed `DevBox`, VMM `MappedBox`, `MulticastArena`, page-locked/managed buffers, `PageLockGuard`), NVRTC programs with lowered symbols and modules/functions/launches through `cuLaunchKernelEx` (the `gpu!` macro became `Gpu()` + `KernelCall`), tensor maps and CUDA graphs (capture, `ParallelChildren`, instantiate/update/replay), cuBLASLt (row-major convention, deterministic heuristics), NCCL (typed collectives, grouped reduce+broadcast) and NVTX. Local host upgraded to CUDA 13.3 + NCCL 2.32.7; the RTX 4080 SUPER (SM89) runs the suite for real; 11 new test executables, all host presets green, tensor maps and multicast skip on WSL by driver limitation. |
| 2026-12-22 | M08 validated on 2×H20 (SM90): fixed the `DevBox` pool-free race, the multicast unmap and stream-helper context binding; added two-rank NCCL, multi-device capture, NVLS and cluster tests and an NVRTC option golden; cuBLASLt heuristics match the reference byte for byte. CI and 4/8-GPU groups pending. |
| 2026-12-21 | M09 implemented (T01–T04): the runtime core — `Shape` and `TensorView` with the exact `try_view_stride` reshape rule (brute-force property tests), the frozen host/device ABI structs with an NVRTC `offsetof`-probe round-trip kernel, `ComputeArena` (shared→forward→output packing, allocation-kind selection, the reference's estimate formulas) with `TensorDescriptor` and the peer-collective gate, and `CudaContextCore`/`CudaContext<T, K>`/`CudaContextSet` (peer enable before allocation, NCCL comms, per-rank `TryParMap` with error aggregation) with `WorkStreamSet` splits sharing the sync event. All host presets green on the RTX 4080 SUPER host; the only tidy findings are two carried cognitive-complexity warnings. |
| 2026-12-22 | M10 implemented (T01–T03, first T04 operators): the kernel tree with the manifest-driven families — the reference sources extracted verbatim under attribution, the SM80 family's thin entry with the arch-neutral operators, `cmake/EmbedFiles.cmake`'s embedded registry and `tools/ci/check_kernel_sources.sh`; the NVRTC dispatch (KernelSpec/KernelFamily/KernelCompiler) and `CudaKernels` with the GEMV dispatch and the deterministic heuristic cache; launchers for rmsnorm, silu, rope, merge_params and the decode GEMV. `KernelParam` became const-correct after compute-sanitizer traced illegal kernel accesses to const views binding the scalar template. The dense-operator suites run under the new `gpu` ctest label; all green on the RTX 4080 SUPER host. |

