# Reference Baseline (M00-T01)

This document freezes the Rust reference implementation in `infire/` and
records which of its test suites run on the development machine without a
Hopper GPU. It is the deliverable of roadmap task **M00-T01**.

Status: **complete for the CPU-only scope.** GPU and model-dependent results
are deferred to M00-T03, which needs Hopper hardware ([Q] Q-03).

## 1. Reference identity

| Item | Value |
|---|---|
| Repository | `infire/` (nested git repository, untracked by the parent repo) |

*Update (2026-12-19, after the baseline run):* `infire/` is now a submodule of
the parent repo, pinned to our fork branch `openinfer` on
`github.com/divedb/infire` (`43bb9ec`) — a four-line visibility-only diff over
the `eab0079` recorded above (`pub mod rope`, `pub mod arch`, two `pub fn`),
applied so the fixture harness can call that code directly (roadmap Q-14).
Visibility keywords do not affect compilation output or behaviour, so the
baseline results in this file remain valid for the fork commit.
| Commit | `eab00796fc483c44d02a6d22a938896f872643e2` ("Initial commit", 2026-11-30 14:48:45 +0100) |
| Workspace version | `2025.4.0` |
| `Cargo.lock` SHA-256 | `1d2295b3fb801ae0112acff1f1cbbe93a66333f0f0eff2ebf172ddcb12abc8e6` |
| `Cargo.toml` SHA-256 | `2e4fa913cb8da0f8a32d79b04d8c695d44dd96f78b880fc2cc9e26fc4d4d6f26` |
| Pre-existing local change | untracked `TODO.md` (SHA-256 `0280e9cf7f86389d2947f0f521fc35be4e9ce650db6043546de5ca018caf417a`), a learning plan that is not part of the reference |
| `rust-toolchain` file | none (the reference does not pin a toolchain) |

The reference tree must stay byte-identical to this state. The only allowed
`git -C infire status --porcelain` output is `?? TODO.md`.

## 2. Environment

| Item | Value |
|---|---|
| OS | Ubuntu 24.04.5 LTS on WSL2 (kernel 6.18.58.1-microsoft-standard-WSL2) |
| CPU / RAM | 32 logical cores / 31 GiB |
| GPU | 1x NVIDIA GeForce RTX 4080 SUPER, compute capability 8.9, 16 GiB, driver 610.88 (`nvidia-smi` 610.57.01) |
| CUDA toolkit | **not installed** (no `nvcc`, no `libnvrtc`, no `libcublasLt`, no NCCL) |
| Rust | `rustc 1.100.1 (20ddd0171 2026-11-25)`, LLVM 23.1.5; `cargo 1.100.1 (3acc79c0c 2026-11-05)`; stable toolchain |
| Python | 3.12.3 (the Python bindings target 3.13+) |

Consequences:

- The reference compiles without a CUDA toolkit, because `cudarc` uses its
  `dynamic-loading` feature. CUDA libraries are only loaded at run time.
- Any test that compiles kernels fails at the first NVRTC call with
  `Unable to dynamically load the "nvrtc" shared library`.
- Even with a CUDA toolkit installed, the kernels target `sm_90a` and cannot
  run on this SM 8.9 GPU. GPU validation needs H100/H200 hardware.

## 3. Procedure

Reproduce with:

```bash
tools/reference/run_cpu_baseline.sh
```

The script:

1. Prints the reference commit and `Cargo.lock` hash.
2. Runs `cargo fetch --locked`, so `Cargo.lock` cannot change. Crates go to
   `~/.cargo/registry`; the git dependency `mooncake-rs` goes to `~/.cargo/git`.
3. Builds the test binaries of `cuda-jit`, `infire-model-bundle`, `infire`,
   `infire-server` and `tensor-layout` in release mode, with
   `CARGO_TARGET_DIR=$HOME/.cache/openinfer/reference-target`, **outside the
   repository**. Exact binary paths come from cargo's JSON messages.
4. Runs every test **individually** (`<binary> --exact <test> --test-threads 1`,
   120 s timeout). The reference requires single-threaded GPU tests, and running
   tests one at a time stops a GPU-dependent test from aborting the rest of its
   binary. Ignored tests are recorded, not run.
5. Writes `$HOME/.cache/openinfer/logs/summary.tsv` (one `STATUS\tbinary\ttest`
   line per test) and one log file per test.
6. Builds `infire-py`, the `disagg-pd` feature and standalone `tensor-layout`
   as separate checks.
7. Fails if the reference tree was modified.

Wall time on this machine: about 35 s for the cold release build, plus about
20 s for the test runs.

## 4. Results summary

| Test binary | Total | Pass | Fail | Ignored | Notes |
|---|---:|---:|---:|---:|---|
| `infire-server` lib (`src/lib.rs`) | 35 | **35** | 0 | 0 | All CPU-only: 24 batcher, 6 schema, 2 service, 3 bootstrap/profile |
| `infire-server` bin (`src/main.rs`) | 3 | 0 | 3 | 0 | E2E tests; need `INFIRE_LLAMA_3_TEST_PATH` (model) + Hopper |
| `infire-model-bundle` lib | 0 | 0 | 0 | 0 | — |
| `infire-model-bundle` `tests/open_model_bundle.rs` | 2 | **2** | 0 | 0 | Mock bundles; CPU-only |
| `infire` lib (`src/lib.rs`) | 132 | **36** | 88 | 8 | 88 failures all from the missing NVRTC (Section 5.2) |
| `infire` `tests/inference.rs` | 2 | 1* | 1 | 0 | Need model checkpoints; *see Section 5.4 |
| `cuda-jit` lib | 10 | 1 | 9 | 0 | 2 need NVRTC, 7 need ≥ 2 GPUs |
| `cuda-jit` `tests/nvrtc_peer.rs` | 1 | 1* | 0 | 0 | *Returns early with fewer than 2 GPUs (vacuous pass) |
| `cuda-jit` `tests/tp8_decode_collective.rs` | 1 | 0 | 0 | 1 | Ignored by the reference (8-GPU test) |
| `tensor-layout` | 0 | 0 | 0 | 0 | No tests |
| **Total** | **186** | **76** | **101** | **9** | **Every failure is caused by the environment; none is a reference defect** |

Of the 76 passes, **74 are genuine CPU-only tests** and 2 are vacuous
early-return passes (`nvrtc_peer`, `test_kimi_generate_multi`).

## 5. Classification

### 5.1 Genuine CPU-only passes (74), the host-side behavioural baseline

These tests define the reference behaviour that the C++ host modules
(M02–M07) must reproduce. They are the primary port targets in M05-T03,
M06-T02, M07-T01 and others.

**`infire-server` (35)**

- `batcher::test::` (24): `batcher_drops_disconnected_prefill_before_processing_more_tokens`,
  `batcher_drops_empty_and_zero_token_requests_before_prefill`,
  `chunked_prefill_keeps_decode_page_floor_until_continuation_finishes`,
  `closed_sender_removal_cannot_transfer_a_retiring_sample`,
  `full_cache_slots_leave_standalone_requests_in_bounded_channel`,
  `ignore_eos_controls_task_completion`,
  `interleaved_prefill_chunks_fill_the_pipeline_and_release_pages`,
  `kv_admission_completes_mixed_lengths_with_exact_pp_lineage`,
  `kv_admission_preserves_fifo_and_reservation_through_replay`,
  `kv_admission_releases_canceled_work_and_skips_canceled_fifo_head`,
  `non_prefill_profile_can_merge_jobs`,
  `partial_prefill_and_decode_swaps_reset_before_exact_replay`,
  `pp1_active_long_and_new_shorts_join_and_remain_generation_safe`,
  `pp1_concurrent_admissions_share_each_real_generation`,
  `pp1_max_tokens_and_eos_lifecycles_survive_pre_retirement`,
  `pp1_pre_retirement_sustains_one_real_batch_and_token_per_outer_forward`,
  `pp1_without_pre_retirement_keeps_normal_delayed_cadence`,
  `pp2_delayed_results_do_not_leak_during_active_long_and_short_admission`,
  `pp2_explicit_lineage_survives_interleaved_cohorts_empty_drains_and_removal`,
  `pp_prefill_jobs_use_separate_microbatches`,
  `prompt_chunking_records_each_consumed_token_once`,
  `sample_extent_and_pending_slot_mismatches_fail_closed`,
  `separate_prefill_jobs_do_not_merge_with_active_decode`,
  `short_prefill_jobs_use_adjacent_microbatches`.
- `schema::test::` (6): `basic_prompt`, `ignore_eos_defaults_false_and_parses_true`,
  `invalid_chat_template_render_returns_prompt_error`,
  `request_edges_reject_raw_empty_and_zero_max_tokens_before_tokenization`,
  `tokenizer_failure_returns_prompt_error`, `tool_calling`.
- `service::test::` (2): `prompt_validation_errors_return_clear_client_messages`,
  `streamed_decode_failure_returns_body_error`.
- `test::` (3): `kimi_decode_merges_short_prefill_jobs_even_with_fp8_cache`,
  `kimi_profiles_are_locked`, `panicking_model_thread_returns_bootstrap_error`.

The remaining 21 of the 45 `#[test]`s in `batcher.rs` are compiled only with
the `disagg-pd` feature (Section 5.6).

**`infire-model-bundle` (2):** `open_llama3_bundle`, `open_llama4_bundle`.

**`infire` lib (36):**

- `arch::test::` (3): `kimi_fp8_cache_configuration_is_strict`,
  `kimi_fp8_cache_quantizes_full_latent`, `llama_cache_accounting_stays_bf16`.
- `cuda::batch_profile_test::` (4): `explicit_continuation_validation_fails_closed_on_bad_lineage`,
  `only_nonempty_all_continue_submissions_are_graph_eligible`,
  `pp1_direct_retirement_refills_queue_without_placeholder`,
  `pre_retired_queue_state_rejects_pp2`.
- `cuda::fp8_fa3_prompt_layout_test::requires_single_slot_descending_contiguous_token_suffix`.
- `cuda::graph_handler::tests::` (4): `cache_bound_configuration_uses_documented_default_and_zero_disables`,
  `graph_index_distinguishes_mla_profiles_and_params_slots`,
  `lru_policy_enforces_bound_and_recency`,
  `only_all_continue_batches_receive_decode_cache_keys`.
- `cuda::mla_split_mode_test::` (3): `mla_split_profile_handles_small_batches`,
  `mla_split_profile_observes_dominant_and_scratch_boundaries`,
  `mla_split_profile_profiles_mixed_batch_sizes`.
- `cuda::kernels::` (3): `experts::test::marlin_repack_int4`,
  `fa3_exact::test::fp8_prefill_rejects_undersized_or_overflowed_spill`,
  `mla::wgmma_splits_test::split_counts`.
- `cuda::transforms::kimi_mla_attention::test::` (6): `bf16_fa3_cache_configuration_rejects_fp8_cache`,
  `completed_short_fp8_prefill_uses_bf16_compute_without_losing_kv_safety`,
  `kimi_yarn_all_dimension_softmax_multiplier`,
  `native_prefill_flag_controls_page_scaled_scratch`,
  `partial_storage_covers_wgmma_splits`, `prefill_attention_path_selection`.
- `cuda::transforms::kimi_moe::tests::` (12): `chunk_schedule_preserves_prefill_overlap_dispatch`,
  `chunk_schedule_selects_shared_overlap_at_validated_decode_boundaries`,
  `int4_large_dispatch_starts_at_prefill_threshold`,
  `int4_wgmma_launchers_match_tp4_and_tp8_profiles`,
  `large_fp8_decode_chunks_preserve_fallback_boundaries`,
  `marlin_chunk_schedule_defaults_on_and_exact_zero_opts_out`,
  `marlin_compact_chunks_match_prefix_map_dispatch`,
  `marlin_gate_schedule_covers_every_decode_batch_through_64`,
  `marlin_gate_schedule_has_exact_batch_and_routed_grid_boundaries`,
  `marlin_gate_schedule_preserves_direct_row_mixed_and_opt_out_paths`,
  `marlin_gate_schedule_selects_matching_down_schedule`,
  `tma_decode_experts_preserve_schedule_and_fallbacks`.

I checked that none of these 36 return early on a missing GPU or environment
variable (no `Device::`/`CudaContext`/`env::var`/early `return` in their first
lines). They are real host-side tests of dispatch, scheduling and
configuration logic.

**`cuda-jit` lib (1):** `nccl::test::nccl_fixed_root_rejects_empty_ranks_before_cuda`.

### 5.2 Blocked: NVRTC library missing (90)

Every one of these fails at the same place, with the same message:
`cudarc-0.17.8/src/lib.rs:159: Unable to dynamically load the "nvrtc" shared library`.
They need a CUDA 13 toolkit **and** an SM90a GPU.

| Module | Count |
|---|---:|
| `infire` `cuda::kernels::mla::test` | 24 |
| `infire` `cuda::kernels::fa3_fp8::test` | 11 |
| `infire` `cuda::kernels::fa3_exact::test` | 9 |
| `infire` `cuda::kernels::experts::test` | 8 |
| `infire` `cuda::kernels::peer_allreduce::test` | 14 |
| `infire` `cuda::kernels::materialize_mla_kv::test` | 6 |
| `infire` `cuda::kernels::sample::test` | 4 |
| `infire` `cuda::kernels::router::test` | 3 |
| `infire` `cuda::transforms::kimi_mla_attention::test` | 2 |
| `infire` `cuda::kernels::{gemv,merge_params,rmsnorm,silu,unshuffle_for_experts}::test` | 5 (1 each) |
| `infire` `cuda::transforms::{kimi_moe,output}::tests` | 2 (1 each) |
| `cuda-jit` `program::test::{compile_basic_program, compile_lowered_program}` | 2 |
| **Total** | **90** |

### 5.3 Blocked: needs ≥ 2 GPUs (7)

`cuda-jit` `nccl::test::{nccl_all_gather, nccl_broadcast, nccl_gather,
nccl_single_graph_capture_all_reduce, nccl_single_graph_capture_reduce_sum_broadcast}`
and `mem::multicast::test::multicast_ld_reduce_probe` fail with
`CUDA_ERROR_INVALID_DEVICE ("invalid device ordinal")`.
`nccl::test::nccl_fixed_root_bf16_sum_preserves_geometry_replicas_and_guards`
panics with `NCCL tests require at least two devices`.

### 5.4 Blocked: needs a model checkpoint (4), plus vacuous passes (2)

| Test | Result | Reason |
|---|---|---|
| `infire-server` `test::e2e_llama3_basic` | FAIL | `Provide INFIRE_LLAMA_3_TEST_PATH ...: NotPresent` |
| `infire-server` `test::e2e_llama3_penalties` | FAIL | same |
| `infire-server` `test::e2e_llama3_needle_in_haystack` | FAIL | same (the mandatory kernel-change gate per `infire/src/cuda/AGENTS.md`) |
| `infire` `tests/inference.rs::test_infire` | FAIL | `ModelBundle::open` → `IoError(NotFound)` (no `INFIRE_LLAMA_3_TEST_PATH`) |
| `infire` `tests/inference.rs::test_kimi_generate_multi` | PASS (vacuous) | returns early when `INFIRE_KIMI_TEST_PATH` is unset |
| `cuda-jit` `tests/nvrtc_peer.rs::nvrtc_driver_launch_can_read_and_atomically_update_peer_memory` | PASS (vacuous) | returns early when `Device::count() < 2` |

These move to M00-T03 (Hopper + checkpoints).

### 5.5 Ignored by the reference (9, not run)

`cuda::dispatch_bench::kimi_decode_dispatch_timing`,
`cuda::kernels::experts::test::marlin_compact_down_configuration_timing`,
`cuda::kernels::experts::test::marlin_compact_gate_configuration_timing`,
`cuda::kernels::fa3_exact::test::native_exact_direct_256k_chunk_timing`,
`cuda::kernels::mla::test::mla_fp8_decode_timing`,
`cuda::kernels::rope::test::rope`,
`cuda::kernels::router::test::compact_routing_configuration_timing`,
`cuda::transforms::peer_ar_rms::tests::fp8_mixed_prefix_reduction_preserves_decode_bits_and_prompt_suffix`
(all `infire` lib), and `cuda-jit`
`tp8_decode_collective::tp8_bf16_decode_collectives_preserve_replicas_graphs_and_guards`.

### 5.6 Not built in this environment

| Target | Result | Reason |
|---|---|---|
| `infire-server --features disagg-pd` (and the 21 disagg-only batcher tests, the `disaggregated/*` tests and the router tests) | **Build fails** | `mooncake-rs` build script: `ERROR: Mooncake Transfer Engine not found!` The native Mooncake libraries must be installed (see `infire/docker/workers-ai/Dockerfile`). Deferred to M16 |
| `infire-py` | Builds OK | Its pytest suites need maturin, Python ≥ 3.13, a GPU and a model. Deferred to M15 / M00-T03 |

## 6. Findings about the reference itself

1. **`tensor-layout` does not build on its own.** `cargo build -p tensor-layout`
   fails with `` `std` feature is currently required to build `clap` ``. The
   workspace declares `clap` with `default-features = false`. `std` is only
   enabled through `infire-server`'s `foundations` dependency, which turns on
   clap's default features (verified with `cargo tree -e features -i clap`). The tool
   builds only through feature unification when built together with
   `infire-server` (e.g. a workspace build). This is a latent reference build
   bug; the C++ port (M03-T05) does not inherit it.
2. **Unused-dependency warnings:** cargo 1.100 reports `vec1` (`infire`) and
   `tokio-stream` (`infire-server`) as unused. They are harmless and recorded
   only for completeness.
3. Some tests depend on the GPU in ways that look like a pass when the
   hardware is missing (Section 5.4). Parity CI for the C++ rewrite must not
   count such early returns as passes (`gtest` `GTEST_SKIP()` will be used
   instead).

## 7. Artifacts

| Artifact | Location | In git? |
|---|---|---|
| Reproduction script | `tools/reference/run_cpu_baseline.sh` | yes |
| This document | `docs/reference/BASELINE.md` | yes |
| Build output | `$HOME/.cache/openinfer/reference-target/` | no |
| Per-test logs and `summary.tsv` | `$HOME/.cache/openinfer/logs/` | no |
| Downloaded crates | `~/.cargo/registry`, `~/.cargo/git` | no |

## 8. Follow-ups

- **M00-T02:** the 74 genuine CPU tests and the public APIs they exercise
  (`Batcher`, `ModelExecutor`, schema, `KVPageManager`) are the basis for the
  golden-fixture harness.
- **M00-T03:** rerun the 90 NVRTC tests, the 7 multi-GPU tests and the 4
  model-dependent tests on Hopper with checkpoints.
- **M16:** install the native Mooncake Transfer Engine to build `disagg-pd`
  and run its tests.
