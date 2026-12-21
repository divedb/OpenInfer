# CPU golden fixtures

JSON files that record what the Rust reference in `infire/` computes on the
CPU. The C++ rewrite is tested against them: a module replays the inputs,
compares its outputs field by field, and reports the first difference.

- Reference: `infire/` at commit `eab00796fc483c44d02a6d22a938896f872643e2`
  (workspace version 2025.4.0). `manifest.json` repeats the commit, the
  SHA-256 of the reference `Cargo.lock` and the toolchain.
- Producer: `reference/harness` (crate `infire-harness`), a separate Rust
  workspace that depends on the reference crates by path and drives them
  through their public API. `infire/` is never written to.
- Regenerating gives identical bytes; `tests/determinism.rs` in the harness
  asserts it, and so does `tools/regen_golden.sh --check` for the committed
  tree.

## Regenerating and checking

```sh
tools/regen_golden.sh            # regenerate tests/golden
tools/regen_golden.sh --check    # fail unless tests/golden equals a regeneration
tools/regen_golden.sh --test     # also run the harness self-tests
```

The script builds the harness with `--locked` into
`$CARGO_TARGET_DIR` (default `~/.cache/openinfer/harness-target`, outside the
repository) and refuses to run if `infire/` has uncommitted changes. One full
generation takes a few seconds.

**Model tokenizers.** The three real tokenizers are inputs, not repository
files. The harness loads them from `$INFIRE_MODELS_DIR/<name>/tokenizer.json`
(default `~/.cache/openinfer/models/<name>/`) and `--tokenizer NAME=PATH`
overrides. Without them `--check` fails with these instructions. Download
(ModelScope IDs):

```sh
pip install --user modelscope
modelscope download --model LLM-Research/Meta-Llama-3.1-8B-Instruct \
    tokenizer.json tokenizer_config.json config.json --local_dir ~/.cache/openinfer/models/llama3_1_8b
modelscope download --model LLM-Research/Llama-4-Scout-17B-16E-Instruct \
    tokenizer.json tokenizer_config.json config.json --local_dir ~/.cache/openinfer/models/llama4_scout
modelscope download --model moonshotai/Kimi-K2-Instruct \
    tiktoken.model tokenization_kimi.py tokenizer_config.json chat_template.jinja config.json \
    --local_dir ~/.cache/openinfer/models/kimi_k2
python3 tools/convert_kimi_tiktoken.py \
    --tiktoken ~/.cache/openinfer/models/kimi_k2/tiktoken.model \
    --config  ~/.cache/openinfer/models/kimi_k2/tokenizer_config.json \
    --out     ~/.cache/openinfer/models/kimi_k2/tokenizer.json \
    --check   tests/golden/tokenizer/corpus.json
```

The two Llama files are the upstream distributions (Llama Community Licence);
Kimi K2 ships **no** HF `tokenizer.json` — its `tokenizer.json` is produced
from `tiktoken.model` (MIT-licensed model) by `tools/convert_kimi_tiktoken.py`
and validated id-for-id against tiktoken itself (378 texts × both
special-token settings, 0 mismatches). Input digests are pinned in each
`tokenizer/<name>/meta.json`.

The harness alone:

```sh
cd reference/harness
cargo run --release --locked --offline -- list                 # generator names and file sizes
cargo run --release --locked --offline -- generate rng --out /tmp/rng
cargo run --release --locked --offline -- check --only batch-traces
```

## Review rule for fixture changes

A fixture diff is expected in exactly three situations, and the change
request must say which one it is:

1. **The reference commit moved.** `manifest.json` shows the new commit; the
   diffs are the reference's own changes and are reviewed as such.
2. **A generator changed.** The harness diff and the fixture diff are
   reviewed together; the generator's own checks (frozen expectations, source
   anchors, the two-runs test) must pass.
3. **A gap was closed**, for example a real tokenizer was added. The new
   files and the `pending` list in `manifest.json` change; existing files must
   not.

Any other diff is a determinism bug. Do not commit regenerated fixtures to
make a failing `--check` pass.

## Conventions

- Every file starts with a `"schema"` string (`infire.golden.<family>/1`) and
  carries a `"semantics"` or `"source"` block that explains its fields.
- `"provenance"` tells how a value was obtained; see the table below.
- `f32` values are `{"bits": "0x…", "value": <shortest Rust repr>}`: compare
  the bits. Hex strings are lowercase, without separators. Keys keep
  insertion order. Errors are the reference's `Display` text.
- Token ids, counts and positions are plain integers; `null` means "absent"
  in the reference too.

| provenance          | meaning                                                                                     | files                                   |
| ------------------- | ------------------------------------------------------------------------------------------- | --------------------------------------- |
| `public_api`        | Returned by a public function of a reference crate, called by the harness.                   | most fixtures, incl. `rope/rope_factors.json` and `kv_pages/kv_geometry.json` (their modules were made public in our reference fork, Q-14) |
| `static_extraction` | Read from the reference source text by the harness, not executed.                             | `kernel_launch/sites.json`              |
| `documentation`     | Read by a person from cited source lines. The harness re-checks every cited line and cross-checks the value against the extracted inventory on each run. | `kernel_launch/llama3_dense.json`       |

## Contents

80 JSON files, about 36.6 MB. `manifest.json` lists every file with its SHA-256
and record counts.

### `rng/` — 1.4 MB

`chacha20.json`: `ChaCha20Rng::seed_from_u64(seed)` for 16 seeds (0, 1, 2, 3,
42, 100, 12345, 65535, 2^16, 2^31, 2^32−1, 2^32, 2^63−1, 2^63, `u64::MAX`,
0x9E3779B97F4A7C15). Per seed: the state after seeding (`get_seed`, the key
words, stream, word position), 10 000 `random_range(0.0f32..=1.0)` draws as
f32 bits, 256 raw `next_u32` words, 128 `next_u64` values. Plus `skip_ahead`
(48 cases, each equal to the unbroken stream), `fill_bytes` and `from_seed`.
The server seeds a request's sampler with `seed_from_u64(request seed)`, and
every prefill and decode row draws one `rand` value from it, so the C++
sampler must reproduce this stream exactly.

### `bf16/` — 1.1 MB

`half_bf16.json`: `half::bf16` 2.6.0, the host bfloat16 of the reference
(`cpu_output.rs` quantizes CPU logits with `bf16::from_f32(v).to_f32()`).
`from_f32` maps 20 608 f32 bit patterns to bf16: hand-picked edge values
(signed zeros, infinities, NaN payloads, subnormals, the overflow boundary,
ties in both directions), 16 bf16 values × 6 discarded low halves, 16 384
random bit patterns and 4 096 random values in [−8, 8). `to_f32_all` and
`round_trip_all` cover every one of the 65 536 bf16 patterns. `compare` is
the `partial_cmp` matrix of 20 values, NaNs and signed zeros included. The
harness asserts the rules the fixture documents: widening is `bits << 16`,
round trips are the identity, and NaNs gain the quiet bit 0x0040.

### `config/` — 150 KB

- `model_config.json`: 39 synthetic `config.json` documents parsed by the
  reference, 26 of them successfully. For each success every `ModelConfig`
  field, the derived accessors (`head_dim`, layer lists, KV geometry) and the
  `is_eos` probes; for each failure the error text. Covers Llama 3, Llama 4
  and Kimi K2 shapes and the malformed variants.
- `model_bundle.json`: the two mock bundles of the reference: tensor names,
  shapes, dtypes, the first values, `get_checked_tensor` results, the errors
  of opening a broken bundle, and how `chat_templates` are discovered.

### `kv_pages/` — 60 KB

- `page_manager.json`: 12 scripted `KVPageManager` sequences: first-fit slot
  and page allocation, aligned reservations, release and reuse.
- `kv_geometry.json`: the KV cache layout (layers per pipeline stage, bytes
  per page, key and value widths) for 24 configurations, including Kimi K2
  with the FP8 cache on and off.
- `kimi_fp8_cache_env.json`: how `kimi_fp8_cache_enabled()` parses its
  environment variable: 8 cases, 5 rejected.

### `rope/` — 31 KB

`rope_factors.json`: the RoPE frequency table and, for YaRN models, the
concentration factor, for 24 configurations.

### `chat/` — 1.1 MB

- `renders.json`: 1297 renders of the reference chat template engine over 16
  templates (the reference's own testdata template and ones written to reach
  every context input), message sets, tool sets and model types. 1092 of them
  were verified against an independent render with the date injected; the
  rest are error cases with the error text. `date_string` is fixed to
  `1 January 2000` everywhere, so the C++ engine must inject the same value.
- `tool_calls.json`: `ChatTemplate::extract_tool_calls` on 16 model outputs
  for each model type.
- The `tokenized` array in `renders.json` contains 240 tokenization outcomes
  across the two mock and three external tokenizers.

### `tokenizer/` — 22 MB

- `corpus.json`: the 378 texts every tokenizer, chat and schema fixture is
  evaluated on: the reference's haystack and prompts, unicode edge cases,
  whitespace, numbers, multilingual text, code, special-token texts, all 256
  byte values, and seeded random UTF-8.
- `llama3_1_8b/`, `llama4_scout/`, `kimi_k2/`: the real tokenizers (vocab
  128 256 / 201 135 / 163 840). `encode.json` holds 378 texts × both
  `encode_special_tokens` settings with decodings for both
  `skip_special_tokens` values; `stream_decode.json` and
  `single_id_decode.json` cover every id. These exercise real BPE merges,
  added tokens and multi-byte splits, and are the differential gate for the
  C++ tokenizer backend (ADR-006). `kimi_k2`'s `tokenizer.json` is the
  converted tiktoken vocabulary (see *Regenerating and checking*).
- `llama3-mock/`: `meta.json` (tokenizer configuration), `vocab.json`,
  `encode.json`, `stream_decode.json` and `single_id_decode.json`.
- `llama4-mock/meta.json` only: the reference's two mock files differ in
  bytes but parse to the same tokenizer.

### `schema/` — 2.3 MB

- `prompt_parse.json`: 84 request bodies parsed as `Prompt`: the JSON
  literals of the reference's unit tests, built requests and invalid ones,
  with error category, line, column and message.
- `prompt_tokenize.json`: 735 `Prompt::tokenize` results over seven
  tokenizers and five templates, including every error variant.
- `response_shapes.json`: the SSE frames, the padding rule and the final
  frame.
- `e2e_llama3_requests.json`: the 9 requests of the reference's end-to-end
  Llama 3 tests (golden prompts, penalties, needle in a haystack), rebuilt
  exactly, with the expected responses.

### `batch_traces/` — 3.1 MB

41 scripted scenarios for the scheduler, one file each plus `index.json`.
The real `Batcher` runs against a scripted executor that follows the public
`ModelExecutor` contract; every executor call, every submitted row and every
emitted token is recorded, so the C++ scheduler can be replayed against the
same script and compared call for call.

| group                      | scenarios                                                                                                   |
| -------------------------- | ----------------------------------------------------------------------------------------------------------- |
| single-stage (PP1)        | pre-retirement on and off, `max_tokens` 1, staggered and concurrent admissions, explicit continuation state |
| end of generation          | EOS on the first sample, EOS mid-generation, `ignore_eos`, fixed EOS token                                   |
| disconnects                | before prefill, during decode, admission closed mid-generation and before any task                           |
| sampling                   | parameters, penalties and seeds on every row; 130 tokens across page boundaries                               |
| pipelines                  | PP2 with and without the continuation side channel, PP3, chunked prefill interleaved with short requests     |
| prefill chunking           | 200-token prompt at batch 64 and 128, two prompts in one batch, batch limit 8                                |
| memory pressure            | prefill headroom, decode pages, a stall, eviction with recompute                                            |
| job placement              | `separate_prefill_jobs` on PP1 and PP2, with and without a decoding task                                     |
| KV admission               | deferral, FIFO order, oversized request                                                                      |
| limits                     | one cache slot, full admission channel, page alignment 4, invalid requests, context cap, mixed lengths       |

Each file has a `note`, the executor settings, the tasks, the steps with
their executor calls, the statistics and the checks the generator asserted.
The statistics (forwards, rows, peak pages, replays, tokens per task) are
frozen in the harness source; a scheduling change in the reference fails the
generation instead of producing a different trace.

### `kernel_launch/` — 160 KB

- `sites.json`: all 74 `gpu!` launches of `infire/src/cuda/kernels` with
  file, line, enclosing impl and function, kernel name expression, argument
  expressions, the builder chain (grid, block, shared memory, cluster) and
  the bodies of the helper functions the chain calls. 10 of them exist only
  in unit tests. Also the 50 `KernelLauncher` impls with their name,
  `smem`, `cluster_size` and `prefill_batch` bodies and constructor
  templates. This is an inventory: expressions are source text, not values.
- `llama3_dense.json`: concrete launch tuples for the Llama 3 dense path at
  Llama 3.1 8B dimensions: attention (decode and prefill), RMSNorm,
  embeddings, SiLU, fused RoPE + KV scatter and the two `merge_params`
  kernels, for batch sizes 1 to 64 and 2048. Each value cites the lines it
  was read from; the `do_matmul` dispatch table shows which shapes take the
  dense decode GEMV instead of cuBLASLt.

## Reference behaviour the fixtures pin

These surprised the harness author; a C++ port that "fixes" one of them will
differ from the reference.

- **Chat templates.** An undefined variable renders as empty (the reference
  is lenient), an out-of-range index is an error, `custom_tools is defined`
  is true for `None`, `raise_exception` is not registered, `tojson` sorts
  object keys, and the template helper `.get(key, default)` ignores the
  default. A template that renders nothing yields the `EmptyPrompt` error.
- **Tokenizers.** A BPE model without `unk_token` drops every character that
  is not in its vocabulary instead of failing; `encode_fast` returns empty
  token strings, which is why the reference only consumes ids.
- **Configs.** Llama 4 fields in a config that is not Llama 4 are ignored;
  `torch_dtype: "u8"` is rejected (the serde name is `uint8`).
- **Scheduler.** Prefill rows are submitted in descending position order.
  Closing the admission channel fails `forward` even with work in flight and
  leaves a one-stage executor rejecting further calls, so admission must
  outlive the requests. `is_eos` is not consulted for `ignore_eos`. EOS on
  the prefill sample delivers no token. A prefill needs its pages plus 16
  spare pages to be admitted; in a cache small enough this stalls a chunked
  prefill or a recomputed task forever (`prefill_stalls_when_headroom_is_exhausted`
  records it). A task that cannot get a page evicts itself and is recomputed
  from its first token once the cache is free. `KVPageManager::is_empty`
  looks at slots only. `tokens_left` is `min(context − prompt, max_tokens)`.
- **Launches.** `merge_params` makes its whole grid one cluster and declares
  a cluster size of 16. `do_matmul` takes the dense GEMV only for batches of
  1–2, `n ≤ 3072` and aligned strides.

## Gaps

The `pending` list of `manifest.json` is empty: the real-tokenizer gap was
closed on 2026-12-19 (see *Regenerating and checking*). Still open:

- **Model checkpoints.** Only tokenizer/config/chat-template files are
  downloaded; the GPU tasks (M00-T03, M00-T04) need the weights.
- **GPU behaviour.** Kernel results are not recorded here; M00-T03 covers
  them. The launch table is static and curated, not captured from a device.
- **Disaggregated prefill/decode.** The harness builds the reference without
  its `disagg-pd` feature, so `Batcher` traces cover the standalone path.
- **Batcher diagnostics.** With `INFIRE_DECODE_DIAGNOSTICS=1` the batcher
  prints counters to stdout; they are not captured.
- **Kimi added-token flags.** The converted Kimi tokenizer marks all 256
  special ids `special: true` so that `decode(skip_special_tokens=true)`
  skips them all; the official transformers config leaves `<|tool_call_end|`
  non-special. The reference decodes served text with skip=true, so the
  conversion follows the serving behaviour; the difference is documented in
  `tools/convert_kimi_tiktoken.py`.
