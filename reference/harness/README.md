# infire-harness

Generates the CPU golden fixtures in `tests/golden` from the frozen Rust
reference in `infire/`. It is a workspace of its own so that the reference
tree stays untouched: it depends on `infire`, `infire-model-bundle` and
`infire-server` by path, pins their exact dependency versions, and builds into
a target directory outside the repository.

```sh
tools/regen_golden.sh              # regenerate tests/golden
tools/regen_golden.sh --check      # compare tests/golden with a regeneration
tools/regen_golden.sh --test       # harness self-tests (tests/determinism.rs)
cargo run --release --locked --offline -- list
cargo run --release --locked --offline -- generate batch-traces --out /tmp/bt
```

Build artefacts go to `$CARGO_TARGET_DIR`, default
`~/.cache/openinfer/harness-target`. See `tests/golden/README.md` for the
fixtures themselves.

## Generators

`src/lib.rs` lists them in execution order; each adds files to one in-memory
`FixtureSet`, so generation never touches the disk until the caller writes it.

| generator             | source            | output           |
| --------------------- | ----------------- | ---------------- |
| `rng`                 | `rng.rs`          | `rng/`           |
| `config`              | `config.rs`       | `config/`        |
| `kv-pages`            | `kv_pages.rs`     | `kv_pages/`      |
| `rope`                | `rope.rs`         | `rope/`          |
| `chat`                | `chat.rs`         | `chat/`          |
| `tokenizer`           | `tokenizer.rs`    | `tokenizer/`     |
| `schema`              | `schema.rs`       | `schema/`        |
| `batch-traces`        | `batch_traces.rs` | `batch_traces/`  |
| `kernel-launch-table` | `kernel_launch/`  | `kernel_launch/` |

## Rules the harness follows

- **Public API only.** Everything the reference computes comes through an
  exported function. The exceptions are the files in `src/reference/`, which
  are copies of private reference code; `reference::verify` compares the
  full-file copies with the reference on every generation and in the tests,
  and the kernel launch table compares its two copied blocks with their
  lines. Fixtures made from a copy say so with `"provenance": "verbatim_copy"`
  (roadmap question Q-14).
- **Nothing depends on the machine.** No timestamps, no absolute paths, no
  hash-map iteration order, no wall clock. `json.rs` writes JSON with the
  keys in insertion order and every `f32` as its bit pattern. Two generators
  set environment variables the reference reads; generation is therefore
  single-threaded, and the tests take turns.
- **A generator checks its own assumptions.** `ensure!` guards the facts a
  fixture relies on; the batch scenarios assert frozen statistics; the kernel
  launch table re-checks its source anchors. A failing check means the
  fixture would be wrong, never that the reference misbehaved.
- **Reference quirks are recorded, not corrected.** A behaviour that looks
  like a bug is pinned in a fixture and listed in the fixture README.

## Adding a fixture

1. Add the generation function and register it in `generators()`; give every
   file a `schema` string and a `semantics` block.
2. Run the generator twice into two directories and `diff -r` them, then run
   `tools/regen_golden.sh --test`.
3. Regenerate with `tools/regen_golden.sh` and state the reason for the diff
   in the change (review rule in `tests/golden/README.md`).

## Debugging aids

- `INFIRE_HARNESS_DEBUG_DIR=<dir>` writes the partial trace of a batch
  scenario whose drain never ends.
- `INFIRE_HARNESS_DUMP_EXPECT=1` prints the batch-scenario statistics as the
  Rust table in `batch_traces.rs`; paste it only together with a reference
  change that explains it.
