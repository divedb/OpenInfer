#!/usr/bin/env bash
# Runs the reference (Rust) Infire test suites without modifying infire/.
# Build artifacts and logs go outside the repository.
#
# Usage: tools/reference/run_cpu_baseline.sh
# Env:   INFIRE_BASELINE_DIR (default: $HOME/.cache/openinfer)
set -uo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ref="${repo_root}/infire"
out="${INFIRE_BASELINE_DIR:-${HOME}/.cache/openinfer}"
export CARGO_TARGET_DIR="${out}/reference-target"
logs="${out}/logs"
mkdir -p "${logs}"

cd "${ref}"
echo "reference commit: $(git rev-parse HEAD)"
sha256sum Cargo.lock

cargo fetch --locked

# Test binaries of the default-feature workspace (infire-py and the
# disagg-pd feature are built separately below). The exact executable paths
# come from cargo's JSON messages, so stale binaries from other feature sets
# in the shared target directory are never picked up.
mapfile -t test_bins < <(
  cargo test --locked --release --no-run --message-format=json \
    -p cuda-jit -p infire-model-bundle -p infire -p infire-server \
    -p tensor-layout 2>/dev/null |
  python3 -c '
import json, sys
for line in sys.stdin:
    try:
        msg = json.loads(line)
    except ValueError:
        continue
    if msg.get("reason") == "compiler-artifact" and msg.get("executable") \
            and msg.get("profile", {}).get("test"):
        print(msg["executable"])
')
if [[ ${#test_bins[@]} -eq 0 ]]; then
  echo "ERROR: no test binaries were built" >&2
  exit 1
fi
printf 'test binary: %s\n' "${test_bins[@]}"

# Runs every test of a test binary individually (--exact, single-threaded,
# 120 s timeout) so that GPU-dependent tests cannot abort the whole binary.
# Writes "<STATUS>\t<binary>\t<test>" lines to the summary file.
run_each() {
  local bin="$1" summary="$2" name t rc status
  name="$(basename "${bin}" | sed 's/-[0-9a-f]*$//')"
  local ignored
  ignored="$("${bin}" --list --ignored 2>/dev/null | sed -n 's/: test$//p')"
  for t in $("${bin}" --list 2>/dev/null | sed -n 's/: test$//p'); do
    if grep -qxF "${t}" <<<"${ignored}"; then
      printf 'IGNORED\t%s\t%s\n' "${name}" "${t}" >> "${summary}"
      continue
    fi
    timeout 120 "${bin}" --exact "${t}" --test-threads 1 \
      > "${logs}/${name}.${t}.log" 2>&1
    rc=$?
    case "${rc}" in
      0) status=PASS ;;
      124) status=TIMEOUT ;;
      *) status=FAIL ;;
    esac
    printf '%s\t%s\t%s\n' "${status}" "${name}" "${t}" >> "${summary}"
  done
}

summary="${logs}/summary.tsv"
: > "${summary}"
for bin in "${test_bins[@]}"; do
  run_each "${bin}" "${summary}"
done

echo "== status counts"
cut -f1 "${summary}" | sort | uniq -c
echo "== nvrtc load failures (expected without a CUDA toolkit)"
grep -l 'Unable to dynamically load the "nvrtc"' "${logs}"/*.log | wc -l
echo "summary: ${summary}"

echo "== optional builds"
cargo build --locked --release -p infire-py > "${logs}/py-build.log" 2>&1 \
  && echo "infire-py: build OK" || echo "infire-py: build FAILED"
cargo test --locked --release -p infire-server --features disagg-pd --no-run \
  > "${logs}/disagg-build.log" 2>&1 \
  && echo "disagg-pd: build OK" || echo "disagg-pd: build FAILED (see log)"
cargo build --locked --release -p tensor-layout > "${logs}/tensor-layout.log" 2>&1 \
  && echo "tensor-layout (standalone): build OK" \
  || echo "tensor-layout (standalone): build FAILED (see log)"

if [[ -n "$(git status --porcelain | grep -v '^?? TODO.md$')" ]]; then
  echo "ERROR: reference tree was modified" >&2
  exit 1
fi
echo "reference tree unchanged"
