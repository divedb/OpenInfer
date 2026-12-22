#!/usr/bin/env bash
# CI check: the kernel manifest agrees with the kernel tree. Validates
# that every manifest source exists, virtual include names are unique,
# every entry point exists, and the SM80 family references no SM90-only
# sources. CI-agnostic — the workflow calls this.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"

python3 - << 'PYCHECK'
import json
import re
import sys
from pathlib import Path

root = Path(".")
manifest = json.loads((root / "kernels/manifest.json").read_text())

names = {}
shared_files = {"ops/reduce.cuh"}
problems = []

for family in manifest["families"]:
    family_name = family["name"]
    sources = family["sources"]
    family_names = set()
    if not any(s["name"] == family["entry"] for s in sources):
        problems.append(f"{family_name}: entry not in sources")

    for source in sources:
        if "sm_80" in family["archs"] and source["file"].startswith(("arch/sm90a/", "ops/sm90a/")):
            problems.append(f"{family_name}: Hopper-only source {source['file']}")
        path = root / "kernels" / source["file"]
        if not path.exists():
            problems.append(f"{family_name}: missing file {source['file']}")
        name = source["name"]
        file = source["file"]
        # A virtual name can be reused across families only for the same
        # explicitly shared header. Within one family it must be unique.
        if name in family_names or (name in names and names[name] != file):
            problems.append(f"{family_name}: duplicate virtual name {name}")
        family_names.add(name)
        names[name] = file

# The SM80 family must not reference the reference family's SM90-only
# sources (cluster kernels, WGMMA/TMA helpers); the block reduce is the
# one arch-neutral shared header.
sm80 = next(f for f in manifest["families"] if f["name"] == "sm80")
reference = next(f for f in manifest["families"] if f["name"] == "reference")
sm80_files = {s["file"] for s in sm80["sources"]}
for source in reference["sources"]:
    if source["file"] in sm80_files and source["file"] not in shared_files:
        problems.append(f"sm80 references SM90-only source {source['file']}")

# Verify both the reference compilation unit and its shared primitives.
# The split operator headers record the source range after attribution.
frozen = root / "infire/infire/src/cuda/kernels"
for source in reference["sources"]:
    local = root / "kernels" / source["file"]
    original = frozen / source["name"]
    if not original.exists() or not local.exists() or local.read_bytes() != original.read_bytes():
        problems.append(f"reference mismatch: {source['name']}")

lines = (root / "kernels/ops/inference.cu").read_text().splitlines()
for header in (root / "kernels/ops/sm90a").glob("*.cuh"):
    content = header.read_text().splitlines()
    match = re.search(r"lines (\d+)–(\d+)", content[0])
    if not match or content[1:] != lines[int(match[1])-1:int(match[2])]:
        problems.append(f"extraction mismatch: {header.name}")

if problems:
    for problem in problems:
        print(f"kernel-sources: {problem}", file=sys.stderr)
    sys.exit(1)

print(f"kernel-sources: {len(names)} sources across "
      f"{len(manifest['families'])} families OK")
PYCHECK
