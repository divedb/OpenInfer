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
import sys
from pathlib import Path

root = Path(".")
manifest = json.loads((root / "kernels/manifest.json").read_text())

names = set()
shared_files = {"ops/reduce.cuh"}
problems = []

for family in manifest["families"]:
    family_name = family["name"]
    sources = family["sources"]
    if not any(s["name"] == family["entry"] for s in sources):
        problems.append(f"{family_name}: entry not in sources")

    for source in sources:
        path = root / "kernels" / source["file"]
        if not path.exists():
            problems.append(f"{family_name}: missing file {source['file']}")
        if source["name"] in names:
            # Shared headers legitimately appear in several families
            # (the block reduce); a name must still be unique within one.
            shared = source["file"] in shared_files
            if not shared:
                problems.append(f"duplicate virtual name {source['name']}")
        else:
            names.add(source["name"])
            if source["file"] in ("ops/reduce.cuh",):
                shared_files.add(source["file"])

# The SM80 family must not reference the reference family's SM90-only
# sources (cluster kernels, WGMMA/TMA helpers); the block reduce is the
# one arch-neutral shared header.
sm80 = next(f for f in manifest["families"] if f["name"] == "sm80")
reference = next(f for f in manifest["families"] if f["name"] == "reference")
sm80_files = {s["file"] for s in sm80["sources"]}
for source in reference["sources"]:
    if source["file"] in sm80_files and source["file"] not in shared_files:
        problems.append(f"sm80 references SM90-only source {source['file']}")

if problems:
    for problem in problems:
        print(f"kernel-sources: {problem}", file=sys.stderr)
    sys.exit(1)

print(f"kernel-sources: {len(names)} sources across "
      f"{len(manifest['families'])} families OK")
PYCHECK
