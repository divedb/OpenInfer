#!/usr/bin/env python3
"""Compares a candidate run with a baseline run under declared tolerances.

Both files use the format in runs.py and must cover the same checkpoint,
revision, mode and prompt ids. Tolerances come from tests/qwen/tolerances.json:
the `default` block overlaid with the checkpoint's own block.

teacher_forced  Per step: top-1 agreement, |target logprob difference| and
                the largest logprob difference over tokens both top-k lists
                contain. Steps whose baseline top-2 margin is below
                `near_tie_margin` count as near ties and do not fail top-1.
greedy          Matching prefix per case, the first divergent step and the
                finish reasons. Fails below `greedy_min_prefix_fraction`.
sampled         Total variation distance between the two empirical
                first-token distributions; fails above `sampling_max_tvd`.

Exits non-zero when any check fails. `--report` writes the per-case details.
"""

import argparse
import collections
import json
import pathlib
import sys

import runs

ROOT = pathlib.Path(__file__).resolve().parents[2]


def tolerances_for(checkpoint, path=ROOT / "tests/qwen/tolerances.json"):
    data = json.loads(pathlib.Path(path).read_text())
    merged = dict(data["default"])
    merged.update(data.get("checkpoints", {}).get(checkpoint, {}))
    return merged


def compare_teacher_forced(base, cand, tol):
    steps = near_ties = top1_matches = 0
    max_target = max_shared = 0.0
    details = []
    for b, c in zip(base["cases"], cand["cases"]):
        first_mismatch = None
        for i, (bs, cs) in enumerate(zip(b["steps"], c["steps"])):
            steps += 1
            margin = bs["top"][0][1] - bs["top"][1][1] if len(bs["top"]) > 1 else float("inf")
            same_top1 = bs["top"][0][0] == cs["top"][0][0]
            if margin < tol["near_tie_margin"]:
                near_ties += 1
            elif same_top1:
                top1_matches += 1
            elif first_mismatch is None:
                first_mismatch = i
            max_target = max(max_target, abs(bs["target_logprob"] - cs["target_logprob"]))
            cand_top = dict(map(tuple, cs["top"]))
            shared = [abs(lp - cand_top[t]) for t, lp in bs["top"] if t in cand_top]
            max_shared = max([max_shared] + shared)
        details.append({"name": b["name"], "first_top1_mismatch": first_mismatch})
    decided = steps - near_ties
    agreement = top1_matches / decided if decided else 1.0
    failures = []
    if agreement < tol["top1_agreement_min"]:
        failures.append(f"top-1 agreement {agreement:.4f} < {tol['top1_agreement_min']}")
    if max_target > tol["target_logprob_max_abs"]:
        failures.append(f"target logprob diff {max_target:.4f} > {tol['target_logprob_max_abs']}")
    if max_shared > tol["topk_logprob_max_abs"]:
        failures.append(f"top-k logprob diff {max_shared:.4f} > {tol['topk_logprob_max_abs']}")
    summary = {"steps": steps, "near_ties": near_ties, "top1_agreement": agreement,
               "max_target_logprob_diff": max_target, "max_topk_logprob_diff": max_shared}
    return summary, details, failures


def compare_greedy(base, cand, tol):
    total = matched = 0
    details = []
    for b, c in zip(base["cases"], cand["cases"]):
        prefix = 0
        for x, y in zip(b["generated_ids"], c["generated_ids"]):
            if x != y:
                break
            prefix += 1
        length = max(len(b["generated_ids"]), 1)
        total += length
        matched += min(prefix, length)
        details.append({"name": b["name"], "matching_prefix": prefix,
                        "first_divergence": None if prefix == len(b["generated_ids"]) == len(c["generated_ids"]) else prefix,
                        "finish_reasons": [b["finish_reason"], c["finish_reason"]]})
    fraction = matched / total if total else 1.0
    failures = []
    if fraction < tol["greedy_min_prefix_fraction"]:
        failures.append(f"matching prefix fraction {fraction:.4f} < {tol['greedy_min_prefix_fraction']}")
    return {"cases": len(details), "matching_prefix_fraction": fraction}, details, failures


def total_variation(a, b):
    ca, cb = collections.Counter(a), collections.Counter(b)
    return 0.5 * sum(abs(ca[k] / len(a) - cb[k] / len(b)) for k in ca.keys() | cb.keys())


def compare_sampled(base, cand, tol):
    details = [{"name": b["name"], "tvd": total_variation(b["samples"], c["samples"]),
                "samples": [len(b["samples"]), len(c["samples"])]}
               for b, c in zip(base["cases"], cand["cases"])]
    worst = max((d["tvd"] for d in details), default=0.0)
    failures = []
    if worst > tol["sampling_max_tvd"]:
        failures.append(f"total variation distance {worst:.4f} > {tol['sampling_max_tvd']}")
    small = [d["name"] for d in details if min(d["samples"]) < tol["sampling_min_samples"]]
    if small:
        failures.append(f"fewer than {tol['sampling_min_samples']} samples: {', '.join(small)}")
    return {"cases": len(details), "max_tvd": worst}, details, failures


def compare(base, cand, tol):
    for key in ("checkpoint", "revision", "mode"):
        if base[key] != cand[key]:
            return {}, [], [f"{key} differs: {base[key]} vs {cand[key]}"]
    names = [(c["name"], c["prompt_ids"]) for c in base["cases"]]
    if names != [(c["name"], c["prompt_ids"]) for c in cand["cases"]]:
        return {}, [], ["the runs cover different cases or prompt ids"]
    if base["mode"] == "teacher_forced":
        mismatched = [b["name"] for b, c in zip(base["cases"], cand["cases"])
                      if b["continuation_ids"] != c["continuation_ids"]]
        if mismatched:
            return {}, [], [f"continuations differ: {', '.join(mismatched)}"]
    return {"teacher_forced": compare_teacher_forced, "greedy": compare_greedy,
            "sampled": compare_sampled}[base["mode"]](base, cand, tol)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--tolerances", default=str(ROOT / "tests/qwen/tolerances.json"))
    parser.add_argument("--report")
    args = parser.parse_args()
    base, cand = runs.load(args.baseline), runs.load(args.candidate)
    summary, details, failures = compare(base, cand,
                                         tolerances_for(base["checkpoint"], args.tolerances))
    report = {"baseline": base["engine"], "candidate": cand["engine"], "mode": base["mode"],
              "summary": summary, "failures": failures, "cases": details}
    if args.report:
        pathlib.Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("mode", "summary", "failures")}, indent=1))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
