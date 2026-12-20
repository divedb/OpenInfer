"""The run format shared by every engine runner and by compare.py.

A run file records what one engine produced for a list of token-id prompts:

  {"schema": "openinfer.diff_engines.run/1",
   "engine": {"name": ..., "version": ...},
   "checkpoint": <name from checkpoints.json>, "revision": <commit>,
   "dtype": "bfloat16", "mode": "teacher_forced" | "greedy" | "sampled",
   "cases": [...]}

Per mode, each case carries:
  teacher_forced  name, prompt_ids, continuation_ids and `steps`: for every
                  continuation position the top-k `[token_id, logprob]` pairs
                  of the next-token distribution, most likely first, plus
                  `target_logprob` of the forced continuation token.
  greedy          name, prompt_ids, generated_ids, finish_reason.
  sampled         name, prompt_ids, temperature, top_k, top_p, and `samples`:
                  the first generated token for each of `len(samples)` seeds.
"""

import json
import pathlib

SCHEMA = "openinfer.diff_engines.run/1"
MODES = ("teacher_forced", "greedy", "sampled")


def check_engine_version(engine, version):
    pins = json.loads(pathlib.Path(__file__).with_name("checkpoints.json").read_text())
    expected = pins["engines"][engine]
    if version != expected:
        raise ValueError(f"expected {engine} {expected}, got {version}")


def teacher_forced_ids(prompts_path, prompts, checkpoint, revision, greedy_path=None):
    """Use the fixed corpus by default, or replay a matching greedy run."""
    if greedy_path is None:
        continuations = json.loads(prompts_path.read_text())["continuation_ids"]
    else:
        run = load(greedy_path)
        if (run["checkpoint"], run["revision"], run["mode"]) != (checkpoint, revision, "greedy"):
            raise ValueError("continuations require a greedy run for this checkpoint and revision")
        cases = {case["name"]: case for case in run["cases"]}
        continuations = {}
        for name, ids in prompts:
            if name not in cases or cases[name]["prompt_ids"] != ids:
                raise ValueError(f"greedy run does not match prompt {name}")
            continuations[name] = cases[name]["generated_ids"]
    for name, _ in prompts:
        if not continuations.get(name):
            raise ValueError(f"missing continuation for {name}")
    return continuations


def new_run(engine, version, checkpoint, revision, dtype, mode):
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode}")
    return {"schema": SCHEMA, "engine": {"name": engine, "version": version},
            "checkpoint": checkpoint, "revision": revision, "dtype": dtype,
            "mode": mode, "cases": []}


def load(path):
    with open(path) as f:
        run = json.load(f)
    if run.get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a {SCHEMA} file")
    return run


def save(path, run):
    with open(path, "w") as f:
        json.dump(run, f, indent=1)
        f.write("\n")


def corpus_prompts(prompts_path, names=None):
    """(name, ids) pairs from a checkpoint's prompts.json, texts then chats."""
    with open(prompts_path) as f:
        prompts = json.load(f)
    rows = [(t["name"], t["ids"]) for t in prompts["texts"] if t["ids"]]
    rows += [("chat:" + c["name"], c["ids"]) for c in prompts["chats"]]
    return [r for r in rows if names is None or r[0] in names]
