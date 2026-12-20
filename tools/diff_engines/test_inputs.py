"""Offline checks for pinned engine runs and checkpoint inputs."""

import json
import pathlib
import tempfile
import unittest
from unittest import mock

import run_openai
import runs

HERE = pathlib.Path(__file__).resolve().parent
PINS = json.loads((HERE / "checkpoints.json").read_text())


class InputTest(unittest.TestCase):
    def test_every_checkpoint_has_fixed_continuations(self):
        for entry in PINS["checkpoints"]:
            name = entry["name"]
            with self.subTest(name=name):
                path = HERE.parents[1] / "tests/qwen" / name / "prompts.json"
                prompts = runs.corpus_prompts(path)
                suffixes = runs.teacher_forced_ids(path, prompts, name, entry["revision"])
                self.assertEqual({n for n, _ in prompts}, suffixes.keys())
                for ids in suffixes.values():
                    self.assertTrue(ids)
                    self.assertTrue(all(isinstance(i, int) and i >= 0 for i in ids))

    def test_greedy_override_requires_same_revision_and_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "greedy.json"
            run = runs.new_run("transformers", "test", "model", "rev", "bfloat16", "greedy")
            run["cases"] = [{"name": "a", "prompt_ids": [2], "generated_ids": [3]}]
            runs.save(path, run)
            self.assertEqual(runs.teacher_forced_ids(None, [("a", [2])], "model", "rev", path),
                             {"a": [3]})
            for rev, ids in [("other", [2]), ("rev", [1])]:
                with self.assertRaises(ValueError):
                    runs.teacher_forced_ids(None, [("a", ids)], "model", rev, path)

    def test_version_mismatches_fail(self):
        for engine in ("sglang", "vllm", "transformers"):
            runs.check_engine_version(engine, PINS["engines"][engine])
            with self.assertRaisesRegex(ValueError, engine):
                runs.check_engine_version(engine, "unknown")

    @mock.patch("run_openai.post")
    def test_sglang_native_ids(self, post):
        post.return_value = {"output_ids": [5], "meta_info": {"finish_reason": {"type": "length"}}}
        self.assertEqual(run_openai.generate("sglang", "url", "model", [2], 1, seed=9),
                         ([5], "length"))
        post.assert_called_once_with("url/generate", {
            "input_ids": [2], "sampling_params": {"max_new_tokens": 1, "sampling_seed": 9}})

    @mock.patch("run_openai.post")
    def test_vllm_completion_ids(self, post):
        choice = {"logprobs": {"tokens": ["token_id:6", "token_id:7"]}, "finish_reason": "stop"}
        post.return_value = {"choices": [choice]}
        self.assertEqual(run_openai.generate("vllm", "url", "model", [2], 3, temperature=0),
                         ([6, 7], "stop"))
        self.assertTrue(post.call_args.args[1]["return_tokens_as_token_ids"])
        choice["logprobs"]["tokens"] = ["text:6"]
        with self.assertRaises(ValueError):
            run_openai.generate("vllm", "url", "model", [2], 3, temperature=0)


if __name__ == "__main__":
    unittest.main()
