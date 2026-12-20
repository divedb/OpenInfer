"""Unit tests of compare.py on synthetic runs (python3 -m unittest)."""

import unittest

import compare
import runs

TOL = {"top1_agreement_min": 0.99, "near_tie_margin": 0.05, "target_logprob_max_abs": 0.25,
       "topk_logprob_max_abs": 0.25, "greedy_min_prefix_fraction": 0.9,
       "sampling_max_tvd": 0.06, "sampling_min_samples": 4}


def run(mode, cases):
    r = runs.new_run("e", "1", "ckpt", "rev", "bfloat16", mode)
    r["cases"] = cases
    return r


def tf_case(tops, targets):
    return {"name": "a", "prompt_ids": [1, 2], "continuation_ids": [5] * len(tops),
            "steps": [{"top": t, "target_logprob": lp} for t, lp in zip(tops, targets)]}


class TeacherForcedTest(unittest.TestCase):
    def test_identical_runs_pass(self):
        case = tf_case([[[5, -0.1], [6, -2.0]]], [-0.1])
        summary, _, failures = compare.compare(run("teacher_forced", [case]),
                                               run("teacher_forced", [case]), TOL)
        self.assertEqual(failures, [])
        self.assertEqual(summary["top1_agreement"], 1.0)

    def test_top1_flip_fails_unless_near_tie(self):
        base = tf_case([[[5, -0.1], [6, -2.0]]], [-0.1])
        cand = tf_case([[[6, -0.1], [5, -0.2]]], [-0.2])
        _, details, failures = compare.compare(run("teacher_forced", [base]),
                                               run("teacher_forced", [cand]), TOL)
        self.assertTrue(any("top-1" in f for f in failures))
        self.assertEqual(details[0]["first_top1_mismatch"], 0)

        tied = tf_case([[[5, -0.70], [6, -0.72]]], [-0.70])
        _, _, failures = compare.compare(run("teacher_forced", [tied]),
                                         run("teacher_forced", [cand]), TOL)
        self.assertFalse(any("top-1" in f for f in failures))

    def test_logprob_drift_fails(self):
        base = tf_case([[[5, -0.1], [6, -2.0]]], [-0.1])
        cand = tf_case([[[5, -0.5], [6, -2.0]]], [-0.5])
        _, _, failures = compare.compare(run("teacher_forced", [base]),
                                         run("teacher_forced", [cand]), TOL)
        self.assertEqual(len(failures), 2)

    def test_different_continuations_are_rejected(self):
        base = tf_case([[[5, -0.1], [6, -2.0]]], [-0.1])
        cand = dict(base, continuation_ids=[9])
        _, _, failures = compare.compare(run("teacher_forced", [base]),
                                         run("teacher_forced", [cand]), TOL)
        self.assertIn("continuations differ", failures[0])


class GreedyTest(unittest.TestCase):
    def case(self, ids, finish="stop"):
        return {"name": "a", "prompt_ids": [1], "generated_ids": ids, "finish_reason": finish}

    def test_prefix_fraction(self):
        summary, details, failures = compare.compare(
            run("greedy", [self.case([1, 2, 3, 4])]),
            run("greedy", [self.case([1, 2, 9, 9], "length")]), TOL)
        self.assertEqual(summary["matching_prefix_fraction"], 0.5)
        self.assertEqual(details[0]["first_divergence"], 2)
        self.assertEqual(details[0]["finish_reasons"], ["stop", "length"])
        self.assertTrue(failures)

    def test_equal_runs_have_no_divergence(self):
        _, details, failures = compare.compare(run("greedy", [self.case([1, 2])]),
                                               run("greedy", [self.case([1, 2])]), TOL)
        self.assertIsNone(details[0]["first_divergence"])
        self.assertEqual(failures, [])

    def test_mismatched_prompts_are_rejected(self):
        other = dict(self.case([1]), prompt_ids=[2])
        _, _, failures = compare.compare(run("greedy", [self.case([1])]),
                                         run("greedy", [other]), TOL)
        self.assertIn("different cases", failures[0])


class SampledTest(unittest.TestCase):
    def case(self, samples):
        return {"name": "a", "prompt_ids": [1], "temperature": 1.0, "top_k": -1,
                "top_p": 1.0, "samples": samples}

    def test_total_variation(self):
        self.assertAlmostEqual(compare.total_variation([1, 1, 2, 2], [1, 2, 2, 2]), 0.25)

    def test_distribution_shift_fails(self):
        _, _, failures = compare.compare(run("sampled", [self.case([1, 1, 2, 2])]),
                                         run("sampled", [self.case([1, 2, 2, 2])]), TOL)
        self.assertTrue(any("total variation" in f for f in failures))

    def test_too_few_samples_fail(self):
        _, _, failures = compare.compare(run("sampled", [self.case([1, 2])]),
                                         run("sampled", [self.case([1, 2])]), TOL)
        self.assertTrue(any("fewer than" in f for f in failures))


class ToleranceTest(unittest.TestCase):
    def test_checkpoint_block_overrides_default(self):
        tol = compare.tolerances_for("qwen3_4b")
        self.assertEqual(tol["top1_agreement_min"], 0.99)


if __name__ == "__main__":
    unittest.main()
