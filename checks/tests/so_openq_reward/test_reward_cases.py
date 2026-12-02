"""Reward cases, no judge: the reward table (final_reward) and ascore() end to end with scripted judge replies.

    python -m unittest -v checks.tests.so_openq_reward.test_reward_cases      (from the repo root)
"""
import asyncio
import json
import unittest

from skyrl_extensions.judge.so_openq_reward import RewardSettings, ascore, final_reward
from skyrl_extensions.judge.so_openq_reward.severity import bin_of

S = RewardSettings()
ROW = {"uuid": "case", "answer_format": "boxed", "points_final": ["The sum is 4."],
       "prompt": [{"role": "user", "content": "Put your final answer in \\boxed{}.\n\nWhat is 2 + 2?"}]}
RESPONSE = "We add the numbers: 2 + 2 = 4.\n\nSo the sum is 4.\n\n\\boxed{4}<|endoftext|>"
STATED = {"points": [{"n": 1, "evidence": "4", "explanation": "The answer gives 4.", "status": "stated"}]}
MISSING = {"points": [{"n": 1, "evidence": "", "explanation": "Not given.", "status": "missing"}]}


def issue(evidence, kind="wrong_step"):
    return {"evidence": evidence, "kind": kind, "correction": "x"}


class Scripted:
    """Replies by call type: correctness (science_v3c) or chunk (science_chunks_v2). Each list is used in order; a
    reply may be a dict (sent as JSON), a str (sent as is) or an Exception (raised)."""

    def __init__(self, correctness=(), chunk=()):
        self.lists = {"correctness": list(correctness), "chunk": list(chunk)}
        self.calls = []

    async def complete(self, messages, response_format):
        kind = "chunk" if "<chunk>" in messages[1]["content"] else "correctness"
        self.calls.append((kind, messages))
        r = self.lists[kind].pop(0)
        if isinstance(r, Exception):
            raise r
        return r if isinstance(r, str) else json.dumps(r)


class NoJudge:
    async def complete(self, messages, response_format):
        raise AssertionError("the judge must not be called")


def run(row, response, judge, settings=None):
    return asyncio.run(ascore(row, response, judge, settings))


def comp(**kw):
    c = {"precheck": {"fired": False}, "answer": "4", "format_ok": True, "failed_calls": [], "correct": True, "n": 0}
    c.update(kw)
    return c


class RewardTable(unittest.TestCase):
    def test_table(self):
        cases = [  # (components, reward, reason)
            (comp(precheck={"fired": True}), 0.0, "precheck"),
            (comp(answer=None), 0.0, "no_answer"),
            (comp(failed_calls=["chunk_0"]), 0.0, "failed_call"),
            (comp(correct=False, n=None), 0.0, "wrong"),
            (comp(correct=False, n=7, format_ok=False), 0.0, "wrong"),
        ]
        for n, v in [(0, 1.0), (1, 0.8), (2, 0.8), (3, 0.65), (5, 0.65), (6, 0.5), (40, 0.5)]:
            cases.append((comp(n=n), v, "ok"))
            cases.append((comp(n=n, format_ok=False), round(v - 0.1, 6), "ok"))
        for c, reward, reason in cases:
            with self.subTest(c=c):
                self.assertEqual(final_reward(c, S), (reward, reason))

    def test_settings(self):
        s = RewardSettings(bins=((0, 0, 1.0), (1, 1, 0.85), (2, 3, 0.7), (4, None, 0.5)), format_penalty=0.6,
                           failed_call_reward=None)
        self.assertEqual(final_reward(comp(n=3), s), (0.7, "ok"))
        self.assertEqual(final_reward(comp(n=4, format_ok=False), s), (0.0, "ok"))  # never below 0
        self.assertEqual(final_reward(comp(failed_calls=["correctness_1"]), s), (None, "failed_call"))
        self.assertEqual(bin_of(0, S.bins), ("0", 1.0))
        self.assertEqual(bin_of(4, S.bins), ("3-5", 0.65))
        self.assertEqual(bin_of(9, S.bins), ("6+", 0.5))
        for bad in (((0, 0, 1.0), (2, None, 0.5)), ((0, 1, 1.0), (2, 3, 0.5)), ((1, None, 1.0),)):
            with self.assertRaises(ValueError):
                RewardSettings(bins=bad)


class EndToEnd(unittest.TestCase):
    def test_precheck_no_calls(self):
        out = run(ROW, "Let me think. " + "ab" * 150 + "\n\\boxed{4}", NoJudge())
        self.assertEqual((out["reward"], out["reason"], out["judge_calls"]), (0.0, "precheck", 0))
        self.assertEqual(out["precheck"]["repeat_unit"], "ab")

    def test_no_answer_no_calls(self):
        out = run(ROW, "The sum is 4.", NoJudge())
        self.assertEqual((out["reward"], out["reason"], out["answer"], out["judge_calls"]), (0.0, "no_answer", None, 0))

    def test_clean_correct(self):
        j = Scripted([STATED] * 3, [{"issues": []}])
        out = run(ROW, RESPONSE, j)
        self.assertEqual((out["reward"], out["reason"], out["answer"], out["format_ok"], out["n"], out["bin"]),
                         (1.0, "ok", "4", True, 0, "0"))
        self.assertEqual(out["judge_calls"], 4)
        user = j.calls[0][1][1]["content"]
        self.assertIn("<question>\nWhat is 2 + 2?\n</question>", user)   # instruction paragraph removed
        self.assertIn("<points>\n1. The sum is 4.\n</points>", user)
        self.assertNotIn("<|endoftext|>", j.calls[-1][1][1]["content"])    # special tokens out of the chunk

    def test_fallback_format(self):
        row = {**ROW, "answer_format": "dparen"}
        out = run(row, RESPONSE, Scripted([STATED] * 3, [{"issues": [issue("2 + 2 = 4")]}]))
        self.assertEqual((out["matched_format"], out["format_ok"], out["n"], out["reward"]), ("boxed", False, 1, 0.7))

    def test_unknown_format_uses_fallback(self):
        row = {**ROW, "answer_format": "none"}
        out = run(row, RESPONSE, Scripted([STATED] * 3, [{"issues": []}]))
        self.assertEqual((out["answer"], out["format_ok"], out["reward"]), ("4", False, 0.9))

    def test_wrong_skips_chunks(self):
        """Rule "all" rejects 1 wrong run of 3, stops at it and makes no chunk calls; "majority" accepts it."""
        out = run(ROW, RESPONSE, Scripted([STATED, MISSING, STATED]))
        self.assertEqual((out["reward"], out["reason"], out["correct_runs"], out["judge_calls"], out["n"]),
                         (0.0, "wrong", [True, False], 2, None))
        out = run(ROW, RESPONSE, Scripted([MISSING, STATED, STATED]))            # wrong in run 1: one call
        self.assertEqual((out["reward"], out["correct_runs"], out["judge_calls"]), (0.0, [False], 1))
        out = run(ROW, RESPONSE, Scripted([STATED, MISSING, STATED]), RewardSettings(stop_correctness_early=False))
        self.assertEqual((out["reward"], out["correct_runs"], out["judge_calls"]), (0.0, [True, False, True], 3))
        out = run(ROW, RESPONSE, Scripted([STATED, MISSING, STATED], [{"issues": []}]),
                  RewardSettings(correctness_rule="majority"))
        self.assertEqual((out["reward"], out["reason"]), (1.0, "ok"))
        out = run(ROW, RESPONSE, Scripted([MISSING, MISSING, STATED]), RewardSettings(correctness_rule="majority"))
        self.assertEqual((out["reward"], out["correct_runs"], out["judge_calls"]), (0.0, [False, False], 2))   # decided
        out = run(ROW, RESPONSE, Scripted([STATED, STATED, STATED], [{"issues": []}]),
                  RewardSettings(correctness_runs=1))
        self.assertEqual((out["reward"], out["judge_calls"]), (1.0, 2))

    def test_minor_and_invalid_issues_do_not_count(self):
        chunk = {"issues": [issue("So the sum is 4.", "slip"), issue("text that is not in the chunk at all"),
                            issue("2 + 2 = 4", "wrong_side_remark")]}
        out = run(ROW, RESPONSE, Scripted([STATED] * 3, [chunk]))
        self.assertEqual((out["n"], out["reward"], len(out["issues"]), len(out["invalid_issues"])), (0, 1.0, 2, 1))

    def test_overlapping_issues_merged(self):
        chunk = {"issues": [issue("2 + 2 = 4", "wrong_step"), issue("= 4.", "wrong_fact"),
                            issue("So the sum is 4.", "invented")]}
        out = run(ROW, RESPONSE, Scripted([STATED] * 3, [chunk]))
        self.assertEqual(out["chunks"][0]["n_major_raw"], 3)
        self.assertEqual((out["n"], out["bin"], out["reward"]), (2, "1-2", 0.8))

    def test_n_is_max_over_chunks_and_window(self):
        a = "Step A. " + "x" * 40 + "\n\n"
        resp = a + "First claim one.\n\nFirst claim two.\n\n" + "y" * 60 + "\n\nSecond claim.\n\n\\boxed{4}"
        chunks = [{"issues": [issue("First claim one."), issue("First claim two.")]},
                  {"issues": [issue("Second claim.")]}]
        s = RewardSettings(chunk_chars=100)
        out = run(ROW, resp, Scripted([STATED] * 3, list(chunks)), s)
        self.assertEqual(out["n_chunks"], 2)
        self.assertEqual((out["n"], out["reward"]), (2, 0.8))
        s = RewardSettings(chunk_chars=100, window_chars=10_000)
        out = run(ROW, resp, Scripted([STATED] * 3, list(chunks)), s)
        self.assertEqual((out["n_measure"], out["n"], out["reward"]), ("window 10000", 3, 0.65))

    def test_retry_then_ok(self):
        bad_evidence = {"points": [{"n": 1, "evidence": "five", "explanation": "x", "status": "stated"}]}
        j = Scripted(["not json", bad_evidence, STATED, STATED, STATED], [RuntimeError("server down"), {"issues": []}])
        out = run(ROW, RESPONSE, j)
        self.assertEqual((out["reward"], out["failed_calls"]), (1.0, []))
        self.assertEqual(len(out["judge_log"][0]["tries"]), 3)

    def test_failed_call(self):
        j = Scripted(["{}"] * 3 + [STATED] * 2)
        out = run(ROW, RESPONSE, j)
        self.assertEqual((out["reward"], out["reason"], out["failed_calls"], out["judge_calls"]),
                         (0.0, "failed_call", ["correctness_1"], 1))                 # a failed call stops the runs
        j = Scripted([STATED] * 3, ["{bad"] * 3)
        out = run(ROW, RESPONSE, j, RewardSettings(failed_call_reward=None))
        self.assertEqual((out["reward"], out["reason"], out["failed_calls"], out["n"]),
                         (None, "failed_call", ["chunk_0"], None))


if __name__ == "__main__":
    unittest.main()
