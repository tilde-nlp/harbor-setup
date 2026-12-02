"""Parity test: replay the stored Thinklite-27B replies for the 41 rollouts through ascore() and check every reward.

Stored replies (tests/data/thinklite_replies.jsonl): 3 correctness runs (science_v3c) and 3 chunk runs
(science_chunks_v2) per rollout, keyed by the sha256 of the request messages that produced them. A request whose
messages or response_format differ from the stored ones finds no reply and fails the test, so this also checks that
the export builds the same prompts (question, points, extracted answer, chunks) as the original runs.
Expected values (tests/data/expected.jsonl) were computed with the original answer_points code from the stored
results, not with this package. One reward per chunk run: 41 x 3 = 123 rewards.

    python -m unittest -v checks.tests.so_openq_reward.test_parity      (from the repo root)

The dataset rows are read from <repo>/data/so_openq_step2v4/so_openq.step2v4.kept.jsonl (paths.data, not in git).
"""
import asyncio
import collections
import hashlib
import json
import unittest
from pathlib import Path

from skyrl_extensions.judge.so_openq_reward import RewardSettings, ascore
from skyrl_extensions.judge.so_openq_reward.question import question_of
from skyrl_extensions.judge.so_openq_reward.reward import points_of

HERE = Path(__file__).resolve().parent
KEPT = HERE.parents[2] / "data/so_openq_step2v4/so_openq.step2v4.kept.jsonl"   # the repo's data/


def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def sha(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class ReplayJudge:
    """Returns the stored reply for exactly these messages (correctness: runs 1, 2, 3 in order)."""

    def __init__(self, replies):
        self.queue = collections.defaultdict(collections.deque)
        self.rf = {}
        for r in replies:
            self.queue[r["messages_sha256"]].append(r["content"])
            self.rf[r["messages_sha256"]] = r["response_format_sha256"]

    async def complete(self, messages, response_format):
        key = sha(messages)
        if not self.queue.get(key):
            raise AssertionError("no stored reply for these messages: the prompt differs from the original run")
        if sha(response_format) != self.rf[key]:
            raise AssertionError("response_format differs from the original run")
        return self.queue[key].popleft()

    def left(self):
        return sum(len(q) for q in self.queue.values())


class Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.expected = load(HERE / "data/expected.jsonl")
        cls.responses = {r["uuid"]: r["response"] for r in load(HERE / "data/rollouts.jsonl")}
        cls.replies = collections.defaultdict(list)
        for r in load(HERE / "data/thinklite_replies.jsonl"):
            cls.replies[r["uuid"]].append(r)
        want = {e["uuid"] for e in cls.expected}
        cls.rows = {}
        with open(KEPT, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["uuid"] in want:
                    cls.rows[r["uuid"]] = r

    def judge(self, uuid, chunk_run):
        rs = [r for r in self.replies[uuid] if r["call"] == "correctness"]
        rs = sorted(rs, key=lambda r: r["run"]) + [r for r in self.replies[uuid]
                                                   if r["call"] == "chunk" and r["run"] == chunk_run]
        return ReplayJudge(rs)

    def test_data(self):
        self.assertEqual(len(self.expected), 41)
        self.assertEqual(len(self.rows), 41, "every rollout's dataset row is in {}".format(KEPT))
        for e in self.expected:
            row = self.rows[e["uuid"]]
            self.assertEqual(question_of(row), e["question"], f"step {e['step']}: question")
            self.assertEqual(points_of(row), e["points"], f"step {e['step']}: points")

    def test_all_rewards(self):
        """Every chunk run, all 3 correctness runs and the chunk check also on wrong answers (so every stored reply is
        replayed and n is compared on all 41), then the default settings (correctness runs stop at the first that is
        not correct, no chunk calls on wrong answers): same rewards, fewer calls."""
        all_on = RewardSettings(check_chunks_when_wrong=True, stop_correctness_early=False)
        mismatches, checked = [], 0
        for e in self.expected:
            row, resp = self.rows[e["uuid"]], self.responses[e["uuid"]]
            for k in (1, 2, 3):
                j = self.judge(e["uuid"], k)
                out = asyncio.run(ascore(row, resp, j, all_on))
                got = (out["precheck"]["fired"], out["answer"], out["format_ok"], out["correct_runs"], out["n"],
                       out["reward"])
                want = (e["precheck_fired"], e["answer"], e["format_ok"], e["correct_runs"],
                        e["n_by_chunk_run"][k - 1], e["reward_by_chunk_run"][k - 1])
                if got != want:
                    mismatches.append((e["step"], k, got, want))
                self.assertEqual(j.left(), 0, f"step {e['step']} run {k}: stored replies not used")
                self.assertEqual(out["failed_calls"], [])
                self.assertEqual(out["n_chunks"], e["n_chunks"])
                default = asyncio.run(ascore(row, resp, self.judge(e["uuid"], k)))
                self.assertEqual(default["reward"], e["reward_by_chunk_run"][k - 1])
                runs = e["correct_runs"]
                made = 0 if e["precheck_fired"] or e["answer"] is None else (
                    runs.index(False) + 1 if False in runs else len(runs))
                self.assertEqual(default["correct_runs"], runs[:made])
                self.assertEqual(default["judge_calls"], made + (e["n_chunks"] if e["correct"] else 0))
                checked += 1
        self.assertEqual(checked, 123)
        self.assertEqual(mismatches, [], "(step, chunk run, got, want): precheck, answer, format_ok, "
                                         "correct runs, n, reward")


if __name__ == "__main__":
    unittest.main()
