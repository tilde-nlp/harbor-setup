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
        self.options = []           # the options of each call (new settings on: max_tokens, repetition)
        for r in replies:
            self.queue[r["messages_sha256"]].append(r["content"])
            self.rf[r["messages_sha256"]] = r["response_format_sha256"]

    async def complete(self, messages, response_format, **options):
        self.options.append((messages[0]["content"][:40], options))
        key = sha(messages)
        if not self.queue.get(key):
            raise AssertionError("no stored reply for these messages: the prompt differs from the original run")
        if sha(response_format) != self.rf[key]:
            raise AssertionError("response_format differs from the original run")
        reply = self.queue[key].popleft()
        await asyncio.sleep(0)            # let concurrent calls interleave (chunks_after_first_correct)
        return reply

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

    def test_call_handling_on(self):
        """chunks_after_first_correct, no_retry_on_length and the judge reply settings of so_openq_points.yaml on
        (repetition check, time limit, max_tokens per call type, failed_call neutral): the same 123 rewards and
        correctness runs as the default order; chunk calls start after run 1 and are cancelled when run 2 or 3 says
        not correct; each call gets its type's max_tokens."""
        on = RewardSettings(chunks_after_first_correct=True, no_retry_on_length=True, stream_repetition_check=True,
                            call_timeout_s=600, correctness_max_tokens=4096, chunk_max_tokens=10240,
                            failed_call="neutral")
        calls = {"default": 0, "on": 0, "cancelled": 0}
        for e in self.expected:
            row, resp = self.rows[e["uuid"]], self.responses[e["uuid"]]
            for k in (1, 2, 3):
                default = asyncio.run(ascore(row, resp, self.judge(e["uuid"], k)))
                j = self.judge(e["uuid"], k)
                out = asyncio.run(ascore(row, resp, j, on))
                for head, opts in j.options:
                    want = 4096 if head.startswith("You check a model's final answer") else 10240
                    self.assertEqual((opts["max_tokens"], opts["repetition"].every), (want, 300))
                for f in ("reward", "reason", "correct_runs", "n", "failed_calls"):
                    self.assertEqual(out[f], default[f], f"step {e['step']} run {k}: {f}")
                self.assertEqual(out["reward"], e["reward_by_chunk_run"][k - 1])
                extra = out["judge_calls"] - default["judge_calls"]
                started = e["n_chunks"] if (not e["precheck_fired"] and e["answer"] is not None
                                            and e["correct_runs"][0] and not e["correct"]) else 0
                self.assertEqual(extra, started, f"step {e['step']}: chunk calls started for a wrong answer")
                calls["default"] += default["judge_calls"]
                calls["on"] += out["judge_calls"]
                calls["cancelled"] += out["cancelled_calls"]
        print("\nparity, 123 replays: judge calls default {default}, chunks_after_first_correct {on} "
              "(cancelled {cancelled})".format(**calls))


if __name__ == "__main__":
    unittest.main()
