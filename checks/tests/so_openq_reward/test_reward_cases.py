"""Reward cases, no judge: the reward table (final_reward) and ascore() end to end with scripted judge replies.

    python -m unittest -v checks.tests.so_openq_reward.test_reward_cases      (from the repo root)
"""
import asyncio
import json
import unittest

from skyrl_extensions.judge.so_openq_reward import RewardSettings, ascore, final_reward
from skyrl_extensions.judge.so_openq_reward.extract import extract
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


class ExtractorSettings(unittest.TestCase):
    """The three extractor changes (extract.py docstring): each off by default, each on alone. Shapes from the
    so_openq_points smoke rollouts (ids step:index:sample)."""

    def test_dparen_final(self):
        s = "So the count differs.\n\n**((Spin-3/2): 4 massless (±3/2). Combined \\(\\neq\\) 2 only.))**"   # 2:4423:6
        self.assertIsNone(extract("dparen", s)["answer"])
        e = extract("dparen", s, dparen_final=True)
        self.assertEqual((e["answer"], e["format_ok"], e["rule"]),
                         ("Spin-3/2): 4 massless (±3/2). Combined \\(\\neq\\) 2 only.", True, "dparen_final"))
        # the strict rule still wins: an earlier ((X)) is not stretched to a later "))"
        self.assertEqual(extract("dparen", "((4)) since f(g(x))", dparen_final=True)["answer"], "4")
        # only if nothing but whitespace / closing markup follows the final "))" (2:4423:1: LaTeX mid-reasoning)
        s = "Wait: $((1),(-\\frac12))$ are a conjugate pair.\n\nSo the count is 4."
        self.assertIsNone(extract("dparen", s, dparen_final=True)["answer"])
        self.assertEqual(extract("dparen", "So:\n\n_((a) b))_ .", dparen_final=True)["answer"], "a) b")

    def test_answer_is_any_case(self):
        s = "The correct answer is [Gauss's law (in operator form)]"                                    # 1:116:3
        self.assertIsNone(extract("answer_is_sq", s)["answer"])
        e = extract("answer_is_sq", s, answer_is_any_case=True)
        self.assertEqual((e["answer"], e["format_ok"], e["rule"]), ("Gauss's law (in operator form)", True, "requested"))

    def test_placeholders(self):
        for s in ("**your answer here**", "text\n\n**X**", "**Answer: X**", "**answer**", "**Final answer: final answer**"):
            with self.subTest(s=s):
                self.assertIsNotNone(extract("bold", s)["answer"])
                e = extract("bold", s, placeholders=True)
                self.assertEqual((e["answer"], e["format_ok"], e["rule"]), (None, False, "placeholder"))
        self.assertEqual(extract("bold", "**Answer: Xe**", placeholders=True)["answer"], "Answer: Xe")
        out = run({**ROW, "answer_format": "bold"}, "**X**", NoJudge(), RewardSettings(placeholder_no_answer=True))
        self.assertEqual((out["reward"], out["reason"], out["judge_calls"], out["answer_rule"]),
                         (0.0, "no_answer", 0, "placeholder"))

    def test_near_miss(self):
        s = "Mirrors reflect.\n\n**Answer:** Gamma rays and X-rays\nboth pass.\n\nThanks."               # 2:2133:7
        self.assertEqual(extract("bold", s)["answer"], "Answer:")
        e = extract("bold", s, near_miss=True)
        self.assertEqual((e["answer"], e["format_ok"], e["rule"]), ("Gamma rays and X-rays\nboth pass.", False, "bold_label"))
        self.assertEqual(extract("bold", "**Answer:** **4**", near_miss=True)["rule"], "requested")   # last bold no label
        s = "Sine and cosine differ by a phase.\n\n(Periodic oscillation (not a pulse).)"             # 1:2946:2
        self.assertIsNone(extract("dparen", s)["answer"])
        e = extract("dparen", s, near_miss=True)
        self.assertEqual((e["answer"], e["format_ok"], e["rule"]), ("Periodic oscillation (not a pulse).", False,
                                                                     "paren_paragraph"))
        for s in ("(a) first.\n\n(b) second.", "Text.\n\n(True) and more"):    # not one pair around the paragraph
            self.assertIsNone(extract("dparen", s, near_miss=True)["answer"])
        e = extract("answer_is_sq", "[Alpha particles]", near_miss=True)                                 # 2:2579:0
        self.assertEqual((e["answer"], e["format_ok"], e["rule"]), ("Alpha particles", False, "bracket_paragraph"))
        self.assertIsNone(extract("answer_is_sq", "[Alpha particles]")["answer"])
        e = extract("answer_is_sq", "[X]", near_miss=True, placeholders=True)                            # 1:116:6
        self.assertEqual((e["answer"], e["rule"]), (None, "placeholder"))
        self.assertIsNone(extract("answer_is_sq", "\\[x = 1\\]", near_miss=True)["answer"])     # display math
        for s in ("(4)\n\n\\boxed{5}", "\\boxed{5}\n\n(4)"):      # near misses only when no fallback matches (4:3286:3)
            e = extract("dparen", s, near_miss=True)
            self.assertEqual((e["answer"], e["rule"]), ("5", "fallback"))
        e = extract("bold", "\\boxed{5}\n\n**Answer:** 4", near_miss=True)
        self.assertEqual((e["answer"], e["rule"]), ("5", "fallback"))
        e = extract("dparen", "Text.\n\n**(Gauge symmetry (local).)**", near_miss=True)          # markup around it
        self.assertEqual((e["answer"], e["rule"]), ("Gauge symmetry (local).", "paren_paragraph"))
        e = extract("dparen", "Text.\n\n(**Final Answer**)  \n**(Gauge symmetry.)**", near_miss=True)   # 2:4630:7
        self.assertEqual((e["answer"], e["rule"]), ("Gauge symmetry.", "paren_paragraph"))         # its last line
        e = extract("answer_is_sq", "Text.\n\n`[Alpha particles]`", near_miss=True)
        self.assertEqual((e["answer"], e["rule"]), ("Alpha particles", "bracket_paragraph"))
        s = "A **logarithmic* divergence.\n\n### Final Answer:\n\n**Logarithmic**"                  # 3:1213:6
        self.assertIsNone(extract("bold", s)["answer"])                                # odd number of **
        e = extract("bold", s, near_miss=True)
        self.assertEqual((e["answer"], e["format_ok"], e["rule"]), ("Logarithmic", True, "bold_from_end"))
        self.assertEqual(extract("bold", "**a** **b**", near_miss=True)["rule"], "requested")
        j = Scripted([STATED] * 3, [{"issues": []}])
        out = run({**ROW, "answer_format": "dparen"}, "Done.\n\n(4)", j, RewardSettings(near_miss_fallbacks=True))
        self.assertEqual((out["answer"], out["reward"], out["answer_rule"]), ("4", 0.9, "paren_paragraph"))

    def test_bold_at_end(self):
        for s, want in (("momentum **and** energy conservation.", "and"),                     # 1:2306:7
                        ("**S**: Structure functions quantify velocity statistics", "S"),       # 1:3515:0
                        ("The answer:\n\n**4**", "4"), ("**4**.", "4"), ("(**4**)", "4"), ("**4**  \n*", "4")):
            with self.subTest(s):
                self.assertEqual(extract("bold", s)["answer"], want)
                self.assertEqual(extract("bold", s, bold_at_end=True)["answer"], None if s.startswith(("mom", "**S")) else want)
        e = extract("bold", "**4** is it. \\boxed{5}", bold_at_end=True)                 # then the fallbacks apply
        self.assertEqual((e["answer"], e["format_ok"], e["rule"]), ("5", False, "fallback"))
        e = extract("bold", "Text.\n\n**Answer:** Gamma rays\n\nThanks.", bold_at_end=True, near_miss=True)
        self.assertEqual((e["answer"], e["rule"]), ("Gamma rays", "bold_label"))      # a label is not at the end


class PartialCredit(unittest.TestCase):
    TWO = {**ROW, "points_final": ["The sum is 4.", "It is even."]}
    HALF = {"points": [{"n": 1, "evidence": "4", "explanation": "x", "status": "stated"},
                       {"n": 2, "evidence": "", "explanation": "x", "status": "missing"}]}
    NONE = {"points": [{"n": 1, "evidence": "", "explanation": "x", "status": "missing"},
                       {"n": 2, "evidence": "4", "explanation": "x", "status": "contradicted"}]}

    def test_wrong_gets_stated_share_of_the_first_run(self):
        s = RewardSettings(partial_credit=0.05)
        out = run(self.TWO, RESPONSE, Scripted([self.HALF]), s)
        self.assertEqual((out["reward"], out["reason"], out["points_stated"], out["points_total"], out["judge_calls"]),
                         (0.025, "wrong", 1, 2, 1))
        out = run(self.TWO, RESPONSE, Scripted([self.NONE]), s)
        self.assertEqual((out["reward"], out["points_stated"]), (0.0, 0))
        both = {"points": [dict(p, status="stated", evidence="4") for p in self.HALF["points"]]}
        out = run(self.TWO, RESPONSE, Scripted([both, self.HALF]), s)          # first run all stated, second not
        self.assertEqual((out["reward"], out["correct_runs"]), (0.05, [True, False]))
        out = run(self.TWO, RESPONSE, Scripted([self.HALF]))                    # off: 0
        self.assertEqual((out["reward"], out["points_stated"]), (0.0, 1))

    def test_no_answer_precheck_failed_call_stay_zero(self):
        s = RewardSettings(partial_credit=0.05, attempts=1)
        self.assertEqual(run(self.TWO, "The sum is 4.", NoJudge(), s)["reward"], 0.0)
        self.assertEqual(run(self.TWO, "x " + "ab" * 150 + "\\boxed{4}", NoJudge(), s)["reason"], "precheck")
        out = run(self.TWO, RESPONSE, Scripted([self.HALF, "not json"]), RewardSettings(partial_credit=0.05, attempts=1,
                                                                                         stop_correctness_early=False))
        self.assertEqual((out["reward"], out["reason"]), (0.0, "failed_call"))

    def test_limit(self):
        RewardSettings(partial_credit=0.0999)
        for bad in (0.1, 0.5, -0.01):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RewardSettings(partial_credit=bad)


class Timed(Scripted):
    """Scripted, and each reply takes `seconds[kind]` (a list per call, or one number). Logs (kind, start, end)."""

    def __init__(self, correctness=(), chunk=(), seconds=None, meta=None):
        super().__init__(correctness, chunk)
        self.seconds, self.meta, self.spans = seconds or {}, meta, []

    async def complete(self, messages, response_format):
        kind = "chunk" if "<chunk>" in messages[1]["content"] else "correctness"
        d = self.seconds.get(kind, 0.0)
        d = d.pop(0) if isinstance(d, list) else d
        t = asyncio.get_running_loop().time()
        self.spans.append([kind, t, None])
        await asyncio.sleep(d)
        self.spans[-1][2] = asyncio.get_running_loop().time()
        reply = await super().complete(messages, response_format)
        return (reply, dict(self.meta)) if self.meta else reply


EARLY = RewardSettings(chunks_after_first_correct=True)


class CallHandling(unittest.TestCase):
    def test_chunks_start_after_run_1_and_rewards_match(self):
        j = Timed([STATED] * 3, [{"issues": [issue("2 + 2 = 4")]}], {"correctness": 0.05, "chunk": 0.08})
        out = run(ROW, RESPONSE, j, EARLY)
        self.assertEqual([k for k, _, _ in j.spans], ["correctness", "correctness", "chunk", "correctness"])
        self.assertAlmostEqual(j.spans[2][1], j.spans[1][1], delta=0.02)     # the chunk call starts with run 2
        late = run(ROW, RESPONSE, Timed([STATED] * 3, [{"issues": [issue("2 + 2 = 4")]}],
                                        {"correctness": 0.05, "chunk": 0.08}))
        for k in ("reward", "reason", "n", "correct_runs", "judge_calls"):
            self.assertEqual(out[k], late[k], k)
        self.assertEqual((out["reward"], out["judge_calls"], out["cancelled_calls"]), (0.8, 4, 0))
        self.assertLess(out["judge_wall_seconds"], late["judge_wall_seconds"] - 0.05)   # 0.15 vs 0.23

    def test_run_2_wrong_cancels_the_running_chunk_call(self):
        j = Timed([STATED, MISSING], [{"issues": []}], {"correctness": 0.03, "chunk": 1.0})
        out = run(ROW, RESPONSE, j, EARLY)
        self.assertEqual((out["reward"], out["reason"], out["correct_runs"]), (0.0, "wrong", [True, False]))
        self.assertEqual((out["judge_calls"], out["cancelled_calls"], out["n"], out["issues"]), (3, 1, None, []))
        self.assertEqual(out["chunks"][0]["status"], "cancelled")
        self.assertAlmostEqual(out["chunks"][0]["seconds"], 0.03, delta=0.02)   # ran alongside run 2 only
        self.assertLess(out["judge_wall_seconds"], 0.5)

    def test_finished_chunk_results_are_ignored_on_a_wrong_answer(self):
        """The chunk call finished (here: failed, a bad reply 3 times) before run 3 said not correct: no failed call,
        no issues, reason wrong."""
        j = Timed([STATED, STATED, MISSING], ["not json"] * 3, {"correctness": 0.05, "chunk": 0.001})
        out = run(ROW, RESPONSE, j, EARLY)
        self.assertEqual((out["reward"], out["reason"], out["failed_calls"], out["cancelled_calls"]), (0.0, "wrong", [], 0))
        self.assertEqual(out["chunks"][0]["status"], "ignored")

    def test_run_1_wrong_or_failed_starts_no_chunk_call(self):
        out = run(ROW, RESPONSE, Timed([MISSING]), EARLY)
        self.assertEqual((out["judge_calls"], out["chunks"]), (1, []))
        out = run(ROW, RESPONSE, Timed(["bad"] * 3), EARLY)
        self.assertEqual((out["reason"], out["judge_calls"], out["chunks"]), ("failed_call", 1, []))

    def test_no_retry_on_length(self):
        length = {"finish_reason": "length"}
        out = run(ROW, RESPONSE, Timed(['{"points": [', STATED], meta=length), RewardSettings(no_retry_on_length=True))
        self.assertEqual((out["reason"], len(out["judge_log"][0]["tries"])), ("failed_call", 1))
        self.assertIn("not retried", out["judge_log"][0]["tries"][0]["error"])
        out = run(ROW, RESPONSE, Timed(['{"points": [', STATED, STATED, STATED], [{"issues": []}], meta=length))
        self.assertEqual((out["reason"], len(out["judge_log"][0]["tries"])), ("ok", 2))     # off: retried
        stop = {"finish_reason": "stop"}                                                     # other failures: 3 tries
        out = run(ROW, RESPONSE, Timed(["bad", "bad", STATED, STATED, STATED], [{"issues": []}], meta=stop),
                  RewardSettings(no_retry_on_length=True))
        self.assertEqual((out["reason"], len(out["judge_log"][0]["tries"])), ("ok", 3))

    def test_reasoning_failed_gets_the_highest_bin(self):
        s = RewardSettings(reasoning_failed_highest_bin=True)
        out = run(ROW, RESPONSE, Scripted([STATED] * 3, ["bad"] * 3), s)
        self.assertEqual((out["reward"], out["reason"], out["failed_calls"]), (0.5, "reasoning_failed", ["chunk_0"]))
        out = run({**ROW, "answer_format": "bold"}, RESPONSE, Scripted([STATED] * 3, ["bad"] * 3), s)   # fallback
        self.assertEqual((out["reward"], out["reason"]), (0.4, "reasoning_failed"))
        out = run(ROW, RESPONSE, Scripted([STATED] * 3, ["bad"] * 3))                                     # off
        self.assertEqual((out["reward"], out["reason"]), (0.0, "failed_call"))
        out = run(ROW, RESPONSE, Scripted([STATED, "bad", "bad", "bad"]), s)       # a correctness call: failed_call
        self.assertEqual((out["reward"], out["reason"]), (0.0, "failed_call"))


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
