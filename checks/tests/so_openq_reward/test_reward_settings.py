"""The so_openq reward with the settings of configs/single_step/so_openq_points.yaml (judge.reward), no judge:
judges.py SoOpenQ.parse_reward (config -> package settings), SoOpenQ.ascore with scripted replies (the env side) and
SoOpenQ.apply_length_penalty with token counts (the trainer side). The package defaults are tested in
test_reward_cases / test_parity.

    python -m unittest -v checks.tests.so_openq_reward.test_reward_settings      (from the repo root)
"""
import asyncio
import dataclasses
import unittest

from skyrl_extensions.judge.judges import LengthPenalty, SoOpenQ
from skyrl_extensions.judge.so_openq_reward import RewardSettings, final_reward

from .test_reward_cases import MISSING, NoJudge, Scripted, STATED, comp, issue

# configs/single_step/so_openq_points.yaml judge.reward, with end resolved (max_generate_length)
CONFIG = {"bins": [0, 1, 3, 6], "reasoning_penalty": [0, 0.3, 0.45, 0.6], "format_penalty": 0.1,
          "correctness_rule": "all", "failed_call_reward": 0.0,
          "length_penalty": {"applies_to": "all", "max": 0.2, "start": 4096, "end": 61440}}
SETTINGS, LENGTH = SoOpenQ.parse_reward(CONFIG)
MID = 4096 + (61440 - 4096) // 2          # ramp 0.5

SIX = ["Claim one is false.", "Claim two is false.", "Claim three is false.", "Claim four is false.",
       "Claim five is false.", "Claim six is false."]
RESPONSE = "We add the numbers: 2 + 2 = 4.\n\n" + " ".join(SIX) + "\n\nSo the sum is 4.\n\n\\boxed{4}<|endoftext|>"


def reward_with_length(env_reward, reason, n_tokens):
    """Trainer side for one rollout: the env's reward and verdict, the response's token count."""
    rewards, metrics = SoOpenQ.apply_length_penalty(
        [env_reward], [[0] * n_tokens], [{"judge_reason_" + reason: 1.0, "judge_reason_ok": float(reason == "ok")}],
        LENGTH)
    return rewards[0], metrics


def rollout(answer_format, response, judge, n_tokens):
    """Env side (SoOpenQ.ascore, the so_openq_points settings) then trainer side -> (reward, env metrics, metrics)."""
    r = {"prompt": [{"role": "user", "content": "Put your final answer in \\boxed{}.\n\nWhat is 2 + 2?"}],
         "completion": response,
         "extras": {"reward_spec": {"points": ["The sum is 4."], "answer_format": answer_format}, "extra_info": {"uuid": "u"}}}
    env_reward, env_metrics, _ = asyncio.run(SoOpenQ.ascore(r, judge))
    rewards, metrics = SoOpenQ.apply_length_penalty([env_reward], [[0] * n_tokens], [env_metrics], LENGTH)
    return rewards[0], env_metrics, metrics


class Settings(unittest.TestCase):
    def test_config_to_package(self):
        self.assertEqual(SETTINGS.bins, ((0, 0, 1.0), (1, 2, 0.7), (3, 5, 0.55), (6, None, 0.4)))
        self.assertEqual((SETTINGS.format_penalty, SETTINGS.correctness_rule, SETTINGS.correctness_runs,
                          SETTINGS.failed_call_reward), (0.1, "all", 3, 0.0))
        self.assertEqual(LENGTH, LengthPenalty(0.2, 4096, 61440, "all"))

    def test_omitted_keys_keep_package_defaults(self):
        self.assertEqual(SoOpenQ.parse_reward({}), (RewardSettings(), LengthPenalty()))
        s, _ = SoOpenQ.parse_reward({"reasoning_penalty": [0, 0.2, 0.35, 0.5]})   # the package's values, as penalties
        self.assertEqual(s, RewardSettings())
        s, _ = SoOpenQ.parse_reward({"correctness_rule": "majority", "failed_call_reward": 0.25})
        self.assertEqual((s.bins, s.correctness_rule, s.failed_call_reward), (RewardSettings().bins, "majority", 0.25))

    def test_extractor_switches(self):
        s, _ = SoOpenQ.parse_reward({"dparen_final_close": True, "near_miss_fallbacks": True})
        self.assertEqual((s.dparen_final_close, s.placeholder_no_answer, s.near_miss_fallbacks), (True, False, True))
        self.assertEqual(SETTINGS.dparen_final_close or SETTINGS.placeholder_no_answer or SETTINGS.near_miss_fallbacks,
                         False)
        s, _ = SoOpenQ.parse_reward({"answer_is_sq_any_case": True, "partial_credit": 0.05, "bold_at_end": True})
        self.assertEqual((s.answer_is_sq_any_case, s.partial_credit, s.bold_at_end), (True, 0.05, True))
        self.assertFalse(SETTINGS.bold_at_end)
        s, _ = SoOpenQ.parse_reward({"chunks_after_first_correct": True, "no_retry_on_length": True})
        self.assertEqual((s.chunks_after_first_correct, s.no_retry_on_length), (True, True))
        for bad in ({"placeholder_no_answer": "yes"}, {"no_retry_on_length": 1}, {"partial_credit": 0.1}, {"partial_credit": True},
                    {"partial_credit": "0.05"}, {"reasoning_failed_highest_bin": True}):   # the last: removed
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SoOpenQ.parse_reward(bad)

    def test_bad_settings_fail(self):
        for bad in ({"bin": [0]}, {"bins": [0, 2], "reasoning_penalty": [0, 0.1, 0.2]}, {"bins": [1, 3, 6]},
                    {"bins": [0, 3, 3]}, {"correctness_rule": "one"}, {"failed_call_reward": None},
                    {"length_penalty": {"max": 0.2, "start": 4096}}, {"length_penalty": {"max": 0.2, "start": 9, "end": 9}},
                    {"length_penalty": {"max": 0.2, "start": 0, "end": 9, "min": 1}},
                    {"length_penalty": {"max": 0.2, "start": 0, "end": 9}},                       # applies_to: no default
                    {"length_penalty": {"applies_to": "wrong", "max": 0.2, "start": 0, "end": 9}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SoOpenQ.parse_reward(bad)

    def test_judge_reply_settings(self):
        s, _ = SoOpenQ.parse_reward({"stream_repetition_check": True, "repetition_check_chars": 300,
                                     "call_timeout_s": 600, "correctness_max_tokens": 4096,
                                     "chunk_max_tokens": 10240, "failed_call": "neutral"})
        self.assertEqual((s.stream_repetition_check, s.repetition_check_chars, s.call_timeout_s, s.correctness_max_tokens,
                          s.chunk_max_tokens, s.failed_call), (True, 300, 600.0, 4096, 10240, "neutral"))
        off = RewardSettings()
        self.assertEqual((off.stream_repetition_check, off.call_timeout_s, off.correctness_max_tokens,
                          off.chunk_max_tokens, off.failed_call), (False, None, None, None, "zero"))
        s, _ = SoOpenQ.parse_reward({"call_timeout_s": None, "chunk_max_tokens": None})
        self.assertEqual((s.call_timeout_s, s.chunk_max_tokens), (None, None))
        for bad in ({"stream_repetition_check": 1}, {"repetition_check_chars": 0}, {"repetition_check_chars": None},
                    {"call_timeout_s": 0}, {"call_timeout_s": "600"}, {"correctness_max_tokens": 4096.5},
                    {"chunk_max_tokens": -1}, {"chunk_max_tokens": True}, {"failed_call": "drop"}, {"failed_call": None}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SoOpenQ.parse_reward(bad)

    def test_configs_parse_with_everything_on(self):
        """so_openq_points.yaml and its smoke config: judge.reward parses, the judge reply settings all on."""
        yaml = __import__("pytest").importorskip("yaml")
        from pathlib import Path
        root = Path(__file__).resolve().parents[3] / "configs/single_step"
        for name in ("so_openq_points.yaml", "so_openq_points_smoke.yaml"):
            with self.subTest(config=name):
                cfg = yaml.safe_load((root / name).read_text())["judge"]["reward"]
                cfg["length_penalty"]["end"] = 61440            # ${...max_generate_length}, resolved by render.py
                s, _ = SoOpenQ.parse_reward(cfg)
                self.assertEqual((s.stream_repetition_check, s.repetition_check_chars, s.call_timeout_s,
                                  s.correctness_max_tokens, s.chunk_max_tokens, s.failed_call, s.no_retry_on_length),
                                 (True, 300, 720.0, 4096, 10240, "neutral", True))


class RewardTable(unittest.TestCase):
    def test_table(self):
        """R = 1 - reasoning[bin] - 0.1 (fallback format) - 0.2 * ramp(L) for a correct answer."""
        cases = []
        for n, value in [(0, 1.0), (1, 0.7), (2, 0.7), (3, 0.55), (5, 0.55), (6, 0.4), (40, 0.4)]:
            for format_ok in (True, False):
                for tokens, length in [(100, 0.0), (4096, 0.0), (MID, 0.1), (61440, 0.2), (70000, 0.2)]:
                    want = round(value - 0.1 * (not format_ok) - length, 6)
                    cases.append((comp(n=n, format_ok=format_ok), tokens, want))
        for c, tokens, want in cases:
            with self.subTest(n=c["n"], format_ok=c["format_ok"], tokens=tokens):
                env_reward, reason = final_reward(c, SETTINGS)
                self.assertEqual(reason, "ok")
                self.assertEqual(reward_with_length(env_reward, reason, tokens)[0], want)

    def test_zero_cases_get_the_length_term_too(self):
        """applies_to all: precheck, no answer, wrong and failed call lose 0.2 * ramp as well, below 0."""
        for c in (comp(precheck={"fired": True}), comp(answer=None), comp(correct=False, n=None),
                  comp(failed_calls=["chunk_0"])):
            env_reward, reason = final_reward(c, SETTINGS)
            with self.subTest(reason=reason):
                self.assertEqual(env_reward, 0.0)
                for tokens, want in ((4096, 0.0), (10000, -0.020592), (MID, -0.1), (61440, -0.2), (90000, -0.2)):
                    self.assertEqual(reward_with_length(env_reward, reason, tokens)[0], want)

    def test_extremes(self):
        self.assertEqual(reward_with_length(1.0, "ok", 4096)[0], 1.0)            # highest
        self.assertEqual(reward_with_length(0.3, "ok", 61440)[0], 0.1)           # lowest correct: 1 - 0.6 - 0.1 - 0.2
        self.assertEqual(reward_with_length(1.0, "ok", 4097)[0], round(1.0 - 0.2 / 57344, 6))   # first token past start

    def test_length_metrics_and_other_rollouts(self):
        rewards, m = SoOpenQ.apply_length_penalty(
            [1.0, 0.0, 1.0, 10.0], [[0] * MID, [0] * 61440, [0] * 61440, [0] * 61440],
            [{"judge_reason_ok": 1.0}, {"judge_reason_ok": 0.0, "judge_reason_wrong": 1.0}, {}, {"judge_correct": 1.0}],
            LENGTH)
        self.assertEqual(rewards, [0.9, -0.2, 1.0, 10.0])   # not so_openq (no verdict / another judge): unchanged
        self.assertAlmostEqual(m["environment/so_openq_length_ramp"], 0.75)   # mean over the 2 so_openq rollouts
        self.assertAlmostEqual(m["environment/so_openq_length_penalty"], 0.15)
        self.assertAlmostEqual(m["environment/so_openq_reward_final"], 0.35)  # a mean that includes the negative one
        self.assertEqual(SoOpenQ.apply_length_penalty([1.0], [[0] * 61440], [{"judge_reason_ok": 1.0}], LengthPenalty()),
                         ([1.0], {}))   # length penalty off: nothing changes, nothing logged


class EndToEnd(unittest.TestCase):
    """SoOpenQ.ascore reads the settings from JUDGE_REWARD (SoOpenQ.config): set them as the config would."""

    def setUp(self):
        self.saved, SoOpenQ._config = SoOpenQ._config, (SETTINGS, LENGTH)

    def tearDown(self):
        SoOpenQ._config = self.saved

    def test_correct_at_exactly_4096_tokens_has_no_length_penalty(self):
        reward, m, lm = rollout("boxed", RESPONSE, Scripted([STATED] * 3, [{"issues": []}]), 4096)
        self.assertEqual((reward, m["judge_reason_ok"], m["judge_n"]), (1.0, 1.0, 0.0))
        self.assertEqual((lm["environment/so_openq_length_ramp"], lm["environment/so_openq_length_penalty"]), (0.0, 0.0))

    def test_lowest_correct_reward(self):
        """n = 6 (6+ bin), the answer only in the fallback \\boxed{} (the row asks for bold), L at the cap: 0.1."""
        chunk = {"issues": [issue(x, kind) for x, kind in zip(SIX, ["wrong_fact", "wrong_step", "invented"] * 2)]}
        reward, m, lm = rollout("bold", RESPONSE, Scripted([STATED] * 3, [chunk]), 61440)
        self.assertEqual((m["judge_n"], m["judge_format_ok"], m["judge_reason_ok"]), (6.0, 0.0, 1.0))
        self.assertEqual(reward, 0.1)
        self.assertEqual(lm["environment/so_openq_length_ramp"], 1.0)

    def test_middle(self):
        chunk = {"issues": [issue(SIX[0]), issue(SIX[1]), issue(SIX[2], "invented")]}   # n = 3
        reward, m, _ = rollout("boxed", RESPONSE, Scripted([STATED] * 3, [chunk]), MID)
        self.assertEqual((m["judge_n"], reward), (3.0, round(1 - 0.45 - 0.1, 6)))

    def test_failed_chunk_call(self):
        """A failed chunk call on a correct answer: failed_call_reward (0) and the length term of any rollout (applies_to
        all), like a failed correctness call; no reasoning_failed verdict any more."""
        reward, m, lm = rollout("boxed", RESPONSE, Scripted([STATED] * 3, ["bad"] * 3), MID)
        self.assertEqual((reward, m["judge_reason_failed_call"], m["judge_reason_ok"]), (-0.1, 1.0, 0.0))
        self.assertNotIn("judge_reason_reasoning_failed", m)
        reward, m, _ = rollout("boxed", RESPONSE, Scripted([STATED, "bad", "bad", "bad"]), 100)
        self.assertEqual((reward, m["judge_reason_failed_call"]), (0.0, 1.0))

    def test_wrong_answer_pays_the_length_term(self):
        for tokens, want in ((100, 0.0), (4096, 0.0), (10000, -0.020592), (MID, -0.1), (61440, -0.2)):
            with self.subTest(tokens=tokens):
                reward, m, lm = rollout("boxed", RESPONSE, Scripted([STATED, STATED, MISSING]), tokens)
                self.assertEqual((reward, m["judge_reason_wrong"], m["judge_calls"]), (want, 1.0, 3.0))
                self.assertEqual(lm["environment/so_openq_length_penalty"], -want)

    def test_precheck_and_no_answer_pay_the_length_term(self):
        for response, reason in (("Let me think. " + "ab" * 150 + "\n\\boxed{4}", "precheck"), ("The sum is 4.", "no_answer")):
            with self.subTest(reason=reason):
                reward, m, _ = rollout("boxed", response, NoJudge(), 61440)
                self.assertEqual((reward, m["judge_reason_" + reason], m["judge_calls"]), (-0.2, 1.0, 0.0))
                self.assertEqual(rollout("boxed", response, NoJudge(), 4096)[0], 0.0)


if __name__ == "__main__":
    unittest.main()
