"""The so_openq length penalty in the trainer hook, without the cluster: made-up rollouts, no model, no torch, no SkyRL.
judges.SoOpenQ.length_terms is the arithmetic; postprocess.JudgePostprocessMixin is the hook JudgeTrainer runs before
SkyRL's postprocess_generator_output, which turns generator_output["rewards"] into the per-token rewards the GRPO
advantage is computed from. Settings: max 0.2, start 4,096, end 61,440. Most cases use applies_to all (every so_openq
rollout pays the length term, rewards go below 0: the runs up to 2026-12-08); applies_to correct, what configs/
single_step/so_openq_points*.yaml use now, is tested too.

    python -m unittest -v checks.tests.so_openq_reward.test_length_hook      (from the repo root)
"""
import os
import tempfile
import unittest
from types import SimpleNamespace

from skyrl_extensions.judge import rollout_log
from skyrl_extensions.judge.judges import LengthPenalty, SoOpenQ
from skyrl_extensions.judge.postprocess import JudgePostprocessMixin

LENGTH = LengthPenalty(0.2, 4096, 61440, "all")
CORRECT_ONLY = LengthPenalty(0.2, 4096, 61440, "correct")
OK, WRONG = {"judge_reason_ok": 1.0}, {"judge_reason_ok": 0.0, "judge_reason_wrong": 1.0}
NO_ANSWER = {"judge_reason_ok": 0.0, "judge_reason_no_answer": 1.0}
PRECHECK = {"judge_reason_ok": 0.0, "judge_reason_precheck": 1.0}
FAILED = {"judge_reason_ok": 0.0, "judge_reason_failed_call": 1.0}


def penalty(reward, verdict, tokens, length=LENGTH):
    t = SoOpenQ.length_terms([reward], [tokens], [verdict], length)[0]
    return t["penalty"], t["reward"]


class Arithmetic(unittest.TestCase):
    def test_cases(self):
        cases = [  # (env reward, verdict, tokens, penalty, final reward)
            (1.0, OK, 4096, 0.0, 1.0),
            (1.0, OK, 10000, 0.0206, 0.9794),
            (1.0, OK, 32000, 0.0973, 0.9027),
            (1.0, OK, 61440, 0.2, 0.8),
            (1.0, OK, 61441, 0.2, 0.8),
            (1.0, OK, 200000, 0.2, 0.8),          # more than 61,440: still 0.2, not more
            (0.3, OK, 61440, 0.2, 0.1),           # lowest other reward (6+ issues, fallback format) + full penalty
            (0.0, WRONG, 4096, 0.0, 0.0),         # wrong answer: the same length term, below 0
            (0.0, WRONG, 10000, 0.0206, -0.0206),
            (0.0, WRONG, 32000, 0.0973, -0.0973),
            (0.0, WRONG, 61440, 0.2, -0.2),
            (0.0, WRONG, 200000, 0.2, -0.2),      # not below -0.2
            (0.0, NO_ANSWER, 61440, 0.2, -0.2),
            (0.0, PRECHECK, 61440, 0.2, -0.2),
            (0.0, FAILED, 61440, 0.2, -0.2),      # failed_call_reward 0
        ]
        for reward, verdict, tokens, want_penalty, want_final in cases:
            with self.subTest(reward=reward, ok=verdict["judge_reason_ok"], tokens=tokens):
                got_penalty, got_final = penalty(reward, verdict, tokens)
                self.assertAlmostEqual(got_penalty, want_penalty, places=4)
                self.assertAlmostEqual(got_final, want_final, places=4)
        self.assertEqual(penalty(1.0, OK, 10000), (0.020592, 0.979408))   # 0.2 * 5,904 / 57,344 = 0.0205915...
        self.assertEqual(penalty(1.0, OK, 32000), (0.097321, 0.902679))   # 0.2 * 27,904 / 57,344
        self.assertEqual(penalty(0.0, WRONG, 10000), (0.020592, -0.020592))

    def test_no_clamp_at_zero(self):
        """applies_to all: nothing is clamped at 0, for any rollout (a correct answer with a low env reward too)."""
        self.assertEqual(penalty(0.05, OK, 61440), (0.2, -0.15))
        self.assertEqual(penalty(0.25, FAILED, 61440), (0.2, 0.05))          # failed_call_reward 0.25

    def test_correct_only(self):
        """applies_to correct (the earlier behaviour): only correct answers, clamped at 0; others keep their reward."""
        for reward, verdict, tokens, want in ((1.0, OK, 10000, (0.020592, 0.979408)), (0.3, OK, 61440, (0.2, 0.1)),
                                              (0.05, OK, 61440, (0.05, 0.0)), (0.0, WRONG, 61440, (0.0, 0.0)),
                                              (0.0, NO_ANSWER, 61440, (0.0, 0.0)), (0.0, FAILED, 61440, (0.0, 0.0))):
            with self.subTest(reward=reward, verdict=verdict, tokens=tokens):
                self.assertEqual(penalty(reward, verdict, tokens, CORRECT_ONLY), want)

    def test_other_judges_and_penalty_off(self):
        self.assertEqual(SoOpenQ.length_terms([10.0], [61440], [{"judge_correct": 1.0}], LENGTH), [None])
        t = SoOpenQ.length_terms([1.0], [61440], [OK], LengthPenalty())[0]
        self.assertEqual((t["ramp"], t["penalty"], t["reward"]), (None, 0.0, 1.0))


class FakeSkyRLTrainer:
    """Stands in for RayPPOTrainer: records the rewards its postprocess_generator_output receives, i.e. the rewards
    SkyRL turns into per-token rewards and the advantage."""

    def postprocess_generator_output(self, generator_output, uids, *args, **kwargs):
        self.rewards_for_advantage = list(generator_output["rewards"])
        return generator_output, uids


class Trainer(JudgePostprocessMixin, FakeSkyRLTrainer):
    def __init__(self, overlong_buffer_len=0):
        self.cfg = SimpleNamespace(
            trainer=SimpleNamespace(algorithm=SimpleNamespace(overlong_buffer_len=overlong_buffer_len,
                                                              overlong_buffer_penalty_factor=1.0)),
            generator=SimpleNamespace(sampling_params=SimpleNamespace(max_generate_length=61440)))
        self.all_metrics, self.global_step = {}, 3


def generator_output():
    env_rewards = [1.0, 1.0, 1.0, 0.0, 0.3, 10.0]
    tokens = [4096, 10000, 61440, 61440, 61440, 50000]
    verdicts = [OK, OK, OK, WRONG, OK, {"judge_correct": 1.0}]   # the last: another judge, no length term
    return {"rewards": list(env_rewards), "response_ids": [[7] * n for n in tokens], "env_metrics": verdicts,
            "stop_reasons": ["stop", "stop", "length", "length", "length", "stop"],
            "trajectory_ids": [SimpleNamespace(instance_id=str(i // 2), repetition_id=i % 2) for i in range(6)]}, env_rewards


class Hook(unittest.TestCase):
    def setUp(self):
        self.saved, SoOpenQ._config = SoOpenQ._config, (SoOpenQ.parse_reward({})[0], LENGTH)

    def tearDown(self):
        SoOpenQ._config = self.saved

    def test_advantage_gets_the_reward_after_the_length_term(self):
        trainer = Trainer()
        out, env_rewards = generator_output()
        trainer.postprocess_generator_output(out, ["0", "0", "1", "1", "2", "2"])
        want = [1.0, 0.979408, 0.8, -0.2, 0.1, 10.0]                   # the wrong one at the cap: -0.2
        self.assertEqual(trainer.rewards_for_advantage, want)          # what SkyRL computes the advantage from
        self.assertNotEqual(trainer.rewards_for_advantage, env_rewards)  # not the env's rewards
        m = trainer.all_metrics
        self.assertAlmostEqual(m["environment/so_openq_length_ramp"], (0 + 5904 / 57344 + 1 + 1 + 1) / 5)
        self.assertAlmostEqual(m["environment/so_openq_length_penalty"], (0 + 0.020592 + 0.2 + 0.2 + 0.2) / 5)
        self.assertAlmostEqual(m["environment/so_openq_reward_final"], (1.0 + 0.979408 + 0.8 - 0.2 + 0.1) / 5)

    def test_dapo_term_comes_after_the_length_term(self):
        trainer = Trainer(overlong_buffer_len=4096)
        out, _ = generator_output()
        trainer.postprocess_generator_output(out, [])
        self.assertEqual(trainer.rewards_for_advantage[2], 0.8 - 1.0)    # length 0.2, then the full DAPO factor at the cap

    def test_trainer_records(self):
        with tempfile.TemporaryDirectory() as d:
            os.environ["JUDGE_ROLLOUTS_DIR"], os.environ["RUN_DIR"] = d, "/x/20261202-000000-so_openq_points"
            try:
                trainer = Trainer()
                out, _ = generator_output()
                trainer.postprocess_generator_output(out, [])
                recs = rollout_log.load(d, 3)
            finally:
                del os.environ["JUDGE_ROLLOUTS_DIR"], os.environ["RUN_DIR"]
        self.assertEqual(len(recs), 5)                                   # not the other judge's rollout
        r = recs[1]
        self.assertEqual((r["id"], r["tokens"], r["at_cap"], r["reward_in"], r["length_penalty"], r["reward_final"]),
                         ("20261202-000000-so_openq_points:3:0:1", 10000, False, 1.0, 0.020592, 0.979408))
        self.assertEqual((recs[2]["at_cap"], recs[2]["stop_reason"], recs[3]["ok"], recs[3]["reward_final"]),
                         (True, "length", False, -0.2))
        self.assertEqual((r["response_sha256"], r["response_chars"]), (None, None))   # no tokenizer: no hash, no error


def grpo_advantages(rewards, uids, eps=1e-6):
    """SkyRL's compute_grpo_outcome_advantage (ppo_utils.py, grpo_norm_by_std): (r - group mean) / (group std + eps),
    std with Bessel's correction (torch.std)."""
    import statistics
    groups = {}
    for r, u in zip(rewards, uids):
        groups.setdefault(u, []).append(r)
    return [(r - statistics.fmean(groups[u])) / (statistics.stdev(groups[u]) + eps) for r, u in zip(rewards, uids)]


class FailedNeutral(unittest.TestCase):
    """judge.reward.failed_call neutral: a rollout whose judge call failed gets the mean final reward of the other
    rollouts of its group, so its GRPO advantage is 0; when all of the group failed, all get 0."""

    def setUp(self):
        settings = SoOpenQ.parse_reward({"failed_call": "neutral"})[0]
        self.saved, SoOpenQ._config = SoOpenQ._config, (settings, LENGTH)

    def tearDown(self):
        SoOpenQ._config = self.saved

    def output(self, env_rewards, verdicts, tokens):
        return {"rewards": list(env_rewards), "response_ids": [[7] * n for n in tokens], "env_metrics": verdicts,
                "stop_reasons": ["stop"] * len(env_rewards), "trajectory_ids": None}

    def test_one_of_eight_failed(self):
        env = [1.0, 0.7, 0.0, 0.0, 0.55, 1.0, 0.0, 0.4]
        verdicts = [OK, OK, WRONG, WRONG, OK, OK, FAILED, OK]
        tokens = [4096, 10000, 20000, 61440, 5000, 4096, 30000, 8000]
        uids = ["p"] * 8
        with tempfile.TemporaryDirectory() as d:
            os.environ["JUDGE_ROLLOUTS_DIR"], os.environ["RUN_DIR"] = d, "/x/20261202-000000-so_openq_points"
            try:
                trainer = Trainer()
                trainer.postprocess_generator_output(self.output(env, verdicts, tokens), uids)
                recs = rollout_log.load(d, 3)
            finally:
                del os.environ["JUDGE_ROLLOUTS_DIR"], os.environ["RUN_DIR"]
        got = trainer.rewards_for_advantage
        after_length = [t["reward"] for t in SoOpenQ.length_terms(env, tokens, verdicts, LENGTH)]
        others = [r for i, r in enumerate(after_length) if i != 6]
        self.assertEqual(got[:6] + got[7:], others)                          # the 7 others: unchanged
        self.assertAlmostEqual(got[6], sum(others) / 7, places=12)           # the failed one: their mean
        adv = grpo_advantages(got, uids)
        self.assertAlmostEqual(adv[6], 0.0, places=9)
        self.assertNotAlmostEqual(grpo_advantages(after_length, uids)[6], 0.0, places=3)   # zero: it would not be 0
        m = trainer.all_metrics
        self.assertEqual((m["environment/so_openq_failed_neutral"], m["environment/so_openq_failed_groups_all"]), (1.0, 0.0))
        r = recs[6]
        self.assertEqual((r["failed_call_neutral"], r["reward_in"], r["reward_before_neutral"], r["ok"]),
                         (True, 0.0, after_length[6], False))
        self.assertAlmostEqual(r["reward_final"], sum(others) / 7, places=12)
        self.assertEqual((recs[0]["failed_call_neutral"], recs[0]["reward_before_neutral"]), (False, None))

    def test_all_eight_failed(self):
        """Different lengths (applies_to all) would give them different rewards and advantages: all get 0."""
        tokens = [4096, 8000, 12000, 20000, 30000, 40000, 50000, 61440]
        trainer = Trainer()
        out = self.output([0.0] * 8, [FAILED] * 8, tokens)
        out["rewards"] += [1.0, 0.0]                                       # another group, nothing failed
        out["response_ids"] += [[7] * 4096, [7] * 61440]
        out["env_metrics"] += [OK, WRONG]
        uids = ["a"] * 8 + ["b"] * 2
        trainer.postprocess_generator_output(out, uids)
        got = trainer.rewards_for_advantage
        self.assertEqual(got, [0.0] * 8 + [1.0, -0.2])
        self.assertTrue(all(a == 0.0 for a in grpo_advantages(got, uids)[:8]))
        self.assertEqual((trainer.all_metrics["environment/so_openq_failed_neutral"],
                          trainer.all_metrics["environment/so_openq_failed_groups_all"]), (8.0, 1.0))

    def test_groups_from_trajectory_ids_without_uids(self):
        out = self.output([1.0, 0.0, 0.0, 1.0], [OK, FAILED, FAILED, OK], [4096] * 4)
        out["trajectory_ids"] = [SimpleNamespace(instance_id=i // 2, repetition_id=i % 2) for i in range(4)]
        trainer = Trainer()
        trainer.postprocess_generator_output(out, [])
        self.assertEqual(trainer.rewards_for_advantage, [1.0, 1.0, 1.0, 1.0])

    def test_zero_keeps_the_env_reward(self):
        SoOpenQ._config = (SoOpenQ.parse_reward({"failed_call": "zero"})[0], LENGTH)
        trainer = Trainer()
        trainer.postprocess_generator_output(self.output([1.0, 0.0], [OK, FAILED], [4096, 61440]), ["p", "p"])
        self.assertEqual(trainer.rewards_for_advantage, [1.0, -0.2])
        self.assertNotIn("environment/so_openq_failed_neutral", trainer.all_metrics)


if __name__ == "__main__":
    unittest.main()
