"""The so_openq length penalty in the trainer hook, without the cluster: made-up rollouts, no model, no torch, no SkyRL.
judges.SoOpenQ.length_terms is the arithmetic; postprocess.JudgePostprocessMixin is the hook JudgeTrainer runs before
SkyRL's postprocess_generator_output, which turns generator_output["rewards"] into the per-token rewards the GRPO
advantage is computed from. Settings: max 0.2, start 4,096, end 61,440, applies_to all (configs/single_step/
so_openq_points.yaml): every so_openq rollout pays the length term, rewards go below 0; applies_to correct is tested too.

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


if __name__ == "__main__":
    unittest.main()
