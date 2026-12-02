"""The judge entrypoint's generator and trainer classes against the real SkyRL (/opt/SkyRL, so only in the container:
./check.sh selftest -k so_openq). No GPU, no vLLM, no judge: a fake inference client answers, a probe env stands in
for JudgeEnv. What it catches without a job:
    - a generator or trainer class that SkyRL cannot build or call (job 24222780: the __class__ swap of SkyRL's
      generator, "object layout differs");
    - JudgeExp.get_generator passing other arguments than SkyRL's own BasePPOExp.get_generator;
    - _setup_env_extras / generate signatures: every env gets its rollout's step, phase, dataset index and sample;
    - what SkyRLGymGenerator really hands postprocess_generator_output (per-token reward lists, trajectory_ids None):
      the length term reaches the reward SkyRL computes the advantage from, and the trainer's rollout log records
      carry the same ids and response hashes as the env's.

    ./check.sh selftest -k test_skyrl_classes
"""
import asyncio
import os
import tempfile
import unittest
from unittest import mock

try:
    import skyrl  # noqa: F401
except ModuleNotFoundError:   # outside the container; a SkyRL that fails to import is an error, not a skip
    raise unittest.SkipTest("needs SkyRL: run it in the container (./check.sh selftest)")

import skyrl_gym
from skyrl.train.entrypoints.main_base import BasePPOExp
from skyrl.train.generators.skyrl_gym_generator import SkyRLGymGenerator
from skyrl.train.generators.utils import prepare_generator_input
from skyrl.train.trainer import RayPPOTrainer
from skyrl_gym.envs.base_text_env import BaseTextEnv, BaseTextEnvStepOutput

from skyrl_extensions.judge import entrypoint, rollout_log
from skyrl_extensions.judge.judges import LengthPenalty, SoOpenQ
from skyrl_extensions.judge.postprocess import JudgePostprocessMixin, RolloutMetaMixin

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MODEL_DIR = os.environ.get("CHECK_TEST_MODEL", os.path.join(ROOT, "tildeopen"))
ENV = "so_openq_skyrl_probe"
LENGTH = LengthPenalty(0.2, 4, 40, "all")
STEP, N_SAMPLES = 3, 2


class ProbeEnv(BaseTextEnv):
    """Stands in for JudgeEnv: keeps the extras it got, writes the env's rollout record like JudgeEnv.step, reports a
    so_openq verdict (judge_reason_ok) so the length term applies. Reward by sample: 1.0 for sample 0, 0.0 for 1."""
    seen = []

    def __init__(self, env_config=None, extras=None):
        super().__init__()
        self.extras = extras or {}
        ProbeEnv.seen.append(self.extras)

    def init(self, prompt):
        self.prompt = prompt
        return prompt, {}

    def step(self, action):
        self.action = action
        self.reward = 1.0 if self.extras["rollout_meta"]["sample"] == 0 else 0.0
        rollout_log.write_rollout(self.extras, self.prompt, action, lambda: {}, 0.0)
        return BaseTextEnvStepOutput(observations=[], reward=self.reward, done=True, metadata={})

    def get_metrics(self):
        return {"judge_reason_ok": 1.0 if self.reward > 0 else 0.0}


if ENV not in skyrl_gym.envs.registration.registry:
    skyrl_gym.envs.register(id=ENV, entry_point=ProbeEnv)


class FakeEngines:
    """The inference client as agent_loop calls it: one prompt per call, the response decided by the session id
    (<dataset index>_<sample>), a different length for each rollout."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.texts = {}

    async def generate(self, engine_input, model=None):
        sid = engine_input["session_ids"][0]
        index, sample = sid.rsplit("_", 1)
        text = "Answer {}: ".format(sid) + "lorem " * (3 + 7 * int(index) + 4 * int(sample))
        self.texts[sid] = text
        ids = self.tokenizer.encode(text, add_special_tokens=False) + [self.tokenizer.eos_token_id]
        return {"responses": [text], "response_ids": [ids], "stop_reasons": ["stop"]}

    async def finish_session(self, session_id):
        return None


def config(**algorithm):
    cfg = entrypoint.JudgeConfig()
    cfg.environment.env_class = ENV
    cfg.generator.n_samples_per_prompt = N_SAMPLES
    cfg.generator.batched = False
    cfg.trainer.policy.model.path = MODEL_DIR
    for k, v in algorithm.items():
        setattr(cfg.trainer.algorithm, k, v)
    return cfg


class RolloutLogOn:
    def __enter__(self):
        self.dir = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"JUDGE_ROLLOUTS_DIR": self.dir.name,
                                                "RUN_DIR": "/x/20261202-000000-so_openq_points"})
        self.env.start()
        return self.dir.name

    def __exit__(self, *exc):
        self.env.stop()
        self.dir.cleanup()


@unittest.skipUnless(os.path.exists(os.path.join(MODEL_DIR, "tokenizer_config.json")), "no model dir " + MODEL_DIR)
class SkyRLClasses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    def setUp(self):
        self.saved, SoOpenQ._config = SoOpenQ._config, (SoOpenQ.parse_reward({})[0], LENGTH)
        ProbeEnv.seen = []

    def tearDown(self):
        SoOpenQ._config = self.saved

    def exp(self):
        return object.__new__(entrypoint.JudgeExp)   # get_generator needs nothing that __init__ sets up

    def test_classes(self):
        self.assertTrue(issubclass(entrypoint.RolloutMetaGenerator, SkyRLGymGenerator))
        self.assertTrue(issubclass(entrypoint.RolloutMetaGenerator, RolloutMetaMixin))
        self.assertTrue(issubclass(entrypoint.JudgeTrainer, RayPPOTrainer))
        self.assertTrue(issubclass(entrypoint.JudgeTrainer, JudgePostprocessMixin))
        self.assertTrue(issubclass(entrypoint.JudgeExp, BasePPOExp))

    def test_generator_has_skyrls_arguments(self):
        """JudgeExp.get_generator builds RolloutMetaGenerator (log on) or SkyRL's generator (log off), with the
        arguments SkyRL's BasePPOExp.get_generator passes."""
        cfg, client = config(), FakeEngines(self.tokenizer)
        real_init = SkyRLGymGenerator.__init__
        with mock.patch.object(SkyRLGymGenerator, "__init__", autospec=True, side_effect=real_init) as init:
            skyrls = BasePPOExp.get_generator(self.exp(), cfg, self.tokenizer, client)
            with RolloutLogOn():
                ours = self.exp().get_generator(cfg, self.tokenizer, client)
            plain = self.exp().get_generator(cfg, self.tokenizer, client)
        self.assertIs(type(skyrls), SkyRLGymGenerator)
        self.assertIs(type(ours), entrypoint.RolloutMetaGenerator)
        self.assertIs(type(plain), SkyRLGymGenerator)
        (a_args, a_kwargs), (b_args, b_kwargs) = init.call_args_list[0], init.call_args_list[1]
        self.assertEqual((a_args[1:], sorted(a_kwargs)), (b_args[1:], sorted(b_kwargs)))
        for k in a_kwargs:
            self.assertEqual(a_kwargs[k], b_kwargs[k], k)

    def run_step(self, cfg):
        """One training step's generate and postprocess_generator_output, as RayPPOTrainer.train runs them, with the
        real SkyRLGymGenerator.generate and RayPPOTrainer.postprocess_generator_output."""
        client = FakeEngines(self.tokenizer)
        generator = self.exp().get_generator(cfg, self.tokenizer, client)
        prompts = [{"prompt": [{"role": "user", "content": "Question {}?".format(i)}], "env_class": None,
                    "env_extras": {"reward_spec": {"ground_truth": "x"}}, "uid": str(i)} for i in range(3)]
        generator_input, uids = prepare_generator_input(prompts, N_SAMPLES, None, ENV, "train", STEP)
        out = asyncio.run(generator.generate(generator_input))
        skyrl_rewards = [list(r) if isinstance(r, list) else r for r in out["rewards"]]
        response_ids = [list(ids) for ids in out["response_ids"]]

        trainer = object.__new__(entrypoint.JudgeTrainer)   # what postprocess_generator_output uses of __init__
        trainer.cfg, trainer.all_metrics, trainer.global_step, trainer.tokenizer = cfg, {}, STEP, self.tokenizer
        final, final_uids = trainer.postprocess_generator_output(out, uids)
        return client, uids, skyrl_rewards, response_ids, final, final_uids, trainer

    def test_step(self):
        with RolloutLogOn() as d:
            client, uids, skyrl_rewards, response_ids, final, final_uids, trainer = self.run_step(config())
            records = rollout_log.join(rollout_log.load(d, STEP))

        # every env got its rollout's step, phase, dataset index and sample (RolloutMetaMixin via _setup_env_extras)
        metas = sorted((m["rollout_meta"]["index"], m["rollout_meta"]["sample"]) for m in ProbeEnv.seen)
        self.assertEqual(metas, [(str(i), s) for i in range(3) for s in range(N_SAMPLES)])
        for m in ProbeEnv.seen:
            self.assertEqual((m["rollout_meta"]["step"], m["rollout_meta"]["phase"]), (STEP, "train"))

        # what SkyRL hands the hook: per-token rewards (no custom chat template), no trajectory_ids
        self.assertIsInstance(skyrl_rewards[0], list)
        self.assertEqual(final_uids, uids)
        n_tokens = [len(ids) for ids in response_ids]
        for i, (uid, n) in enumerate(zip(uids, n_tokens)):
            sample = i % N_SAMPLES
            env_reward = 1.0 if sample == 0 else 0.0
            want = round(env_reward - LENGTH.maximum * LENGTH.ramp(n), 6)
            with self.subTest(rollout=i):
                per_token = final["rewards"][i]                       # what SkyRL computes the advantage from
                self.assertEqual(len(per_token), n)
                self.assertAlmostEqual(sum(per_token), want, places=6)
                self.assertEqual(sum(1 for r in per_token if r != 0), 1 if want != 0 else 0)
                if env_reward:                                        # at the token where SkyRL put the env's reward
                    where = next(j for j, r in enumerate(skyrl_rewards[i]) if r != 0)
                    self.assertAlmostEqual(per_token[where], want, places=6)
        self.assertGreater(len(set(n_tokens)), 1)
        self.assertIn("environment/so_openq_length_penalty", trainer.all_metrics)
        self.assertIn("reward/avg_raw_reward", trainer.all_metrics)   # SkyRL's own postprocess ran after the hook

        # the rollout log: one env and one trainer record per rollout, same id, same response
        self.assertEqual(len(records), len(uids))
        for rid, pair in records.items():
            with self.subTest(id=rid):
                env_rec, tr_rec = pair["rollout"], pair["trainer"]
                self.assertIsNotNone(env_rec)
                self.assertIsNotNone(tr_rec)
                self.assertEqual(rid, "20261202-000000-so_openq_points:{}:{}:{}".format(STEP, env_rec["index"],
                                                                                        env_rec["sample"]))
                self.assertEqual(env_rec["response"], client.texts["{}_{}".format(env_rec["index"], env_rec["sample"])])
                self.assertEqual(tr_rec["response_sha256"], env_rec["response_sha256"])
                self.assertEqual(tr_rec["reward_in"], 1.0 if env_rec["sample"] == 0 else 0.0)

    def test_step_with_dapo(self):
        """DAPO overlong term on per-token rewards: after the length term, at the same token."""
        cfg = config(overlong_buffer_len=8)
        cfg.generator.sampling_params.max_generate_length = 24
        with RolloutLogOn():
            _, uids, _, response_ids, final, _, _ = self.run_step(cfg)
        for i, ids in enumerate(response_ids):
            n = len(ids)
            want = round((1.0 if i % N_SAMPLES == 0 else 0.0) - LENGTH.maximum * LENGTH.ramp(n), 6)
            want -= min(max(n - 16, 0), 8) / 8 * 1.0
            with self.subTest(rollout=i, tokens=n):
                self.assertAlmostEqual(sum(final["rewards"][i]), want, places=6)
        self.assertTrue(any(len(ids) > 16 for ids in response_ids))


if __name__ == "__main__":
    unittest.main()
