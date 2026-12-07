"""The so_openq rollout log under the fully-async trainer (skyrl_extensions/judge/rollout_log.py, postprocess.py,
entrypoint.JudgeAsyncTrainer, tools/so_openq_verify.py, tools/so_openq_show.py). What it shows:
    - generate calls running concurrently (as SkyRL's async workers run them, one prompt group each, at different
      steps) give every env its own call's step: the old RolloutMetaMixin, which kept the batch metadata on the
      generator, fails the same test; generate shows disable_tqdm to inspect.signature and forwards it;
    - SkyRL's real FullyAsyncRayPPOTrainer.train() loop (real generation workers, staleness manager and
      convert_generation_group_mini_batch_to_training_input; the real SkyRLGymGenerator with a fake inference client;
      training, weight sync and the model replaced by stubs): groups generated at one step and trained at a later
      one get trainer records with step = the training step and gen_step = the step SkyRL measures staleness from,
      both records of each rollout join, and so_openq_verify passes and reports the groups never trained;
    - a sync step with the new code gives gen_step = batch_step = step and verifies;
    - so_openq_verify passes on a log with stale and never-trained groups, fails on an unmatched record, a partly
      trained group, or a never-trained group of a sync run, and passes on a sync log written before gen_step existed
      (fixtures/rollout_log_sync_old: 4 rollouts of the smoke run of 2026-12-03, prompts and judge texts cut,
      responses and hashes as written: the env's response keeps the special tokens the trainer's hash leaves out);
    - the response hashes are compared modulo special tokens, and a different text still fails;
    - a damaged gzip member (crash in the middle of a write, then more records appended) loses only that record.
The model-free parts need pydantic (judges.py); the train() loop and the real generator need SkyRL and the tokenizer
of the model dir (CHECK_TEST_MODEL, default ./tildeopen): so in the container.

    ./check.sh selftest -k async_rollout_log
"""
import asyncio
import gzip
import inspect
import io
import json
import os
import random
import shutil
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

pytest.importorskip("pydantic")

from skyrl_extensions.judge import rollout_log  # noqa: E402
from skyrl_extensions.judge.judges import LengthPenalty, SoOpenQ  # noqa: E402
from skyrl_extensions.judge.postprocess import JudgePostprocessMixin, RolloutMetaMixin, set_gen_steps  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import so_openq_show  # noqa: E402
import so_openq_verify  # noqa: E402

OLD_SYNC_LOG = os.path.join(ROOT, "checks", "tests", "fixtures", "rollout_log_sync_old")
LENGTH = LengthPenalty(0.2, 4, 40, "all")
RUN = "20261207-120000-so_openq_points_async"


@pytest.fixture
def log(monkeypatch, tmp_path):
    """The rollout log on, in tmp_path/rollouts, run id RUN; the so_openq reward settings with a length term."""
    d = tmp_path / "rollouts"
    (tmp_path / RUN).mkdir()
    monkeypatch.setenv("JUDGE_ROLLOUTS_DIR", str(d))
    monkeypatch.setenv("RUN_DIR", str(tmp_path / RUN))
    monkeypatch.setattr(SoOpenQ, "_config", (SoOpenQ.parse_reward({})[0], LENGTH))
    return str(d)


def setup_run(fully_async):
    rollout_log.setup({**SoOpenQ.settings_meta(), "fully_async": fully_async})


# ---------------------------------------------------------------- generator: concurrent calls, disable_tqdm
class FakeGymGenerator:
    """SkyRLGymGenerator.generate's structure without a model: one agent_loop task per row, each calls
    _setup_env_extras (after an await, as the real tasks start only when the event loop runs them), "steps" an env
    in a thread (the env executor) and returns a response. Records what each env got and every disable_tqdm."""

    def __init__(self):
        self.envs, self.disable_tqdm = [], []

    def _setup_env_extras(self, env_class, env_extras, sampling_params, trajectory_id):
        return env_extras

    async def agent_loop(self, env_extras, trajectory_id, delay):
        await asyncio.sleep(delay)
        extras = self._setup_env_extras("judge", env_extras, None, trajectory_id)
        await asyncio.sleep(delay)
        text = "response {}_{}".format(trajectory_id.instance_id, trajectory_id.repetition_id)
        await asyncio.to_thread(self.envs.append, (trajectory_id.instance_id, trajectory_id.repetition_id, extras))
        return text

    async def generate(self, input_batch, disable_tqdm=False):
        self.disable_tqdm.append(disable_tqdm)
        rng = random.Random(str(input_batch["trajectory_ids"][0].instance_id))
        texts = await asyncio.gather(*(self.agent_loop(e, t, rng.uniform(0, 0.02)) for e, t in
                                       zip(input_batch["env_extras"], input_batch["trajectory_ids"])))
        return {"response_ids": [[1] * len(t) for t in texts], "rewards": [0.0] * len(texts),
                "stop_reasons": ["stop"] * len(texts), "trajectory_ids": None}


class Generator(RolloutMetaMixin, FakeGymGenerator):
    pass


class OldRolloutMetaMixin:
    """RolloutMetaMixin before this change (commit a89a1e6): the batch metadata on the generator instance."""

    async def generate(self, input_batch, *args, **kwargs):
        self._rollout_batch_meta = input_batch.get("batch_metadata")
        return await super().generate(input_batch, *args, **kwargs)

    def _setup_env_extras(self, env_class, env_extras, sampling_params, trajectory_id):
        env_extras = super()._setup_env_extras(env_class, env_extras, sampling_params, trajectory_id)
        bm = getattr(self, "_rollout_batch_meta", None)
        phase = getattr(bm, "training_phase", None)
        return {**env_extras, "rollout_meta": {
            "step": getattr(bm, "global_step", None), "phase": getattr(phase, "value", phase),
            "index": getattr(trajectory_id, "instance_id", None),
            "sample": getattr(trajectory_id, "repetition_id", None)}}


class OldGenerator(OldRolloutMetaMixin, FakeGymGenerator):
    pass


def group_input(uid, step, n=4):
    """prepare_generator_input's output for one prompt (what one async worker passes to generate)."""
    return {"prompts": [[{"role": "user", "content": "q" + uid}]] * n, "env_classes": ["judge"] * n,
            "env_extras": [{"reward_spec": {"ground_truth": "x"}} for _ in range(n)],
            "trajectory_ids": [SimpleNamespace(instance_id=uid, repetition_id=i) for i in range(n)],
            "batch_metadata": SimpleNamespace(global_step=step, training_phase=SimpleNamespace(value="train"))}


def run_concurrently(generator, groups, **kwargs):
    async def main():
        return await asyncio.gather(*(generator.generate(group_input(uid, step), **kwargs) for uid, step in groups))
    return asyncio.run(main())


GROUPS = [("10", 1), ("11", 1), ("12", 2), ("13", 2), ("14", 3), ("15", 4), ("16", 4), ("17", 5)]


def wrong_steps(generator):
    want = dict(GROUPS)
    return [(uid, sample, extras["rollout_meta"]["step"]) for uid, sample, extras in generator.envs
            if extras["rollout_meta"]["step"] != want[uid]]


def test_concurrent_generate_calls_each_env_gets_its_groups_step(log):
    g = Generator()
    outs = run_concurrently(g, GROUPS)
    assert len(g.envs) == 4 * len(GROUPS)
    assert wrong_steps(g) == []
    for uid, sample, extras in g.envs:
        assert (extras["rollout_meta"]["index"], extras["rollout_meta"]["sample"], extras["rollout_meta"]["phase"]) \
            == (uid, sample, "train")
    # the generator output carries the env's id and batch step of every rollout, in row order
    for (uid, step), out in zip(GROUPS, outs):
        assert out["rollout_log"] == [{"id": "{}:{}:{}:{}".format(RUN, step, uid, i), "batch_step": step}
                                      for i in range(4)]
    # the caller's env_extras are not changed
    inp = group_input("10", 1)
    asyncio.run(g.generate(inp))
    assert all("rollout_meta" not in e for e in inp["env_extras"])


def test_the_same_test_fails_with_the_old_shared_attribute():
    g = OldGenerator()
    run_concurrently(g, GROUPS)
    wrong = wrong_steps(g)
    assert len(wrong) > len(g.envs) // 2 and {s for _, _, s in wrong} == {5}   # every env got the last call's step


def test_disable_tqdm_visible_and_forwarded(log):
    assert "disable_tqdm" in inspect.signature(Generator().generate).parameters     # fully_async_trainer.py:923
    g = Generator()
    run_concurrently(g, GROUPS[:2], disable_tqdm=True)
    asyncio.run(g.generate(group_input("20", 1)))
    assert g.disable_tqdm == [True, True, False]


# ---------------------------------------------------------------- a stale log through the trainer hook
class SkyRLPostprocess:
    def postprocess_generator_output(self, generator_output, uids, *args, **kwargs):
        return generator_output, uids


class Trainer(JudgePostprocessMixin, SkyRLPostprocess):
    """postprocess_generator_output of JudgeAsyncTrainer, without SkyRL (its own postprocess: a no-op)."""

    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=False: "".join(chr(i) for i in ids))

    def __init__(self):
        self.cfg = SimpleNamespace(
            trainer=SimpleNamespace(algorithm=SimpleNamespace(overlong_buffer_len=0, overlong_buffer_penalty_factor=1.0)),
            generator=SimpleNamespace(sampling_params=SimpleNamespace(max_generate_length=60)))
        self.all_metrics, self.global_step = {}, 0


def rollout_text(uid, sample):
    return "answer {} {} ".format(uid, sample) + "x" * (3 * int(uid) + 5 * sample)


def generate_group(uid, batch_step, n=3, write=None, env_tail=""):
    """One group as an async worker produces it: every env writes its rollout record (into step_<batch_step>), then
    the generator output with its rollout_log ids. write: which samples' envs get to write (default all). env_tail:
    text the env's response has after what the trainer decodes (real runs: "<|assistant|><|endoftext|>", the special
    tokens SkyRL's HTTP client keeps and decode(..., skip_special_tokens=True) drops)."""
    out = {"response_ids": [], "rewards": [], "env_metrics": [], "stop_reasons": [], "trajectory_ids": None,
           "rollout_log": []}
    for s in range(n):
        text, ok = rollout_text(uid, s), s == 0
        meta = {"step": batch_step, "phase": "train", "index": uid, "sample": s}   # RolloutMetaMixin
        if write is None or s in write:
            rollout_log.write_rollout({"rollout_meta": meta}, [{"role": "user", "content": "q"}], text + env_tail, lambda: {
                "correctness": [], "chunks": [], "reason": "ok" if ok else "wrong", "reward_env": 1.0 if ok else 0.0,
                "precheck": {}, "answer_format": {}, "answer": None, "correct_runs": [], "n": None, "bin": None,
                "penalties": {}, "judge_calls": 0}, 0.1)
        out["response_ids"].append([ord(c) for c in text])
        out["rewards"].append(1.0 if ok else 0.0)
        out["env_metrics"].append({"judge_reason_ok": 1.0 if ok else 0.0})
        out["stop_reasons"].append("stop")
        out["rollout_log"].append({"id": rollout_log.rollout_id(batch_step, uid, s), "batch_step": batch_step})
    return out


def train_step(trainer, step, groups):
    """What JudgeAsyncTrainer.convert_generation_group_mini_batch_to_training_input does with the hook: gen_steps
    in, then the concatenated output (concatenate_generator_outputs flattens every list) through postprocess."""
    groups = [SimpleNamespace(uid=uid, generator_output=out, global_step_when_scheduled=gen) for uid, out, gen in groups]
    set_gen_steps(groups)
    keys = groups[0].generator_output.keys()
    out = {k: (None if groups[0].generator_output[k] is None else
               [x for g in groups for x in g.generator_output[k]]) for k in keys}
    uids = [g.uid for g in groups for _ in g.generator_output["response_ids"]]
    trainer.global_step = step
    trainer.postprocess_generator_output(out, uids)


def stale_log():
    """Steps 1-3, 2 groups each: "1" and "2" generated and trained at 1; "3" handed to the generator at 1, scheduled
    at 2 (slot), trained at 2; "4" generated at 1, trained at 2 (stale by 1); "5" and "6" generated at 2, trained
    at 3; "7" generated at 3 and never trained (run ended), one of its envs had not finished."""
    setup_run(fully_async=True)
    t = Trainer()
    g = {uid: generate_group(uid, b) for uid, b in (("1", 1), ("2", 1), ("3", 1), ("4", 1), ("5", 2), ("6", 2))}
    generate_group("7", 3, write={0, 1})
    train_step(t, 1, [("1", g["1"], 1), ("2", g["2"], 1)])
    train_step(t, 2, [("3", g["3"], 2), ("4", g["4"], 1)])
    train_step(t, 3, [("6", g["6"], 2), ("5", g["5"], 2)])


def test_stale_log_joins_and_verifies(log):
    stale_log()
    trainer_files = {s: [r for r in rollout_log.load(log, s) if r["record"] == "trainer"] for s in (1, 2, 3)}
    got = {(r["index"], r["sample"]): (r["step"], r["gen_step"], r["batch_step"], r["id"])
           for rs in trainer_files.values() for r in rs}
    assert got[("3", 0)] == (2, 2, 1, RUN + ":1:3:0")         # trained at 2, scheduled at 2, handed over at 1
    assert got[("4", 2)] == (2, 1, 1, RUN + ":1:4:2")         # stale by 1
    assert got[("5", 1)] == (3, 2, 2, RUN + ":2:5:1")
    assert all(r["step"] == s for s, rs in trainer_files.items() for r in rs)
    assert {r["index"] for r in rollout_log.load(log, 1) if r["record"] == "rollout"} == {"1", "2", "3", "4"}
    # the rollouts of one training step, each with its rollout record from an earlier file
    pairs = rollout_log.trained(log, 2)
    assert [(j["rollout"]["index"], j["trainer"] and j["trainer"]["step"]) for j in pairs] \
        == [("3", 2)] * 3 + [("4", 2)] * 3 + [("5", None)] * 3 + [("6", None)] * 3   # then: handed over at 2, trained at 3
    assert all(j["rollout"]["id"] == j["trainer"]["id"] for j in pairs[:6])
    problems, s = so_openq_verify.verify(log)
    assert problems == [], problems
    assert s["rollouts"] == 20 and s["same_response"] == 18
    assert (s["never_trained_groups"], s["never_trained"]) == (1, 2)
    assert s["staleness"] == {0: 9, 1: 9}                      # "4", "5", "6" trained one step after gen_step
    # --steps: training steps
    problems, s = so_openq_verify.verify(log, [2])
    assert problems == [] and s["same_response"] == 6 and "never_trained" not in s
    problems, s = so_openq_verify.verify(log, [3])
    assert problems == [] and s["same_response"] == 6 and s["never_trained"] == 2


def test_show_selects_by_training_step(log, capsys):
    stale_log()
    r, t = so_openq_show.pick(log, 2, index=4)
    assert (r["index"], r["sample"], t["step"], t["gen_step"]) == ("4", 1, 2, 1)
    buf = io.StringIO()
    so_openq_show.show(r, t, out=buf)
    assert "step 2 (gen_step 1, staleness 1; batch step 1)" in buf.getvalue()
    # by id: from the file of its batch step, the trainer record found at the later step
    r, t = so_openq_show.pick(log, rid=RUN + ":2:6:0")
    assert t["step"] == 3 and r["batch_step"] == 2
    # never trained
    r, t = so_openq_show.pick(log, rid=RUN + ":3:7:1")
    assert t is None
    buf = io.StringIO()
    so_openq_show.show(r, t, out=buf)
    assert "batch step 3 (train, not trained)" in buf.getvalue()


def rewrite(d, step, keep):
    path = rollout_log.step_path(d, step)
    recs = [r for r in rollout_log.read(path) if keep(r)]
    os.remove(path)
    for r in recs:
        rollout_log.write(step, r, d)


def test_verify_fails_on_unmatched_records(log):
    stale_log()
    rewrite(log, 1, lambda r: not (r["record"] == "rollout" and r["id"] == RUN + ":1:4:1"))   # a lost rollout record
    problems, _ = so_openq_verify.verify(log)
    assert problems == [RUN + ":1:4:1: trainer record without a rollout record"]


def test_verify_fails_on_a_partly_trained_group(log):
    stale_log()
    rewrite(log, 3, lambda r: not (r["record"] == "trainer" and r["id"] == RUN + ":2:5:2"))   # a lost trainer record
    problems, _ = so_openq_verify.verify(log)
    assert problems == [RUN + ":2:5:2: no trainer record, but other rollouts of its group have one"]


def test_verify_fails_on_an_untrained_group_of_a_sync_run(log):
    setup_run(fully_async=False)
    t = Trainer()
    train_step(t, 1, [("1", generate_group("1", 1), 1)])
    generate_group("2", 1)                                    # sync: every train rollout of a step is trained there
    problems, s = so_openq_verify.verify(log)
    assert problems == ["{}:1:2:{}: no trainer record (step not finished?)".format(RUN, i) for i in range(3)]
    assert s["same_response"] == 3 and s["staleness"] == {0: 3}


def test_response_hash_compared_modulo_special_tokens(log):
    """Real runs: the env's text ends in special tokens the trainer's decode drops; same response. Other extra text:
    not the same response."""
    from skyrl_extensions.judge.so_openq_reward import chunks

    assert so_openq_verify.SPECIAL.pattern == chunks.SPECIAL.pattern          # the env's pattern (a copy in the tool)
    setup_run(fully_async=False)
    train_step(Trainer(), 1, [("1", generate_group("1", 1, env_tail="<|assistant|><|endoftext|>"), 1)])
    problems, s = so_openq_verify.verify(log)
    assert problems == [] and s["same_response"] == 3, problems
    train_step(Trainer(), 2, [("2", generate_group("2", 2, env_tail=" and more<|endoftext|>"), 2)])
    problems, s = so_openq_verify.verify(log)
    assert len(problems) == 3 and all("NOT the same response" in p for p in problems) and s["same_response"] == 3
    # a record whose stored response is not the full hashed text: the stored hash only
    rewrite(log, 1, lambda r: r.update(response=r["response"][:5]) or True if r["record"] == "rollout" else True)
    problems, _ = so_openq_verify.verify(log, [1])
    assert len(problems) == 3 and all("NOT the same response" in p for p in problems), problems


def test_verify_passes_on_an_old_sync_log(tmp_path):
    problems, s = so_openq_verify.verify(OLD_SYNC_LOG)
    assert problems == [] and s["rollouts"] == 4 and s["same_response"] == 4 and s["staleness"] == {0: 4}
    r, t = so_openq_show.pick(OLD_SYNC_LOG, 2, index=1)
    assert (r["step"], t["step"], rollout_log.gen_step(t), rollout_log.batch_step(r)) == (2, 2, 2, 2)
    # and it fails when broken: one trainer record gone
    d = str(tmp_path / "old")
    shutil.copytree(OLD_SYNC_LOG, d)
    rewrite(d, 2, lambda r: not (r["record"] == "trainer" and r["sample"] == 1))
    problems, _ = so_openq_verify.verify(d)
    assert problems == ["20261203-093556-so_openq_points_smoke:2:2579:1: no trainer record, but other rollouts of its "
                        "group have one"], problems


def test_damaged_member_loses_one_record(log, capsys):
    os.makedirs(log)
    for i in range(3):
        rollout_log.write(1, {"record": "rollout", "id": str(i)})
    path = rollout_log.step_path(log, 1)
    with open(path, "ab") as f:                               # a crash in the middle of a write
        f.write(gzip.compress(json.dumps({"record": "rollout", "id": "cut"}).encode() + b"\n")[:15])
    for i in range(3, 5):                                     # the resumed run appends to the same file
        rollout_log.write(1, {"record": "rollout", "id": str(i)})
    assert [r["id"] for r in rollout_log.read(path)] == ["0", "1", "2", "3", "4"]
    assert "skipped 1 damaged gzip member" in capsys.readouterr().err
    with open(path, "ab") as f:                               # truncated at the end
        f.write(gzip.compress(b'{"id": "last"}\n')[:-4])
    assert len(rollout_log.read(path)) == 5


def test_line_separators_inside_a_record(log):
    """json.dumps(ensure_ascii=False) keeps U+2028 as is: a record is one line by "\\n" only (as gzip.open reads)."""
    os.makedirs(log)
    rollout_log.write(1, {"record": "rollout", "id": "a", "response": "x y\x85z"})
    assert rollout_log.read(rollout_log.step_path(log, 1))[0]["response"] == "x y\x85z"


# ---------------------------------------------------------------- SkyRL's real async loop (container)
try:
    import skyrl  # noqa: F401
    HAVE_SKYRL = True
except ModuleNotFoundError:
    HAVE_SKYRL = False
MODEL_DIR = os.environ.get("CHECK_TEST_MODEL", os.path.join(ROOT, "tildeopen"))
needs_skyrl = pytest.mark.skipif(not (HAVE_SKYRL and os.path.exists(os.path.join(MODEL_DIR, "tokenizer_config.json"))),
                                 reason="needs SkyRL and the tokenizer of " + MODEL_DIR + " (the container)")
ENV = "so_openq_async_probe"
N_SAMPLES = 2


_probe = None


def probe_env():
    """The probe env class, registered as ENV once."""
    global _probe
    if _probe is not None:
        return _probe
    import skyrl_gym
    from skyrl_gym.envs.base_text_env import BaseTextEnv, BaseTextEnvStepOutput

    class ProbeEnv(BaseTextEnv):
        """Stands in for JudgeEnv: writes the env's rollout record (judge part: no calls, a verdict); sample 0 is
        correct (reward 1), the others wrong."""
        seen = []

        def __init__(self, env_config=None, extras=None):
            super().__init__()
            self.extras = extras or {}
            ProbeEnv.seen.append(self.extras)

        def init(self, prompt):
            self.prompt = prompt
            return prompt, {}

        def step(self, action):
            self.ok = self.extras["rollout_meta"]["sample"] == 0
            reward = 1.0 if self.ok else 0.0
            rollout_log.write_rollout(self.extras, self.prompt, action, lambda: {
                "correctness": [], "chunks": [], "reason": "ok" if self.ok else "wrong", "reward_env": reward}, 0.0)
            return BaseTextEnvStepOutput(observations=[], reward=reward, done=True, metadata={})

        def get_metrics(self):
            return {"judge_reason_ok": 1.0 if self.ok else 0.0}

    if ENV not in skyrl_gym.envs.registration.registry:
        skyrl_gym.envs.register(id=ENV, entry_point=ProbeEnv)
    _probe = ProbeEnv
    return _probe


class FakeEngines:
    """The inference client as agent_loop calls it: the response decided by the session id (<index>_<sample>), its
    duration by the dataset index (some groups take longer than a training step: they become stale)."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    async def generate(self, engine_input, model=None):
        sid = engine_input["session_ids"][0]
        index, sample = sid.rsplit("_", 1)
        await asyncio.sleep(random.Random(index).choice([0.01, 0.02, 0.2, 0.35]))
        text = "Answer {}: ".format(sid) + "lorem " * (3 + int(index) % 7 + 4 * int(sample))
        ids = self.tokenizer.encode(text, add_special_tokens=False) + [self.tokenizer.eos_token_id]
        return {"responses": [text], "response_ids": [ids], "stop_reasons": ["stop"],
                "response_logprobs": [[-0.5] * len(ids)]}

    async def finish_session(self, session_id):
        return None


class Dataloader:
    """SkyRL's _AsyncDataloader as the loop uses it: one prompt per call, None when the epoch is done."""

    def __init__(self, n):
        self.prompts = [[{"prompt": [{"role": "user", "content": "Question {}?".format(i)}], "env_class": None,
                          "env_extras": {"reward_spec": {"ground_truth": "x"}}, "uid": str(i)}] for i in range(n)]
        self.consumed = []

    async def get_next_non_consumed_data(self):
        return self.prompts.pop(0) if self.prompts else None

    async def mark_consumed_uids(self, uids):
        self.consumed.extend(uids)

    def num_trained(self):
        return len(self.consumed)

    async def reset_at_epoch_end(self):
        self.consumed = []


def config():
    from skyrl_extensions.judge import entrypoint

    cfg = entrypoint.JudgeConfig()
    cfg.environment.env_class = ENV
    cfg.generator.n_samples_per_prompt = N_SAMPLES
    cfg.generator.batched = False
    cfg.trainer.policy.model.path = MODEL_DIR
    cfg.trainer.epochs, cfg.trainer.eval_interval, cfg.trainer.eval_before_train = 1, -1, False
    cfg.trainer.ckpt_interval = cfg.trainer.hf_save_interval = 0
    cfg.trainer.update_ref_every_epoch = False
    return cfg


def run_async_training(tokenizer, steps, batch=3, workers=6, max_staleness=1, prompts=40):
    """SkyRL's FullyAsyncRayPPOTrainer.train() on a JudgeAsyncTrainer with the real generation workers, staleness
    manager, convert_generation_group_mini_batch_to_training_input and RolloutMetaGenerator (SkyRLGymGenerator).
    Stubbed: _run_training (a short sleep, so generation overlaps training), weight sync, SkyRL's own
    postprocess_generator_output and convert_to_training_input. -> (trainer, [(training step, [(uid,
    global_step_when_scheduled)])], tracker.log calls, [(input_batch, kwargs)] of SkyRLGymGenerator.generate))."""
    from skyrl.train.fully_async_trainer import FullyAsyncRayPPOTrainer, _AsyncStalenessManager
    from skyrl.train.generators.skyrl_gym_generator import SkyRLGymGenerator
    from skyrl.train.trainer import RayPPOTrainer
    from skyrl.train.utils.trainer_utils import ResumeMode

    from skyrl_extensions.judge import entrypoint

    probe_env().seen.clear()
    cfg = config()
    cfg.trainer.max_training_steps = steps
    generator = object.__new__(entrypoint.JudgeExp).get_generator(cfg, tokenizer, FakeEngines(tokenizer))
    assert type(generator) is entrypoint.RolloutMetaGenerator
    consumed = []

    def fake_init(self, *args, **kwargs):
        self.cfg, self.generator, self.tokenizer = kwargs["cfg"], generator, tokenizer
        self.resume_mode = ResumeMode.NONE
        self.mini_batch_size, self.max_staleness_steps = batch, max_staleness
        self.num_parallel_generation_workers, self.sample_full_batch = workers, False
        self._gen_buffer_maxsize = batch * (max_staleness + 1)
        self._staleness_manager = _AsyncStalenessManager(workers, batch, max_staleness)
        self.num_steps_per_epoch = prompts // batch
        self.total_training_steps = steps
        self.all_metrics, self.all_timings = {}, {}
        self.ref_model = self.trajectory_logger = None
        self._ray_gpu_monitor = self._vllm_metrics_scraper = None
        self._phase_gauge, self._loop_gauges, self.tracker = mock.MagicMock(), mock.MagicMock(), mock.MagicMock()
        self.dispatch = mock.MagicMock()
        self.dispatch.save_weights_for_sampler = mock.AsyncMock()
        self.dispatch.get_timing_metrics.return_value = {}
        self.async_train_dataloader = Dataloader(prompts)
        self.init_weight_sync_state = lambda: None

    async def fake_run_training(self, training_input):
        await asyncio.sleep(0.1)
        return "trained step {}".format(self.global_step)

    real_convert = entrypoint.JudgeAsyncTrainer.convert_generation_group_mini_batch_to_training_input

    def spy_convert(self, groups, dropped_groups=None):
        consumed.append((self.global_step, [(g.uid, g.global_step_when_scheduled) for g in groups]))
        return real_convert(self, groups, dropped_groups)

    real_generate = SkyRLGymGenerator.generate
    with mock.patch.object(FullyAsyncRayPPOTrainer, "__init__", fake_init):
        trainer = entrypoint.JudgeAsyncTrainer(cfg=cfg)
    with mock.patch.object(FullyAsyncRayPPOTrainer, "_run_training", fake_run_training), \
            mock.patch.object(entrypoint.JudgeAsyncTrainer, "convert_generation_group_mini_batch_to_training_input",
                              spy_convert), \
            mock.patch.object(RayPPOTrainer, "postprocess_generator_output", lambda self, out, uids, **kw: (out, uids)), \
            mock.patch.object(RayPPOTrainer, "convert_to_training_input", lambda self, out, uids: "training input"), \
            mock.patch.object(SkyRLGymGenerator, "generate", autospec=True, side_effect=real_generate) as gen:
        asyncio.run(trainer.train())
    return trainer, consumed, trainer.tracker.log.call_args_list, [(c.args[1], c.kwargs) for c in gen.call_args_list]


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_DIR)


@needs_skyrl
def test_real_async_loop_stale_groups_join_and_verify(log, tokenizer, monkeypatch):
    setup_run(fully_async=True)
    trainer, consumed, logged, generate_calls = run_async_training(tokenizer, steps=5)
    assert [s for s, _ in consumed] == [1, 2, 3, 4, 5]
    assert generate_calls and all(kw.get("disable_tqdm") is True for _, kw in generate_calls)   # the workers' call
    # the batch step of each group: what SkyRL put in the batch metadata of its generate call
    batch_step = {inp["trajectory_ids"][0].instance_id: inp["batch_metadata"].global_step for inp, _ in generate_calls}
    assert len(batch_step) == len(generate_calls)
    staleness_logged = {c.kwargs["step"]: c.args[0] for c in logged if "async/staleness_max" in c.args[0]}
    scheduled = {(uid, step): gen for step, groups in consumed for uid, gen in groups}
    assert max(step - gen for (_, step), gen in scheduled.items()) >= 1, "no stale group: the test proves nothing"

    trainers = [r for s in rollout_log.steps(log) for r in rollout_log.load(log, s) if r["record"] == "trainer"]
    rollouts = {r["id"]: r for s in rollout_log.steps(log) for r in rollout_log.load(log, s) if r["record"] == "rollout"}
    assert len(trainers) == 5 * 3 * N_SAMPLES
    by_step = {}
    for t in trainers:
        assert (t["index"], t["step"]) in scheduled, t                 # trained at the step SkyRL trained its group
        assert t["gen_step"] == scheduled[(t["index"], t["step"])]     # SkyRL's global_step_when_scheduled
        r = rollouts[t["id"]]                                          # joined by id
        assert (r["index"], r["sample"]) == (t["index"], t["sample"]) and t["response_sha256"] == r["response_sha256"]
        assert t["batch_step"] == r["batch_step"] <= t["gen_step"] <= t["step"]
        assert t in rollout_log.load(log, t["step"]) and r in rollout_log.load(log, r["batch_step"])
        by_step.setdefault(t["step"], []).append(t["step"] - t["gen_step"])
    for step, st in by_step.items():                                   # step - gen_step is SkyRL's staleness
        assert staleness_logged[step]["async/staleness_max"] == max(st)
        assert staleness_logged[step]["async/staleness_min"] == min(st)
        assert staleness_logged[step]["async/staleness_mean"] == pytest.approx(sum(st) / len(st))
    # every env got its own group's batch step (concurrent generate calls)
    seen = [e["rollout_meta"] for e in probe_env().seen]
    assert len({(m["index"], m["sample"]) for m in seen}) == len(seen) >= len(trainers)
    assert all(m["step"] == batch_step[m["index"]] and m["phase"] == "train" for m in seen)
    assert all(t["batch_step"] == batch_step[t["index"]] for t in trainers)

    problems, s = so_openq_verify.verify(log)
    assert problems == [], problems
    untrained = {r["index"] for r in rollouts.values()} - {t["index"] for t in trainers}
    assert s.get("never_trained_groups", 0) == len(untrained)
    assert s["same_response"] == len(trainers) and set(s["staleness"]) - {0}


@needs_skyrl
def test_sync_step_with_the_new_code_verifies(log, tokenizer):
    """RayPPOTrainer's order: generate at step 3 (RolloutMetaGenerator), then JudgeTrainer's hook at step 3."""
    from skyrl.train.generators.utils import prepare_generator_input

    from skyrl_extensions.judge import entrypoint

    probe_env()
    setup_run(fully_async=False)
    cfg = config()
    generator = object.__new__(entrypoint.JudgeExp).get_generator(cfg, tokenizer, FakeEngines(tokenizer))
    prompts = Dataloader(3).prompts
    generator_input, uids = prepare_generator_input([p[0] for p in prompts], N_SAMPLES, None, ENV, "train", 3)
    out = asyncio.run(generator.generate(generator_input))
    trainer = object.__new__(entrypoint.JudgeTrainer)
    trainer.cfg, trainer.all_metrics, trainer.global_step, trainer.tokenizer = cfg, {}, 3, tokenizer
    with mock.patch("skyrl.train.trainer.RayPPOTrainer.postprocess_generator_output", lambda self, o, u, **kw: (o, u)):
        trainer.postprocess_generator_output(out, uids)
    recs = rollout_log.load(log, 3)
    trainers = [r for r in recs if r["record"] == "trainer"]
    assert len(trainers) == 3 * N_SAMPLES and len(recs) == 2 * len(trainers)
    assert all((t["step"], t["gen_step"], t["batch_step"]) == (3, 3, 3) for t in trainers)
    assert all(t["id"] == "{}:3:{}:{}".format(RUN, t["index"], t["sample"]) for t in trainers)   # the id as before
    problems, s = so_openq_verify.verify(log)
    assert problems == [] and s["same_response"] == len(trainers) and s["staleness"] == {0: len(trainers)}
