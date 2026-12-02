"""
The trainer and generator hooks of the judge entrypoint, as mixins without torch or SkyRL imports, so the arithmetic and
what reaches SkyRL can be tested anywhere (checks/tests/so_openq_reward/test_length_hook.py). entrypoint.py combines
them with RayPPOTrainer and SkyRLGymGenerator.

JudgePostprocessMixin.postprocess_generator_output, before SkyRL's own (which turns rewards into the per-token rewards
the GRPO advantage is computed from):
    1. so_openq length term (judges.SoOpenQ.length_terms) with the real token count, len(response_ids): the env gets
       only the text. Only rollouts whose env verdict is ok (env_metrics judge_reason_ok = 1).
    2. DAPO soft overlong punishment (trainer.algorithm.overlong_buffer_len > 0, default 0 = off; see entrypoint.py):
       every rollout, of any judge and whether correct or not, within overlong_buffer_len tokens of the cap loses up
       to overlong_buffer_penalty_factor; it can take a reward below 0. Logged as overlong_penalty. The so_openq length
       term (length_penalty) is the other one: correct answers only, from start to end, at most max.
    3. the rollout log's trainer records (rollout_log.py), one per so_openq rollout.
RolloutMetaMixin: gives every env its rollout's step, sample index and dataset index (extras["rollout_meta"]), so the
env's log record and the trainer's carry the same id.
"""
from skyrl_extensions.judge import rollout_log


def overlong_penalty(response_length, max_length, buffer_len, factor):
    """DAPO soft overlong punishment: 0 up to max_length - buffer_len, then linear up to factor."""
    exceed = response_length - (max_length - buffer_len)
    if exceed <= 0:
        return 0.0
    return min(exceed, buffer_len) / buffer_len * factor


def decoded(tokenizer, ids):
    """The response text from its token ids, as SkyRL made the text the env got: decode(ids, skip_special_tokens=True)
    (skyrl InferenceEngineOutput: "tokenizer.decode(response_token_ids, skip_special_tokens=True) == responses").
    None without a tokenizer or when decoding fails (a warning; the log never stops training)."""
    if tokenizer is None:
        return None
    try:
        return tokenizer.decode(ids, skip_special_tokens=True)
    except Exception as e:  # noqa: BLE001
        rollout_log._warn("decode of response_ids", e)
        return None


def trajectory_keys(generator_output, uids):
    """(dataset index, sample index) per rollout: the generator's trajectory ids, else uids in order."""
    tids = generator_output.get("trajectory_ids")
    if tids:
        return [(t.instance_id, t.repetition_id) for t in tids]
    seen = {}
    out = []
    for u in uids:
        out.append((u, seen.get(u, 0)))
        seen[u] = seen.get(u, 0) + 1
    return out


class JudgePostprocessMixin:
    def postprocess_generator_output(self, generator_output, uids, *args, **kwargs):
        from skyrl_extensions.judge.judges import SoOpenQ

        algo = self.cfg.trainer.algorithm
        rewards_in = list(generator_output["rewards"])
        env_metrics = generator_output.get("env_metrics") or []
        dapo = algo.overlong_buffer_len > 0
        if not rewards_in or not (env_metrics or dapo):
            return super().postprocess_generator_output(generator_output, uids, *args, **kwargs)
        assert not isinstance(rewards_in[0], list), "the length and overlong terms need one reward per rollout"

        n_tokens = [len(ids) for ids in generator_output["response_ids"]]
        terms = SoOpenQ.length_terms(rewards_in, n_tokens, env_metrics) if env_metrics else [None] * len(rewards_in)
        rewards = [t["reward"] if t else r for t, r in zip(terms, rewards_in)]
        metrics = SoOpenQ.length_metrics(terms)
        max_length = self.cfg.generator.sampling_params.max_generate_length   # single-step: the response cap
        overlong = [overlong_penalty(n, max_length, algo.overlong_buffer_len, algo.overlong_buffer_penalty_factor)
                    if dapo else 0.0 for n in n_tokens]
        rewards = [r - o for r, o in zip(rewards, overlong)]
        generator_output["rewards"] = rewards
        self.all_metrics.update(metrics)

        if rollout_log.enabled():
            step = self.global_step
            stops = generator_output.get("stop_reasons") or [None] * len(rewards)
            for i, ((index, sample), t) in enumerate(zip(trajectory_keys(generator_output, uids), terms)):
                if t is None:
                    continue   # not a so_openq rollout
                text = decoded(getattr(self, "tokenizer", None), generator_output["response_ids"][i])
                rollout_log.write(step, {
                    "record": "trainer", "id": rollout_log.rollout_id(step, index, sample), "run_id": rollout_log.run_id(),
                    "step": step, "index": index, "sample": sample,
                    "tokens": n_tokens[i], "stop_reason": stops[i], "at_cap": stops[i] == "length",
                    "max_generate_length": max_length,
                    "reward_in": rewards_in[i], "ok": t["ok"], "ramp": t["ramp"], "length_penalty": t["penalty"],
                    "overlong_penalty": overlong[i], "reward_final": rewards[i],
                    "response_sha256": None if text is None else rollout_log.text_sha256(text),
                    "response_chars": None if text is None else len(text)})
            self.all_metrics["environment/rollout_log_write_failures"] = rollout_log.failures()
        return super().postprocess_generator_output(generator_output, uids, *args, **kwargs)


class RolloutMetaMixin:
    """Generator mixin: extras["rollout_meta"] = {step, phase, index, sample} for every env (a copy of the extras:
    SkyRL shares one extras dict between a prompt's samples)."""

    async def generate(self, input_batch, *args, **kwargs):
        self._rollout_batch_meta = input_batch.get("batch_metadata")
        return await super().generate(input_batch, *args, **kwargs)

    def _setup_env_extras(self, env_class, env_extras, sampling_params, trajectory_id):
        env_extras = super()._setup_env_extras(env_class, env_extras, sampling_params, trajectory_id)
        bm = getattr(self, "_rollout_batch_meta", None)
        phase = getattr(bm, "training_phase", None)
        return {**env_extras, "rollout_meta": {
            "step": getattr(bm, "global_step", None),
            "phase": getattr(phase, "value", phase),
            "index": getattr(trajectory_id, "instance_id", None),
            "sample": getattr(trajectory_id, "repetition_id", None)}}
