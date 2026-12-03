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
    3. judge.reward.failed_call neutral: a rollout whose judge call failed (env_metrics judge_reason_failed_call = 1)
       gets the mean reward of the other rollouts of its group (uid), after 1 and 2, so its advantage is 0; all of the
       group failed: all 0 (judges.SoOpenQ.failed_neutral). Metrics so_openq_failed_neutral (rollouts replaced),
       so_openq_failed_groups_all (groups where every rollout failed).
    4. the rollout log's trainer records (rollout_log.py), one per so_openq rollout: reward_in (the env's),
       reward_before_neutral and reward_final.
RolloutMetaMixin: gives every env its rollout's step, sample index and dataset index (extras["rollout_meta"]), so the
env's log record and the trainer's carry the same id.

What SkyRLGymGenerator hands the trainer (checked against /opt/SkyRL, test_skyrl_classes.py runs it): "rewards" is one
per-token list per rollout (0 everywhere but the token where the env's reward sits) unless a custom chat template is set
(then one float); single-step, so one non-zero entry at most. "trajectory_ids" is None except in step-wise training, so
the (dataset index, sample) of a rollout comes from uids in order (trajectory_keys), which matches the env's
TrajectoryID: prepare_generator_input emits n_samples_per_prompt rows per uid with repetition_id 0..n-1.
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


def scalar_reward(reward):
    """(reward, where) of one rollout's reward as SkyRL gives it: a float -> (it, None); a per-token list -> its one
    non-zero value and that index (the last token when all are 0, where SkyRL puts a float reward). More than one
    non-zero entry (several turns) has no single reward to correct: AssertionError."""
    if not isinstance(reward, list):
        return float(reward), None
    nonzero = [i for i, r in enumerate(reward) if r != 0]
    assert len(nonzero) <= 1, "the length and overlong terms need one reward per rollout, got {} non-zero per-token " \
        "rewards (multi-turn?)".format(len(nonzero))
    where = nonzero[0] if nonzero else len(reward) - 1
    return (float(reward[where]) if reward else 0.0), where


def with_reward(original, where, reward):
    """The rollout's reward in SkyRL's form again: a float, or the per-token list with reward at the same token."""
    if where is None:
        return reward
    if where < 0:
        return original        # empty response: no token to put it on (SkyRL itself would fail on it)
    out = [0.0] * len(original)
    out[where] = reward
    return out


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
        skyrl_rewards = list(generator_output["rewards"])
        env_metrics = generator_output.get("env_metrics") or []
        dapo = algo.overlong_buffer_len > 0
        if not skyrl_rewards or not (env_metrics or dapo):
            return super().postprocess_generator_output(generator_output, uids, *args, **kwargs)
        rewards_in, where = zip(*(scalar_reward(r) for r in skyrl_rewards))
        rewards_in = list(rewards_in)

        n_tokens = [len(ids) for ids in generator_output["response_ids"]]
        terms = SoOpenQ.length_terms(rewards_in, n_tokens, env_metrics) if env_metrics else [None] * len(rewards_in)
        rewards = [t["reward"] if t else r for t, r in zip(terms, rewards_in)]
        metrics = SoOpenQ.length_metrics(terms)
        max_length = self.cfg.generator.sampling_params.max_generate_length   # single-step: the response cap
        overlong = [overlong_penalty(n, max_length, algo.overlong_buffer_len, algo.overlong_buffer_penalty_factor)
                    if dapo else 0.0 for n in n_tokens]
        rewards = [r - o for r, o in zip(rewards, overlong)]
        neutral = [None] * len(rewards)
        if env_metrics and SoOpenQ.config()[0].failed_call == "neutral":
            tids = generator_output.get("trajectory_ids")   # GRPO groups by uid; step-wise training: trajectory ids
            groups = list(uids) if len(uids or []) == len(rewards) else [t.instance_id for t in tids] if tids else None
            assert groups is not None, "failed_call neutral: no uid / trajectory id for each rollout, no GRPO groups"
            rewards, neutral, m = SoOpenQ.failed_neutral(rewards, groups, env_metrics)
            metrics.update(m)
        generator_output["rewards"] = [with_reward(orig, w, r) for orig, w, r in zip(skyrl_rewards, where, rewards)]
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
                    "overlong_penalty": overlong[i],
                    # failed_call neutral: the reward after the length / DAPO terms, replaced by reward_final
                    "failed_call_neutral": neutral[i] is not None,
                    "reward_before_neutral": None if neutral[i] is None else neutral[i]["reward_before"],
                    "reward_final": rewards[i],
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
