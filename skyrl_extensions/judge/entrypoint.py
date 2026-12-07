"""
Entrypoint: on-policy single-step RL where the reward comes from a judge model (env "judge", env.py).

Everything about training is SkyRL's main_base: the generator samples from the policy's vLLM engines, GRPO
as configured. Like SkyRL's examples/train/llm_as_a_judge/main_llm_judge.py, this file only registers the env.
Before any model is loaded it waits for the judge servers and checks them, so a judge that does not come up
costs minutes, not a loaded policy.

Rows of the dataset choose their env themselves (env_class column): "judge" rows are judged, rows of another
env (e.g. the gsm8k validation set, env_class "gsm8k") keep their rule-based reward.

Optional DAPO soft overlong punishment (trainer.algorithm.overlong_buffer_len > 0; off by default), the same
rule as SkyRL's examples/train/algorithms/dapo/main_dapo.py: with L = generator.sampling_params.
max_generate_length and B = overlong_buffer_len, a response of n > L - B tokens loses
(n - (L - B)) / B * overlong_buffer_penalty_factor of its reward, up to the whole factor at n = L. Not
main_dapo itself: it would drop the judge env, the judge server check and SpillPolicyWorker.

so_openq length penalty (judge.reward.length_penalty; judges.py SoOpenQ): applied here, not in the env, because env.step
gets only the response text while generator_output["response_ids"] holds the generated tokens. Only rollouts whose
env verdict is "ok" (generator_output["env_metrics"]: judge_reason_ok = 1) lose max * ramp. Before the DAPO term.
The code of both terms is postprocess.JudgePostprocessMixin (no torch / SkyRL imports: tested in checks/tests).

Rollout log (judge.save_rollouts; rollout_log.py): every rollout and judge call on disk. The generator is then
RolloutMetaGenerator, SkyRLGymGenerator with postprocess.RolloutMetaMixin (step and sample index for each env), built
with the arguments of SkyRL's own get_generator; the driver writes the run's files first. Not a __class__ swap of
SkyRL's generator: CPython refuses it ("object layout differs", because GeneratorInterface derives from abc.ABC,
whose __slots__ = () puts the two classes on different base chains). checks/tests/so_openq_reward/test_skyrl_classes.py
builds both classes against the real SkyRL and runs one generate + postprocess_generator_output.

Fully-async training (trainer.fully_async.enabled; configs/single_step/so_openq_points_async.yaml): get_trainer
returns JudgeAsyncTrainer, the same postprocessing and SpillPolicyWorker on SkyRL's FullyAsyncRayPPOTrainer
(generation workers and trainer run concurrently). Its one change to SkyRL's loop: the end-of-run save is the sync
trainer's (see JudgeAsyncTrainer). Off (the default): JudgeTrainer, SkyRL's RayPPOTrainer, as before.

Run (inside the container, under ray; ./submit.sh does this):
    python -m skyrl_extensions.judge.entrypoint <skyrl overrides>
"""
import os
import sys
from dataclasses import dataclass

import ray

from skyrl.backends.skyrl_train.inference_servers.utils import resolve_policy_model_name
from skyrl.train.config import AlgorithmConfig, make_config
from skyrl.train.entrypoints.main_base import BasePPOExp
from skyrl.train.fully_async_trainer import FullyAsyncRayPPOTrainer
from skyrl.train.generators.skyrl_gym_generator import SkyRLGymGenerator
from skyrl.train.trainer import RayPPOTrainer
from skyrl.train.utils import validate_cfg
from skyrl.train.utils.utils import initialize_ray

from skyrl_extensions.judge import rollout_log
from skyrl_extensions.judge.postprocess import JudgePostprocessMixin, RolloutMetaMixin, set_gen_steps


@dataclass
class JudgeAlgorithmConfig(AlgorithmConfig):
    overlong_buffer_len: int = 0              # 0 = no overlong punishment (DAPO example: 512)
    overlong_buffer_penalty_factor: float = 1.0


JudgeConfig = make_config(algorithm_cls=JudgeAlgorithmConfig)


class RolloutMetaGenerator(RolloutMetaMixin, SkyRLGymGenerator):
    # generate and _setup_env_extras: postprocess.RolloutMetaMixin, then SkyRLGymGenerator's
    pass


class SpillPolicyWorkerMixin:
    def build_models(self, PolicyWorker, CriticWorker, RefWorker):
        # With a reference on the policy GPUs (use_kl_loss, layout.ref_nodes 0) the workers offload to host RAM,
        # and SkyRL then binds each worker's memory strictly to one NUMA node: rank 0 cannot gather the model
        # for the HF export (host OOM, notes/BUGS.md). SpillPolicyWorker lets the memory spill over; its export
        # also copies the start model's tokenizer files. Same worker as the pregenerated runs.
        if self.cfg.trainer.strategy == "fsdp":
            from skyrl_extensions.pregenerated.entrypoint import SpillPolicyWorker
            PolicyWorker = SpillPolicyWorker
        return super().build_models(PolicyWorker, CriticWorker, RefWorker)


class JudgeTrainer(JudgePostprocessMixin, SpillPolicyWorkerMixin, RayPPOTrainer):
    # postprocess_generator_output: postprocess.JudgePostprocessMixin (so_openq length term, DAPO overlong term,
    # rollout log trainer records), then RayPPOTrainer's. build_models: SpillPolicyWorkerMixin.
    pass


class JudgeAsyncTrainer(JudgePostprocessMixin, SpillPolicyWorkerMixin, FullyAsyncRayPPOTrainer):
    """
    JudgeTrainer on SkyRL's fully-async trainer (trainer.fully_async.enabled), plus the sync trainer's end-of-run save.

    SkyRL's async loop ends every step with global_step += 1 (fully_async_trainer.py:648), and after the loop it
    saves the checkpoint and the HF export again unconditionally (:718-726), so they land in global_step_<last+1>:
    a duplicate of the last step's weights (~120 GB export). The sync trainer instead steps back to the last
    trained step and saves only what that step has not saved yet (trainer.py:575-590). Here: a save while
    global_step is not the step just trained (_run_training records it) is that end-of-run save; it is written
    under the last trained step, or skipped if that step already has it. Checkpoint and export are tracked
    separately. The checkpoint goes through FullyAsyncRayPPOTrainer.save_checkpoints, so fully_async_state.pt is in
    it. Saves during the loop (ckpt_interval, hf_save_interval, epoch end) run at the trained step and are unchanged.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._trained_step = None     # global_step of the last _run_training
        self._saved_step = {}         # "checkpoint" / "hf export" -> the last global_step it was saved under

    async def _run_training(self, training_input):
        status = await super()._run_training(training_input)
        self._trained_step = self.global_step
        return status

    def save_checkpoints(self):
        folder = self._save_at_trained_step("checkpoint", super().save_checkpoints)
        # SkyRL returns the checkpoint folder; when skipped, it is the one that already has the checkpoint
        return folder or os.path.join(self.cfg.trainer.ckpt_path, "global_step_{}".format(self._trained_step))

    def save_models(self):
        self._save_at_trained_step("hf export", super().save_models)

    def _save_at_trained_step(self, what, save):
        step = self._trained_step
        if step is None or step == self.global_step:
            # during the loop: SkyRL's save of the step just trained (or nothing trained yet: SkyRL's own choice)
            result = save()
            self._saved_step[what] = self.global_step
            return result
        if self._saved_step.get(what) == step:
            print("JudgeAsyncTrainer: end-of-run {} skipped: global_step_{} already has it".format(what, step), flush=True)
            return None
        # the end-of-run save: under the last trained step. The generation workers are stopped by now (SkyRL
        # cancels them before leaving the loop), so nothing else reads global_step while it is stepped back.
        print("JudgeAsyncTrainer: end-of-run {} under global_step_{} (not {})".format(what, step, self.global_step), flush=True)
        current, self.global_step = self.global_step, step
        try:
            result = save()
        finally:
            self.global_step = current
        self._saved_step[what] = step
        return result

    def convert_generation_group_mini_batch_to_training_input(self, groups, dropped_groups=None):
        # rollout log: each rollout's gen_step (its group's global_step_when_scheduled) for the trainer records that
        # postprocess_generator_output writes in here (postprocess.set_gen_steps)
        set_gen_steps(groups, dropped_groups)
        return super().convert_generation_group_mini_batch_to_training_input(groups, dropped_groups)


class JudgeExp(BasePPOExp):
    def get_generator(self, cfg, tokenizer, inference_engine_client):
        # With the rollout log on: each env learns its rollout's step and sample index (postprocess.RolloutMetaMixin).
        # The arguments are those of SkyRL's BasePPOExp.get_generator (the test compares them).
        if not rollout_log.enabled():
            return super().get_generator(cfg, tokenizer, inference_engine_client)
        return RolloutMetaGenerator(
            generator_cfg=cfg.generator,
            skyrl_gym_cfg=cfg.environment.skyrl_gym,
            inference_engine_client=inference_engine_client,
            tokenizer=tokenizer,
            policy_model_name=resolve_policy_model_name(cfg),
        )

    def get_trainer(self, cfg, tracker, tokenizer, train_dataset, eval_dataset, inference_engine_client, generator, colocate_pg):
        # As SkyRL's examples/train/fully_async/main_fully_async.py, but picked by the config: one entrypoint.
        trainer_cls = JudgeAsyncTrainer if cfg.trainer.fully_async.enabled else JudgeTrainer
        return trainer_cls(
            cfg=cfg, tracker=tracker, tokenizer=tokenizer, train_dataset=train_dataset,
            eval_dataset=eval_dataset, inference_engine_client=inference_engine_client,
            generator=generator, colocate_pg=colocate_pg,
        )


@ray.remote(num_cpus=1)
def skyrl_entrypoint(cfg):
    # In the task, not in main(): the generator (and with it every env) lives in this process.
    from skyrl_gym.envs import register

    from skyrl_extensions.judge import env

    client = env.connect(wait_s=int(os.environ.get("JUDGE_STARTUP_TIMEOUT_S", "1800")))
    if rollout_log.enabled():
        from skyrl_extensions.judge.judges import SoOpenQ
        rollout_log.setup({**SoOpenQ.settings_meta(),
                           "judge": {"name": os.environ.get("JUDGE_NAME"), "model": client.model, "urls": client.urls,
                                     "temperature": client.temperature, "max_tokens": client.max_tokens,
                                     "extra_body": client.extra_body},
                           "max_generate_length": cfg.generator.sampling_params.max_generate_length,
                           "n_samples_per_prompt": cfg.generator.n_samples_per_prompt,
                           "train_batch_size": cfg.trainer.train_batch_size,
                           "fully_async": bool(cfg.trainer.fully_async.enabled)})
    register(id="judge", entry_point="skyrl_extensions.judge.env:JudgeEnv")
    JudgeExp(cfg).run()


def main() -> None:
    cfg = JudgeConfig.from_cli_overrides(sys.argv[1:])
    validate_cfg(cfg)
    if cfg.generator.batched:
        raise ValueError("generator.batched=true runs the judge requests one at a time: set it to false")
    if cfg.trainer.algorithm.overlong_buffer_len > cfg.generator.sampling_params.max_generate_length:
        raise ValueError("trainer.algorithm.overlong_buffer_len is longer than max_generate_length")
    if rollout_log.enabled() and cfg.generator.vision_language_generator:
        raise ValueError("the rollout log (judge.save_rollouts) needs the text generator, not vision_language_generator")
    initialize_ray(cfg)
    ray.get(skyrl_entrypoint.remote(cfg))


if __name__ == "__main__":
    main()
