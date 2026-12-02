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

Rollout log (judge.save_rollouts; rollout_log.py): every rollout and judge call on disk. The generator then gets
postprocess.RolloutMetaMixin (step and sample index for each env); the driver writes the run's files first.

Run (inside the container, under ray; ./submit.sh does this):
    python -m skyrl_extensions.judge.entrypoint <skyrl overrides>
"""
import os
import sys
from dataclasses import dataclass

import ray

from skyrl.train.config import AlgorithmConfig, make_config
from skyrl.train.entrypoints.main_base import BasePPOExp
from skyrl.train.trainer import RayPPOTrainer
from skyrl.train.utils import validate_cfg
from skyrl.train.utils.utils import initialize_ray

from skyrl_extensions.judge import rollout_log
from skyrl_extensions.judge.postprocess import JudgePostprocessMixin, RolloutMetaMixin


@dataclass
class JudgeAlgorithmConfig(AlgorithmConfig):
    overlong_buffer_len: int = 0              # 0 = no overlong punishment (DAPO example: 512)
    overlong_buffer_penalty_factor: float = 1.0


JudgeConfig = make_config(algorithm_cls=JudgeAlgorithmConfig)


class JudgeTrainer(JudgePostprocessMixin, RayPPOTrainer):
    # postprocess_generator_output: postprocess.JudgePostprocessMixin (so_openq length term, DAPO overlong term,
    # rollout log trainer records), then RayPPOTrainer's.

    def build_models(self, PolicyWorker, CriticWorker, RefWorker):
        # With a reference on the policy GPUs (use_kl_loss, layout.ref_nodes 0) the workers offload to host RAM,
        # and SkyRL then binds each worker's memory strictly to one NUMA node: rank 0 cannot gather the model
        # for the HF export (host OOM, notes/BUGS.md). SpillPolicyWorker lets the memory spill over; its export
        # also copies the start model's tokenizer files. Same worker as the pregenerated runs.
        if self.cfg.trainer.strategy == "fsdp":
            from skyrl_extensions.pregenerated.entrypoint import SpillPolicyWorker
            PolicyWorker = SpillPolicyWorker
        return super().build_models(PolicyWorker, CriticWorker, RefWorker)


class JudgeExp(BasePPOExp):
    def get_generator(self, cfg, tokenizer, inference_engine_client):
        # With the rollout log on: each env learns its rollout's step and sample index (postprocess.RolloutMetaMixin)
        generator = super().get_generator(cfg, tokenizer, inference_engine_client)
        if rollout_log.enabled():
            generator.__class__ = type("RolloutMeta" + type(generator).__name__, (RolloutMetaMixin, type(generator)), {})
        return generator

    def get_trainer(self, cfg, tracker, tokenizer, train_dataset, eval_dataset, inference_engine_client, generator, colocate_pg):
        return JudgeTrainer(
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
                           "train_batch_size": cfg.trainer.train_batch_size})
    register(id="judge", entry_point="skyrl_extensions.judge.env:JudgeEnv")
    JudgeExp(cfg).run()


def main() -> None:
    cfg = JudgeConfig.from_cli_overrides(sys.argv[1:])
    validate_cfg(cfg)
    if cfg.generator.batched:
        raise ValueError("generator.batched=true runs the judge requests one at a time: set it to false")
    if cfg.trainer.algorithm.overlong_buffer_len > cfg.generator.sampling_params.max_generate_length:
        raise ValueError("trainer.algorithm.overlong_buffer_len is longer than max_generate_length")
    initialize_ray(cfg)
    ray.get(skyrl_entrypoint.remote(cfg))


if __name__ == "__main__":
    main()
