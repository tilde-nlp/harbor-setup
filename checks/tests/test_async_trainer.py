"""The judge entrypoint's trainer choice and JudgeAsyncTrainer (skyrl_extensions/judge/entrypoint.py) against the real
SkyRL (/opt/SkyRL, so only in the container). No GPU, no Ray, no model: the end-of-run tests run SkyRL's real
FullyAsyncRayPPOTrainer.train() loop with generation, training and the model writes replaced by stubs. What it shows:
    - get_trainer returns JudgeTrainer for the on-policy config (no trainer.fully_async) and JudgeAsyncTrainer
      when trainer.fully_async.enabled;
    - the end-of-run save lands under the last trained step, skips what that step already saved (checkpoint and
      HF export each on its own), writes fully_async_state.pt into the final checkpoint and no global_step_<last+1>
      (SkyRL alone writes one: fully_async_trainer.py:718-726);
    - JudgeAsyncTrainer.build_models uses SpillPolicyWorker, as JudgeTrainer does.

    ./check.sh selftest -k test_async_trainer
"""
import asyncio
import os
from types import SimpleNamespace
from unittest import mock

import pytest
import yaml

try:
    import skyrl  # noqa: F401
except ModuleNotFoundError:   # outside the container; a SkyRL that fails to import is an error, not a skip
    pytest.skip("needs SkyRL: run it in the container (./check.sh selftest)", allow_module_level=True)

import torch
from skyrl.train.fully_async_trainer import FullyAsyncRayPPOTrainer
from skyrl.train.trainer import RayPPOTrainer
from skyrl.train.utils.trainer_utils import ResumeMode

from skyrl_extensions.judge import entrypoint
from skyrl_extensions.judge.postprocess import JudgePostprocessMixin

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ON_POLICY = os.path.join(ROOT, "configs", "single_step", "so_openq_points.yaml")


# ---------------------------------------------------------------- trainer choice
def fully_async_overrides(path):
    """The trainer.fully_async.* leaves of a run config's skyrl section, as SkyRL CLI overrides (the rest of the
    section needs the launcher's ${...} values; only these decide the trainer)."""
    with open(path) as f:
        section = (yaml.safe_load(f)["skyrl"].get("trainer") or {}).get("fully_async") or {}
    return ["trainer.fully_async.{}={}".format(k, str(v).lower() if isinstance(v, bool) else v)
            for k, v in section.items()]


def chosen_trainer(overrides):
    cfg = entrypoint.JudgeConfig.from_cli_overrides(overrides)
    with mock.patch.object(entrypoint, "JudgeTrainer") as sync, \
            mock.patch.object(entrypoint, "JudgeAsyncTrainer") as fully_async:
        trainer = entrypoint.JudgeExp.get_trainer(None, cfg, "tracker", "tok", "train", None, "client", "gen", "pg")
    built = [name for name, cls in (("JudgeTrainer", sync), ("JudgeAsyncTrainer", fully_async)) if cls.called]
    assert len(built) == 1, built
    cls = sync if built[0] == "JudgeTrainer" else fully_async
    assert trainer is cls.return_value
    assert cls.call_args.kwargs == dict(cfg=cfg, tracker="tracker", tokenizer="tok", train_dataset="train",
                                        eval_dataset=None, inference_engine_client="client", generator="gen",
                                        colocate_pg="pg")
    return built[0]


def test_on_policy_config_gets_the_sync_trainer():
    overrides = fully_async_overrides(ON_POLICY)
    assert overrides == []        # so_openq_points.yaml has no fully_async section: SkyRL's default (off)
    assert chosen_trainer(overrides) == "JudgeTrainer"
    assert chosen_trainer(["trainer.fully_async.enabled=false"]) == "JudgeTrainer"


def test_fully_async_enabled_gets_the_async_trainer():
    assert chosen_trainer(["trainer.fully_async.enabled=true"]) == "JudgeAsyncTrainer"


def test_trainer_classes():
    assert issubclass(entrypoint.JudgeAsyncTrainer, FullyAsyncRayPPOTrainer)
    assert issubclass(entrypoint.JudgeAsyncTrainer, JudgePostprocessMixin)
    assert issubclass(entrypoint.JudgeTrainer, JudgePostprocessMixin)
    assert issubclass(entrypoint.JudgeTrainer, RayPPOTrainer)
    assert not issubclass(entrypoint.JudgeTrainer, FullyAsyncRayPPOTrainer)
    # our postprocessing comes before SkyRL's in both
    for cls in (entrypoint.JudgeTrainer, entrypoint.JudgeAsyncTrainer):
        mro = cls.__mro__
        assert mro.index(JudgePostprocessMixin) < mro.index(RayPPOTrainer)


# ---------------------------------------------------------------- build_models
@pytest.mark.parametrize("cls_name", ["JudgeTrainer", "JudgeAsyncTrainer"])
def test_build_models_uses_spill_policy_worker(cls_name):
    from skyrl_extensions.pregenerated.entrypoint import SpillPolicyWorker

    cls = getattr(entrypoint, cls_name)
    trainer = cls.__new__(cls)    # no __init__: build_models only reads cfg.trainer.strategy
    trainer.cfg = SimpleNamespace(trainer=SimpleNamespace(strategy="fsdp"))
    with mock.patch.object(RayPPOTrainer, "build_models", autospec=True, return_value="built") as base:
        assert trainer.build_models("PolicyWorker", "CriticWorker", "RefWorker") == "built"
    base.assert_called_once_with(trainer, SpillPolicyWorker, "CriticWorker", "RefWorker")


# ---------------------------------------------------------------- end-of-run save
class Dataloader:
    """The async dataloader as train() and FullyAsyncRayPPOTrainer.save_checkpoints use it."""

    def __init__(self):
        self.consumed = []

    def num_trained(self):
        return len(self.consumed)

    async def mark_consumed_uids(self, uids):
        self.consumed.extend(uids)

    def get_consumed_uids_list(self):
        return list(self.consumed)

    def get_filtered_uids_list(self):
        return []

    async def reset_at_epoch_end(self):
        self.consumed = []


def run_training(tmp_path, steps_per_epoch, max_training_steps, ckpt_interval, hf_save_interval):
    """
    SkyRL's real FullyAsyncRayPPOTrainer.train() on a JudgeAsyncTrainer, 1 group per step, 1 epoch. Stubbed:
    generation (one worker putting groups), _run_training, weight sync, and the two disk writers under the save
    methods (RayPPOTrainer.save_checkpoints / save_models: they create global_step_N and record N).
    FullyAsyncRayPPOTrainer.save_checkpoints is real: it writes fully_async_state.pt.
    Returns (trainer, [("checkpoint" | "hf export", step) in order]).
    """
    ckpt_path, export_path = str(tmp_path / "ckpts"), str(tmp_path / "exports")
    cfg = SimpleNamespace(trainer=SimpleNamespace(
        epochs=1, max_training_steps=max_training_steps, ckpt_interval=ckpt_interval,
        hf_save_interval=hf_save_interval, eval_interval=-1, eval_before_train=False, update_ref_every_epoch=False,
        ckpt_path=ckpt_path, export_path=export_path,
        critic=SimpleNamespace(model=SimpleNamespace(path=None)),                       # has_critic: False
        policy=SimpleNamespace(torch_profiler_config=SimpleNamespace(enable=False))))   # no profiler
    saves = []

    def fake_init(self, *args, **kwargs):     # what FullyAsyncRayPPOTrainer.__init__ sets up, as stubs
        self.cfg = kwargs["cfg"]
        self.resume_mode = ResumeMode.NONE
        self.mini_batch_size = 1
        self.num_parallel_generation_workers = 1
        self.sample_full_batch = False
        self._gen_buffer_maxsize = 2
        self.num_steps_per_epoch = steps_per_epoch
        self.total_training_steps = min(steps_per_epoch, max_training_steps or steps_per_epoch)
        self.all_metrics, self.all_timings = {}, {}
        self.ref_model = None
        self._ray_gpu_monitor = self._vllm_metrics_scraper = None
        self._phase_gauge, self._loop_gauges, self.tracker = mock.MagicMock(), mock.MagicMock(), mock.MagicMock()
        self.dispatch = mock.MagicMock()
        self.dispatch.save_weights_for_sampler = mock.AsyncMock()
        self.dispatch.get_timing_metrics.return_value = {}
        self._staleness_manager = mock.MagicMock()
        self._staleness_manager.notify_capacity_change = mock.AsyncMock()
        self._staleness_manager.validate_state_at_epoch_end = mock.AsyncMock()
        self.async_train_dataloader = Dataloader()
        self.init_weight_sync_state = lambda: None
        self.convert_generation_group_mini_batch_to_training_input = lambda groups, dropped: "training input"

        async def generate(buffer):           # exactly one epoch of groups, like the real workers
            for i in range(steps_per_epoch):
                await buffer.put(SimpleNamespace(uid="uid{}".format(i)))
        self._run_generate_for_a_group_loop = generate

    async def fake_run_training(self, training_input):
        return "trained step {}".format(self.global_step)

    def write_checkpoint(self):
        folder = os.path.join(self.cfg.trainer.ckpt_path, "global_step_{}".format(self.global_step))
        os.makedirs(folder)                   # exist_ok=False: a second save of the same step fails here
        saves.append(("checkpoint", self.global_step))
        return folder

    def write_export(self):
        os.makedirs(os.path.join(self.cfg.trainer.export_path, "global_step_{}".format(self.global_step), "policy"))
        saves.append(("hf export", self.global_step))

    with mock.patch.object(FullyAsyncRayPPOTrainer, "__init__", fake_init):
        trainer = entrypoint.JudgeAsyncTrainer(cfg=cfg)
    with mock.patch.object(FullyAsyncRayPPOTrainer, "_run_training", fake_run_training), \
            mock.patch.object(RayPPOTrainer, "save_checkpoints", write_checkpoint), \
            mock.patch.object(RayPPOTrainer, "save_models", write_export):
        asyncio.run(trainer.train())
    return trainer, saves


def steps_on_disk(path):
    return sorted(int(d.split("_")[-1]) for d in os.listdir(path)) if os.path.isdir(path) else []


def test_smoke_saves_export_at_interval_and_final_checkpoint_at_last_step(tmp_path):
    # the smoke config: 6 steps, ckpt_interval 25, hf_save_interval 2
    trainer, saves = run_training(tmp_path, steps_per_epoch=50, max_training_steps=6, ckpt_interval=25,
                                  hf_save_interval=2)
    assert saves == [("hf export", 2), ("hf export", 4), ("hf export", 6), ("checkpoint", 6)]
    assert steps_on_disk(tmp_path / "ckpts") == [6]                  # not 7
    assert steps_on_disk(tmp_path / "exports") == [2, 4, 6]          # 6 not saved twice, no 7
    state = torch.load(str(tmp_path / "ckpts" / "global_step_6" / "fully_async_state.pt"), weights_only=False)
    assert state["consumed_uids"] == ["uid{}".format(i) for i in range(6)]
    assert trainer.global_step == 7                                  # SkyRL's counter restored after the save


def test_last_step_checkpoint_not_repeated_while_export_is_written(tmp_path):
    # the checkpoint interval hits the last step, the export interval does not: each decided on its own
    _, saves = run_training(tmp_path, steps_per_epoch=50, max_training_steps=6, ckpt_interval=3, hf_save_interval=4)
    assert saves == [("checkpoint", 3), ("hf export", 4), ("checkpoint", 6), ("hf export", 6)]
    assert steps_on_disk(tmp_path / "ckpts") == [3, 6]
    assert steps_on_disk(tmp_path / "exports") == [4, 6]
    assert os.path.exists(tmp_path / "ckpts" / "global_step_6" / "fully_async_state.pt")


def test_epoch_end_saves_are_not_repeated(tmp_path):
    # the full run: the last step ends the epoch, where SkyRL's loop saves both; the end-of-run save adds nothing
    _, saves = run_training(tmp_path, steps_per_epoch=5, max_training_steps=None, ckpt_interval=25,
                            hf_save_interval=25)
    assert saves == [("checkpoint", 5), ("hf export", 5)]
    assert steps_on_disk(tmp_path / "ckpts") == [5]
    assert steps_on_disk(tmp_path / "exports") == [5]
