"""
Submit-time rules of launch/render.py for trainer.fully_async.enabled (check_fully_async): each rule SkyRL's
FullyAsyncRayPPOTrainer asserts after the job started is rejected at render time. Plain Python + PyYAML:
    python -m pytest checks/tests/test_async_render.py
The configs are the sync smoke config plus the overrides the async configs carry (KNOBS.md).
"""
import importlib.util
import os

import pytest

from checks.tests.conftest import ROOT

_spec = importlib.util.spec_from_file_location("render", os.path.join(ROOT, "launch", "render.py"))
render = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(render)

SMOKE = os.path.join(ROOT, "configs", "single_step", "so_openq_points_smoke.yaml")   # batch = mini-batch = 16
ASYNC = [   # the async smoke's differences that check_fully_async reads (KNOBS.md)
    "skyrl.trainer.fully_async.enabled=true",
    "skyrl.trainer.fully_async.num_parallel_generation_workers=16",
    "skyrl.trainer.fully_async.max_staleness_steps=1",
    "skyrl.trainer.algorithm.policy_loss_type=rollout_is",
    "skyrl.trainer.algorithm.dynamic_sampling.type=null",
]
BATCH_64 = ["skyrl.trainer.train_batch_size=64", "skyrl.trainer.policy_mini_batch_size=64"]


def _render(overrides=(), drop=()):
    """skyrl_args of SMOKE + overrides, with the keys in drop removed; raises render.ConfigError on a failed check."""
    cfg = render.load(SMOKE)
    for o in overrides:
        render.apply_override(cfg, o)
    for key in drop:
        *parents, last = key.split(".")
        node = cfg
        for p in parents:
            node = node[p]
        del node[last]
    c = render.Resolver(cfg, "test", strict=False).resolve_all()   # not strict: no model dir / container needed
    render.check(c)
    return render.skyrl_args(c["skyrl"])


def _rejected(match, overrides=(), drop=()):
    with pytest.raises(render.ConfigError, match=match):
        _render(overrides, drop)


def test_valid_async_config_passes_and_renders_null():
    args = _render(ASYNC)
    assert "trainer.algorithm.dynamic_sampling.type=null" in args
    assert "trainer.fully_async.enabled=true" in args
    assert "trainer.algorithm.policy_loss_type=rollout_is" in args


def test_valid_async_full_batch_passes():
    _render(ASYNC + BATCH_64 + ["skyrl.trainer.fully_async.num_parallel_generation_workers=64"])
    _render(ASYNC + BATCH_64 + ["skyrl.trainer.fully_async.num_parallel_generation_workers=128"])   # upper bound included


def test_sync_config_is_unaffected():
    bad = ["skyrl.trainer.algorithm.dynamic_sampling.type=none",
           "skyrl.trainer.fully_async.num_parallel_generation_workers=1"]
    base = _render()
    assert not any("fully_async" in a or "dynamic_sampling" in a for a in base)
    assert set(base) < set(_render(bad))                                       # no async rule without enabled
    _render(bad + ["skyrl.trainer.fully_async.enabled=false"])


def test_batch_must_equal_mini_batch():
    _rejected(r"train_batch_size=32 must equal policy_mini_batch_size=16",
              ASYNC + ["skyrl.trainer.train_batch_size=32"])


def test_workers_below_batch_rejected():
    _rejected(r"num_parallel_generation_workers=8 must be within policy_mini_batch_size=16 \.\. .* = 32",
              ASYNC + ["skyrl.trainer.fully_async.num_parallel_generation_workers=8"])


def test_workers_above_batch_times_staleness_rejected():
    _rejected(r"num_parallel_generation_workers=33 must be within .*max_staleness_steps=1 \+ 1\) = 32",
              ASYNC + ["skyrl.trainer.fully_async.num_parallel_generation_workers=33"])


def test_absent_workers_key_uses_skyrl_default_768():
    # batch 64, staleness 1: 64..128, and SkyRL's default 768 workers is out of it
    _rejected(r"num_parallel_generation_workers=768 must be within policy_mini_batch_size=64",
              ASYNC + BATCH_64, drop=["skyrl.trainer.fully_async.num_parallel_generation_workers"])


def test_absent_staleness_key_uses_skyrl_default_4():
    _render(ASYNC + ["skyrl.trainer.fully_async.num_parallel_generation_workers=80"],     # 16 x (4 + 1) = 80
            drop=["skyrl.trainer.fully_async.max_staleness_steps"])
    _rejected(r"max_staleness_steps=4 \+ 1\) = 80",
              ASYNC + ["skyrl.trainer.fully_async.num_parallel_generation_workers=81"],
              drop=["skyrl.trainer.fully_async.max_staleness_steps"])


def test_absent_loss_is_regular_and_rejected():
    _rejected(r"policy_loss_type=regular recomputes old log-probs; use rollout_is, dppo, or cispo",
              ASYNC, drop=["skyrl.trainer.algorithm.policy_loss_type"])


def test_cispo_needs_rollout_anchor():
    _rejected(r"policy_loss_type=cispo \(cispo_anchor=old\)",
              ASYNC + ["skyrl.trainer.algorithm.policy_loss_type=cispo"])
    _rejected(r"policy_loss_type=cispo \(cispo_anchor=old\)",
              ASYNC + ["skyrl.trainer.algorithm.policy_loss_type=cispo", "skyrl.trainer.algorithm.cispo.cispo_anchor=old"])
    _render(ASYNC + ["skyrl.trainer.algorithm.policy_loss_type=cispo", "skyrl.trainer.algorithm.cispo.cispo_anchor=rollout"])


def test_dppo_accepted():
    _render(ASYNC + ["skyrl.trainer.algorithm.policy_loss_type=dppo"])


def test_dynamic_sampling_string_none_rejected():
    _rejected(r"dynamic_sampling.type is the string 'none', not YAML null",
              ASYNC + ["skyrl.trainer.algorithm.dynamic_sampling.type=none"])


def test_dynamic_sampling_filter_rejected():
    _rejected(r"dynamic_sampling.type=filter is not supported: set it to null",
              ASYNC + ["skyrl.trainer.algorithm.dynamic_sampling.type=filter"])


def test_absent_dynamic_sampling_is_null_and_accepted():
    args = _render(ASYNC, drop=["skyrl.trainer.algorithm.dynamic_sampling"])
    assert not any("dynamic_sampling" in a for a in args)


def test_colocate_all_rejected_also_when_absent():
    _rejected(r"placement.colocate_all must be false", ASYNC + ["skyrl.trainer.placement.colocate_all=true"])
    _rejected(r"placement.colocate_all must be false \(SkyRL default: true\)",
              ASYNC, drop=["skyrl.trainer.placement.colocate_all"])


def test_generator_batched_rejected():
    _rejected(r"fully_async: generator.batched must be false", ASYNC + ["skyrl.generator.batched=true"])
