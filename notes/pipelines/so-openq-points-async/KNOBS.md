# so_openq_points async: knobs and readouts

Status: built
Last updated: 2026-12-07
Build spec: [SPEC.md](SPEC.md)

Fully-async variant of the single-step `so_openq_points` training. In the sync run a step waits for the
slowest of 512 rollouts (median step 839 s, of which 763 s generation; mean rollout 279 s; training ~80 s).
Here 64 generation workers run all the time and the trainer takes a step as soon as 64 prompt groups are
ready, so rollouts can be up to one step old when trained on. The on-policy run (`so_openq_points.yaml`)
stays as it is: same entrypoint, the config picks the trainer.

SkyRL paths below are relative to the SkyRL checkout at the pinned commit `59d4daed`
(local: `~/repos/SkyRL`, in the container: `/opt/SkyRL`).

## Run

- Train: `./submit.sh configs/single_step/so_openq_points_async.yaml` (on LUMI)
- Smoke: `./submit.sh configs/single_step/so_openq_points_async_smoke.yaml` (~30 min of training after ~16 min of start-up; dev-g, 1 h limit)
- Check without submitting: `./submit.sh --dry-run <config>` (on LUMI: the full configs need the model dir)
- Base config: `configs/single_step/so_openq_points_async.yaml`; copy it for new async experiments.
- On-policy (unchanged): `./submit.sh configs/single_step/so_openq_points.yaml`

## Knobs

Only what differs from `configs/single_step/so_openq_points.yaml`, highest impact first. Everything not
listed (lr 3e-6, warmup 3, 88 steps, 1 epoch, 8 samples per prompt, GRPO with std norm, KL 0.001, the whole
`judge:` block, length penalty, node layout, `max_env_workers` 128) is copied unchanged; its meaning is in
the comments of that file. "Where set" is the async config unless stated.

| Knob | Where set | Value | Effect on training | Takes effect at |
|---|---|---|---|---|
| `trainer.fully_async.enabled` | config | `true` (sync: absent) | Picks the async trainer; vLLM keeps its KV cache across weight syncs | `skyrl_extensions/judge/entrypoint.py:165` (`get_trainer`); SkyRL `skyrl/train/fully_async_trainer.py:374` |
| `trainer.algorithm.policy_loss_type` | config | `rollout_is` (sync: `regular`) | Gradient = ratio x advantage x grad log p, with ratio = p_trainer / p_vLLM-at-sampling. The async trainer accepts only `rollout_is`, `dppo`, or `cispo` with a rollout anchor. The second difference from the sync run, besides async itself | SkyRL `skyrl/backends/skyrl_train/utils/ppo_utils.py:824` |
| `trainer.algorithm.eps_clip_low` / `eps_clip_high` | config | 0.2 / 0.2 (SkyRL default, written out) | A token whose ratio is outside (0.8, 1.2) gets zero gradient (hard zero, not a clamp). The only real trust region against stale rollouts | `ppo_utils.py:850` |
| `trainer.fully_async.max_staleness_steps` | config | 1 | Rollouts may be sampled by weights up to 1 step old. Not a hard limit: a very slow rollout is still trained on, with a warning | `fully_async_trainer.py:184` |
| `trainer.fully_async.num_parallel_generation_workers` | config | 64 (smoke: 16) | Prompt groups generated at once (x 8 rollouts). Must be within batch .. batch x (staleness + 1): 64..128, smoke 16..32 | `fully_async_trainer.py:353` |
| `trainer.train_batch_size` = `policy_mini_batch_size` | config | 64 (smoke: 16) | Groups per update; must be equal in async | `fully_async_trainer.py:377` |
| `trainer.algorithm.off_policy_correction.sequence_mask_metric` | config | `null` (SkyRL default, written out) | Off: no whole rollout is dropped for its ratio. SkyRL's async example uses `geometric` (0.99-1.01); our vLLM-vs-trainer noise (0.015-0.025 nats/token) alone could exceed that | SkyRL `skyrl/train/config/config.py:801` |
| `trainer.fully_async.clear_kv_cache_on_weight_sync` | config | `false` (SkyRL default, written out) | A rollout in flight during a weight sync continues with the new weights on a KV cache computed by the old ones. Its per-token log-probs are those of the weights that sampled each token | SkyRL `worker_dispatch.py:703`, `fsdp_worker.py:302` |
| `trainer.algorithm.dynamic_sampling.type` | config | `null` | Must be YAML `null`; the string `none` is not None and the trainer would stop | `fully_async_trainer.py:380` |
| `trainer.placement.colocate_all`, `generator.batched` | config | `false`, `false` (same as sync) | Required by the async trainer | `fully_async_trainer.py:388-392` |
| `trainer.fully_async.sample_full_batch` | SkyRL default | `false` | Zero-variance groups still take a batch slot (as in sync) | `fully_async_trainer.py:383` |
| `environment.skyrl_gym.max_env_workers` | config | 128 (same) | At most 128 rollouts judged at once, while up to 512 can be in flight; the rest wait for a thread | SkyRL `skyrl_gym_generator.py:172` |
| ⚠ hidden: a failing generation worker | SkyRL, hard-coded | `os._exit(1)` | Any exception in one worker kills the whole job | `fully_async_trainer.py:962` |
| ⚠ hidden: `generator.use_cache_salt` | SkyRL default | on | Prefix cache is not shared between weight versions | SkyRL `skyrl/train/config/config.py:1259` |
| End-of-run save | `JudgeAsyncTrainer` (`skyrl_extensions/judge/entrypoint.py:89`) | same as the sync trainer | The last checkpoint and export are written under the last trained step (`global_step_88`; smoke `global_step_6`), and nothing already saved at that step is saved again. Without the fix SkyRL's async trainer writes a duplicate `global_step_89` (same weights, ~120 GB export) | `skyrl_extensions/judge/entrypoint.py:113-139` (`save_checkpoints`, `save_models`, `_save_at_trained_step`); SkyRL async `fully_async_trainer.py:718-726`, sync behaviour to match `skyrl/train/trainer.py:575-590` |
| `trainer.project_name` | config | `so_openq_points_async` / `..._async_smoke` | Separate checkpoint, export and rollout-log directories | `launch/render.py:491` (rollout log); `ckpt_path`, `export_path`: `so_openq_points_async.yaml:233-234` |

Smoke-only differences from the async config: the same ones the sync smoke has against the sync config,
except the time limit (1 h here, 2 h in the sync smoke)
(`slurm.partition: dev-g`, `slurm.time: "01:00:00"`, `max_training_steps: 6`, batch 16,
`max_generate_length: 8192`, `judge.reward.length_penalty.start: 512`, `ckpt_interval: 25`,
`hf_save_interval: 2`, project name), plus workers 16. Saves in the smoke run: exports at steps 2, 4, 6 and
the end-of-run checkpoint `global_step_6` (with `fully_async_state.pt`); about 80 s per export
and 40 s per checkpoint in past runs.

## Inputs

Same as `so_openq_points`: `data/so_openq_points/train.parquet` (5,686 prompts -> 88 steps of 64),
the TildeOpen model dir, judge `Sparset/Thinklite-27B` on 2 judge nodes, container `multitorch_sandbox.sif`
with SkyRL `59d4daed`. `./submit.sh` runs `./check.sh pre`, which checks them.

## Readouts

| What | Where | Healthy | Broken |
|---|---|---|---|
| Staleness | metrics `async/staleness_mean/max/min/ratio/violation_count` (slurm log; `tools/collect_metrics.py` -> `<run>/metrics.csv`) | mean between 0 and 1, max mostly 1 | `violation_count` > 0 on most steps -> rollouts take longer than a training step allows; all 0 -> nothing overlaps, no gain from async |
| Tokens with zero gradient | `policy/loss_metrics/clip_ratio` | a few % at step 1 (the noise floor), no steep rise | tens of % -> ratio band too tight for the vLLM/trainer gap, or the policy moves too fast |
| vLLM vs trainer log-probs | `policy/minibatch_rollout_logprobs_abs_diff_mean` (`policy/rollout_train_logprobs_*` is not logged with this loss) | ~0.015 as in the sync runs, somewhat higher with stale groups | several times higher -> stale weights or a logprob bug |
| Step time | `timing/step`, `timing/wait_for_generation_buffer` (replaces `timing/generate`) | step well under the sync 839 s; wait is most of it | wait ~ 760 s -> no speed-up; wait ~ 0 -> generation outruns training (raise staleness is pointless, training is the limit) |
| Reward | `reward/avg_raw_reward`, `environment/so_openq_reward_final`, `environment/judge_reason_*` | same level at step 1 as the sync run, then rising | `judge_reason_failed_call` high -> judge overloaded |
| Buffer | `async/gen_buffer_qsize_at_wait_start` | small | always near its maximum (128; smoke 32) -> training is the bottleneck |
| Rollout log | `previous_runs/rollouts/<project_name>/step_NNNNNN.jsonl.gz`; `step` = the training step that used the group, `gen_step` = the step at which its generation started (`step - gen_step` is the staleness SkyRL reports); read with `tools/so_openq_show.py`, check with `tools/so_openq_verify.py`. As built: in an async run `step_N.jsonl.gz` holds the rollout records generated under batch step N (field `batch_step`) and the trainer records of training step N (`step`, `gen_step`, `batch_step`); the tools join them across files and report by training step, and groups generated but never trained are reported, not failures. Locally, plain Python: `python3 tools/so_openq_show.py <rollouts dir> [--step N] [--index K \| --id ID \| --uuid UUID] [--full]`, `python3 tools/so_openq_verify.py <rollouts dir> [--steps 1-6] [--quiet]` | verify reports no missing or unmatched records; `step - gen_step` mostly 0 or 1 | unmatched trainer/rollout records |
| Run health | `./check.sh run <run dir>` | per-step table with reward, policy and timing columns on the same row | timings shifted to the next step, progress `None` |
| Notebook | `notebooks/metrics.ipynb` | async runs load; staleness and buffer-wait shown | KeyError on `timing/generate` |
| Async checkpoint | `<ckpt_path>/global_step_N/fully_async_state.pt` | smoke: `global_step_6/fully_async_state.pt` exists at the end, and there is no `global_step_7` | missing, or a `global_step_7` directory |

Gaps: there is no control run that separates "async" from "`rollout_is` loss" (a sync run with
`rollout_is` would; not built here). Resuming an async run from a checkpoint is untested.
After a resume of an async run the end-of-run save falls back to SkyRL's `global_step_<N+1>` naming (resume is out
of scope). With `sample_full_batch` (not used) the save override and the reward metrics are not right.
In `notebooks/metrics.ipynb` async saves fall outside `timing/step`, so "other" / "untimed gaps" include save time
for async runs, and there is no panel for `policy/minibatch_rollout_logprobs_abs_diff_mean`. The console-log
fixture of the metric tools (`checks/tests/fixtures/async_console.log`) is synthetic until the first real async log
exists.

## Decisions

Settled with the user on 2026-12-07:

- Loss `rollout_is`: the async trainer refuses `regular`; the pregen configs already use it. Rejected: `dppo`, `cispo` (no experience with them here).
- Ratio band 0.2 (SkyRL default): the trust region against stale samples, since KL 0.001 is weak. Rejected: the pregen band (0, 1e9), which never drops a token.
- No sequence masking: `geometric` 0.99-1.01 is tighter than our log-prob noise floor. Revisit after the first run's ratio metrics.
- KV cache kept across weight syncs (SkyRL default and tested path). Rejected: clearing it, which costs recomputation.
- Everything else identical to `so_openq_points`. The sync + `rollout_is` control run is noted, not built.
- Rollout log: `step` is the training step, plus `gen_step`.
- Tools fixed in this build: `collect_metrics.py`, `./check.sh run`, rollout-log tools; the notebook only as far as needed for async runs. All must keep working for sync runs.
- Smoke: 30 min of training, mirroring the sync smoke; workers 16. Changed after the cold read of the spec (2026-12-07): `ckpt_interval` 25 instead of 3, because the async trainer always saves a checkpoint at the end, which already exercises `fully_async_state.pt`.
- Smoke time limit 1 h: the user's choice (2026-12-07), over the 2 h of the sync smoke. Budget: ~16 min start-up + ~30 min training + ~6 min saves; a job cut off by the limit before step 6 means the smoke run is too slow, not that the limit is wrong.
- End-of-run save as in the previous (sync) trainings: the user had no problem with it and wants it unchanged (2026-12-07). Rejected: accepting SkyRL's duplicate `global_step_89`.
- One entrypoint: `trainer.fully_async.enabled` picks the trainer; on-policy configs keep today's trainer and loss.
- My calls (user accepted the list): submit-time checks for async configs in `launch/render.py` (accepting the same losses SkyRL accepts); `SpillPolicyWorker` carried over to the async trainer; no per-worker progress bars; project names and config location; watchdog `HANG_TIMEOUT_MIN=60` unchanged; out of scope: resume from an async checkpoint, the Harbor async path, `sample_full_batch`.

## Changed during build

Nothing changed a knob or readout value.

- ⚠ Finding, fixed in the tool: before this build `tools/so_openq_verify.py` passed on no real run. The text the env
  hashes ends in `<|assistant|><|endoftext|>` (SkyRL's HTTP client decodes with special tokens), the trainer hashes
  the text decoded without them, so the response hash differed on every rollout. The judge and the reward never saw
  the tail. Verify now compares the hashes modulo special tokens; nothing a run writes changed.
- ⚠ Still open (for the user): real sync logs still end in `FAIL` for two other reasons that this build did not
  touch: chunk judge calls that returned no reasoning text (8 in the sync smoke log, 897 in the full run) and
  rollouts of a crashed step without a trainer record. The async smoke log will most likely show the first kind too,
  so "verify passes on the smoke log" may fail on it. Whether an empty reasoning is a problem or only a count is the
  user's call.
- ⚠ Smoke run result (job 24288073, 2026-12-07, run from the LUMI side clone `_build_async`): 6 steps in 20 min,
  all readouts produced, `global_step_6/fully_async_state.pt` written, no `global_step_7`, exports at 2, 4, 6,
  `./check.sh run` 4 PASS. But staleness went past the setting: `async/staleness_max` 2-3 and
  `async/staleness_violation_count` 2, 2, 4, 1 on steps 3-6 (mean 0.8-1.1). A smoke step took 104-180 s, shorter
  than a slow rollout, and `max_staleness_steps` is not a hard limit. By the Readouts table this is the "broken"
  pattern; whether the full run (64 groups per step) shows it too is not known. Open for the user: accept, raise
  `max_staleness_steps`, or lower the worker count.
- `so_openq_verify.py` on the smoke rollout log: `FAIL: 16 problem(s)`, all 16 "chunks call has no reasoning text"
  (the kind the user chose to keep as a problem); response hashes equal on 768 of 768 joined rollouts; 16 groups
  generated but never trained (reported, not a problem); `step - gen_step`: 0: 272, 1: 424, 2: 56, 3: 16 rollouts.
