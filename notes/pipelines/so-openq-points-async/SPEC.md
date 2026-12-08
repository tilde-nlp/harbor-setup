# so_openq_points async: build spec

Knob values, inputs and readouts: [KNOBS.md](KNOBS.md). That file is the source of truth; this spec says what to build.

## Goal

Run the single-step `so_openq_points` training with SkyRL's fully-async trainer: generation workers and the
trainer run concurrently, rollouts up to one step stale. Deliver two configs,
`configs/single_step/so_openq_points_async.yaml` and `so_openq_points_async_smoke.yaml`, and the small code
changes they need. "Working" = the smoke run finishes its 6 steps on LUMI and every readout in KNOBS.md is
produced, while the on-policy `so_openq_points.yaml` behaves exactly as before.

## Context

Read these first:
- `configs/single_step/so_openq_points.yaml` and `so_openq_points_smoke.yaml`: the configs to copy. Keep their
  comment style (every key commented, header explains the run).
- `skyrl_extensions/judge/entrypoint.py`: `JudgeExp.get_trainer` always returns `JudgeTrainer` (sync). The async
  trainer plugs in here.
- `skyrl_extensions/judge/postprocess.py`: `JudgePostprocessMixin` (reward terms + trainer records of the
  rollout log) and `RolloutMetaMixin` (tells each env its step).
- `skyrl_extensions/judge/rollout_log.py`: file layout and ids of the rollout log.
- SkyRL at the pinned commit, local checkout `~/repos/SkyRL` (read-only reference; do not change it):
  `skyrl/train/fully_async_trainer.py` (asserts at `:353-404`, worker loop `:890-962`, metrics/timing logging
  `:627`, `:646`, end-of-run save `:718-726`), `examples/train/fully_async/main_fully_async.py` (how the trainer is selected),
  `docs/content/docs/tutorials/fully_async.mdx`.
- `launch/render.py` `check()` (`:264-343`): submit-time config rules.
- `tools/collect_metrics.py`, `checks/runlog.py`, `tools/so_openq_verify.py`, `tools/so_openq_show.py`,
  `notebooks/metrics.ipynb`: the readout tools.

Non-obvious facts:
- The async trainer logs two console blocks per step (metrics, then timings) where the sync one logs one, has
  no `timing/generate`, and its progress bar is titled "Training Step Progress".
- Each async worker calls `generator.generate()` concurrently for one prompt group. `RolloutMetaMixin.generate`
  stores the batch metadata on the generator instance, so concurrent calls overwrite each other (wrong `step`
  in env records). It also hides the `disable_tqdm` parameter that the trainer looks for with
  `inspect.signature` (`fully_async_trainer.py:923`).
- A group is generated at one step and trained at a later one. Two "generation steps" exist:
  `batch_metadata.global_step` (taken before the staleness slot is acquired, `:902-916`; the only one the
  generator and env see) and `global_step_when_scheduled` (after the slot, `:920`; what `async/staleness_*`
  uses). `gen_step` in the rollout log means the second. `postprocess_generator_output` is not told it; the
  trainer has it per group in `convert_generation_group_mini_batch_to_training_input` (uids are unique within
  the single epoch). The env writes its rollout record before the training step is known, so the current id
  `run:step:index:sample` and per-step file cannot stay the join key.
- With `rollout_is` and no off-policy correction the trainer skips the policy forward, so
  `policy/rollout_train_logprobs_*` is not logged; `policy/minibatch_rollout_logprobs_abs_diff_mean` is.
- After the last step the async trainer saves once more as `global_step_<last+1>` (`:718-726`); the sync
  trainer saves under the last step and skips what was already saved (`skyrl/train/trainer.py:575-590`).
- `dynamic_sampling.type` must render as `null`; YAML `none` is the string "none".
- Tests need the container: `./check.sh selftest` on LUMI (`ssh lumi`, repo clone at
  `/scratch/project_465003062/environment/containers/skyrl-training`, same commit as local `main`). There is no
  local pytest environment with SkyRL. `launch/render.py` and the tools are plain Python and run locally, but
  `./submit.sh --dry-run` of the full-length configs fails locally (no model dir, so the context is assumed
  32768 < 61440): dry-run those on LUMI. The smoke configs render locally with warnings.
- Sample data: local sync rollout logs in `~/so_openq_points_smoke/` (step files + `runs/`), usable as a
  fixture source; sync slurm logs and rollout logs of the full runs are on LUMI under `previous_runs/`
  (e.g. `20261203-181914-so_openq_points`); `rollout.csv` at the repo top is `collect_metrics.py` output of
  the two sync runs.
- Working tree: `notebooks/metrics.ipynb` has the user's uncommitted edits (keep them; build on top), and nine
  files show mode-only changes (do not commit the mode changes). Work on a branch `build/so-openq-points-async`.
- The agent may write on LUMI only inside that directory, and `./submit.sh` there needs the user's approval
  (a hook asks). Do not switch the branch of the LUMI clone; to run tests on the build branch, use a separate
  git worktree or clone inside that directory and point `SANDBOX=` at the main clone's `multitorch_sandbox.sif`.

## Decisions

Settled with the user; build to them, don't revisit (reasons in KNOBS.md "Decisions"):
- One entrypoint, `skyrl_extensions.judge.entrypoint`; `trainer.fully_async.enabled` picks the trainer.
- Loss `rollout_is`, ratio band 0.2/0.2, no sequence masking, KV cache kept on weight sync.
- All other training, judge and reward settings identical to `so_openq_points.yaml`.
- Rollout log: `step` = training step that consumed the group; `gen_step` = step at generation.
- Checkpoints and exports end up at the same step numbers as in a sync run; no duplicate `global_step_<last+1>`.

## Scope

- In: the two configs; async trainer selection; rollout-log correctness under concurrency; submit-time checks;
  the readout tools listed below; tests.
- Out: resuming an async run from a checkpoint; the Harbor path (`skyrl_extensions/harbor_judge`, `tilde/`,
  `launch/harbor_*`); `sample_full_batch`; a sync + `rollout_is` control config; changes to SkyRL itself or to
  `setup/patches`; any change to `so_openq_points.yaml` or its smoke config.

## Work

1. **Trainer selection** (`skyrl_extensions/judge/entrypoint.py`): add a `JudgeAsyncTrainer`
   (`JudgePostprocessMixin` + `FullyAsyncRayPPOTrainer`) with the same `build_models` override
   (`SpillPolicyWorker`) as `JudgeTrainer`; `get_trainer` returns it when `cfg.trainer.fully_async.enabled`,
   else `JudgeTrainer` as today. `JudgeAsyncTrainer` also makes the end-of-run save behave like the sync
   trainer's (KNOBS.md "End-of-run save") without changing SkyRL; if that is not possible without copying
   the whole training loop, ask the user. Depends on: none.
2. **Rollout log under async** (`postprocess.py`, `rollout_log.py`, `tools/so_openq_verify.py`,
   `tools/so_openq_show.py`): per-call metadata instead of the shared instance attribute; `generate` accepts
   and forwards `disable_tqdm`; records carry `gen_step`; rollout and trainer records of one rollout join
   again, and the tools select and report by training step. The file layout and id scheme are yours to choose;
   logs of past sync runs must still read and verify. Update the format description at the top of
   `rollout_log.py`. Depends on: 1 (for the trainer side).
3. **Submit-time checks** (`launch/render.py` `check()`): when `skyrl.trainer.fully_async.enabled` is true,
   fail with a clear message unless: batch == mini-batch; batch <= workers <= batch x (staleness + 1);
   the loss is one SkyRL's async trainer accepts (`rollout_is`, `dppo`, or `cispo` with
   `cispo.cispo_anchor: rollout`); `dynamic_sampling.type` is null; `colocate_all` and `generator.batched` are
   false. `render.py` does not import SkyRL: for absent keys use SkyRL's defaults (workers 768, staleness 4,
   loss `regular`, dynamic sampling null), with a comment naming the SkyRL commit. Depends on: none.
4. **Configs** (`configs/single_step/so_openq_points_async.yaml`, `..._async_smoke.yaml`): copies of the sync
   pair with exactly the differences in KNOBS.md "Knobs" (defaults marked "written out" appear explicitly, with
   comments). Header comments describe the async run, its readouts and the submit commands. Add a
   `fully_async` section to `configs/REFERENCE.yaml`. Depends on: 3.
5. **Metric tools** (`tools/collect_metrics.py`, `checks/runlog.py`, `notebooks/metrics.ipynb`): one row per
   step holding both console blocks; progress read from either progress-bar title; the notebook loads async
   runs (no `timing/generate` assumption; shows `async/staleness_*` and `timing/wait_for_generation_buffer`).
   Sync logs give the same output as before. Depends on: none.
6. **Tests** (`checks/tests/`): cover 1-3 and 5, including a concurrent-`generate` test for 2 and a fixture of
   an async-style console log for 5 (build it from the trainer's logging code if no real log exists yet).
   Depends on: 1, 2, 3, 5.
7. **Smoke run on LUMI**: needs the code on LUMI and the user's approval of `./submit.sh`. Ask the user how
   they want it there (default: they merge the build branch and pull on LUMI). Then check the readouts.
   Depends on: all.

## Acceptance

Every item must be shown passing, with the command and its output:

- **On-policy unchanged**: on LUMI, `./submit.sh --dry-run configs/single_step/so_openq_points.yaml` renders
  the same `skyrl_args` on the build branch as on `main` (capture the `main` output first); `get_trainer`
  returns `JudgeTrainer` for it (test).
- **Knob wiring**: the dry-run `skyrl_args` of both async configs (on LUMI) contain every value in KNOBS.md
  (`dynamic_sampling.type=null` among them); a diff of the parsed YAML leaves (not the text) of
  `so_openq_points_async.yaml` against `so_openq_points.yaml`, and of the async smoke against the async config,
  shows exactly the differences KNOBS.md lists; `render.py` rejects each violated async rule (tests).
- **End-of-run save**: a test shows the final save uses the last trained step and skips what that step
  already saved.
- **Rollout log**: a test with concurrent `generate` calls gives every env record its own group's step;
  `so_openq_verify.py` passes on a log with stale groups (test fixture) and on an existing sync log
  (`~/so_openq_points_smoke/`, or a full run's log on LUMI).
- **Metric tools**: `collect_metrics.py` and `./check.sh run` on an async log put reward, policy and timing on
  the same step row; on a sync run on LUMI (`previous_runs/20261203-181914-so_openq_points`) their output
  is the same on the build branch as on `main`.
- **Tests**: `./check.sh selftest` passes in the container on LUMI.
- **Smoke run** (after the user's approval): 6 steps finish; `async/staleness_*`,
  `timing/wait_for_generation_buffer` and `policy/loss_metrics/clip_ratio` are in `metrics.csv`;
  `global_step_6/fully_async_state.pt` exists and no `global_step_7` was written; `so_openq_verify.py` passes on its rollout log; `./check.sh run` passes.
  If the smoke run cannot be submitted, say so plainly and leave `Status: agreed`.

## Changing the design

If the build needs a knob or readout to differ from KNOBS.md, ask the user. If they are unavailable, take the
most conservative option, record it under "Changed during build" in KNOBS.md marked ⚠ with the reason, and
continue. Other implementation choices are yours.

## When done

1. Update KNOBS.md to as-built: real `file:line`s, final defaults, the exact train and smoke commands. Set
   `Status: built`.
2. Report to the user in this order: how to run it; the knobs, highest impact first; where to look during a
   run and what healthy and broken look like; anything under "Changed during build".
