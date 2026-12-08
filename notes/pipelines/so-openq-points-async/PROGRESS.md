# so_openq_points async: progress

Status: done
Branch: build/so-openq-points-async (from main a89a1e6)
Updated: 2026-12-07
Now: finished. Smoke job 24288073 completed (6/6 steps); final report given to the user. Uncommitted on purpose: `notebooks/metrics.ipynb` (user's edits + slice 5's), `notes/` (untracked, the user's).

## Open questions (need the user)

- none. Answered 2026-12-07: smoke run submitted from the side clone `_build_async` (outputs land there, not in the main clone); verify keeps `no reasoning text` as a problem — report counts plainly, the item passes only if those are the sole problems, stated as such.

## Slices

| # | Slice | Depends on | Files | Status | Commit |
|---|---|---|---|---|---|
| 1 | Trainer selection + end-of-run save | - | `skyrl_extensions/judge/entrypoint.py`, `checks/tests/test_async_trainer.py` | done (verified) | `d39af53` |
| 2 | Rollout log under async | 1 | `skyrl_extensions/judge/postprocess.py`, `rollout_log.py`, (`entrypoint.py`), `tools/so_openq_verify.py`, `tools/so_openq_show.py`, `checks/tests/test_async_rollout_log.py`, `checks/tests/so_openq_reward/test_rollout_log.py`, fixture `rollout_log_sync_old/` | done (verified) | `a01d1cf` |
| 3 | Submit-time checks | - | `launch/render.py`, `checks/tests/test_async_render.py` | done (verified) | `cdd545a` |
| 4 | Configs | 3 | `configs/single_step/so_openq_points_async{,_smoke}.yaml`, `configs/REFERENCE.yaml` | done (checked by me) | `7ec81b0` |
| 5 | Metric tools | - | `tools/collect_metrics.py`, `checks/runlog.py`, `notebooks/metrics.ipynb`, `checks/tests/test_async_metrics.py` (+fixtures) | done (verified; notebook left uncommitted) | `a79c20c` |
| 6 | Tests | 1,2,3,5 | written by each slice in its own test file; this slice = full selftest + gaps | todo | |
| 7 | Smoke run on LUMI | all | - | done: job 24288073, 6/6 steps | |

## Setup facts (for a resuming orchestrator)

- LUMI test clone: `/scratch/project_465003062/environment/containers/skyrl-training/_build_async` (clone of main
  a89a1e6, ignored by the main clone's .gitignore; `data`, `tildeopen`, `hf`, `multitorch_sandbox.sif` are symlinks
  to the main clone). Sync local working tree into it: `/tmp/async_build/sync_lumi.sh` (rsync of changed+new files;
  recreate from this description if /tmp was wiped). Run tests: `ssh lumi 'cd <clone> && bash check.sh selftest [pytest args]'`
  (`check.sh` is not executable in the clone: use `bash check.sh`).
- The resource guard hook needs literal paths in ssh commands that write (no `$var`, no `../`).
- Baseline selftest on main AND in the clone: `134 passed, 3 skipped, 6 errors` — the 6 errors are pre-existing
  (`data/so_openq_step2v4/...` missing, `checks/tests/so_openq_reward/test_parity.py`, `test_env.py`). "Selftest passes" = no
  new failures beyond these.
- User-owned uncommitted state: `notebooks/metrics.ipynb` (content edits; slice 5 builds on top, the notebook is NOT
  committed by me), nine mode-only changes (incl. `launch/render.py`, `tools/collect_metrics.py`: when committing
  those, reset the index mode to 100644 with `git update-index --chmod=-x <file>` after `git add`).

## Evidence

- Slice 3: LUMI `bash check.sh selftest -k async_render` → `16 passed, 1 skipped, 142 deselected`; verifier: dry-run of all 25 configs byte-identical HEAD vs new render.py; 8/11 mutations caught.
- Slice 3 known minor gaps (accepted, not fixed): a quoted number in an async knob gives TypeError instead of ConfigError; `sample_full_batch` assert not mirrored (out of scope); loss rule is a whitelist; no test for batch/mini-batch/batched defaults.

- Slice 1: LUMI `bash check.sh selftest -k test_async_trainer` → `8 passed`; full selftest `158 passed, 3 skipped, 6 errors` (the 6 pre-existing); removing the save override → `3 failed`.
- Slice 1 note: when the final save is skipped because the last step was already checkpointed by `ckpt_interval` (full run, step 88 ends the epoch), `fully_async_state.pt` keeps the mid-loop epoch value; matters only for resume (out of scope).

- Slice 4: `python3 /tmp/async_build/yaml_leaf_diff.py` async vs sync → 9 added leaves + project_name; smoke vs async → 11 changed leaves; both exactly KNOBS.md. LUMI dry-run of both configs clean, 67 args (worker report; re-run at Finish).
- Slice 4 follow-ups: config header's rollout-log tool commands must match slice 2's CLI; stale comment in the sync smoke header (says 3 h, value 2 h) left alone (file off-limits) → tell the user.
- Slice 5: LUMI `selftest -k async_metrics` → `7 passed`; old vs new `collect_metrics.py` and `check.sh run` on `previous_runs/20261203-181914-so_openq_points` → empty diffs (outputs in `_build_async/_cmp/`). Not done: notebook has no panel for `policy/minibatch_rollout_logprobs_abs_diff_mean`.

- Slice 1 verifier: pass; 6/6 mutations caught, 4 extra edge tests passed (1-step run, ckpt_interval -1, exception in final save). Notes, all outside our configs: after a RESUME the final save falls back to SkyRL's `global_step_<N+1>` naming; with `sample_full_batch` the epoch-exhausted saves are treated as end-of-run saves and reward metrics miss our reward terms. Both are out of scope (resume, sample_full_batch) → mention in KNOBS gaps.
- Leftovers on LUMI to delete by hand (agent may not delete there): `_verify1/`, `_build_async/launch/render_main.py`, `_build_async/_cmp/`, and `_build_async/` itself at the end.

- Slice 5 verifier: pass; fixture matches SkyRL's logging code where the parsers care (both blocks logged under the same step, `:627`/`:646`, increment at `:648`); old vs new identical on 3 real sync logs; notebook reproduces the user's saved summary on `rollout.csv`. Notes (not fixed): `runlog` drops a redone step in a hand-concatenated resumed log; async saves are outside `timing/step`, so the notebook's "other"/"untimed gaps" include save time for async runs; fixture uses `vllm/train/...` where real async keys are `vllm/...` (parsing unaffected) — re-check against the real smoke log.

- Slice 2 (worker): LUMI full selftest `178 passed, 3 skipped, 6 errors` (the 6 pre-existing); against the old mixin `3 failed`. Design: env record → `step_<batch_step>` with `batch_step`; trainer record → `step_<training step>` with `step`, `gen_step`, `batch_step`; id unchanged; ids travel in `generator_output["rollout_log"]`; tools join across files; never-trained groups reported only when meta.json has `fully_async`. OPEN: local sync logs `~/so_openq_points_smoke` fail verify under the OLD tool too (old hash mismatches, no meta.json) → acceptance "passes on an existing sync log" can only be shown as old == new unless the verifier finds a passing real log on LUMI.
- Acceptance on-policy unchanged (me): LUMI `bash submit.sh --dry-run configs/single_step/so_openq_points.yaml` in main clone vs `_build_async` → identical after replacing the clone path (only timestamp lines differ). Outputs: `/tmp/async_build/dry_main.txt`, `dry_build.txt`.
- Acceptance knob wiring (me): LUMI dry-run of both async configs rc=0, every KNOBS value present incl. `dynamic_sampling.type=null` (`/tmp/async_build/dry_so_openq_points_async*.txt`).

- Slice 2 verifier: pass; 6/7 mutations caught (surviving: eval-phase check, eval is off). Old vs new verify give identical problem multisets on 4 real sync logs (local smoke 349, local lumi_20261203 1032, LUMI so_openq_points 46012, LUMI so_openq_points_smoke 1032) — all FAIL under both, see Q2. Minor, not fixed: dynamic-sampling `replace` and eval rollouts produce colliding ids (neither used); damaged gzip members reported on stderr only; show header no longer prints the phase.
- LUMI leftovers also: `_verify2/`.

- Acceptance tests (me): LUMI `bash check.sh selftest` in `_build_async` with the complete build → `178 passed, 3 skipped, 6 errors` (the 6 pre-existing).

- Q2 resolved by me (tooling only, Explore agent: judge/reward never see the tail): verify compares hashes modulo special tokens, commit `c3e0212`; full selftest `179 passed, 3 skipped, 6 errors`. Real logs old → new problems: local smoke 349 → 93 (crashed step), LUMI so_openq_points 46012 → 970 (897 no reasoning text, 71 untrained, 2 real decode differences at the generation cap), LUMI so_openq_points_smoke 1032 → 8 (no reasoning text); fixture `rollout_log_sync_old` (real records, real hashes) → `OK: 0 problem(s)`.
- Commits so far: cdd545a (3), d39af53 (1), a79c20c (5), 7ec81b0 (4), a01d1cf (2), 4889615 (config header), c3e0212 (verify hash).

- Smoke acceptance (me, on LUMI in `_build_async`): progress `6/6 [20:23]`, 0 error lines; `metrics.csv` 6 rows with `async/staleness_*`, `timing/wait_for_generation_buffer`, `policy/loss_metrics/clip_ratio` (none missing); `ckpts/so_openq_points_async_smoke_tildeopen_ckpt/global_step_6/fully_async_state.pt` exists, no `global_step_7`, exports 2/4/6; `bash check.sh run <run dir>` → `4 PASS, 1 SKIP`; `so_openq_verify.py` → `FAIL: 16 problem(s)`, all `no reasoning text` (user chose to keep that as a problem), hashes 768/768.
- ⚠ Smoke staleness: max 2-3, violation_count 2,2,4,1 on steps 3-6 with max_staleness_steps 1 → open for the user (recorded in KNOBS.md).

## Decisions (mine)

- Tests live in one file per slice (`checks/tests/test_async_*.py`) so parallel workers don't collide.

- Verify hash check: fixed in the tool only (accept raw, special-stripped, or end-of-turn-stripped hash) rather than changing what runs write, so old logs stay comparable.

## Log

- Setup: branch created, LUMI clone made, baseline selftest captured.
