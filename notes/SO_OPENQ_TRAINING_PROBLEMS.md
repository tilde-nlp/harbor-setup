# so_openq_points: probable problems in the training setup, and fixes

Written 2026-12-10, after the async run 20261208-142906-so_openq_points_async (job 24312275) collapsed into
gibberish. Covers both configs: `configs/single_step/so_openq_points.yaml` (sync) and
`so_openq_points_async.yaml`.

How to read the evidence:

- **Our runs**: numbers from the Slurm logs and rollout logs on LUMI, pulled 2026-12-09. LUMI has been
  closed since, so nothing here was re-measured.
- **Sources**: a web research pass on 2026-12-10. `[checked]` = the quoted claim was re-read in the source
  after the research pass. `[research pass]` = read once by a research agent through a summarising fetch,
  not re-checked. Several sources are unreviewed preprints; they are marked in the reference list.
- "Weight" of a rollout = |advantage| x generated tokens. It is a rough measure of its share of an update
  under `token_mean`, not an exact one (confident tokens give smaller gradients; ordinary text partly
  cancels, repeated loops do not).

## Summary

| # | Problem | Where | How sure | Cheapest fix |
|---|---|---|---|---|
| 1 | Group std turns the length penalty into a full-size advantage in all-wrong groups | both | mechanism certain; share of the damage not measured | `judge.reward.length_penalty.applies_to: correct` |
| 2 | One long rollout can take most of an update (`token_mean`, cap 61,440) | both | measured | lower `max_generate_length` |
| 3 | Rollouts that loop to the cap stay in the loss and hijack single updates | both | measured in sync (grad norm 74, 100) | lower cap; give repetition-flagged rollouts advantage 0 |
| 4 | Async: the staleness limit is not enforced | async | measured; causal role not proven | drop groups older than the limit |
| 5 | Async: the only off-policy correction is a per-token band | async | plausible from sources | add a sequence-level mask |
| 6 | Learning rate 3e-6 with no trust region | both | circumstantial | `lr: 1e-6` |
| 7 | Async: KV cache kept across weight syncs | async | unlikely as a cause | `clear_kv_cache_on_weight_sync: true` |

Problems 1-3 are in the sync config too. The sync run finished 88 steps with rising reward, but collapses of
this kind are reported after 100-300 steps in setups that looked stable [3][19][27], so 88 clean steps do
not show that it is safe. (2026-12-14: the 88 steps were not clean. From step 71 the sync run's short replies
carry stray foreign words, 11-20% of replies by the end; see "Async run with `applies_to: correct`" below.)

What happened in the async run, for reference: it matched the sync run through step 11 (KL to the reference
0.0026 at step 10 in both), then drifted about 3x faster (0.022 against 0.007 at step 20). Trainer-side
entropy rose before any reply looked wrong. Gibberish replies: 1-2% at generation steps 18-22, 12% at 25,
23-32% at 28-30, 33-48% from step 32 to the end. Reward fell from 0.19 to 0.09, the no-answer rate rose
from 20% to 55%.

---

## 1. Group std turns the length penalty into a full-size advantage in all-wrong groups

**What.** The advantage is (reward - group mean) / (group std + 1e-6), per group of 8, with the sample std
(SkyRL `ppo_utils.py`, `compute_grpo_outcome_advantage`). Multiplying all rewards of a group by a constant
multiplies the mean, the deviations and the std by the same constant, so it cancels: only the pattern of
rewards inside the group matters, not their size.

In a group where all 8 answers are wrong the judge reward is 0 for all, and the length penalty
(`length_penalty.applies_to: all`, from 4,096 tokens) is the only difference:

| Group (all wrong) | Rewards | Advantages |
|---|---|---|
| all under 4,096 tokens | 0 x8 | 0 x8 |
| one reply at 4,300 tokens | 0 x7, -0.0007 | +0.35 x7, **-2.47** |
| one reply at 61,440 tokens | 0 x7, -0.2 | +0.35 x7, **-2.47** |
| replies at 5,000 and 30,000 | 0 x6, -0.003, -0.090 | +0.37 x6, **+0.27**, -2.47 |
| two replies equally long | 0 x6, -0.04 x2 | +0.54 x6, -1.62 x2 |

For comparison, the one correct answer in a group of seven wrong ones gets +2.47.

Consequences:

- The size of the penalty (0.2 max, the ramp) has no effect in these groups. The rule becomes "the longest
  reply loses, at full strength".
- A wrong reply 204 tokens over the threshold is pushed down as hard as a lone correct answer is pushed up.
- Wrong answers get positive advantages, including long ones that are merely shorter than the longest.
- Such a group outweighs the groups that teach correctness: weight 77,000 with one 30,000-token reply,
  against 3,200 for a normal group with one correct answer.

**Garbage can be reinforced.** A rollout gets a positive advantage whenever its reward is above its group's
mean. The reward gives the same 0 to a fluent wrong answer, a no-answer, a loop and gibberish, so in an
all-wrong group "above the mean" only means "shorter than the others":

| Group (all wrong) | Advantages |
|---|---|
| seven garbage replies at 20,000 tokens, one at 40,000 | **+0.35** x7 (weight 49,600 for "more of this"), -2.47 (weight 99,000) |
| four gibberish replies at 300 tokens, four fluent wrong attempts at 5,000 | **+0.94** for each gibberish reply, -0.94 for each fluent attempt |

Nothing in the reward says gibberish is worse than a wrong answer, and short garbage beats a long honest
attempt from step 1 on. Once most of a group is garbage, the reward selects for shorter garbage. That fits
the async run: the gibberish rate stayed at 33-48% from step 32 while its median length fell from about
25,000 characters to 1,500-3,000. A loop that reaches the cap gets the lowest possible reward, so this
applies mostly to garbage that stops earlier.

**In our runs.** 41-67% of groups had no correct answer (`reward/avg_pass_at_8` 0.33-0.59). How many of the
long rollouts sat in all-wrong groups was not measured (open check 2). Of the rollouts over 4,096 tokens,
22% had a positive advantage in steps 2-20 and 14% in steps 21-42 (when 91% of them were gibberish); how
many of the positive ones were garbage and not long correct answers was not measured (open check 5).

**Sources.**

- "Dark Room" [2] `[checked]`: in all-fail groups a small shaping term is "the only within-group variation"
  and "std normalization amplifies it to full-scale advantages", independent of its coefficient. All such
  runs collapsed (15-135 steps); "removing only the std normalizer turns 0% into baseline parity"; skipping
  all-fail groups helped only partly. Different setting (agent tasks, Qwen3 1.7-8B), unreviewed.
- "Tricks or Traps" [5] `[research pass]`: "dividing by this small standard deviation during normalization
  can excessively amplify gradient updates"; recommends group mean with batch-level std.
- Li et al. [6] `[research pass]`: with dense judge rewards "even very small differences between responses
  get magnified into values of order one"; removing the std helped with a judge reward, was neutral with a
  binary one.
- Dr. GRPO [4] `[research pass]`: std normalisation weights low-variance questions higher; they drop it.
- DAPO [7] `[research pass]`: keeps the std, but filters groups on correctness, separately from the
  overlong penalty, so an all-wrong group never trains.
- Most published setups keep the group std (DeepSeekMath, DAPO, Skywork-OR1, SimpleRL-Zoo; verl, TRL and
  OpenRLHF defaults; our pinned SkyRL). Nearly all of them use a binary reward, where an all-wrong group has
  exactly zero variance.

**Fixes**, least change first:

| Fix | Knob | Cost |
|---|---|---|
| Length penalty on correct answers only | `judge.reward.length_penalty.applies_to: correct` (exists) | a long wrong reply is no longer penalised for length; problem 2 still applies to it in mixed groups |
| Drop all-wrong groups and resample (DAPO dynamic sampling) | `trainer.algorithm.dynamic_sampling.type: filter` (sync trainer only; the async trainer refuses it). It drops groups whose reward std is 0 and keeps sampling until 64 groups are kept. It runs before our length term is added (SkyRL `trainer.py`: `handle_dynamic_sampling` before `postprocess_generator_output`), so it sees the judge reward only: all-wrong groups are dropped even with `applies_to: all`, all-correct groups with different rewards are kept | about half the groups are all-wrong, so roughly 2x the generation per step and half as many steps per pass over the 5,686 prompts; prompts the model cannot solve at all never train. Not run yet with our hooks |
| Group mean, batch-level std | needs code in `skyrl_extensions/judge/postprocess.py` (or a SkyRL advantage estimator) | new code; what Spinning-Up-style PPO does |
| No std at all | `trainer.algorithm.grpo_norm_by_std: false` | advantages become raw reward differences (about 3x smaller): the effective step size changes, lr may need retuning |

SkyRL's `zero_variance_filter` does not help by itself: with `applies_to: all` the length term makes the
variance real.

`applies_to: correct` also removes the garbage-reinforcement case (everything in an all-wrong group gets 0
again). It does not make garbage score below a fluent wrong answer. That would need a floor in the reward
for repetition-flagged or unparseable replies, which is a reward-design decision with its own risk: any
difference inside an all-wrong group is amplified by the std in the same way.

## 2. One long rollout can take most of an update

**What.** `token_mean` sums the loss over every token of the batch and divides by the token count (SkyRL
`ppo_utils.py`, `apply_loss_reduction_to_advantages_minibatch`). GRPO gives every token of a rollout the
same advantage. So a rollout's share of the update is |advantage| x tokens, and with a cap of 61,440 against
a typical reply of 600-800 tokens one rollout can be 60-100x a normal one. The step size is roughly fixed
(Adam, grad clip 1.0), so this is a share of a fixed step.

The push on a negative-advantage rollout is "make each of these tokens less likely", not "be shorter". On
fluent text (high-probability tokens) that raises entropy.

**In our runs.**

- Rollouts over 4,096 tokens were 1-5% of rollouts but carried 33-70% of the weight in async steps 4-13 and
  83-94% from step 26. The sync run looked the same early (25-66% in steps 1-10; 174 such rollouts in steps
  1-20 against 183 in async).
- 77% of them had a negative advantage before the collapse (steps 2-20), 86% after. Before the collapse 99%
  of them were ordinary fluent text.
- Token-mean also hurts in mixed groups: with one correct answer and one wrong 30,000-token reply, the long
  reply gets advantage -0.57 and 86% of the group's weight, the correct answer 7%.

**Sources.**

- MiniMax-M1 [1] `[checked]`: "the latter portions of generated sequences degraded into incoherent or
  garbled text"; "negative samples increase in length substantially faster than positive samples";
  "disproportionately large negative gradients accumulate in the latter segments", from "the inherently
  unequal nature of GRPO's advantage normalization and the token-level loss we adopt". Fixes: repetition
  early stop, "combined sample-level loss and token-level normalization", lower gradient-clipping threshold.
- Cui et al. [8] and CE-GPPO [9] `[research pass]`: negative advantage on high-probability tokens raises
  entropy.
- Zhu et al. [11] `[research pass]`: training on negative samples keeps entropy high; "extensive training
  with NSR (e.g., over hundreds of gradient steps) leads to a noticeable decline in performance".
- NPO [10] `[research pass]`: unbounded likelihood-lowering (gradient ascent) ends with the model
  generating gibberish; a weight that vanishes for already-unlikely samples prevents it.
- VL Norm [12] `[research pass]`: overlong responses "tend to dominate the gradient and increase its
  variance". Unreviewed.
- AReaL issue #1970 [25] `[research pass]`: length-proportional negative advantages -> entropy and KL up ->
  gibberish.
- Against changing the weighting: token-level loss is the majority choice (DAPO, Skywork-OR1, Archer,
  SimpleRL-Zoo, Magistral, verl/TRL/OpenRLHF defaults). DAPO [7] argues sample-level loss under-penalises
  "gibberish and repetitive words" in long samples. Those setups bound a rollout's share elsewhere: caps of
  8k-20k, truncated samples masked, all-wrong groups dropped.

**Fixes.**

| Fix | Knob | Cost |
|---|---|---|
| Lower the generation cap | `skyrl.generator.sampling_params.max_generate_length` (61,440 -> 8,192-16,384); `length_penalty.end` follows it | replies that need more are cut; check the length of correct answers first (open check 3) |
| Per-prompt weighting | `trainer.algorithm.loss_reduction: prompt_mean` (in our pinned SkyRL) | a long rollout can dominate its own group but not the batch; changes the effective step size |
| Per-sequence weighting | `loss_reduction: sequence_mean` | every rollout counts by its advantage alone; tokens of long replies get a weak signal |

Staying on `token_mean` with a lower cap keeps us on the common path.

## 3. Rollouts that loop to the cap stay in the loss

**What.** A rollout that repeats a phrase until the cap is 61,440 tokens that all push the same way. While
the loop tokens have probability near 1 the gradient is near zero; once they are slightly less certain, the
gradient is large and coherent.

**In our runs (sync).** Steps containing a 61,440-token rollout: 2 in steps 1-47, 12 in steps 48-88. Grad
norm on such steps (before clipping; normal 0.3-0.4): 0.26-0.39 at steps 16, 48, 60, 66, 68; 0.92 at 71;
**74** at 81; **100** at 84; 9 at 88. Clipping at 1.0 means one rollout set the direction of those updates.
The trainer-vs-vLLM log-prob gap for the batch was 2-3x higher on steps 81 and 84. Only about 0.2% of
rollouts in the last 15 steps were this long; reward did not fall within the 88 steps. Why the gradient grew
is an inference: the rollouts themselves were not inspected (open check 1).

**Sources.**

- MiniMax-M1 [1] `[checked]`: "pathologically long and repetitive responses, whose large gradients
  threatened model stability"; "generation is halted if 3,000 consecutive tokens each have a probability
  above 0.99".
- DAPO [7] `[research pass]`: overlong filtering (masking truncated samples) "significantly stabilizes
  training". "Tricks or Traps" [5]: the benefit shrinks at a 20k threshold. Skywork-OR1 [24]: masking did
  not help them.
- "Content Clipping" [13] `[research pass]`: looping rollouts drive the gradient norm up by one to two
  orders of magnitude; reward falls about 100 steps later. Unreviewed.
- ScaleRL [14] `[research pass]`: a truncation rate of 10-15% "typically destabilized training"; stable
  runs stayed under 5%.
- OLMo 2 [15] `[research pass]`: gradient-norm spikes in pretraining traced to long repeated n-grams.

**Fixes.**

| Fix | Knob | Cost |
|---|---|---|
| Lower the cap | as in problem 2 | a loop is at most 8-16k tokens instead of 61k |
| Mask rollouts that hit the cap | `skyrl.generator.apply_overlong_filtering: true` (off by default; masks the loss of rollouts whose stop reason is the length cap) | loops are neither penalised nor trained on |
| Advantage 0 for repetition-flagged rollouts | new, next to the `failed_call: neutral` mechanism (`skyrl_extensions/judge/postprocess.py`; the judge precheck already flags them) | new code; loops are not penalised |
| Stop loops during generation | not available as a config knob in our vLLM setup | - |

## 4. Async: the staleness limit is not enforced

**What.** `max_staleness_steps: 1` is a capacity rule, not a per-group limit: a slow group is still trained
on, with a warning (SkyRL `fully_async_trainer.py`, `_AsyncStalenessManager`). Slow groups are the long
ones, which are also the heavy ones (problem 2).

**In our runs.** From step 3 every step had rollouts 3-9 steps old (3-28 groups per step over the limit).
Over steps 2-42, rollouts 2+ steps old were 17% of rollouts and 50% of the weight; fresh ones 27% and 6%.
Against it as the trigger: the stale share was as high in steps 3-11 (29-68%) while the run still matched
the sync run. The smoke run showed the same pattern (staleness max 2-3).

**Sources.**

- SkyRL docs [18] `[research pass]`: the controller "does NOT strictly guarantee" staleness; stale groups
  are accepted with a warning; importance weighting for fully-async is listed as future work; no
  fully-async learning results are published.
- AReaL [16] `[research pass]`: generation is throttled so the bound holds; at staleness 4 naive PPO scored
  23.3 against 42.0 on-policy, and 42.2 with their decoupled objective; unbounded staleness underperforms
  even with it.
- INTELLECT-3 / Prime-RL [17] `[research pass]`: rollouts more than 8 steps old are discarded and in-flight
  ones cancelled.
- Prime-RL glossary [17], PACE [28]: dropping by age biases batches toward short, easy samples; long
  rollouts accumulate staleness while in flight.

**Fixes.**

| Fix | Knob | Cost |
|---|---|---|
| Drop groups older than the limit | new, in `JudgeAsyncTrainer` (`skyrl_extensions/judge/entrypoint.py`) | new code; drops mostly long rollouts (a bias toward short ones) |
| Lower the cap | as in problem 2 | a rollout can no longer span many steps |
| Raise `max_staleness_steps` | config | does not fix it: only moves the warning threshold |

## 5. Async: the only off-policy correction is a per-token band

**What.** `rollout_is` zeroes tokens whose ratio p_trainer / p_sampler is outside (0.8, 1.2). There is no
sequence-level check (`off_policy_correction.sequence_mask_metric: null`).

**In our runs.** The band zeroed 1-2.5% of tokens until step 25, about the noise floor (1.7% at step 1,
where nothing is stale). It did not react to the drift before the collapse.

**Sources.**

- Liu, Li et al. [19] `[research pass]`: token-level masking lost to sequence-level masking in long runs;
  token-level correction reweights tokens "but not the distribution of prefixes".
- Qi et al. [20] `[research pass]`: under bf16 only GRPO with sequence-level masking stayed stable.
- SkyRL docs [18] `[research pass]`: "We recommend starting with geometric sequence masking"; defaults
  0.99-1.01 (geometric), 0.5-2.0 (product).
- Other token bands are much wider: [0.5, 5] in IcePop and INTELLECT-3 [17]. (2026-12-16: IcePop's own ablation
  does tie a tighter band to instability, see "Three runs compared".)

**Fixes.**

| Fix | Knob | Cost |
|---|---|---|
| Sequence-level mask | `off_policy_correction.sequence_mask_metric: geometric` (`geo_mask_low/high`) or `product` | the default geometric band (about 0.01 nats per token) is close to our trainer-vs-vLLM gap (mean abs 0.015-0.03); measure the per-sequence ratio first, or half the batch may be dropped |

## 6. Learning rate 3e-6 with no trust region

**What.** One gradient update per batch means the PPO ratio is exactly 1 at that update and the clip never
triggers (sync run: clip fraction 0.0000). The sync run is plain policy gradient; the step is limited only
by the learning rate, grad clip 1.0, Adam and the KL term (0.001).

**Sources** `[research pass]`. Every full fine-tune of a 14-32B model found uses 1e-6 or less (DAPO,
Skywork-OR1, Open-Reasoner-Zero, Archer, verl 32B examples; SimpleRL-Zoo 5e-7) [7][24]. 3e-6 appears only
for DeepSeek-R1 (671B) [23] and Ring-1T. Warmup: 3 steps here against 10-160. No source tests learning rate
as a cause of collapse; one [27] reports that lowering it avoids mismatch-driven collapse. Not outliers: KL
0.001, clip 0.2, temperature 1.0, grad clip 1.0, group size 8, one update per batch.

**Fix.** `trainer.policy.optimizer_config.lr: 1e-6`. Cost: slower learning; 88 steps may be too few.

## 7. Async: KV cache kept across weight syncs

**What.** `clear_kv_cache_on_weight_sync: false`: a rollout in flight continues on new weights over a cache
computed by old ones.

**Sources** `[research pass]`. PipelineRL [21] measured it: "only slightly higher divergence" than
recomputing. Magistral [22]: "recomputing the key-value cache is not necessary". AReaL [16] discards and
recomputes. Early in our run the per-step weight change was far below the trainer-vs-vLLM noise floor.

**Fix.** `trainer.fully_async.clear_kv_cache_on_weight_sync: true`. Cost: recomputation after every sync.
Low priority.

---

## Checked and unlikely

- Broken weight sync: trainer and vLLM log-probs agreed at the noise floor through step 20.
- Judge failures: failed calls near zero throughout.
- Different learning-rate schedule or update path in the async trainer: same schedule
  (`constant_with_warmup`), same training function, same grad norms through step 20.
- The sync run's restart at step 11: SkyRL restores optimizer and scheduler state on resume (read in the
  code, not verified in that run's checkpoint).
- The job itself: no crash. It was cancelled by hand at step 42.

## Suggested order

1. Sync config first, since problems 1-3 are in it: `length_penalty.applies_to: correct`, cap 8-16k,
   `lr: 1e-6`. Keep `token_mean` and the std.
2. Async only after that: the same three changes plus a hard staleness drop.
3. One change at a time is not affordable at this run length; the three sync changes address three
   different problems and can go together. A sync run with `rollout_is` would still be needed to separate
   the loss from async.

Readouts to watch (compare `policy/policy_entropy` only between steps with the same
`policy/num_microbatches`: it reads about 2x higher with one microbatch):

| Readout | Healthy | Warning |
|---|---|---|
| `policy/policy_entropy` x mb / (mb - padding mb) | about 0.8, flat or falling | above 0.9 (the raw metric counts padding microbatches as 0: see "Three runs compared") |
| `policy/policy_kl` | slow, near-linear growth | growing about 20% per step |
| `policy/grad_norm` | 0.3-0.4 | above 1 on steps with a long rollout |
| `generate/max_assistant_tokens`, rollouts at the cap | rare | cap reached on most steps |
| `environment/judge_reason_no_answer` | falling | rising |
| `async/staleness_max`, `async/staleness_violation_count` | max 1, count 0 | as in the collapsed run: max 3-9, count 3-28 |

## Check results (2026-12-14, from the rollout logs)

Measured on the full rollout logs of the sync run (88 steps, 45,056 rollouts) and the async run (42 steps,
21,504 rollouts), copied to `~/so_openq_lumi_logs/` (scripts and tables in `analysis/` there). Advantages are
recomputed from `reward_final` per group; the recomputation reproduces the figures in problems 1 and 4
(22% / 14% positive among long rollouts, 17% of rollouts and 50% of the weight 2+ steps old). "Under
`correct`" = the same rollouts with the reward of `length_penalty.applies_to: correct`: a replay, not a
prediction of a new run. "Long" = over 4,096 tokens. "Gibberish" = some 300-character window where 30% or
more of the letters are in words the healthy model never wrote (false positives in healthy steps: 0.3-0.6%).

**Check 2: long rollouts in all-wrong groups.**

| Run, steps | Long rollouts | In all-wrong groups | Weight of all-wrong groups | Long share of weight, as run | Under `correct` |
|---|---|---|---|---|---|
| sync 1-10 | 117 | 58% | 41% | 48% | 19% |
| sync 11-20 | 57 | 44% | 27% | 33% | 13% |
| sync 74-88 | 33 | 33% | 10% | 34% | 21% |
| async 4-13 | 153 | 50% | 37% | 49% | 27% |
| async 14-20 | 25 | 68% | 17% | 14% | 2% |
| async 21-25 | 54 | 67% | 55% | 67% | 32% |
| async 26-42 | 821 | 72% | 81% | 88% | 59% |

Under `correct` the weight of long rollouts falls by 65-87% in async steps 2-25 and by 72-77% in sync steps
1-20; the weight of short rollouts falls by 5-11%. What stays is long wrong replies in groups that have a
correct answer (86 of 183 long rollouts in async steps 2-20).

**Check 5: advantage sign against content.** Every gibberish or looping rollout with a positive advantage
sat in an all-wrong group: 1,218 in the async run, 9 in the sync run, 0 under `correct`. In the async run
they appear only from step 26 (0-2 per step before, 26-132 per step after), when 17% of replies were already
gibberish and the entropy had gone from 0.43 to 2.3. So reinforcement of garbage did not start the collapse;
it fed it once it had started. Before step 26 the positive advantages in all-wrong groups went to fluent
wrong and no-answer replies (262 rollouts in steps 1-20).

**Check 1: the sync run's long rollouts, steps 74-88.** 20 looping rollouts (median 54,685 tokens), 30% of
the weight of those steps, 19 of them with a negative advantage, 16 of them in groups with a correct answer.
Most are punctuation loops ("\n," or "\n." repeated). In the later ones words from many languages break
into the loop, the same material as the async gibberish. The gradient spikes follow the content, not the
length: the cap-length rollouts of step 81 (grad norm 74) and step 84 (100) are word salad between the
punctuation (2,716 and 5,385 distinct words in their last 60%), while clean loops at the cap gave a normal
grad norm (steps 2, 16, 74: 0.26-0.36). Under `correct` these rollouts keep a negative advantage (step 81:
-1.05 -> -0.53, step 84: -1.70 -> -1.45, step 88: -1.75 -> -1.42). The token probabilities under the trainer
were not measured (needs a GPU job that scores these rollouts with the checkpoints).

**Check 3: length of correct answers (sync).** 16,257 correct answers: median 411 tokens, 99th percentile
2,360, maximum 51,605.

| Cap | Correct answers above it | Rollouts above it | Groups that lose every correct answer |
|---|---|---|---|
| 4,096 | 46 (0.28%) | 291 | 5 |
| 8,192 | 8 (0.05%) | 95 | 1 |
| 16,384 | 3 (0.02%) | 36 | 0 |
| 32,768 | 1 | 21 | 0 |

**Staleness (problem 4) under `correct`.** Unchanged: rollouts 2+ steps old carry 46% of the weight in async
steps 2-20 as run and 45% under `correct`.

**Check 4 (per-sequence ratio statistics): not done.** No log has per-sequence log-prob ratios; it needs a
run that logs them.

## Async run with `applies_to: correct` (20261214-141217, job 24484593): same collapse, later

Read on 2026-12-14 at step 34 of 88, job still running. From `metrics.csv` and the rollout log on LUMI;
scripts in `tmp_analysis/` of the LUMI clone (`weights.py`, `stale.py`, `netpush.py`, `top.py`). Only change
against the 2026-12-08 async run: `length_penalty.applies_to: correct`.

"Foreign word" = a reply of at most 4,096 tokens with a Latin Extended-A or Cyrillic letter when the prompt
has none. It catches single stray words in otherwise fluent English, which the gibberish score above (30% of
a 300-character window) does not. Healthy steps: 0-2% of replies.

- **The fix worked as designed.** No all-wrong group had a nonzero advantage in any step.
- **It bought about six steps and a better stretch.** KL, entropy and reward followed the sync run through
  step 29 (KL 0.030 against 0.020, entropy 0.53 against 0.46); raw reward 0.15-0.33 in steps 19-29. Then
  entropy 0.82, 1.11, 2.22 at steps 30-32 (the 2026-12-08 run passed 2 at step 26), reward 0.14 at 33-34.
- **The text went first.** Foreign-word replies per training step: 8-10 of ~490 at steps 22-25, then 25, 55,
  52, 79, 126, 168, 233, 315, 338 at steps 26-34. Trainer entropy was still 0.5-0.7 through step 29.
- **The sync run has the same disease.** Foreign-word replies there: 0-10 of ~510 per step through step 70
  (15 at step 65), then 16, 29, 40, 50, 75, 81 at steps 71-76 and 55-102 (11-20%) through step 88. Reward
  did not fall (0.33 at step 88), which is why it was read as clean. So the
  collapse is not specific to async; async reaches it about 3x sooner. Exports `global_step_80` and
  `global_step_88` of the sync run are from the affected stretch.
- **What was left in the updates.** Rollouts over 4,096 tokens: 0.2-11% of rollouts, 0-50% of the weight per
  step before step 30 (median about 20%; the three heaviest steps, 20-22, at 39-50%). Rollouts 2+ steps old:
  about 14% of rollouts, 27-66% of the weight in most steps. One 31,053-token loop was 17% of step 28.
- **The reward resists the foreign words only weakly.** Short replies with one are judged correct in 16-32%
  of cases against 27-45% for clean ones (steps 26-34), with mean reward of the correct ones 0.5 against
  0.8. They still went from 5% to 73% of replies in eight steps.
- **Not the discriminator: the net push.** Token-weighted mean advantage (sum of advantage x tokens over
  tokens) is negative in most steps of every run, and more so in the sync run (push down / push up 1.5-2.0)
  than in this one before the collapse (1.26).

Not established: which of problems 2, 3, 6 (shared by all three runs) starts it, and why async is faster.

## Three runs compared (2026-12-16)

Full logs of all three runs; tables and scripts in `~/so_openq_lumi_logs/analysis3/` (`build.py`, `leak.py`,
`hazard.py`). Where this section disagrees with the ones above, this one is right.

**Metric correction.** `policy_entropy`, `policy_kl`, `clip_ratio` and the log-prob diff average over all
microbatches, padding ones (value 0) included. Multiply by
`num_microbatches / (num_microbatches - num_padding_microbatches)`. The "2x with one microbatch" effect disappears.
The loss itself is not affected. Corrected entropy:

| Run | Flat near 0.8 until | Then |
|---|---|---|
| async 1 (penalty on all) | step 13 | 0.96 at 14, 1.3 at 20, 3.3 at 26, 6.7 at 31 |
| async 2 (penalty on correct) | step 25 | 0.88 at 26, 1.2 at 30, 2.2 at 32, 3.4 at 34 (cancelled during 35) |
| sync | never rises | falls to 0.5-0.6 by step 45, still there at 88 |

**The first symptom is a leak from the tail of the vocabulary.** Stray words (non-English script or letters, not in
the prompt) per 10,000 generated tokens, replies up to 4,096 tokens, by generation step: about 0.1 in every healthy
step. Async 1 rises from step 14-16, async 2 from 21 (0.2, then 1.8 at 25, 7 at 29, 36 at 34), sync from 70 (0.3,
then 4.3 at 75), where it stays at 2.5-5 through 88. In async 2 this is 5 steps before the entropy. The words are
nearly all different (sync 78-88: 2,456 distinct of 2,637), so no word is being learned.

**The runs share this first stage only in part** (`compare.py`, replies up to 4,096 tokens; "derails" = under 80% of the
60 words after the first stray one are known words):

| Run, generation steps | Replies with a stray word | Stray places that are one word | Derails |
|---|---|---|---|
| sync 74-88 | 13-15% | 79-82% | 3% |
| async 2, 21-24 | 1.8% | 86% | 0% |
| async 2, 25-27 | 8.5% | 65% | 5% |
| async 2, 30-32 | 47% | 53% | 13% |
| async 1, 16-19 | 1.7% | 39% | 10% |
| async 1, 28-30 | 23% | 24% | 84% |

Sync and the start of async 2 look alike: one wrong word, then fluent text. Async 1 differs from the start: whole
foreign passages, and entropy up at step 14, before the words. Sync never reached the second stage within 88 steps.
All sync examples: `sync_stray_words.txt` in the repo root (picked by script and letters, not by probability).

**What does not explain the start.** One dominant rollout: in async 2 steps 21-27 the heaviest is at most 11% of the
update. Net push: -0.01 there. The all-wrong-group penalty: absent in async 2.
In sync, single 61,440-token rollouts were 43-51% of steps 60, 66, 68 and 71, just before its leak.

**Reward.** A stray word costs little: async 2 steps 25-27, advantage of such replies 24 positive, 80 zero, 31
negative, net weight upward. In the other phases the net weight on them is downward, and the leak still grows.

**Band.** `rollout_is` with (0.8, 1.2) drops 1.6-1.7% of tokens at step 1, with no staleness at all. IcePop's default
[0.5, 5] drops 0.1-0.2%, and its [0.5, 2] "immediately destabilizes training" (arXiv 2510.18855, section 9,
Ring-mini-2.0, a MoE). Ours also drops corrective updates; `dppo` (in the pinned SkyRL) does not.

**Against blaming the band alone.** `rollout_is` is GLM-5's async loss (2602.15763, checked), and GLM-5 reports that it
boosts stability. GLM-5 also discards every sample whose oldest weights are too stale; we do not, and rollouts 2+ steps
old carry 40-46% of the update weight in both async runs before the collapse.

**Closest sources** (quotes re-read 2026-12-16): CWM 2510.02387 section 5.2 (32B dense, async GRPO: rejects any rollout
with a rare, low-probability token); ZAYA1-8B 2605.05365 appendix E (same symptom; min-p 1e-5); DeepSeek-V3.2 2512.02556
section 3.1 (top-p plus replayed mask "preserves language consistency"); DVP 2512.23087; DPPO 2602.04879;
Nemotron-Cascade 2512.13607 table 10 and section 4.3 (sequence-level loss, code-switch penalty).

**Not established:** which async part (band, staleness) makes it start about 50 steps sooner. No log has per-token
log-probs, so the probability of the stray tokens was not measured.

## References

`[checked]` = quoted claims re-read in the source on 2026-12-10. All others: research pass only.

1. MiniMax-M1, arXiv 2506.13585, sections 3.2 and 5. https://arxiv.org/html/2506.13585 `[checked]`
2. Wang, "The Dark Room in the Reward Channel", arXiv 2607.21273 (unreviewed, single author).
   https://arxiv.org/abs/2607.21273 `[checked: abstract, introduction; later sections only as a summary]`
3. verl issue #8250, "Actor entropy explosion followed by collapse in async multi-turn tool-use RL" (27B,
   async, token-mean, temperature 1.0, lr 5e-7: entropy 0.51 -> 0.60 over 24 steps, then explosion within
   8; no root cause). https://github.com/verl-project/verl/issues/8250 `[checked]`
4. Liu et al., "Understanding R1-Zero-Like Training" (Dr. GRPO), arXiv 2503.20783.
   https://arxiv.org/abs/2503.20783
5. "Tricks or Traps? A Deep Dive into RL for LLM Reasoning", arXiv 2508.08221.
   https://arxiv.org/abs/2508.08221
6. Li et al., "Jointly Reinforcing Diversity and Quality in Language Model Generations", arXiv 2509.02534.
   https://arxiv.org/abs/2509.02534
7. DAPO, arXiv 2503.14476. https://arxiv.org/abs/2503.14476
8. Cui et al., "The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models",
   arXiv 2505.22617. https://arxiv.org/html/2505.22617
9. CE-GPPO, arXiv 2509.20712. https://arxiv.org/html/2509.20712v4
10. Zhang et al., "Negative Preference Optimization", arXiv 2404.05868. https://arxiv.org/html/2404.05868
11. Zhu et al., "The Surprising Effectiveness of Negative Reinforcement in LLM Reasoning",
    arXiv 2506.01347. https://arxiv.org/html/2506.01347
12. "VL Norm" / ΔL normalisation, arXiv 2509.07558 (unreviewed). https://arxiv.org/abs/2509.07558
13. "Content Clipping", arXiv 2612.12169 (unreviewed, December 2026). https://arxiv.org/abs/2612.12169
14. ScaleRL, arXiv 2510.13786, appendix A.15. https://arxiv.org/html/2510.13786v1
15. OLMo 2, arXiv 2501.00656, section 3.1. https://arxiv.org/html/2501.00656
16. AReaL, arXiv 2505.24298. https://arxiv.org/html/2505.24298
17. INTELLECT-3, arXiv 2512.16144, https://arxiv.org/html/2512.16144; Prime Intellect "Async RL" glossary,
    https://primeintellect.ai/rl-glossary/async-rl; IcePop / Ring-1T, arXiv 2510.18855.
18. SkyRL docs: https://docs.skyrl.ai/docs/tutorials/fully_async and
    https://docs.skyrl.ai/docs/algorithms/off_policy_correction
19. Liu, Li et al., "When Speed Kills Stability: Demystifying RL Collapse from the Training-Inference
    Mismatch". https://richardli.xyz/post/rl-collapse-training-inference/
20. Qi et al., "Defeating the Training-Inference Mismatch via FP16", arXiv 2510.26788.
    https://arxiv.org/html/2510.26788
21. PipelineRL, arXiv 2509.19128. https://arxiv.org/html/2509.19128v2
22. Magistral, arXiv 2506.10910. https://arxiv.org/html/2506.10910
23. DeepSeek-R1, arXiv 2501.12948. https://arxiv.org/abs/2501.12948
24. Skywork-OR1, arXiv 2505.22312; SimpleRL-Zoo, arXiv 2503.18892; Open-Reasoner-Zero, arXiv 2503.24290;
    Archer, arXiv 2507.15778.
25. AReaL issue #1970. https://github.com/areal-project/AReaL/issues/1970
26. Kimi k1.5, arXiv 2501.12599 (length penalty computed within the group, warmed up).
27. "Beyond Precision: ... Simple LR Scheduling Fixes It", arXiv 2602.01826.
    https://arxiv.org/html/2602.01826v1
28. PACE, arXiv 2609.36830 (unreviewed). https://arxiv.org/abs/2609.36830
