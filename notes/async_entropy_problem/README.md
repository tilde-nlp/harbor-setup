# Async RL runs collapse into gibberish

Written 2026-12-16. Runs: `so_openq_points`, TildeOpen 30B, GRPO with an LLM judge as the reward, on LUMI.

- **This file:** what happened, what we know and what we don't.
- [opinions.md](opinions.md): what papers, reports and issue threads say about it, with links.
- [language_slips.md](language_slips.md): why the model slips into other languages, and when it is just noise.
- [examples.md](examples.md): real replies from all three runs.

## In short

Both async runs collapsed into multilingual gibberish: foreign words spread through the replies and entropy shot up.
The sync run shows the first symptom too, from step 70, but did not collapse in its 88 steps.

The best explanation so far is that we sample at temperature 1.0 from the whole vocabulary, so very unlikely tokens
sometimes get picked, and training makes that more frequent instead of less. This fits the logs and several
reports, but **it is not proven**: our logs don't store token probabilities.

## The three runs

| | Async 1 | Async 2 | Sync |
|---|---|---|---|
| Run id | `20261208-142906` | `20261214-141217` | `20261203-181914` |
| Length penalty | all replies | correct replies only | all replies |
| Loss | `rollout_is`, band 0.8-1.2 | same | `regular` |
| Stray words start rising | step 14-16 | step 21 | step 70 |
| Entropy starts rising | step 14 | step 26 | never |
| End | cancelled at step 42, gibberish | cancelled at step 34-35, 66% of replies affected | finished, 11-19% of replies affected |

Shared: 64 prompts x 8 samples, one update per step, lr 3e-6, KL coefficient 0.001, `token_mean` loss, advantages
divided by the group's std, temperature 1.0 with no top-p, top-k or min-p, cap of 61,440 tokens.

## How it developed

Share of replies with a stray word / policy entropy:

| Step | Async 1 | Async 2 | Sync |
|---|---|---|---|
| 10 | 0.8% / 0.77 | 0.4% / 0.73 | 0.8% / 0.78 |
| 15 | 1.0% / 0.94 | 0.6% / 0.76 | 0.8% / 0.81 |
| 20 | 3.4% / 1.30 | 0.0% / 0.65 | 0.6% / 0.69 |
| 25 | 13.6% / 2.22 | 5.6% / 0.75 | 0.6% / 0.75 |
| 30 | 23.9% / 5.72 | 38.2% / 1.20 | 0.0% / 0.71 |
| 34 | 38.8% / 5.46 | 66.5% / 3.43 | 0.2% / 0.67 |
| 70 | | | 1.4% / 0.63 |
| 75 | | | 14.5% / 0.61 |
| 80 | | | 15.6% / 0.65 |
| 88 | | | 12.4% / 0.50 |

*Replies up to 4,096 tokens, by the step that generated them; entropy of the training step with the same number.
"Stray word" = wrong script or letters, see [examples.md](examples.md).*

**The entropy here is corrected.** SkyRL averages in empty padding microbatches as zeros, so the logged value is too
low. Multiply `policy_entropy`, `policy_kl` and `clip_ratio` by `num_microbatches / (num_microbatches - num_padding_microbatches)`.

## Do sync and async fail the same way?

Only at the start.

- **Sync:** one wrong word, then the reply carries on in normal English. 3% of affected replies go bad afterwards.
- **Async 2:** starts like sync (steps 21-24), then whole foreign passages appear and entropy rises.
- **Async 1:** foreign passages and broken English from about step 16, right after entropy starts to rise.

We can't tell whether sync would have collapsed after step 88.

## What we know

- **The leak is there from the start.** Even steps 1-10 have a stray word in about 0.6% of replies. Training
  raises the rate; it does not create the problem.
- **No particular word is being learned.** In late sync, 2,456 of 2,637 stray words were different.
- **What grows is mostly noise, not reasoning in another language.** In samples I read, about 40% of the stray words
  fit their sentence in healthy steps, but only about 5% after the rise. See [language_slips.md](language_slips.md).
- **The reward barely notices.** In async 2, steps 25-27, 135 replies had a stray word: 24 got a positive advantage, 80
  got zero, 31 got a negative one. Accuracy was still rising then (34% in steps 26-30), so it is no early warning.
- **The length penalty was not the root cause.** Limiting it to correct replies delayed the collapse by some steps.
- **One giant reply is not needed.** Before async 2 broke, the heaviest reply was at most 11% of an update. In sync,
  though, single 61k-token loops were 43-51% of steps 60, 66, 68 and 71.
- **Old rollouts weigh a lot in async.** Replies 2 or more steps old carry 40-46% of the update before the
  collapse. `max_staleness_steps: 1` only logs a warning; nothing is dropped.
- **Our loss band is narrow.** It ignores every token whose probability moved by more than 20%, including ones where the
  update would pull the model back. That is 1.6-1.7% of tokens already at step 1.
- **KL does not mark the danger point.** It was about 0.01 when the leak started in async 1, 0.02 in async 2 and
  0.11 in sync.

## What we don't know

1. **Are the stray words really low-probability tokens?** Scoring the sync replies with the step 70 and 80 exports
   would show it. Needs a GPU job.
2. **Why does async get there about 50 steps sooner?** Stale rollouts and the narrow band are the two suspects. No run
   separates them.
3. **What makes the leak grow?** Sources disagree: rewarded replies that contain such words, or the push away from wrong
   replies. See [opinions.md](opinions.md).

## Options for the next run

Already prepared: `configs/single_step/so_openq_points_async_from20_bs128.yaml` continues async 2 from step 20
with twice the batch and the KV cache cleared at every weight sync. It leaves sampling, the loss band and the handling of
old rollouts as they were, so it does not test the suspects above.

| Change | What it addresses | Catch |
|---|---|---|
| `min_p: 1e-5` | unlikely tokens are never sampled | the trainer does not apply the same cut, and our SkyRL version can't replay it. Two sources warn about that mismatch |
| `policy_loss_type: dppo` | never blocks updates that pull the model back | not enough alone: ZAYA1 trained with it and still saw such tokens |
| `max_generate_length: 8192` | long loops, and the oldest rollouts | cuts 23 of 4,508 correct answers (async 2) |
| Drop rollouts that are too old | stale updates | new code; favours short replies |
| Drop or penalise replies with stray tokens | the leak itself | new code; a penalty can cost accuracy |
| `lr: 1e-6` | everything, by going slower | may only delay the collapse |

My suggestion is the first three together, since they need only config changes. That tests whether the collapse can be
stopped, not which change stopped it. **Watch stray words per 10,000 tokens**: about 0.1 is healthy, and in async 2
it rose 5 steps before entropy.

## More detail

- [../SO_OPENQ_TRAINING_PROBLEMS.md](../SO_OPENQ_TRAINING_PROBLEMS.md): full analysis. Its section "Three runs compared"
  overrides the earlier ones.
- `~/so_openq_lumi_logs/analysis3/`: scripts and tables behind the numbers here (local, not in git).
