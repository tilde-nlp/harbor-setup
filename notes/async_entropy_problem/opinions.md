# What others say about it

Written 2026-12-16. Back to the [summary](README.md).

**How far to trust each entry:** ✅ = the quoted passage was re-read in the source. 🔎 = read by a research agent only, not
re-checked. Most are preprints or company reports, and many claims come without an ablation.

## Short version

- **No source describes our exact case**: a dense 30B model with a judge reward, where sync shows it too.
- **Most agree on the first step:** the gibberish starts with very unlikely tokens being sampled.
- **They disagree on why it grows:** rewarded replies that contain such tokens, or the push away from wrong replies.
- **The most common fix** is to cut off the unlikely tokens when sampling, and to apply the same cut in the trainer.

## Closest cases

**CWM (Meta, 32B dense, async GRPO)** ✅ [2510.02387](https://arxiv.org/abs/2510.02387), section 5.2
Gibberish "can increase later when some successful gibberish trajectories get reinforced". They reject any reply containing a
token that is both rare and very unlikely, which "stopped any increasing gibberish generation". No ablation shown.
They also use no KL term and no division by the group's std.

**ZAYA1-8B (Zyphra, small MoE, async)** ✅ [2605.05365](https://arxiv.org/abs/2605.05365), appendix E
Describes what our sync run shows: short bursts of random tokens that the following text mostly ignores. The most
likely token at that spot was a sensible one, often just "the". They believe it "is likely to reinforce itself as a result of
successful (rewarded) traces". `min_p` 1e-5 cut flagged replies from 19.9% to 0.1%, measured when sampling from a
damaged checkpoint, not in training. For training they recommend giving the trainer the same cut.

**unsloth issue #1672 (1-8B models, GRPO)** ✅ [link](https://github.com/unslothai/unsloth/issues/1672)
Mixed-script garbage that grew during training. The maintainer traced most of it to "vLLM sampling the full
vocabulary": the `min_p` setting was silently dropped. With it working, gibberish went from 8 to 0 and from 34 to 0 of
1,024 replies. We also sample the full vocabulary.

**verl issue #8250 (27B, async, tool use)** ✅ [link](https://github.com/verl-project/verl/issues/8250)
Entropy crept from 0.51 to 0.60 over 24 steps, then exploded within 8. Same shape as ours. No cause found, no replies.

## Why does it start?

**Unlikely tokens are where the trainer and vLLM disagree most.**
- ✅ DVP, [2512.23087](https://arxiv.org/abs/2512.23087): the tail of the vocabulary is "a region of unbounded divergence".
  Qwen3-14B collapsed without a cut; a min-p cut of about 2e-6 in both sampler and trainer kept it stable.
- ✅ [2605.14220](https://arxiv.org/abs/2605.14220): small numerical differences alone "can independently cause training
  collapse".

**A few bad tokens inside good replies do the damage.**
- ✅ STAPO, [2602.15620](https://arxiv.org/abs/2602.15620): about 0.01% of tokens contribute little but get oversized
  updates, because they inherit the whole reply's reward. Masking them kept entropy stable (Qwen3 models).

## Why does it grow?

**View 1: rewarded replies teach it.** CWM, ZAYA1 and STAPO, above.

**View 2: pushing away from wrong replies spreads probability to unlikely tokens.**
- ✅ A3PO, [2512.21625](https://arxiv.org/abs/2512.21625): training on wrong replies only "ultimately leads to
  mojibake output".
- ✅ QAE, [2509.22611](https://arxiv.org/abs/2509.22611): "Entropy explosion is disproportionately driven by
  negative-advantage samples".
- ✅ GTPO, [2508.03772](https://arxiv.org/abs/2508.03772): penalising confident replies shifts the model "toward unlikely
  tokens". KL rises "only after collapse".
- ✅ MiniMax-M1, [2506.13585](https://arxiv.org/abs/2506.13585): long wrong replies build up "disproportionately large negative
  gradients", and text turns garbled. They blame the group-normalised advantage plus token-level loss, which we also use.

**What our logs say:** neither view is confirmed. In async 2, steps 25-27, the net push on affected replies was slightly
upward (view 1). In the other phases it was downward and the leak still grew. A user in the unsloth thread saw the
same: gibberish was "consistently" scored down but became "more and more prevalent".

## Why is async worse?

**Old rollouts.**
- ✅ GLM-5, [2602.15763](https://arxiv.org/abs/2602.15763), section 4.1.2: our async loss comes from here, and they report it
  improves stability. But they also throw away every sample that is "too stale". We don't.
- ✅ Scaling laws for async GRPO, [2607.01083](https://arxiv.org/abs/2607.01083): the longer the gap between weight syncs, the lower the
  learning rate has to be, and collapse time scales as 1 / learning rate. Their Qwen3-8B constant would put collapse near
  step 21 at our 3e-6. That is close to what we saw, but they tested small models with much longer gaps, so it may be chance.

**The narrow band.**
- ✅ IcePop / Ring-1T, [2510.18855](https://arxiv.org/abs/2510.18855), section 9: a band of 0.5-5 was stable, 0.5-2 "immediately
  destabilizes training". Ours is 0.8-1.2. Tested on a MoE model.
- ✅ DPPO, [2602.04879](https://arxiv.org/abs/2602.04879): bands on the probability ratio treat unlikely tokens too harshly. Their mask
  "never blocks updates that move the policy ratio towards one". Available in our SkyRL version.
- ✅ ENTR, [2607.22186](https://arxiv.org/abs/2607.22186): a fixed band drops useful tokens and keeps noisy ones. In their test the share
  dropped by an IcePop-style band grew from 0.07% to 19%.
- ✅ Score centering, [2609.20807](https://arxiv.org/abs/2609.20807): sampler and trainer errors feed each other in a loop, and clipping or
  masking brings part of the drift back. Not in our SkyRL version.

**Stale vLLM cache.**
- ✅ SkyRL issue #2246, [link](https://github.com/skyrl-project/SkyRL/issues/2246): after a weight sync vLLM reused old cache entries, and
  the log-prob gap jumped to 0.87. **Probably not our cause:** our gap stayed near 0.03 until the collapse. The issue also
  says clearing the cache has no effect when vLLM has its own nodes. In our version the code does clear it (read, not run).

## What they recommend

| Fix | Who | Evidence | For us |
|---|---|---|---|
| Cut unlikely tokens (min-p, top-p) | ZAYA1, DVP, unsloth, DeepSeek-V3.2 ✅ | good for sampling; one training test (DVP) | `min_p` is a config change |
| Same cut in the trainer | ZAYA1, DVP, DeepSeek-V3.2 ✅ | DeepSeek: top-p plus this "effectively preserves language consistency", no ablation | not in our SkyRL version |
| Reject replies with rare, unlikely tokens | CWM ✅ | stated only. ZAYA1 found the rule too imprecise for training | new code |
| Penalise mixed-language replies | Nemotron-Cascade, DeepSeek-R1 ✅ | R1: slight loss of quality. Cascade: -1 hurt code RL, so they used 0 there | reward change |
| Sequence-level loss | Nemotron-Cascade ✅ | stable steps 350 -> 550, and 950 with bounded rewards | `loss_reduction: sequence_mean` |
| Drop samples that are too old | GLM-5 ✅ | stated only | new code |
| DPPO instead of a ratio band | DPPO ✅ | controlled tests. ZAYA1 used it and still saw gibberish tokens | config change |
| Less weight on wrong replies | A3PO, QAE ✅ | controlled tests, 7-30B | new code |
| Lower learning rate | scaling laws ✅ | small models | config change; may only delay it |
| Bigger batch | ScaleRL 🔎 [2510.13786](https://arxiv.org/abs/2510.13786) | 8B model | the prepared run doubles it |

Links: [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) section 3.1, [DeepSeek-R1](https://arxiv.org/abs/2501.12948),
[Nemotron-Cascade](https://arxiv.org/abs/2512.13607) sections 4.3 and 6.3.

## Where they contradict each other

- **Cutting the tail can backfire.** ✅ [2610.34044](https://arxiv.org/abs/2610.34044) shows that if only the sampler applies the cut and wrong
  replies outweigh right ones, entropy is pushed **up**. With `min_p` 1e-5 the cut is tiny, so the effect should be small, but we
  haven't measured it.
- **Our loss:** GLM-5 reports it as stable, while IcePop and DPPO give reasons against a narrow band. GLM-5 also drops old samples,
  which could explain the difference.
- **Learning rate and KL:** usually named as the first things to try. But in [verl #2738](https://github.com/verl-project/verl/issues/2738) ✅ a
  user with the same entropy jump had already tried a lower learning rate and a stronger KL penalty, without success.
- **Sequence-level loss:** Nemotron-Cascade needed it only with a weaker reward model. With a stronger one, token-level loss
  was just as good.

## My reading

1. **Most likely start:** sampling the full vocabulary at temperature 1.0. The closest cases all point there, and
   the leak is visible from step 1.
2. **Most likely reason async is faster:** old rollouts, the narrow band, or both. I can't separate them with these runs.
3. **Least certain:** what makes the leak grow. The logs fit neither view fully.
