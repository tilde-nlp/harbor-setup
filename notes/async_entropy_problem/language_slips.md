# Why does the model slip into other languages?

Written 2026-12-16. Back to the [summary](README.md). ✅ = quoted passage or abstract re-read in the source.

## In short

There are **two different effects**, and they look alike only on the surface:

1. **Language mixing.** The model has the right idea but says it in another language: "in ⟦Плоскости⟧" ("plane") in a
   sentence about 1+1 dimensions. This is a known habit of multilingual models. Ours does it from the first RL steps on.
2. **Vocabulary noise.** An unrelated word lands in the sentence: "(i.e., Q² = 0) such ⟦місто⟧, that both" ("city"). These
   look like near-random picks from the whole vocabulary.

**RL mostly increases the second one.** So the collapse is not the model "thinking in Russian". The words are foreign
mainly because about a third of our vocabulary is.

## What our replies show

I read random samples and judged whether each marked word fits its sentence.

| Sample | Clearly fits | Read |
|---|---|---|
| Sync, steps 1-69 (healthy) | about 40% | 57 |
| Sync, steps 70-88 | about 5% | 80 |
| Async 2, steps 21-27 | about 6% | 50 |

*One reader, rough judgement. Counting doubtful cases, late sync is nearer 12%.*

**Fits the sentence:**
- "the ⟦хиперзарядное поле⟧ B acquires a vacuum expectation value" (hypercharge field)
- "π system (e.g., from alkenes, carbonyls, ⟦烯⟧ bases" (alkene)
- "unless the phone re-⟦калибрует⟧ the sensor" (calibrates)
- "Ultimate Tensile Strength × ⟦окружности (или площади сечения⟧)" (or cross-section area)

**Does not fit:**
- "Hence ⟦уништи⟧ the top string breaks" (destroy)
- "instead ⟦најпрежение⟧, the fibre is the gauge orbit space"
- "Therefore ⟦jauniešu⟧, NaHCO₃ can react" (of young people)
- "because the seesaw is only ⟦художника⟧?" (of the artist)

### Three signs that the late words are noise

**1. They are spread over the whole vocabulary.** In late sync, 1,042 of 1,086 stray words start with a different token, and
rare tokens turn up almost as often as common ones. In steps 1-69 they lean towards common tokens.

**2. English noise appears too.** "Therefore NameNode the voltage across the resistor", "Therefore ⟦МВД⟧ answer is toilet". Only about 32% of the vocabulary has
foreign letters, so if the picks are random, our count misses most of them.

**3. Many land where the next token should be obvious.** After "However", "Therefore" or "Thus" the model nearly always writes a comma.
In sync, steps 70-88, stray words are 20-36 times over-represented right after those words. In steps 1-69 they are not.

| Sync, steps | Comma after a connective | Stray word there |
|---|---|---|
| 1-30 | 84-87% | 0.0-0.1% |
| 61-69 | 98% | 0.0% |
| 72-73 | 96% | 0.2% |
| 77-80 | 93% | 1.1% |
| 85-88 | 92% | 1.0% |

So training first made the comma almost certain, then that certainty broke down at step 70. Async 2 shows the same from
step 25, and faster: 92% down to 46% by steps 31-32. In async 1 the comma also goes, from step 14, but mostly to plain English words.

**This is a cheap early check for new runs:** it needs only the reply text. Why the comma breaks down is not known.

## Why multilingual models mix languages

**They think in shared concepts and pick the language late.**
- ✅ [2402.10588](https://arxiv.org/abs/2402.10588) (Llama 2): middle layers already hold the right meaning. Only the last layers move it into
  the right language.
- ✅ [2511.10840](https://arxiv.org/abs/2511.10840): same picture in models trained on different language mixes. A small set of late features
  decides the language, and changing them swaps the language.
- ✅ [2505.16538](https://arxiv.org/abs/2505.16538): wrong-language words come from "transition failures in the final layers".

So if the last step slips, you get the right word in the wrong language. That is effect 1.

**Sampling makes it worse.**
- ✅ [2406.20052](https://arxiv.org/abs/2406.20052), the main study of "language confusion": it happens when many tokens are possible and the
  distribution is flat. "Higher T encourages language confusion". Base models are more prone to it.
- ✅ [1904.09751](https://arxiv.org/abs/1904.09751): the tail is tens of thousands of unlikely tokens that are "over-represented in the aggregate".
  Each is rare, but together they get picked. That is effect 2.

**Normal training never forbids it.**
- ✅ [2505.19116](https://arxiv.org/abs/2505.19116): training rewards the right token but never explicitly penalises mixing. Models in their study did not
  tell clean text from mixed text. Adding a penalty fixed it.
- Our judge behaves the same way: mixed replies can still get full reward.

**Some languages are favoured by the output layer.**
- ✅ [2510.17555](https://arxiv.org/abs/2510.17555) (Qwen team): tokens of big languages have larger output embeddings, so they win too often. The right
  token was usually still in the top 5.
- **This does not explain our case.** In TildeOpen, Cyrillic and special-letter tokens have *smaller* embeddings than plain Latin ones (1.18 and
  1.12 against 1.28), and 80 steps of training changed no token's size by more than 0.2%.

## Does RL cause it?

It can, but the papers describe effect 1, not effect 2.

- ✅ [2507.15849](https://arxiv.org/abs/2507.15849) (Chinese-English): RL with checkable rewards is "the critical training stage that leads to language
  mixing". There it helped: forbidding it cost 5.6 points on MATH500.
- ✅ [2505.14815](https://arxiv.org/abs/2505.14815): reasoning models mix more on harder questions and in STEM subjects. Ours are physics and chemistry.
- ✅ [2506.05850](https://arxiv.org/abs/2506.05850): RL pulls reasoning towards the model's dominant language. For English prompts that would mean *less* mixing,
  so it does not explain ours.

## What is special about TildeOpen

✅ From its paper, [2603.08182](https://arxiv.org/abs/2603.08182):
- it covers 34 European languages, and is trained to treat them equally;
- the first 7.5% and the **last 25%** of pretraining show all languages equally often;
- the tokenizer gives the focus languages a similar share, in 131,072 tokens.

My reading, not tested: in an English-heavy model, random noise would mostly look like odd English. In ours it
shows up as Ukrainian, Latvian or Turkish, so it is **easier to see, not necessarily worse**.

## What this means for a fix

| | Language mixing | Vocabulary noise |
|---|---|---|
| Harm | small, sometimes helpful | this is what grows before the collapse |
| `min_p` | helps only if the foreign word is very unlikely | the direct fix |
| Penalty for mixed-language replies | works, can cost accuracy | punishes the symptom, and misses English noise |

That makes `min_p` a better first try than a language penalty.

**Still unproven:** we infer noise from how the words look. Scoring late sync replies with the step 60 and step 80 exports would show the
real probability of each stray word and of the comma it replaced.

*Scripts: `comma.py`, `sample_late.py`, `sample_early_vs_late.py` in `~/so_openq_lumi_logs/analysis3/` (local).*
