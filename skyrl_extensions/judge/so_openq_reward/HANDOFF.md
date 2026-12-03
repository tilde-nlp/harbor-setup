# so_openq reward: handoff

> **In harbor-setup.** The package files are copies of the export, unchanged except for (1) `stop_correctness_early` (settings.py, reward.py): the correctness runs stop at the first that is not correct; (2) for the rollout log only: a judge may return (content, meta) and meta is kept in the try log (judge.py), and each chunk records its [start, end) (chunks.chunk_ranges, reward.py). (3) five extractor switches, all off by default (settings.py, extract.py docstring, config keys of the same names in `judge.reward`): `dparen_final_close`, `placeholder_no_answer`, `near_miss_fallbacks` (near misses only when neither the requested format nor the fallback gives an answer; also bold with an odd number of `**`, paired from the end), `answer_is_sq_any_case`, `bold_at_end`; the output carries `answer_rule` (which rule produced the answer), logged as `answer_format.rule`; (4) `partial_credit` (0 = off, below 0.1): a wrong answer gets partial_credit × stated / points of the first correctness run (`points_stated`, `points_total`, logged as `partial`). (5) judge call handling, all off by default: `chunks_after_first_correct` (chunk calls start once correctness run 1 says correct, alongside runs 2 and 3, and are cancelled if a later run says not correct; same rewards), `no_retry_on_length` (a reply cut at max_tokens fails the call without a retry, unless it is garbage); the output carries `cancelled_calls` and `judge_wall_seconds` (first judge call to last result). (`reasoning_failed_highest_bin` was removed: a failed chunk call is a failed call like any other.) (6) judge replies, all off by default (settings.py, judge.py): `stream_repetition_check` (each reply is streamed; every `repetition_check_chars` (300) characters the precheck's rule, `precheck.repeat_run`, runs on the reasoning and the reply received so far, nothing stripped, so a run of spaces or newlines counts; when it fires the request is cancelled and the try is garbage: always retried up to `attempts`, also at max_tokens), `call_timeout_s` (per try: cancelled, retried once, then the call fails), `correctness_max_tokens` / `chunk_max_tokens` (per call type), `failed_call` (`zero` / `neutral`: read by harbor-setup's trainer hook, not by this package); each try records `ended` (repetition, timeout, max_tokens), the output counts them in `ended`. The paths below are those of the original export folder. In this repo:
> - package: `skyrl_extensions/judge/so_openq_reward/`; import it as `skyrl_extensions.judge.so_openq_reward`.
> - tests and their data: `checks/tests/so_openq_reward/`. Run them from the repo root:
>   `python -m unittest -v checks.tests.so_openq_reward.test_reward_cases checks.tests.so_openq_reward.test_parity`,
>   or all of them, including the env test, with `./check.sh selftest -k so_openq`.
> - data: `data/so_openq_step2v4/` (paths.data, not in git). Build the rows with `python -m skyrl_extensions.judge.dataset so_openq`.
> - the reward in training: judge `so_openq` (`skyrl_extensions/judge/judges.py` SoOpenQ, run by `env.py`). The endpoint, model and sampling settings come from the config's `judge:` section (JUDGE_* variables), not from `JudgeSettings.from_env`. Config: `configs/single_step/so_openq_points.yaml`.

This is a self-contained copy of the so_openq reward from `answer_points` (2026-12-02). It has:
- the precheck;
- the answer extractor;
- the science_v3c correctness check;
- the science_chunks_v2 chunk (reasoning) check;
- the evidence check, issue merging, n, the bins and the final reward.

It is one Python package with one entry function. It has no paths, hosts, ports, GPU ids or keys in it: the judge endpoint and model name are settings.

```
so_openq_reward/            the package
  __init__.py               ascore, score, final_reward, OpenAIJudge, JudgeSettings, RewardSettings
  reward.py                 entry function ascore(): the whole pipeline, and final_reward()
  settings.py               RewardSettings, JudgeSettings (every default; the open decisions are marked OPEN)
  precheck.py               repetition precheck (science_v2 rule)
  extract.py                answer extractor (extract_v2 + Step 1 helpers)
  question.py               question text = last user message without its instruction paragraphs
  instruction_templates.json  the 209 instruction paragraphs (Step 1 rule, from data/so_openq.step2v4.all.jsonl)
  correctness.py            science_v3c: prompt, schema, code check, correct()
  chunks.py                 science_chunks_v2: prompt, schema, chunking, valid/invalid issues
  evidence.py               evidence check (v3c) and evidence location
  severity.py               issue merging, n (per chunk or per window), bins
  judge.py                  judge interface, OpenAIJudge, one checked call with retries
data/
  so_openq.step2v4.kept.jsonl   5,686 rows: the training set (rows carry points_final)
  so_openq.step2v4.all.jsonl    6,315 rows: kept + dropped (drop_reason), for reference
tests/
  test_reward_cases.py      reward table + end-to-end cases with scripted judge replies (no judge)
  test_parity.py            replays the stored Thinklite replies for 41 rollouts, checks all 123 rewards
  data/rollouts.jsonl       the 41 rollouts (uuid, step, response)
  data/thinklite_replies.jsonl  276 stored Thinklite-27B replies (3 correctness + 3 chunk runs per rollout)
  data/expected.jsonl       per rollout: question, points, answer, format, precheck, correct runs, n, reward
requirements.txt
```

## What each part does

The reward is computed in these steps. Steps 1 and 2 can end it early, with no judge calls.

| step | part | what happens |
|---|---|---|
| 1 | **precheck** (`precheck.py`) | Trailing `<\|endoftext\|>` / `<\|assistant\|>` are stripped first. If a 1–10 character pattern repeats back to back over ≥ 200 characters, R = 0 and no judge is called. |
| 2 | **extractor** (`extract.py`) | On the cleaned response, find the row's `answer_format`, taking the **last** opening marker. If it isn't there, fall back to `\boxed{}` or `<final_answer>…</final_answer>` (whichever ends later) and set `format_ok = False`. If neither is found, there is no answer: R = 0 and no judge is called. A marker that doesn't close properly counts as no match; the extractor never falls back to an earlier match. `((X))` also accepts `( (X) )`. |
| 3 | **correctness** (`correctness.py`) | `correctness_runs` calls (default 3), all with the same prompt. Input: the question, the numbered `points_final` and the extracted answer only. A run is correct if every point is "stated". The runs are combined by `correctness_rule` (default `all`: correct in every run). If a reply's evidence for a stated or contradicted point is not found in the answer, the call is retried. |
| 4 | **chunk check** (`chunks.py`) | Runs only if the answer is correct, unless `check_chunks_when_wrong` is set. Special tokens are removed, then the response is cut into chunks of ≤ `chunk_chars` at the last `\n\n` before the limit. There is one call per chunk; the input is the question and the chunk, with no reference answer and no verdict. The judge reports issues of 7 kinds and is not told which kinds count. An issue is valid if its evidence is found in the chunk (v3c evidence check); invalid issues are logged and never retried. |
| 5 | **n** (`severity.py`) | Only valid issues of the major kinds count: `wrong_fact`, `wrong_step`, `invented`, `unreadable`. Each is located in its chunk, and issues whose evidence overlaps are merged and counted once. With the window off, n is the largest count in one chunk. With `window_chars` = W, n is the largest count whose evidence starts inside any W-character window of the whole response. Minor kinds (`wrong_side_remark`, `slip`, `false_action_claim`) are logged only. |
| 6 | **reward** (`reward.final_reward`) | See the formula below. |

```
R = 0                                    precheck fires, or no answer
R = failed_call_reward (0)               any judge call still invalid after `attempts` (3) tries
R = 0                                    answer not correct
R = max(0, bin(n) - format_penalty * (not format_ok))   otherwise
bins (default): n = 0 -> 1.0 | 1-2 -> 0.8 | 3-5 -> 0.65 | 6+ -> 0.5;   format_penalty = 0.1
```

Possible values with the defaults: 1.0, 0.9, 0.8, 0.7, 0.65, 0.55, 0.5, 0.4 and 0.

Judge calls per response:
- 0 if the precheck fires or there is no answer;
- 1 to 3 if the answer is wrong: the correctness runs stop at the first that is not correct (`stop_correctness_early`, added in harbor-setup; False = all 3, as in the analysis);
- 3 + number of chunks if the answer is correct.
- On the 41 parity rollouts: 1.66 calls per rollout on average (3.17 with all 3 runs), with the same rewards.

A chunk is at most 16,000 characters. On the 42 analysed rollouts, 38 were a single chunk.

## Entry function

```python
from so_openq_reward import ascore, OpenAIJudge, JudgeSettings, RewardSettings

judge = OpenAIJudge(JudgeSettings(base_url="http://<vllm host>:<port>/v1", model="Sparset/Thinklite-27B"))
# or: JudgeSettings.from_env()  reads SO_OPENQ_JUDGE_URL, _MODEL, _API_KEY, _TEMPERATURE, ... (see settings.py)
out = await ascore(row, response, judge, RewardSettings())       # inside async code
out["reward"]                                                     # float (or None if failed_call_reward=None)
```

- `ascore(row, response, judge, settings=None)` is the entry. `score(...)` is the same call made synchronously; don't use it inside a running event loop.
- `judge` can be any object with `async complete(messages, response_format) -> str`, where the string is the reply content. `OpenAIJudge` is one such object for an OpenAI-compatible (vLLM) endpoint. Share one judge object, so one HTTP client, across all rollouts.
- The correctness runs are made one after another (stopping early, see above), then the chunks run concurrently. With `stop_correctness_early=False` the correctness runs also run concurrently.

`out` contains:

| field | meaning |
|---|---|
| `reward`, `reason` | the reward; `reason` is `precheck`, `no_answer`, `failed_call`, `wrong` or `ok` |
| `precheck` | `{fired, repeat_chars, repeat_unit}` |
| `requested_format`, `answer`, `format_ok`, `matched_format` | extractor result |
| `correct`, `correct_runs`, `correctness` | combined verdict, per-run verdicts, per-run point statuses (evidence, explanation, status) |
| `n_chunks`, `chunks` | per chunk: `chars`, `status`, `n_major_raw`, `n_major_merged`, `n_minor` |
| `issues`, `invalid_issues` | valid issues (`evidence`, `kind`, `correction`, `chunk_idx`, `major`); dropped ones with `invalid_reason` |
| `n`, `n_measure`, `bin` | n, `chunk` or `window W`, the bin label |
| `failed_calls`, `judge_calls`, `judge_log` | which calls failed, number of calls, every try's reply and error |

## Fields a dataset row must carry

These are the rows of `data/so_openq.step2v4.kept.jsonl`, as they are.

| field | used for |
|---|---|
| `prompt` | chat messages (or a str). The last user message is the question source. |
| `answer_format` | the requested format: `boxed`, `final_answer_tag`, `final_answer_paren`, `answer_paren`, `answer_sq`, `answer_is_sq`, `pipes`, `angle`, `dparen` or `bold`. Any other value means only the fallback is searched, and with `format_ok = False`. |
| `points_final` | list of str: the points the answer must state (Step 2 v4). Falls back to `points` if absent. In the kept file the two differ in 766 rows, so use `points_final`. |
| `question` | optional. If present it is used as is. Otherwise the question is the last user message with its instruction paragraphs removed (`instruction_templates.json`). This reproduces the Step 2 question for all 6,315 rows. |
| `uuid` | optional, only copied into the output |

`response` is the full completion as a string. Trailing or embedded special tokens are fine.

## Judge settings (`JudgeSettings`, the values used for every Thinklite run)

| setting | value |
|---|---|
| model | `Sparset/Thinklite-27B` (served with vLLM v0.24.0) |
| temperature | 0.6 |
| top_p | 0.95 |
| top_k | 20 |
| reasoning effort | `medium` (sent as `reasoning_effort` in `extra_body`) |
| output token limit | 16,384 per call (reasoning + JSON), sent as `max_tokens` |
| response format | JSON schema of the call's Output model, `strict: true` (vLLM structured outputs) |
| tries per call | 3. A try fails on a request error, a reply that is not valid JSON for the schema, or the correctness code check. |

## Dependencies

- Python ≥ 3.10 (tested on 3.12.3).
- `pydantic` ≥ 2 (tested 2.13.4). Needed by the package and the tests.
- `openai` ≥ 1.40 (tested 2.44.0). Needed only for `OpenAIJudge`. The tests pass with `openai` unavailable.
- Nothing else; the standard library covers the rest. The judge server needs structured outputs (vLLM does).

## Tests

Run them from this folder; they need no judge and no network:

```
python -m unittest -v tests.test_reward_cases tests.test_parity
```

- **test_reward_cases** (13 tests):
  - the reward table, every bin boundary with and without the format penalty;
  - the settings checks;
  - end to end with scripted replies: the precheck and no-answer cases make no calls; fallback format; unknown format; a wrong answer skips the chunk calls; the `all` vs `majority` rule; minor and invalid issues don't count; overlapping issues are merged; n is the max over chunks, and the window measure; retry then success; a failed call gives `failed_call_reward`, including `None`.
- **test_parity** (2 tests):
  - It replays the stored Thinklite-27B replies for the 41 rollouts: 3 correctness runs (science_v3c) and 3 chunk runs (science_chunks_v2) each, so 123 rewards.
  - A reply is found only by the sha256 of the exact request messages and response_format of the original run. So the test also proves that the export builds the same question, points, extracted answer, chunks and prompts.
  - The expected values were computed by `answer_points/scripts/export_testdata.py` from the original code and stored results, not from this package.
  - It also checks that each rollout's question and points come out of the row in `data/`.
- Both were run in the vLLM Docker image with only this folder mounted (read-only, no network, `openai` blocked): 15 tests, OK.

The 41 rollouts are the Step 4 rollouts where gpt-6.2-sol's 2 chunk runs agree. With Thinklite (correct in all 3 runs) and chunk run 1, the rewards are 0.0 ×34, 0.8 ×3, 0.5 ×2, 1.0 ×1 and 0.7 ×1. `expected.jsonl` also carries `sol_correct`. Thinklite's all-3 rule disagrees with sol on two rollouts: step 23 (sol correct, Thinklite not) and step 38 (the reverse).

## Open decisions (settings, current value = default)

| setting | default | notes from the analysis |
|---|---|---|
| `bins` | 0 → 1.0, 1–2 → 0.8, 3–5 → 0.65, 6+ → 0.5 | These are the user's first bins. The alternative proposed from the Thinklite v2 distribution is 0 \| 1 \| 2–3 \| 4+, with example values 1.0 / 0.85 / 0.7 / 0.5. The 7 sol-correct rollouts then fall into those bins as 1 / 2 / 2 / 2, and Thinklite puts 34/41 rollouts in the same bin in all 3 runs. |
| `format_penalty` | 0.1 | subtracted when only the fallback found the answer |
| `correctness_runs`, `correctness_rule` | 3, `all` | Correct in all 3 runs was the best rule vs sol: Thinklite 39/41 (1 false accept, 1 false reject). Majority of 3 got 36/41. |
| `failed_call_reward` | 0.0 | `None` lets the caller drop the sample. No call failed in the stored runs. |
| `chunk_chars` | 16,000 (4,000 tokens × 4) | from science_v2; never tuned |
| `window_chars` | None (off) | 4,000 was tried: ρ with sol 0.86 vs 0.85 per chunk; ρ with length 0.36 vs 0.47 |

Other settings, not open decisions:
- `check_chunks_when_wrong` (False): saves judge calls, and the reward is the same.
- `attempts` (3).
- the precheck numbers (10 / 200).

## Where it came from (answer_points)

| export | original |
|---|---|
| precheck.py | rl-rollgen `configs/judges/science_v2/config.py` (REPEAT_RE, clean) |
| extract.py | `scripts/extract_v2.py` + `scripts/step1_categorize.py` (helpers) |
| question.py, instruction_templates.json | `scripts/step1_categorize.py` (paragraphs, split_prompt, ≥ 17 rows) |
| correctness.py | `configs/science_v3c/config.py` (prompt copied by script, unchanged) |
| chunks.py | `configs/science_chunks_v2/config.py` (prompt copied by script, unchanged) |
| evidence.py | `configs/science_v3c` (evidence_found), `scripts/chunks_window.py` (locate) |
| severity.py | `scripts/chunks_window.py` (window_n with merging), `scripts/chunks_n.py` (bins) |
| judge.py | `scripts/chunks_run.py` / `step3_selfcheck.py` (3 tries) + rollgen `_ask.py` (response_format, parse errors) |
| tests/data | `scripts/export_testdata.py` (stored runs: `out/step4/thinklite-27b`, `out/chunks_v2/thinklite-27b`) |
