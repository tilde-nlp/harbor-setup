"""Settings. Every value here is the current default; the ones marked OPEN are open decisions (see HANDOFF.md)."""
import os
from dataclasses import dataclass, field
from typing import Optional, Tuple

PARTIAL_CREDIT_LIMIT = 0.1

# (lowest n, highest n or None = no upper limit, reward before the format penalty)
Bin = Tuple[int, Optional[int], float]


@dataclass(frozen=True)
class RewardSettings:
    # OPEN: bins over n (the largest number of valid major issues in one chunk, or in one window)
    bins: Tuple[Bin, ...] = ((0, 0, 1.0), (1, 2, 0.8), (3, 5, 0.65), (6, None, 0.5))
    # OPEN: subtracted when the answer was found only by the fallback (\boxed{} / <final_answer>)
    format_penalty: float = 0.1
    # OPEN: number of correctness (science_v3c) calls per response, and how they combine
    correctness_runs: int = 3
    correctness_rule: str = "all"          # "all": correct in every run; "majority": in more than half
    # make the correctness runs one after another and stop once the verdict is decided ("all": at the first run that is
    # not correct) or a call fails: same reward, fewer calls. False: all runs for every answer, concurrently.
    stop_correctness_early: bool = True
    # OPEN: reward when a judge call still fails after `attempts` tries (None = let the caller drop the sample)
    failed_call_reward: Optional[float] = 0.0
    # OPEN: chunk size in characters (4,000 tokens x 4 chars)
    chunk_chars: int = 16000
    # OPEN: window for n in characters; None = off (n per chunk)
    window_chars: Optional[int] = None
    # run the chunk check also when the answer is wrong (reward stays 0; only for logs). False saves judge calls.
    check_chunks_when_wrong: bool = False
    # judge calls: tries per call when the reply is not valid JSON for the schema, fails the code check, or errors
    attempts: int = 3
    # judge call handling (harbor-setup additions, all off = the export's behaviour):
    # start the chunk calls as soon as correctness run 1 says correct, alongside runs 2 and 3; cancel them (and ignore
    # their results) if a later run says not correct. Same rewards. Only with stop_correctness_early and without
    # check_chunks_when_wrong (otherwise no effect)
    chunks_after_first_correct: bool = False
    # a try whose reply ended at max_tokens (finish_reason "length") is not retried: the call fails at that try. Not for
    # a garbage try (stream_repetition_check): that one is always retried
    no_retry_on_length: bool = False
    # stream every judge reply and run the repetition check (the precheck's rule on the reasoning and on the reply as
    # received, judge.Repetition) every repetition_check_chars characters; when it fires the request is cancelled and
    # the try is garbage: always retried, up to `attempts`, also when it ended at max_tokens
    stream_repetition_check: bool = False
    repetition_check_chars: int = 300
    # seconds per try of a judge call; a try that reaches it is cancelled and retried once, a second one fails the call.
    # None = no limit
    call_timeout_s: Optional[float] = None
    # output tokens (reasoning + JSON) of a correctness call and of a chunk call; None = the judge's own max_tokens
    correctness_max_tokens: Optional[int] = None
    chunk_max_tokens: Optional[int] = None
    # a sample whose judge call failed after its tries: "zero" = its reward is the env's (failed_call_reward); "neutral" =
    # the trainer sets it to the mean reward of the other samples of its group, so its advantage is 0 (judges.SoOpenQ.
    # failed_neutral). Read by the trainer hook, not by this package: the env's reward is failed_call_reward either way
    failed_call: str = "zero"
    # precheck (science_v2 rule): a 1..unit_chars pattern repeated back to back over >= min_repeat_chars
    precheck_unit_chars: int = 10
    precheck_min_repeat_chars: int = 200
    # extractor changes (extract.py docstring), all off = the export's extractor. harbor-setup additions.
    # ((X)) not found by the strict rule: the last "((" to the final "))" (an answer with unbalanced parentheses)
    dparen_final_close: bool = False
    # an answer that is a placeholder (X, answer, your answer here, final answer) is no answer: R = 0, no judge call
    placeholder_no_answer: bool = False
    # bold label "**Answer:** text", "(answer)" as the last paragraph for ((X)) and "[answer]" as the last paragraph for
    # "Answer is [X]": fallback format, format penalty, only when neither the requested format nor \boxed{} /
    # <final_answer> gives an answer. Also bold with an odd number of "**": paired from the end (requested format)
    near_miss_fallbacks: bool = False
    # bold: the last bold span is the answer only if nothing but whitespace, markup or punctuation follows it
    bold_at_end: bool = False
    # "Answer is [X]" also as "answer is [X]" in any case: the requested format
    answer_is_sq_any_case: bool = False
    # a wrong answer gets partial_credit * (points "stated" in the first correctness run / points); 0 = off. Below
    # PARTIAL_CREDIT_LIMIT, the lowest reward of a correct answer in so_openq_points (1 - 0.6 - 0.1 - 0.2 length)
    partial_credit: float = 0.0

    def __post_init__(self):
        lo = 0
        for i, (a, b, _) in enumerate(self.bins):
            if a != lo or (b is not None and b < a) or (b is None and i != len(self.bins) - 1):
                raise ValueError(f"bins must cover 0, 1, 2, ... without gaps, the last one open: {self.bins}")
            lo = None if b is None else b + 1
        if self.bins[-1][1] is not None:
            raise ValueError("the last bin must be open (highest n = None)")
        if self.correctness_rule not in ("all", "majority"):
            raise ValueError("correctness_rule: 'all' or 'majority'")
        if not 0.0 <= self.partial_credit < PARTIAL_CREDIT_LIMIT:
            raise ValueError("partial_credit must be >= 0 and below {} (the lowest reward of a correct answer), got {}"
                             .format(PARTIAL_CREDIT_LIMIT, self.partial_credit))
        if self.correctness_runs < 1 or self.attempts < 1 or self.chunk_chars < 1:
            raise ValueError("correctness_runs, attempts and chunk_chars must be >= 1")
        if self.repetition_check_chars < 1:
            raise ValueError("repetition_check_chars must be >= 1")
        if self.call_timeout_s is not None and not self.call_timeout_s > 0:
            raise ValueError("call_timeout_s must be > 0 or None, got {}".format(self.call_timeout_s))
        for k in ("correctness_max_tokens", "chunk_max_tokens"):
            if getattr(self, k) is not None and getattr(self, k) < 1:
                raise ValueError("{} must be >= 1 or None, got {}".format(k, getattr(self, k)))
        if self.failed_call not in ("zero", "neutral"):
            raise ValueError("failed_call: 'zero' or 'neutral', got {!r}".format(self.failed_call))


@dataclass(frozen=True)
class JudgeSettings:
    """OpenAI-compatible endpoint (vLLM). Values used for every judge call in the analysis (Thinklite-27B)."""
    base_url: Optional[str] = None         # e.g. the vLLM server's .../v1; required
    model: str = "Sparset/Thinklite-27B"
    api_key: str = "EMPTY"                 # never stored in this folder: pass it, or set the env var below
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: Optional[int] = 20              # None: not sent (APIs that reject it)
    reasoning_effort: Optional[str] = "medium"
    max_tokens: int = 16384                # output tokens per call (reasoning + JSON)
    limit_param: str = "max_tokens"        # "max_completion_tokens" for the OpenAI API
    timeout: float = 3600.0
    extra_body: dict = field(default_factory=dict)  # merged into the request's extra_body

    @classmethod
    def from_env(cls, prefix="SO_OPENQ_JUDGE_", **overrides):
        """SO_OPENQ_JUDGE_URL, _MODEL, _API_KEY (the key itself), _TEMPERATURE, _TOP_P, _TOP_K, _REASONING_EFFORT,
        _MAX_TOKENS, _LIMIT_PARAM; unset ones keep the defaults."""
        env = {k[len(prefix):].lower(): v for k, v in os.environ.items() if k.startswith(prefix)}
        kw = {}
        conv = {"temperature": float, "top_p": float, "top_k": int, "max_tokens": int, "timeout": float}
        for k, v in env.items():
            k = {"url": "base_url"}.get(k, k)
            if k in ("base_url", "model", "api_key", "reasoning_effort", "limit_param") or k in conv:
                kw[k] = conv.get(k, str)(v) if v != "" else None
        kw.update(overrides)
        return cls(**kw)
