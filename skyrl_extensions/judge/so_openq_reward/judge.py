"""The judge client and one checked judge call.

A judge is any object with an async method
    async def complete(self, messages: list[dict], response_format: dict, **options) -> str     # the reply's content
It may also return (content, meta): meta (a dict: reasoning text, tokens, seconds, ...) is kept in the try's log as
"meta", and so is the `meta` attribute of an exception it raises. The reward reads only meta["ended"] (below).
options are passed only when a setting asks for them (all off: complete(messages, response_format)):
    max_tokens=N             this call's output limit (RewardSettings correctness_max_tokens / chunk_max_tokens)
    repetition=Repetition    stream the reply and run the repetition check on it (RewardSettings
                             stream_repetition_check); stream_reply does it for an openai client
meta["ended"], why a reply ended early: "repetition" (the check fired: the request was cancelled) or "max_tokens"
(finish_reason "length"). ask() adds "timeout" (RewardSettings call_timeout_s) itself.
OpenAIJudge is one for an OpenAI-compatible endpoint (vLLM). Tests use replayed or scripted judges.
"""
import asyncio
import json
from dataclasses import dataclass
from typing import Optional

from .precheck import repeat_run


def response_format(output_model):
    """JSON schema of the Output model, enforced by the server (structured outputs), as in the analysis runs."""
    schema = output_model.model_json_schema()
    schema["additionalProperties"] = False
    return {"type": "json_schema", "json_schema": {"name": "output", "schema": schema, "strict": True}}


@dataclass(frozen=True)
class Repetition:
    """The repetition check on a streamed reply: the precheck's rule (a 1..unit_chars pattern repeated back to back over
    >= min_repeat_chars, precheck.repeat_run) on the reasoning and on the reply, each as received (nothing stripped, so
    a run of one character, spaces or newlines too, counts).
    Every `every` new characters of a text, the check runs on its last every + min_repeat_chars + unit_chars
    characters: consecutive windows overlap by more than a run needs to fire, so a run seen whole by a check on the
    whole text is seen by one of them, and each check costs the same however long the text gets. At the end of a
    reply that was not cancelled, once more on the whole texts."""
    every: int = 300
    unit_chars: int = 10
    min_repeat_chars: int = 200

    def window(self):
        return self.every + self.min_repeat_chars + self.unit_chars

    def scan(self, text):
        return repeat_run(text, self.unit_chars, self.min_repeat_chars)


@dataclass(frozen=True)
class CallOptions:
    """How ask() makes one call; None = off. All None: complete(messages, response_format), the export's behaviour."""
    max_tokens: Optional[int] = None
    repetition: Optional[Repetition] = None
    timeout_s: Optional[float] = None       # per try: cancelled when reached; one more try, then the call fails

    def complete_kwargs(self):
        return {k: v for k, v in (("max_tokens", self.max_tokens), ("repetition", self.repetition)) if v is not None}


class _Text:
    """One streamed text (reasoning or reply): its pieces and how much of it the repetition check has seen."""

    def __init__(self):
        self.parts, self.chars, self.checked = [], 0, 0

    def add(self, piece):
        self.parts.append(piece)
        self.chars += len(piece)

    def text(self):
        return "".join(self.parts)


async def stream_reply(client, request, rep):
    """One streamed request on an openai AsyncOpenAI client -> (reply content, meta). rep: Repetition. When the check
    fires the stream is closed (vLLM aborts a request whose client went away) and meta["ended"] = "repetition", with
    meta["repetition"] = {field: reasoning | reply, at_chars: that text's length when it fired, repeat_chars,
    repeat_unit}. Usage (tokens) is only known for a reply that was not cancelled."""
    texts = {"reasoning": _Text(), "reply": _Text()}
    finish, usage, hit = None, None, None
    stream = await client.chat.completions.create(**request, stream=True, stream_options={"include_usage": True})
    try:
        async for chunk in stream:
            if getattr(chunk, "usage", None):
                usage = chunk.usage
            for choice in chunk.choices[:1]:
                d = choice.delta
                reasoning = getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None)
                if reasoning:
                    texts["reasoning"].add(reasoning)
                if d.content:
                    texts["reply"].add(d.content)
                finish = choice.finish_reason or finish
            for field, t in texts.items():
                if t.chars - t.checked >= rep.every:
                    t.checked = t.chars
                    r = rep.scan(t.text()[-rep.window():])
                    if r["fired"]:
                        hit = {"field": field, "at_chars": t.chars, "repeat_chars": r["repeat_chars"],
                               "repeat_unit": r["repeat_unit"]}
                        break
            if hit:
                break
    finally:
        await stream.close()
    if hit is None:                         # the end of the reply: the whole texts
        for field, t in texts.items():
            r = rep.scan(t.text())
            if r["fired"]:
                hit = {"field": field, "at_chars": t.chars, "repeat_chars": r["repeat_chars"], "repeat_unit": r["repeat_unit"]}
                break
    details = getattr(usage, "completion_tokens_details", None)
    meta = {"reasoning": texts["reasoning"].text() or None, "finish_reason": finish,
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "reasoning_tokens": getattr(details, "reasoning_tokens", None),
            "reasoning_chars": texts["reasoning"].chars, "reply_chars": texts["reply"].chars}
    if hit:
        meta.update(ended="repetition", repetition=hit)
    elif finish == "length":
        meta["ended"] = "max_tokens"
    return texts["reply"].text(), meta


class OpenAIJudge:
    """settings: JudgeSettings. Needs the `openai` package (imported here only)."""

    def __init__(self, settings, client=None):
        if not settings.base_url and client is None:
            raise ValueError("JudgeSettings.base_url is not set (or pass an openai.AsyncOpenAI client)")
        from openai import AsyncOpenAI
        self.s = settings
        self.client = client or AsyncOpenAI(base_url=settings.base_url, api_key=settings.api_key,
                                            timeout=settings.timeout, max_retries=3)

    def request(self, messages, rf, max_tokens=None):
        s = self.s
        extra = {"top_p": s.top_p}
        if s.top_k is not None:
            extra["top_k"] = s.top_k
        if s.reasoning_effort is not None:
            extra["reasoning_effort"] = s.reasoning_effort
        extra.update(s.extra_body)
        return {"model": s.model, "messages": messages, "temperature": s.temperature, "response_format": rf,
                "extra_body": extra, s.limit_param: max_tokens or s.max_tokens}

    async def complete(self, messages, rf, max_tokens=None, repetition=None):
        if repetition is not None:
            return await stream_reply(self.client, self.request(messages, rf, max_tokens), repetition)
        resp = await self.client.chat.completions.create(**self.request(messages, rf, max_tokens))
        return resp.choices[0].message.content or ""


async def ask(judge, messages, output_model, check, record, attempts, retry_length=True, log=None, options=None):
    """One judge call with up to `attempts` tries. A try fails if the request raises, the reply is not valid JSON for
    the schema, or check(answers, record) returns an error. -> (answers or None if every try failed, log).
    retry_length=False: a failed try whose reply ended at max_tokens (meta finish_reason "length") is not retried: the
    call fails there (another try would most likely run out too). log: a list to append the tries to (kept by a caller
    that may cancel the call). options: CallOptions (None: all off). With them:
      - a garbage try (meta ended "repetition": the repetition check fired) is always retried, up to `attempts`, also
        when it ended at max_tokens;
      - a try that reaches options.timeout_s is cancelled and retried once: a second one fails the call.
    Each try that ended early carries "ended": repetition | timeout | max_tokens."""
    from pydantic import ValidationError
    rf = response_format(output_model)
    log = [] if log is None else log
    options = options or CallOptions()
    kwargs = options.complete_kwargs()
    timeouts = 0
    for attempt in range(1, attempts + 1):
        try:
            if options.timeout_s is None:
                got = await judge.complete(messages, rf, **kwargs)
            else:
                got = await asyncio.wait_for(judge.complete(messages, rf, **kwargs), options.timeout_s)
        except asyncio.TimeoutError:        # only wait_for's: the openai client's own timeout is APITimeoutError
            timeouts += 1
            log.append({"attempt": attempt, "error": f"time limit {options.timeout_s:g} s reached: cancelled",
                        "ended": "timeout"})
            if timeouts >= 2:
                log[-1]["error"] += " [second time limit: not retried]"
                break
            continue
        except Exception as e:  # server / network error
            log.append({"attempt": attempt, "error": f"{type(e).__name__}: {e}",
                        **({"meta": e.meta} if getattr(e, "meta", None) else {})})
            continue
        text, meta = got if isinstance(got, tuple) else (got, None)
        extra = {"meta": meta} if meta else {}
        ended = (meta or {}).get("ended") or ("max_tokens" if (meta or {}).get("finish_reason") == "length" else None)
        if ended:
            extra["ended"] = ended
        if ended == "repetition":
            rep = meta["repetition"]
            log.append({"attempt": attempt, "reply": text, **extra,
                        "error": "garbage: {!r} repeated over {} characters of the {} ({} characters received)".format(
                            rep["repeat_unit"], rep["repeat_chars"], rep["field"], rep["at_chars"])})
            continue                        # garbage: always retried
        try:
            answers = output_model.model_validate_json(text).model_dump(mode="json")
        except ValidationError as e:
            why = ("reply is not valid JSON; truncated by max_tokens?"
                   if any(err["type"] == "json_invalid" for err in e.errors())
                   else "reply doesn't fit Output: " + "; ".join(
                       f"{'.'.join(map(str, err['loc'])) or 'reply'}: {err['msg']}" for err in e.errors()))
            log.append({"attempt": attempt, "error": why, "reply": text, **extra})
        else:
            err = check(answers, record)
            log.append({"attempt": attempt, "error": err, "reply": text, **extra})
            if err is None:
                return answers, log
        if not retry_length and (meta or {}).get("finish_reason") == "length":
            log[-1]["error"] += " [finish_reason length: not retried]"
            break
    return None, log


def dumps(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True)
