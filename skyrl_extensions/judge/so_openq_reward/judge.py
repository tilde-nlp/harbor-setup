"""The judge client and one checked judge call.

A judge is any object with an async method
    async def complete(self, messages: list[dict], response_format: dict) -> str     # the reply's content
It may also return (content, meta): meta (a dict: reasoning text, tokens, seconds, ...) is kept in the try's log as
"meta", and so is the `meta` attribute of an exception it raises. Only for logging; the reward never reads it.
OpenAIJudge is one for an OpenAI-compatible endpoint (vLLM). Tests use replayed or scripted judges.
"""
import json


def response_format(output_model):
    """JSON schema of the Output model, enforced by the server (structured outputs), as in the analysis runs."""
    schema = output_model.model_json_schema()
    schema["additionalProperties"] = False
    return {"type": "json_schema", "json_schema": {"name": "output", "schema": schema, "strict": True}}


class OpenAIJudge:
    """settings: JudgeSettings. Needs the `openai` package (imported here only)."""

    def __init__(self, settings, client=None):
        if not settings.base_url and client is None:
            raise ValueError("JudgeSettings.base_url is not set (or pass an openai.AsyncOpenAI client)")
        from openai import AsyncOpenAI
        self.s = settings
        self.client = client or AsyncOpenAI(base_url=settings.base_url, api_key=settings.api_key,
                                            timeout=settings.timeout, max_retries=3)

    def request(self, messages, rf):
        s = self.s
        extra = {"top_p": s.top_p}
        if s.top_k is not None:
            extra["top_k"] = s.top_k
        if s.reasoning_effort is not None:
            extra["reasoning_effort"] = s.reasoning_effort
        extra.update(s.extra_body)
        return {"model": s.model, "messages": messages, "temperature": s.temperature, "response_format": rf,
                "extra_body": extra, s.limit_param: s.max_tokens}

    async def complete(self, messages, rf):
        resp = await self.client.chat.completions.create(**self.request(messages, rf))
        return resp.choices[0].message.content or ""


async def ask(judge, messages, output_model, check, record, attempts, retry_length=True, log=None):
    """One judge call with up to `attempts` tries. A try fails if the request raises, the reply is not valid JSON for
    the schema, or check(answers, record) returns an error. -> (answers or None if every try failed, log).
    retry_length=False: a failed try whose reply ended at max_tokens (meta finish_reason "length") is not retried: the
    call fails there (another try would most likely run out too). log: a list to append the tries to (kept by a caller
    that may cancel the call)."""
    from pydantic import ValidationError
    rf = response_format(output_model)
    log = [] if log is None else log
    for attempt in range(1, attempts + 1):
        try:
            got = await judge.complete(messages, rf)
        except Exception as e:  # server / network error
            log.append({"attempt": attempt, "error": f"{type(e).__name__}: {e}",
                        **({"meta": e.meta} if getattr(e, "meta", None) else {})})
            continue
        text, meta = got if isinstance(got, tuple) else (got, None)
        extra = {"meta": meta} if meta else {}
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
