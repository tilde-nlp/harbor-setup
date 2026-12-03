"""
Judge replies, streamed (so_openq_reward/judge.py): the repetition check on the reasoning and the reply as they come,
garbage tries always retried, the time limit per try, max_tokens per call type and why each try ended
(judge.reward stream_repetition_check, call_timeout_s, correctness_max_tokens, chunk_max_tokens).
The streaming tests use a fake vLLM (tools/so_openq_judge_replay.py FakeStreamServer) and the real openai client.
Needs openai and pydantic (the container has them):
    ./check.sh selftest -k judge_stream
"""
import asyncio
import json
import os
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("openai")
from openai import AsyncOpenAI  # noqa: E402

from skyrl_extensions.judge.judges import SoOpenQ  # noqa: E402
from skyrl_extensions.judge.so_openq_reward import RewardSettings, ascore  # noqa: E402
from skyrl_extensions.judge.so_openq_reward import correctness as cr  # noqa: E402
from skyrl_extensions.judge.so_openq_reward.judge import CallOptions, Repetition, ask, stream_reply  # noqa: E402

from .test_reward_cases import RESPONSE, ROW, STATED  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "tools"))
from so_openq_judge_replay import FakeStreamServer  # noqa: E402

REP = Repetition()                                  # every 300 characters, units of 1-10, runs of >= 200
REQUEST = {"model": "m", "messages": [{"role": "user", "content": "x"}], "max_tokens": 4096}
THINKING = "".join("Point {} is stated: the answer gives {} J, which is within 2% of the value.\n".format(i, 100 + i)
                   for i in range(40))      # 3,000+ characters of normal reasoning that lists similar items
REPLY = json.dumps(STATED)


def served(replies, rep=REP, request=REQUEST, **server_kw):
    """Each reply (reasoning, content, finish_reason) through the fake vLLM and stream_reply -> [(content, meta)], server."""
    async def go():
        server = await FakeStreamServer(replies, **server_kw).start()
        client = AsyncOpenAI(base_url=server.url, api_key="x", max_retries=0)
        try:
            return [await stream_reply(client, request, rep) for _ in replies], server
        finally:
            await client.close()
            await server.close()
    return asyncio.run(go())


def test_normal_reply_comes_through_whole():
    for field in ("reasoning_content", "reasoning"):        # vLLM's name, and the newer one
        [(content, meta)], server = served([(THINKING, REPLY, "stop")], reasoning_field=field)
        assert content == REPLY and meta["reasoning"] == THINKING
        assert meta["finish_reason"] == "stop" and "ended" not in meta and meta["completion_tokens"] > 0
        assert not server.served[0]["client_left"] and server.served[0]["request"]["stream"] is True
        assert server.served[0]["request"]["stream_options"] == {"include_usage": True}


def test_garbage_is_cancelled_early():
    """Thinklite's failure: normal reasoning, then one token until max_tokens. Flagged within a few hundred characters
    of the run; the client goes away, so vLLM would abort the request."""
    garbage = THINKING + "\n" * 60000
    [(content, meta)], server = served([(garbage, "", "length")])
    rp = meta["repetition"]
    assert meta["ended"] == "repetition" and rp["field"] == "reasoning" and rp["repeat_unit"] == "\n"
    assert len(THINKING) + 200 <= rp["at_chars"] <= len(THINKING) + 200 + 2 * REP.every
    assert server.served[0]["client_left"] and server.served[0]["sent_chars"] < len(THINKING) + 1000
    assert content == "" and meta["completion_tokens"] is None          # no usage for a cancelled request


@pytest.mark.parametrize("ch", ["x", " ", "\n", "\t", "}", "0"])
def test_a_run_of_one_character_fires(ch):
    """In the reasoning and in the reply, also at the very end, where the precheck's clean() would strip whitespace."""
    [(_, meta_r), (_, meta_c)], _ = served([(THINKING + ch * 400, REPLY, "length"), (THINKING, REPLY + ch * 400, "length")])
    assert (meta_r["ended"], meta_r["repetition"]["field"], meta_r["repetition"]["repeat_unit"]) == ("repetition", "reasoning", ch)
    assert (meta_c["ended"], meta_c["repetition"]["field"], meta_c["repetition"]["repeat_unit"]) == ("repetition", "reply", ch)


def test_run_too_short_for_the_streamed_checks_is_caught_at_the_end():
    """A run that only reaches 200 characters in the last characters before max_tokens: the check at the end."""
    rep = Repetition(every=1000)
    [(_, meta)], server = served([("a b c " * 50 + "z" * 210, "", "length")], rep=rep)
    assert meta["ended"] == "repetition" and meta["finish_reason"] == "length"
    assert not server.served[0]["client_left"]                 # it came to its end before the check


def test_max_tokens_without_garbage():
    [(_, meta)], _ = served([(THINKING, REPLY[:20], "length")])
    assert meta["ended"] == "max_tokens" and "repetition" not in meta


class Scripted:
    """complete() -> the next item: (content, meta) or a number of seconds to sleep (a slow try)."""

    def __init__(self, items):
        self.items, self.calls = list(items), []

    async def complete(self, messages, rf, **options):
        self.calls.append(options)
        item = self.items.pop(0)
        if isinstance(item, (int, float)):
            await asyncio.sleep(item)
            return REPLY, {"finish_reason": "stop"}
        return item


GARBAGE = ("", {"finish_reason": "length", "ended": "repetition",
                "repetition": {"field": "reasoning", "at_chars": 5000, "repeat_chars": 300, "repeat_unit": "\n"}})
CUT = ('{"points": [', {"finish_reason": "length", "ended": "max_tokens"})
GOOD = (REPLY, {"finish_reason": "stop"})
REC = {"points": ["The sum is 4."], "answer": "4"}


def call(judge, retry_length=False, options=CallOptions(repetition=REP)):
    return asyncio.run(ask(judge, [{"role": "user", "content": "x"}], cr.Output, cr.check, REC, 3, retry_length, None, options))


def test_garbage_is_always_retried():
    """Also when it ended at max_tokens and no_retry_on_length is on (retry_length False)."""
    answers, log = call(Scripted([GARBAGE, GARBAGE, GOOD]))
    assert answers is not None and [t.get("ended") for t in log] == ["repetition", "repetition", None]
    answers, log = call(Scripted([GARBAGE] * 3))
    assert answers is None and len(log) == 3 and all(t["ended"] == "repetition" for t in log)
    assert "garbage: '\\n' repeated over 300 characters of the reasoning" in log[0]["error"]


def test_cut_reply_that_is_not_garbage_is_not_retried():
    answers, log = call(Scripted([CUT, GOOD]))
    assert answers is None and len(log) == 1 and log[0]["ended"] == "max_tokens" and "not retried" in log[0]["error"]
    answers, log = call(Scripted([CUT, GOOD]), retry_length=True)
    assert answers is not None and len(log) == 2


def test_time_limit_retried_once():
    opts = CallOptions(timeout_s=0.05)
    answers, log = call(Scripted([1.0, GOOD]), options=opts)
    assert answers is not None and [t.get("ended") for t in log] == ["timeout", None]
    answers, log = call(Scripted([1.0, 1.0, GOOD]), options=opts)            # 3 tries allowed, but 2 time limits
    assert answers is None and [t["ended"] for t in log] == ["timeout", "timeout"]
    assert "time limit 0.05 s" in log[0]["error"] and "second time limit: not retried" in log[1]["error"]
    answers, log = call(Scripted([GARBAGE, 1.0, GOOD]), options=CallOptions(repetition=REP, timeout_s=0.05))
    assert answers is not None and [t.get("ended") for t in log] == ["repetition", "timeout", None]


def test_time_limit_cancels_the_streamed_request():
    """The cancelled try closes the stream: the server sees the client go away (vLLM aborts the request)."""
    async def go():
        server = await FakeStreamServer([(THINKING * 5, REPLY, "stop")], delay_s=0.001).start()
        client = AsyncOpenAI(base_url=server.url, api_key="x", max_retries=0)
        judge = SimpleNamespace(complete=lambda m, rf, **kw: stream_reply(client, REQUEST, kw["repetition"]))
        try:
            got = await ask(judge, [{"role": "user", "content": "x"}], cr.Output, cr.check, REC, 1, True, None,
                            CallOptions(repetition=REP, timeout_s=0.2))
            await asyncio.sleep(0.05)
            return got, server.served
        finally:
            await client.close()
            await server.close()
    (answers, log), srv = asyncio.run(go())
    assert answers is None and log[0]["ended"] == "timeout"
    assert srv[0]["client_left"] and srv[0]["sent_chars"] < srv[0]["total_chars"]


class ByKind:
    """A judge for ascore: the reply by call type, and the options of each call."""

    def __init__(self, chunk_items=None):
        self.calls, self.chunk_items = [], list(chunk_items or [])

    async def complete(self, messages, rf, **options):
        kind = "chunk" if "<chunk>" in messages[1]["content"] else "correctness"
        self.calls.append((kind, options))
        if kind == "correctness":
            return REPLY, {"finish_reason": "stop"}
        return self.chunk_items.pop(0) if self.chunk_items else ('{"issues": []}', {"finish_reason": "stop"})


ON = RewardSettings(stream_repetition_check=True, call_timeout_s=600, correctness_max_tokens=4096,
                    chunk_max_tokens=10240, no_retry_on_length=True)


def test_max_tokens_per_call_type():
    j = ByKind()
    out = asyncio.run(ascore(ROW, RESPONSE, j, ON))
    assert out["reason"] == "ok"
    assert [(k, o["max_tokens"]) for k, o in j.calls] == [("correctness", 4096)] * 3 + [("chunk", 10240)]
    assert all(o["repetition"] == Repetition(300, 10, 200) for _, o in j.calls)
    j = ByKind()
    asyncio.run(ascore(ROW, RESPONSE, j))                    # settings off: complete(messages, response_format)
    assert all(o == {} for _, o in j.calls)


def test_ended_in_the_output_metrics_and_record():
    """A chunk call with 2 garbage tries, then a good one: reward as usual; the counts per reason, the metrics, and
    each try's reason in the rollout record."""
    j = ByKind([GARBAGE, GARBAGE, ('{"issues": []}', {"finish_reason": "stop"})])
    out = asyncio.run(ascore(ROW, RESPONSE, j, ON))
    assert (out["reason"], out["reward"]) == ("ok", 1.0)
    assert out["ended"] == {"repetition": 2, "timeout": 0, "max_tokens": 0}
    saved, SoOpenQ._config = SoOpenQ._config, (ON, SoOpenQ.parse_reward({})[1])
    try:
        r = {"prompt": ROW["prompt"], "completion": RESPONSE,
             "extras": {"reward_spec": {"points": ROW["points_final"], "answer_format": "boxed"}, "extra_info": {"uuid": "u"}}}
        reward, m, out = asyncio.run(SoOpenQ.ascore(r, ByKind([GARBAGE, ('{"issues": []}', {"finish_reason": "stop"})])))
    finally:
        SoOpenQ._config = saved
    assert (m["judge_ended_repetition"], m["judge_ended_timeout"], m["judge_ended_max_tokens"]) == (1.0, 0.0, 0.0)
    rec = SoOpenQ.record(out, ON)
    chunk = rec["chunks"][0]
    assert chunk["ended"] is None and chunk["earlier_tries"][0]["ended"] == "repetition"
    assert chunk["earlier_tries"][0]["repetition"]["repeat_unit"] == "\n"
    assert rec["ended"] == {"repetition": 1, "timeout": 0, "max_tokens": 0}


def test_round_robin_judge_streams_with_the_call_max_tokens():
    """env.RoundRobinJudge (the training path): the request carries this call's max_tokens and stream: true; meta has
    seconds and server, and why it ended."""
    pytest.importorskip("skyrl_gym")
    from skyrl_extensions.judge.env import RoundRobinJudge

    async def go():
        server = await FakeStreamServer([(THINKING + " " * 500, "", "length"), (THINKING, REPLY, "stop")]).start()
        client = SimpleNamespace(urls=[server.url], model="Thinklite-27B", temperature=0.6, max_tokens=16384,
                                 extra_body={"top_p": 0.95, "top_k": 20})
        rr = RoundRobinJudge(client, asyncio.get_running_loop())
        try:
            a = await rr.complete([{"role": "user", "content": "x"}], {"type": "json_object"}, max_tokens=10240,
                                  repetition=REP)
            b = await rr.complete([{"role": "user", "content": "x"}], {"type": "json_object"}, repetition=REP)
            return a, b, server.served
        finally:
            await server.close()
    (_, meta_a), (content_b, meta_b), srv = asyncio.run(go())
    assert srv[0]["request"]["max_tokens"] == 10240 and srv[1]["request"]["max_tokens"] == 16384
    assert srv[0]["request"]["stream"] and srv[0]["request"]["top_k"] == 20
    assert meta_a["ended"] == "repetition" and meta_a["repetition"]["repeat_unit"] == " "
    assert meta_a["seconds"] >= 0 and meta_a["server"].startswith("http://127.0.0.1")
    assert content_b == REPLY and meta_b["reasoning"] == THINKING and "ended" not in meta_b
