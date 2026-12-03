#!/usr/bin/env python3
"""
Replay saved so_openq judge replies through the streaming path and the repetition check: does the check flag the
garbage replies, and only those?

Each saved try (its reasoning text and its JSON reply, from the rollout log: step_NNNNNN.jsonl.gz) is served by a fake
vLLM (FakeStreamServer: OpenAI-compatible, streamed, the reasoning first as delta.reasoning_content, then the reply as
delta.content, a few characters per event like tokens) and read by the real openai client through
so_openq_reward/judge.py stream_reply with the settings' Repetition, exactly as RoundRobinJudge does in training.
A flagged reply is cancelled: the fake server sees the client go away.

    python tools/so_openq_judge_replay.py normal  <rollout log dir or step file> ... [--n 200] [--all]
    python tools/so_openq_judge_replay.py garbage <rollout log dir or step file> ... [--n 20]
    python tools/so_openq_judge_replay.py synthetic <rollout log dir or step file> ... [--n 20]

normal: tries that ended normally (finish_reason stop), the hardest first: the chunk tries with the most issues and the
        correctness tries with the most points (half each); none may be flagged. --all also runs every normal try
        through the check (Repetition on the whole texts as they grow, without the server: faster).
garbage: tries that ended at max_tokens (finish_reason length); all must be flagged, and after how many characters.
synthetic: a stand-in when no garbage is saved: normal replies that switch mid-text to one token repeated up to a
        max_tokens-like length. Not real judge output.
Needs openai (the container's Python).
"""
import argparse
import asyncio
import glob
import gzip
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from skyrl_extensions.judge.so_openq_reward.judge import Repetition, stream_reply  # noqa: E402
from skyrl_extensions.judge.so_openq_reward.settings import RewardSettings  # noqa: E402

DELTA_CHARS = 4          # characters per streamed event, about one token


class FakeStreamServer:
    """An OpenAI-compatible chat completions server that streams scripted replies, in the caller's event loop. Each
    request takes the next reply of `replies`: (reasoning, content, finish_reason). Per request it records how many
    characters it sent and whether the client went away before the end (vLLM aborts such a request)."""

    def __init__(self, replies, delta_chars=DELTA_CHARS, delay_s=0.0, reasoning_field="reasoning_content"):
        self.replies, self.delta_chars, self.delay_s = list(replies), delta_chars, delay_s
        self.reasoning_field = reasoning_field    # vLLM: reasoning_content; newer versions: reasoning
        self.served = []          # per request: {"sent_chars", "total_chars", "client_left", "request"}

    async def start(self):
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.url = "http://127.0.0.1:{}/v1".format(self.server.sockets[0].getsockname()[1])
        return self

    async def close(self):
        self.server.close()
        await self.server.wait_closed()

    async def _handle(self, reader, writer):
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            length = next((int(line.split(b":")[1]) for line in head.split(b"\r\n")
                           if line.lower().startswith(b"content-length:")), 0)
            req = json.loads(await reader.readexactly(length)) if length else {}
            reasoning, content, finish = self.replies.pop(0)
            rec = {"sent_chars": 0, "total_chars": len(reasoning) + len(content), "client_left": False, "request": req}
            self.served.append(rec)
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")

            def event(delta=None, finish_reason=None, usage=None):
                chunk = {"id": "r", "object": "chat.completion.chunk", "created": 0, "model": req.get("model", "m"),
                         "choices": [] if usage else [{"index": 0, "delta": delta or {}, "finish_reason": finish_reason}]}
                if usage:
                    chunk["usage"] = usage
                return b"data: " + json.dumps(chunk).encode() + b"\n\n"

            writer.write(event({"role": "assistant", "content": ""}))
            for field, text in ((self.reasoning_field, reasoning), ("content", content)):
                for i in range(0, len(text), self.delta_chars):
                    if reader.at_eof():          # the client closed the connection: stop, as vLLM aborts
                        rec["client_left"] = True
                        return
                    piece = text[i:i + self.delta_chars]
                    writer.write(event({field: piece}))
                    rec["sent_chars"] += len(piece)
                    await writer.drain()
                    await asyncio.sleep(self.delay_s)
            writer.write(event({}, finish))
            tokens = (rec["total_chars"] + self.delta_chars - 1) // self.delta_chars
            writer.write(event(usage={"prompt_tokens": 100, "completion_tokens": tokens, "total_tokens": tokens + 100}))
            writer.write(b"data: [DONE]\n\n")
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            if self.served:
                self.served[-1]["client_left"] = True
        finally:
            writer.close()


def load_tries(paths):
    """Every try of every judge call in the rollout logs: {id, call, finish_reason, reasoning, reply, n_items}."""
    files = []
    for p in paths:
        files += sorted(glob.glob(os.path.join(p, "step_*.jsonl.gz"))) if os.path.isdir(p) else [p]
    out = []
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("record") != "rollout":
                    continue
                for kind, calls in (("correctness", r["correctness"]), ("chunk", r["chunks"])):
                    for c in calls:
                        for k, t in enumerate(c.get("earlier_tries", []) + [c]):
                            if t.get("reasoning") is None and t.get("reply") is None:
                                continue              # cancelled before anything came back
                            items = None
                            try:
                                items = len(json.loads(t.get("reply") or "")["points" if kind == "correctness" else "issues"])
                            except (ValueError, KeyError, TypeError):
                                pass
                            out.append({"id": "{} {} {} try {}".format(r["id"], kind, c.get("run", c.get("chunk")), k + 1),
                                        "call": kind, "finish_reason": t.get("finish_reason"),
                                        "reasoning": t.get("reasoning") or "", "reply": t.get("reply") or "",
                                        "n_items": items})
    return out


def hardest_normal(tries, n):
    normal = [t for t in tries if t["finish_reason"] == "stop"]
    key = lambda t: (t["n_items"] or 0, len(t["reasoning"]) + len(t["reply"]))
    chunk = sorted((t for t in normal if t["call"] == "chunk"), key=key, reverse=True)
    corr = sorted((t for t in normal if t["call"] == "correctness"), key=key, reverse=True)
    return chunk[: n // 2] + corr[: n - min(n // 2, len(chunk))]


def synthetic_garbage(tries, n, seed=0):
    """Normal replies that switch, at a random point of the reasoning (or the reply), to one token repeated until the
    text is 4,096 tokens x 4 characters long. Labelled synthetic: a stand-in, not judge output."""
    rnd = random.Random(seed)
    tokens = ["\n", " ", "0", "the", ")", "\\", "**", " the", "1.", "ization", "\n\n", "—", " consequently"]
    base = [t for t in tries if t["finish_reason"] == "stop" and len(t["reasoning"]) > 2000]
    out = []
    for i in range(n):
        t = rnd.choice(base)
        tok = tokens[i % len(tokens)]
        field = "reply" if i % 5 == 4 else "reasoning"
        text = t[field] if field == "reasoning" else t["reply"]
        cut = rnd.randint(len(text) // 5, max(len(text) // 5, len(text) * 4 // 5))
        garbage = text[:cut] + tok * ((16384 - cut) // len(tok) + 1)
        g = {**t, "id": "synthetic {:2d}: {!r} x n in the {} (from {})".format(i + 1, tok, field, t["id"]),
             "finish_reason": "length"}
        g[field] = garbage
        out.append(g)
    return out


async def replay(tries, rep):
    """Each try through FakeStreamServer -> openai AsyncOpenAI -> stream_reply. -> one result per try."""
    from openai import AsyncOpenAI

    server = await FakeStreamServer([(t["reasoning"], t["reply"], t["finish_reason"] or "stop") for t in tries]).start()
    client = AsyncOpenAI(base_url=server.url, api_key="x", max_retries=0)
    out = []
    try:
        for t in tries:
            content, meta = await stream_reply(client, {"model": "m", "messages": [{"role": "user", "content": "x"}],
                                                        "max_tokens": 16384}, rep)
            same = (meta.get("ended") == "repetition"
                    or (content == t["reply"] and (meta["reasoning"] or "") == t["reasoning"]))
            out.append({**t, "meta": meta, "served": server.served[len(out)], "intact": same})
    finally:
        await client.close()
        await server.close()
    return out


def first_hit(text, rep):
    """Where the check, run as stream_reply runs it on a text growing DELTA_CHARS at a time, first fires: (chars, result)
    or None."""
    checked = 0
    for end in range(DELTA_CHARS, len(text) + DELTA_CHARS, DELTA_CHARS):
        end = min(end, len(text))
        if end - checked >= rep.every:
            checked = end
            r = rep.scan(text[:end][-rep.window():])
            if r["fired"]:
                return end, r
    r = rep.scan(text)
    return (len(text), r) if r["fired"] else None


def run_start(text, rep):
    """Where the first run long enough to fire starts in text (None: there is none)."""
    from skyrl_extensions.judge.so_openq_reward.precheck import _repeat_re
    return next((m.start() for m in _repeat_re(rep.unit_chars).finditer(text) if len(m.group(0)) >= rep.min_repeat_chars),
                None)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=("normal", "garbage", "synthetic"))
    a.add_argument("paths", nargs="+")
    a.add_argument("--n", type=int)
    a.add_argument("--all", action="store_true", help="normal: also every normal try, through the check only")
    args = a.parse_args()
    s = RewardSettings()
    rep = Repetition(s.repetition_check_chars, s.precheck_unit_chars, s.precheck_min_repeat_chars)
    tries = load_tries(args.paths)
    print("{} tries in {} ({} ended at max_tokens); check every {} characters, a 1-{} character unit repeated over "
          ">= {} characters".format(len(tries), " ".join(args.paths), sum(t["finish_reason"] == "length" for t in tries),
                                    rep.every, rep.unit_chars, rep.min_repeat_chars))
    if args.what == "normal":
        pick = hardest_normal(tries, args.n or 200)
    elif args.what == "garbage":
        pick = [t for t in tries if t["finish_reason"] == "length"][: args.n or 20]
    else:
        pick = synthetic_garbage(tries, args.n or 20)
    if not pick:
        print("no {} tries in these logs".format(args.what))
        sys.exit(1)
    res = asyncio.run(replay(pick, rep))
    flagged = [r for r in res if r["meta"].get("ended") == "repetition"]
    if args.what == "normal":
        print("\n| call | tries | items (min-max) | reasoning chars (max) | reply chars (max) | flagged | stream intact |")
        print("|---|---|---|---|---|---|---|")
        for kind in ("chunk", "correctness"):
            rs = [r for r in res if r["call"] == kind]
            if rs:
                items = [r["n_items"] or 0 for r in rs]
                print("| {} | {} | {}-{} | {:,} | {:,} | {} | {}/{} |".format(
                    kind, len(rs), min(items), max(items), max(len(r["reasoning"]) for r in rs),
                    max(len(r["reply"]) for r in rs), sum(r in flagged for r in rs), sum(r["intact"] for r in rs), len(rs)))
        for r in flagged:
            rp = r["meta"]["repetition"]
            print("FLAGGED {}: {!r} x {} chars in the {} at {} chars".format(r["id"], rp["repeat_unit"], rp["repeat_chars"],
                                                                           rp["field"], rp["at_chars"]))
        if args.all:
            normal = [t for t in tries if t["finish_reason"] == "stop"]
            swept = [(t, f, hit) for t in normal for f in ("reasoning", "reply") for hit in [first_hit(t[f], rep)] if hit]
            print("\nall {} normal tries through the check: {} flagged".format(len(normal), len(swept)))
            for t, field, (at, r) in swept:
                print("FLAGGED {}: {!r} x {} chars in the {} at {} chars".format(t["id"], r["repeat_unit"],
                                                                               r["repeat_chars"], field, at))
    else:
        print("\n| # | reply | flagged | in | run starts at | flagged at | garbage chars received | sent / total | client left |")
        print("|---|---|---|---|---|---|---|---|---|")
        for i, r in enumerate(res, 1):
            rp, sv = r["meta"].get("repetition") or {}, r["served"]
            start = run_start(r[rp["field"]], rep) if rp else None
            print("| {} | {} | {} | {} | {} | {} | {} | {:,} / {:,} | {} |".format(
                i, r["id"][:90], "yes" if r in flagged else "NO", rp.get("field", "-"),
                "-" if start is None else "{:,}".format(start), "{:,}".format(rp["at_chars"]) if rp else "-",
                "-" if not rp or start is None else "{:,}".format(rp["at_chars"] - start),
                sv["sent_chars"], sv["total_chars"], sv["client_left"]))
    print("\n{} of {} flagged".format(len(flagged), len(res)))
    ok = not flagged if args.what == "normal" else len(flagged) == len(res)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
