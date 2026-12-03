"""Entry: ascore(row, response, judge, settings) -> the reward with all its parts.

Order (each step can end it):
  1. precheck fires                         -> R = 0, no judge calls
  2. extractor finds no answer              -> R = 0, no judge calls
  3. correctness: up to `correctness_runs` science_v3c calls, combined by `correctness_rule`. With
     stop_correctness_early (default) one after another, stopping as soon as the verdict is decided (rule
     "all": at the first run that is not correct) or a call fails; otherwise all of them, concurrently
  4. chunk check: one science_chunks_v2 call per chunk (skipped when the answer is wrong, unless
     check_chunks_when_wrong); n from the valid major issues, merged where their evidence overlaps.
     chunks_after_first_correct: the chunk calls start once run 1 says correct, alongside runs 2 and 3; if a later
     run says not correct (or fails) they are cancelled and their results ignored (status cancelled / ignored)
  5. R = failed_call_reward                 if any judge call failed after its tries (a correctness or a chunk call;
                                            with failed_call "neutral" the trainer replaces it: judges.SoOpenQ)
     R = 0                                  if the answer is not correct (partial_credit * stated / points of the
                                            first correctness run, if partial_credit is set)
     R = bin value of n - format_penalty * (answer found only by the fallback), not below 0
Minor issues are logged and never change R.
Each judge call: CallOptions from the settings (judge.ask): max_tokens per call type (correctness_max_tokens,
chunk_max_tokens), the streamed repetition check (stream_repetition_check), the time limit per try (call_timeout_s).
out["ended"]: how many tries ended early, by why: repetition, timeout, max_tokens.
"""
import asyncio
import time

from . import chunks as ch
from . import correctness as cr
from .extract import extract
from .judge import CallOptions, Repetition, ask
from .precheck import clean, precheck
from .question import question_of
from .settings import RewardSettings
from .severity import bin_of, compute_n


ENDED = ("repetition", "timeout", "max_tokens")   # why a try ended early (judge.ask)


def points_of(row):
    """The points the answer must state: points_final (Step 2 v4), else points."""
    pts = row.get("points_final") or row.get("points")
    if not pts:
        raise ValueError(f"row {row.get('uuid')}: no points_final / points")
    return list(pts)


def combine(verdicts, rule):
    if rule == "all":
        return all(verdicts)
    return sum(verdicts) * 2 > len(verdicts)


def decided(verdicts, rule, runs):
    """True if the runs still to come cannot change the combined verdict."""
    rest = runs - len(verdicts)
    return combine(verdicts + [True] * rest, rule) == combine(verdicts + [False] * rest, rule)


def final_reward(c, s):
    """(reward, reason) from the components c (as ascore returns them) and settings s."""
    if c["precheck"]["fired"]:
        return 0.0, "precheck"
    if c["answer"] is None:
        return 0.0, "no_answer"
    if c["failed_calls"]:
        return s.failed_call_reward, "failed_call"
    if not c["correct"]:
        if s.partial_credit and c.get("points_total"):
            return round(s.partial_credit * c["points_stated"] / c["points_total"], 6), "wrong"
        return 0.0, "wrong"
    _, value = bin_of(c["n"], s.bins)
    return round(max(0.0, value - s.format_penalty * (not c["format_ok"])), 6), "ok"


def extract_answer(fmt, response, s):
    """The extractor (extract.py) on clean(response), with the switches of settings s."""
    return extract(fmt, clean(response), dparen_final=s.dparen_final_close, placeholders=s.placeholder_no_answer,
                   near_miss=s.near_miss_fallbacks, answer_is_any_case=s.answer_is_sq_any_case,
                   bold_at_end=s.bold_at_end)


async def ascore(row, response, judge, settings=None):
    s = settings or RewardSettings()
    c = {"uuid": row.get("uuid"), "precheck": precheck(response, s.precheck_unit_chars, s.precheck_min_repeat_chars),
         "requested_format": row.get("answer_format"), "answer": None, "format_ok": False, "matched_format": None,
         "answer_rule": None, "points_total": None, "points_stated": None,
         "correct": None, "correct_runs": [], "correctness": [], "n_chunks": None, "chunks": [], "issues": [],
         "invalid_issues": [], "n": None, "n_measure": "chunk" if s.window_chars is None else f"window {s.window_chars}",
         "bin": None, "failed_calls": [], "judge_calls": 0, "judge_log": [], "cancelled_calls": 0,
         "judge_wall_seconds": None, "ended": dict.fromkeys(ENDED, 0)}
    t0 = []                                       # monotonic time of the first judge call

    def done():
        if c["n"] is not None:
            c["bin"] = bin_of(c["n"], s.bins)[0]
        if t0:                                    # first judge call -> last result (or the cancellation)
            c["judge_wall_seconds"] = round(time.monotonic() - t0[0], 3)
        for call_log in c["judge_log"]:
            for t in call_log["tries"]:
                if t.get("ended") in c["ended"]:
                    c["ended"][t["ended"]] += 1
        c["reward"], c["reason"] = final_reward(c, s)
        return c

    if c["precheck"]["fired"]:
        return done()
    e = extract_answer(row.get("answer_format"), response, s)
    c.update(answer=e["answer"], format_ok=e["format_ok"], matched_format=e["matched_format"], answer_rule=e["rule"])
    if e["answer"] is None:
        return done()

    question = question_of(row)
    rec = {"question": question, "points": points_of(row), "answer": e["answer"]}
    msgs = cr.messages(rec)
    retry_length = not s.no_retry_on_length
    rep = (Repetition(s.repetition_check_chars, s.precheck_unit_chars, s.precheck_min_repeat_chars)
           if s.stream_repetition_check else None)
    opts = {kind: CallOptions(max_tokens=n, repetition=rep, timeout_s=s.call_timeout_s)
            for kind, n in (("correctness", s.correctness_max_tokens), ("chunk", s.chunk_max_tokens))}

    def call(m, out_model, check, r, log=None):
        if not t0:
            t0.append(time.monotonic())
        kind = "correctness" if out_model is cr.Output else "chunk"
        return ask(judge, m, out_model, check, r, s.attempts, retry_length, log, opts[kind])

    def start_chunks():
        """Every chunk call as a task. -> (texts, ranges, tasks, logs, started)."""
        clean_text, ranges = ch.chunk_ranges(response, s.chunk_chars)   # ranges: in the response without special tokens
        texts = [clean_text[a:b] for a, b in ranges]
        logs, started = [[] for _ in texts], [None] * len(texts)

        async def one(k):
            started[k] = time.monotonic()
            r = {"question": question, "chunk": texts[k]}
            return await call(ch.messages(r), ch.Output, ch.check, r, logs[k])
        return texts, ranges, [asyncio.ensure_future(one(k)) for k in range(len(texts))], logs, started

    early = s.chunks_after_first_correct and s.stop_correctness_early and not s.check_chunks_when_wrong
    chunk_state = None
    if s.stop_correctness_early:
        res = []
        while len(res) < s.correctness_runs:
            res.append(await call(msgs, cr.Output, cr.check, rec))
            verdicts = [None if a is None else cr.correct(a) for a, _ in res]
            if early and chunk_state is None and verdicts == [True]:
                chunk_state = start_chunks()               # alongside runs 2 and 3
            if None in verdicts or decided(verdicts, s.correctness_rule, s.correctness_runs):
                break
    else:
        res = await asyncio.gather(*(call(msgs, cr.Output, cr.check, rec) for _ in range(s.correctness_runs)))
    for k, (answers, log) in enumerate(res, 1):
        c["judge_calls"] += 1
        c["judge_log"].append({"call": f"correctness_{k}", "tries": log})
        if answers is None:
            c["failed_calls"].append(f"correctness_{k}")
        c["correct_runs"].append(None if answers is None else cr.correct(answers))
        c["correctness"].append(None if answers is None else answers["points"])
    c["points_total"] = len(rec["points"])
    if c["correctness"] and c["correctness"][0] is not None:          # partial credit: the first run's verdicts
        c["points_stated"] = sum(p["status"] == "stated" for p in c["correctness"][0])
    if not c["failed_calls"]:
        # runs not made (stopped early) cannot change the verdict: filling them either way gives the same result
        c["correct"] = combine(c["correct_runs"] + [False] * (s.correctness_runs - len(c["correct_runs"])),
                               s.correctness_rule)
    if c["failed_calls"] or (not c["correct"] and not s.check_chunks_when_wrong):
        if chunk_state is not None:
            await cancel_chunks(c, chunk_state)
        return done()

    texts, ranges, tasks, logs, _ = chunk_state or start_chunks()
    c["n_chunks"] = len(texts)
    res = await asyncio.gather(*tasks)
    valid_per_chunk = []
    for k, ((answers, log), t) in enumerate(zip(res, texts)):
        c["judge_calls"] += 1
        c["judge_log"].append({"call": f"chunk_{k}", "tries": log})
        if answers is None:
            c["failed_calls"].append(f"chunk_{k}")
            valid_per_chunk.append([])
            c["chunks"].append({"chunk_idx": k, "start": ranges[k][0], "end": ranges[k][1], "chars": len(t), "status": "failed"})
            continue
        valid, invalid = ch.split_issues(answers, t)
        valid_per_chunk.append(valid)
        c["issues"] += [{**x, "chunk_idx": k, "major": x["kind"] in ch.MAJOR_KINDS} for x in valid]
        c["invalid_issues"] += [{**x, "chunk_idx": k} for x in invalid]
        c["chunks"].append({"chunk_idx": k, "start": ranges[k][0], "end": ranges[k][1], "chars": len(t), "status": "ok",
                            "n_major_raw": sum(x["kind"] in ch.MAJOR_KINDS for x in valid),
                            "n_minor": sum(x["kind"] in ch.MINOR_KINDS for x in valid)})
    if not c["failed_calls"]:
        c["n"], per_chunk = compute_n(texts, valid_per_chunk, ch.MAJOR_KINDS, s.window_chars)
        for info, n in zip(c["chunks"], per_chunk):
            info["n_major_merged"] = n
    return done()


async def cancel_chunks(c, state):
    """chunks_after_first_correct, the answer is not correct after all (or a correctness call failed): cancel the chunk
    calls still running and ignore every chunk result. Each is logged: status cancelled (seconds: how long it had run,
    from its first try) or ignored (it had finished)."""
    texts, ranges, tasks, logs, started = state
    now = time.monotonic()
    running = [not t.done() for t in tasks]
    for t, run in zip(tasks, running):
        if run:
            t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    c["n_chunks"] = len(texts)
    for k, (t, run) in enumerate(zip(texts, running)):
        c["judge_calls"] += 1
        c["cancelled_calls"] += run
        c["judge_log"].append({"call": f"chunk_{k}", "tries": logs[k]})
        c["chunks"].append({"chunk_idx": k, "start": ranges[k][0], "end": ranges[k][1], "chars": len(t),
                            "status": "cancelled" if run else "ignored",
                            **({"seconds": round(now - started[k], 3) if started[k] is not None else 0.0} if run else {})})


def score(row, response, judge, settings=None):
    """Synchronous ascore (not from inside a running event loop: there, await ascore)."""
    return asyncio.run(ascore(row, response, judge, settings))
