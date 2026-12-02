"""Entry: ascore(row, response, judge, settings) -> the reward with all its parts.

Order (each step can end it):
  1. precheck fires                         -> R = 0, no judge calls
  2. extractor finds no answer              -> R = 0, no judge calls
  3. correctness: up to `correctness_runs` science_v3c calls, combined by `correctness_rule`. With
     stop_correctness_early (default) one after another, stopping as soon as the verdict is decided (rule
     "all": at the first run that is not correct) or a call fails; otherwise all of them, concurrently
  4. chunk check: one science_chunks_v2 call per chunk (skipped when the answer is wrong, unless
     check_chunks_when_wrong); n from the valid major issues, merged where their evidence overlaps
  5. R = failed_call_reward                 if any judge call failed after `attempts` tries
     R = 0                                  if the answer is not correct
     R = bin value of n - format_penalty * (answer found only by the fallback), not below 0
Minor issues are logged and never change R.
"""
import asyncio

from . import chunks as ch
from . import correctness as cr
from .extract import extract
from .judge import ask
from .precheck import clean, precheck
from .question import question_of
from .settings import RewardSettings
from .severity import bin_of, compute_n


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
        return 0.0, "wrong"
    _, value = bin_of(c["n"], s.bins)
    return round(max(0.0, value - s.format_penalty * (not c["format_ok"])), 6), "ok"


async def ascore(row, response, judge, settings=None):
    s = settings or RewardSettings()
    c = {"uuid": row.get("uuid"), "precheck": precheck(response, s.precheck_unit_chars, s.precheck_min_repeat_chars),
         "requested_format": row.get("answer_format"), "answer": None, "format_ok": False, "matched_format": None,
         "correct": None, "correct_runs": [], "correctness": [], "n_chunks": None, "chunks": [], "issues": [],
         "invalid_issues": [], "n": None, "n_measure": "chunk" if s.window_chars is None else f"window {s.window_chars}",
         "bin": None, "failed_calls": [], "judge_calls": 0, "judge_log": []}

    def done():
        if c["n"] is not None:
            c["bin"] = bin_of(c["n"], s.bins)[0]
        c["reward"], c["reason"] = final_reward(c, s)
        return c

    if c["precheck"]["fired"]:
        return done()
    e = extract(row.get("answer_format"), clean(response))
    c.update(answer=e["answer"], format_ok=e["format_ok"], matched_format=e["matched_format"])
    if e["answer"] is None:
        return done()

    question = question_of(row)
    rec = {"question": question, "points": points_of(row), "answer": e["answer"]}
    msgs = cr.messages(rec)
    if s.stop_correctness_early:
        res = []
        while len(res) < s.correctness_runs:
            res.append(await ask(judge, msgs, cr.Output, cr.check, rec, s.attempts))
            verdicts = [None if a is None else cr.correct(a) for a, _ in res]
            if None in verdicts or decided(verdicts, s.correctness_rule, s.correctness_runs):
                break
    else:
        res = await asyncio.gather(*(ask(judge, msgs, cr.Output, cr.check, rec, s.attempts)
                                     for _ in range(s.correctness_runs)))
    for k, (answers, log) in enumerate(res, 1):
        c["judge_calls"] += 1
        c["judge_log"].append({"call": f"correctness_{k}", "tries": log})
        if answers is None:
            c["failed_calls"].append(f"correctness_{k}")
        c["correct_runs"].append(None if answers is None else cr.correct(answers))
        c["correctness"].append(None if answers is None else answers["points"])
    if c["failed_calls"]:
        return done()
    # runs not made (stopped early) cannot change the verdict: filling them either way gives the same result
    c["correct"] = combine(c["correct_runs"] + [False] * (s.correctness_runs - len(c["correct_runs"])),
                           s.correctness_rule)
    if not c["correct"] and not s.check_chunks_when_wrong:
        return done()

    clean_text, ranges = ch.chunk_ranges(response, s.chunk_chars)   # ranges: in the response without special tokens
    texts = [clean_text[a:b] for a, b in ranges]
    c["n_chunks"] = len(texts)
    recs = [{"question": question, "chunk": t} for t in texts]
    res = await asyncio.gather(*(ask(judge, ch.messages(r), ch.Output, ch.check, r, s.attempts) for r in recs))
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


def score(row, response, judge, settings=None):
    """Synchronous ascore (not from inside a running event loop: there, await ascore)."""
    return asyncio.run(ascore(row, response, judge, settings))
