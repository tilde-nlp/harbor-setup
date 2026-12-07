#!/usr/bin/env python3
"""
Print one rollout of the so_openq rollout log with all its judge calls (skyrl_extensions/judge/rollout_log.py).
Standard library only; run from the repo root.

    python tools/so_openq_show.py <rollouts dir> [--step N] [--index K | --id ID | --uuid UUID] [--full]

    <rollouts dir>  <paths.runs>/rollouts/<project_name>, or <run dir>/rollouts
    --step          the training step (default: the first step; with --id: the step in the id)
    --index         the K-th rollout trained at that step (default 0), in the order of the rollout records (sync: the
                    file's order); after them come the rollouts handed to the generator at that step but not trained
                    there (eval rollouts; fully-async: trained at a later step, or never). --id / --uuid pick one
                    instead
    --full          whole texts (prompt, response, reasoning, replies); default: cut to --width characters
Prints the training step, gen_step (the step its generation was scheduled at) and the staleness step - gen_step.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from skyrl_extensions.judge import rollout_log  # noqa: E402


def cut(text, width):
    if text is None:
        return "None"
    text = str(text)
    return text if width is None or len(text) <= width else "{} [... {} more characters]".format(text[:width], len(text) - width)


def pick(d, step=None, index=0, rid=None, uuid=None):
    """-> (rollout record, trainer record or None) of one rollout. step: the training step (rollout_log.trained);
    without one, the batch step in rid (the file its rollout record is in), else the first step."""
    if step is None:
        parts = (rid or "").rsplit(":", 3)
        step = int(parts[1]) if len(parts) == 4 and parts[1].isdigit() else (rollout_log.steps(d) or [None])[0]
        if step is None:
            raise SystemExit("no step files in " + d)
    entries = [j for j in rollout_log.trained(d, step) if j["rollout"]]
    if rid:
        entries = [j for j in entries if j["rollout"]["id"] == rid]
    elif uuid:
        entries = [j for j in entries if j["rollout"]["uuid"] == uuid]
    else:
        entries = entries[index:index + 1]
    if not entries:
        raise SystemExit("no such rollout at step {} ({} rollout records)".format(
            step, sum(1 for j in rollout_log.trained(d, step) if j["rollout"])))
    r, t = entries[0]["rollout"], entries[0]["trainer"]
    if t is None and r.get("phase") in (None, "train"):     # handed to the generator here, trained later (or never)
        t = rollout_log.find_trainer(d, r["id"], rollout_log.batch_step(r))
    return r, t


def show(r, t, width=600, out=sys.stdout):
    p = lambda *a: print(*a, file=out)
    p("=" * 100)
    if t:
        steps = "step {} (gen_step {}, staleness {}; batch step {})".format(
            t["step"], rollout_log.gen_step(t), t["step"] - rollout_log.gen_step(t), rollout_log.batch_step(r))
    else:
        steps = "batch step {} ({}, not trained)".format(rollout_log.batch_step(r), r.get("phase"))
    p("id {}   {}   uuid {}   dataset index {}   sample {}   run {}   job {}".format(
        r["id"], steps, r["uuid"], r["index"], r["sample"], r["run_id"], r.get("job_id")))
    p("-- prompt")
    for m in r["prompt"]:
        p("[{}] {}".format(m["role"], cut(m["content"], width)))
    p("-- response ({} characters)".format(r["response_chars"]))
    p(cut(r["response"], width))
    p("-- precheck {}   answer format {}   answer: {}".format(json.dumps(r["precheck"]), json.dumps(r["answer_format"]),
                                                             cut(r["answer"], 300)))
    for c in r["correctness"]:
        p("-- correctness run {}: {}   retries {}   tokens {} in / {} out   {} s".format(
            c["run"], "correct" if c["correct"] else "NOT correct", c["retries"], c["prompt_tokens"],
            c["completion_tokens"], c["seconds"]))
        p("   reasoning: " + cut(c["reasoning"], width))
        for pt in c["points"] or []:
            p("   point {}: {:12s} evidence {!r}   {}".format(pt.get("n"), pt.get("status"), cut(pt.get("evidence"), 120),
                                                             cut(pt.get("explanation"), 200)))
        for tr in c["earlier_tries"]:
            p("   failed try {}: {}".format(tr["attempt"], cut(tr["error"], 200)))
    for c in r["chunks"]:
        p("-- chunk {} [{}, {}) {} chars: {}   retries {}   tokens {} in / {} out   {} s   n_major merged {}".format(
            c["chunk"], c["start"], c["end"], c["chars"], c["status"], c["retries"], c["prompt_tokens"],
            c["completion_tokens"], c["seconds"], c["n_major_merged"]))
        p("   reasoning: " + cut(c["reasoning"], width))
        for it in c["issues"]:
            p("   {} {:18s} {}  evidence {!r}{}".format("ok " if it["evidence_found"] else "BAD", it["kind"],
                                                       "major" if it["major"] else "     ", cut(it["evidence"], 120),
                                                       "" if it["evidence_found"] else "  ({})".format(it["invalid_reason"])))
    p("-- reward   reason {}   correct runs {}   n {} (bin {})   penalties {}   env reward {}   calls {}   {} s".format(
        r["reason"], r["correct_runs"], r["n"], r["bin"], json.dumps(r["penalties"]), r["reward_env"], r["judge_calls"],
        r["judge_seconds"]))
    if t:
        p("-- trainer  tokens {}   stop {}{}   reward in {}   ramp {}   length penalty {}   overlong {}   FINAL {}".format(
            t["tokens"], t["stop_reason"], " (AT CAP {})".format(t["max_generate_length"]) if t["at_cap"] else "",
            t["reward_in"], t["ramp"], t["length_penalty"], t["overlong_penalty"], t["reward_final"]))
        p("           same response as judged: {} (decoded {} chars, judged {})".format(
            "yes" if t.get("response_sha256") == r.get("response_sha256") else "NO", t.get("response_chars"), r["response_chars"]))
    else:
        p("-- trainer  no record (eval rollout, or never trained: the step did not finish, or a fully-async run ended "
          "while it was generating)")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("dir")
    a.add_argument("--step", type=int)
    a.add_argument("--index", type=int, default=0)
    a.add_argument("--id")
    a.add_argument("--uuid")
    a.add_argument("--full", action="store_true")
    a.add_argument("--width", type=int, default=600)
    args = a.parse_args()
    show(*pick(args.dir, args.step, args.index, args.id, args.uuid), width=None if args.full else args.width)


if __name__ == "__main__":
    main()
