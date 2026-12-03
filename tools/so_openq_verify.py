#!/usr/bin/env python3
"""
Verify the so_openq rollout log of a finished run (skyrl_extensions/judge/rollout_log.py). Standard library only.

    python tools/so_openq_verify.py <rollouts dir> [--steps 1-6] [--quiet]

For every rollout (joined from its "rollout" and "trainer" records by id):
  - the length penalty, recomputed here from the token count and the run's settings (runs/<run_id>/meta.json:
    reward.length_penalty), against the recorded ramp and penalty:
        ramp = clamp((tokens - start) / (end - start), 0, 1)
        applies_to all:      every rollout pays max * ramp, rewards can go below 0
        applies_to correct:  correct answers (verdict ok) pay reward_env - max(0, reward_env - max * ramp), others 0
  - the two records belong to the same response: the trainer's response_sha256 (its response_ids decoded) equals the
    env's (the text it judged); the reward alone cannot tell, most rewards are 0
  - final reward - env reward = -(length penalty): for every rollout with applies_to all; for correct ones with
    applies_to correct, 0 for the others (minus the DAPO overlong term if that was on); and the reward the trainer
    got = the env's reward. For a rollout whose judge call failed and whose reward was replaced (failed_call neutral)
    this holds for reward_before_neutral, and reward_final = the mean final reward of the other rollouts of its group
    (same step and dataset index), 0 if all of them failed
  - the judge's reasoning text is not empty, for every judge call made
  - how many rollouts stopped at the generation cap
Exit code 1 if any check fails.
"""
import argparse
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from skyrl_extensions.judge import rollout_log  # noqa: E402

TOL = 1e-6


def expected_penalty(reward_env, ok, tokens, lp):
    """(ramp, penalty) from the settings, independently of the training code."""
    top = (lp or {}).get("maximum", (lp or {}).get("max"))   # meta.json: maximum; a config's judge.reward: max
    if not top:
        return None, 0.0
    ramp = min(1.0, max(0.0, (tokens - lp["start"]) / (lp["end"] - lp["start"])))
    if lp.get("applies_to", "correct") == "all":
        return ramp, top * ramp
    if not ok:
        return ramp, 0.0
    return ramp, reward_env - round(max(0.0, reward_env - top * ramp), 6)


def verify(d, steps=None):
    """-> (problems: list of str, summary: dict)."""
    problems, s = [], collections.Counter()
    metas = {}
    neutral, others = [], collections.defaultdict(list)   # failed_call neutral: (step, index, id, reward); the rest
    for step in steps or rollout_log.steps(d):
        for rid, j in rollout_log.join(rollout_log.load(d, step)).items():
            r, t = j["rollout"], j["trainer"]
            if r is None:
                problems.append("{}: trainer record without a rollout record".format(rid))
                continue
            s["rollouts"] += 1
            for kind in ("correctness", "chunks"):
                for c in r[kind]:
                    s["judge_calls"] += 1
                    if not (c.get("reasoning") or "").strip():
                        s["empty_reasoning"] += 1
                        problems.append("{}: {} call {} has no reasoning text".format(rid, kind, c.get("run", c.get("chunk"))))
            if t is None:
                s["no_trainer_record"] += 1
                if r.get("phase") not in (None, "train"):
                    continue
                problems.append("{}: no trainer record (step not finished?)".format(rid))
                continue
            if r["run_id"] not in metas:
                metas[r["run_id"]] = rollout_log.meta(d, r["run_id"])
            meta = metas[r["run_id"]]
            if meta is None:
                problems.append("{}: no runs/{}/meta.json: cannot recompute the length penalty".format(rid, r["run_id"]))
                continue
            lp = meta["reward"]["length_penalty"]
            if t.get("response_sha256") is None:
                s["no_hash"] += 1
                problems.append("{}: the trainer record has no response hash (no tokenizer?): cannot tell that it is the "
                                "same response".format(rid))
            elif t["response_sha256"] != r["response_sha256"]:
                problems.append("{}: NOT the same response: the trainer's decoded response ({} chars) differs from the "
                                "judged one ({} chars)".format(rid, t["response_chars"], r["response_chars"]))
            else:
                s["same_response"] += 1
            ok = r["reason"] in ("ok", "reasoning_failed")   # a correct answer; reasoning_failed: runs before it was removed
            s["at_cap"] += bool(t["at_cap"])
            s["correct"] += ok
            ramp, penalty = expected_penalty(r["reward_env"], ok, t["tokens"], lp)
            if ok != t["ok"]:
                problems.append("{}: env verdict {} but trainer ok={}".format(rid, r["reason"], t["ok"]))
            if abs(t["reward_in"] - r["reward_env"]) > TOL:
                problems.append("{}: the trainer got reward {} but the env returned {}".format(rid, t["reward_in"], r["reward_env"]))
            if (ramp is None) != (t["ramp"] is None) or (ramp is not None and abs(ramp - t["ramp"]) > TOL):
                problems.append("{}: ramp {} recorded, {} recomputed from {} tokens".format(rid, t["ramp"], ramp, t["tokens"]))
            if abs(penalty - t["length_penalty"]) > TOL:
                problems.append("{}: length penalty {} recorded, {} recomputed".format(rid, t["length_penalty"], penalty))
            everyone = lp.get("applies_to", "correct") == "all"
            before = t["reward_before_neutral"] if t.get("failed_call_neutral") else t["reward_final"]
            if t.get("failed_call_neutral"):
                s["neutral"] += 1
                if r["reason"] != "failed_call":
                    problems.append("{}: reward replaced (failed_call neutral) but the env verdict is {}".format(rid, r["reason"]))
                neutral.append((step, r["index"], rid, t["reward_final"]))
            else:
                others[(step, r["index"])].append(t["reward_final"])
            diff, want = before - r["reward_env"], -(penalty if ok or everyone else 0.0) - t["overlong_penalty"]
            if abs(diff - want) > TOL:
                problems.append("{}: final - env reward = {:.6f}, expected {:.6f} ({})".format(
                    rid, diff, want, "-length penalty" if ok or everyone else "not correct: 0"))
            s["negative"] += t["reward_final"] < 0
            s["penalised"] += penalty > 0
            s["overlong"] += t["overlong_penalty"] > 0
    for step, index, rid, got in neutral:
        rest = others[(step, index)]
        want = sum(rest) / len(rest) if rest else 0.0
        if abs(got - want) > TOL:
            problems.append("{}: failed_call neutral reward {} but the other {} of its group average {}".format(
                rid, got, len(rest), want))
    return problems, dict(s)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("dir")
    a.add_argument("--steps", help="e.g. 1-6 or 3")
    a.add_argument("--quiet", action="store_true", help="only the summary and the number of problems")
    args = a.parse_args()
    steps = None
    if args.steps:
        lo, _, hi = args.steps.partition("-")
        steps = list(range(int(lo), int(hi or lo) + 1))
    problems, s = verify(args.dir, steps)
    n = s.get("rollouts", 0)
    print("{} rollouts, {} judge calls; {} correct, {} with a length penalty; stopped at the cap: {} ({:.1%})".format(
        n, s.get("judge_calls", 0), s.get("correct", 0), s.get("penalised", 0), s.get("at_cap", 0),
        s.get("at_cap", 0) / n if n else 0))
    print("same response in both records (sha256): {} of {} joined".format(s.get("same_response", 0),
                                                                         n - s.get("no_trainer_record", 0)))
    if s.get("negative"):
        print("{} rollouts with a negative final reward".format(s["negative"]))
    if s.get("neutral"):
        print("{} rollouts with a failed judge call given the group mean (failed_call neutral)".format(s["neutral"]))
    if s.get("overlong"):
        print("{} rollouts with the DAPO overlong term".format(s["overlong"]))
    if s.get("no_trainer_record"):
        print("{} rollouts without a trainer record".format(s["no_trainer_record"]))
    for p in problems[: 0 if args.quiet else 50]:
        print("PROBLEM " + p)
    print("{}: {} problem(s)".format("FAIL" if problems else "OK", len(problems)))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
