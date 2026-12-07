#!/usr/bin/env python3
"""
Verify the so_openq rollout log of a finished run (skyrl_extensions/judge/rollout_log.py). Standard library only.

    python tools/so_openq_verify.py <rollouts dir> [--steps 1-6] [--quiet]

    --steps   training steps (the "step" of the trainer records); a rollout never trained counts by its batch step

The two records of a rollout are joined by id wherever they are (fully-async: the rollout record in the file of the
step its group was handed to the generator, the trainer record in the file of the step that trained it). Every
trainer record needs its rollout record, and every rollout record of the training phase its trainer record, except
that a fully-async run (runs/<run_id>/meta.json: fully_async) ends with groups still generating: a group none of
whose rollouts has a trainer record is reported as never trained, not as a problem. Steps: batch_step <= gen_step
<= step; step - gen_step (the staleness SkyRL logs) is counted.
For every rollout with both records:
  - the length penalty, recomputed here from the token count and the run's settings (runs/<run_id>/meta.json:
    reward.length_penalty), against the recorded ramp and penalty:
        ramp = clamp((tokens - start) / (end - start), 0, 1)
        applies_to all:      every rollout pays max * ramp, rewards can go below 0
        applies_to correct:  correct answers (verdict ok) pay reward_env - max(0, reward_env - max * ramp), others 0
  - the two records belong to the same response: the trainer's response_sha256 (its response_ids decoded without
    special tokens) equals the env's (the text it judged, special tokens kept), modulo special tokens: equal to the
    env's stored hash, or to the hash of its stored response with the special tokens removed (same_response); the
    reward alone cannot tell, most rewards are 0
  - final reward - env reward = -(length penalty): for every rollout with applies_to all; for correct ones with
    applies_to correct, 0 for the others (minus the DAPO overlong term if that was on); and the reward the trainer
    got = the env's reward. For a rollout whose judge call failed and whose reward was replaced (failed_call neutral)
    this holds for reward_before_neutral, and reward_final = the mean final reward of the other rollouts of its group
    (same run, training step and dataset index), 0 if all of them failed
  - the judge's reasoning text is not empty, for every judge call made
  - how many rollouts stopped at the generation cap
Exit code 1 if any check fails.
"""
import argparse
import collections
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from skyrl_extensions.judge import rollout_log  # noqa: E402

TOL = 1e-6
# The env's special-token pattern (skyrl_extensions/judge/so_openq_reward/chunks.py SPECIAL; a copy, as this tool is
# standard library only and chunks.py imports pydantic; checks/tests/test_async_rollout_log.py keeps them equal).
SPECIAL = re.compile(r"<\|[^|<>\s]{1,40}\|>")
# The end of a turn as the model writes it: the only special tokens in almost every response.
TURN_END = re.compile(r"(?:<\|assistant\|>|<\|endoftext\|>)+\Z")


def same_response(r, t):
    """Whether the trainer record's response hash is the env record's response. The env's text keeps the special
    tokens (SkyRL's HTTP inference client decodes with skip_special_tokens=False, so it ends in e.g.
    <|assistant|><|endoftext|>); the trainer hashes decode(response_ids, skip_special_tokens=True). So: equal to the
    stored hash, or to the hash of the stored full response without special tokens (the judge and reward strip them
    too), or without only the end-of-turn tail (a model can also write tags like <|extra_17|> that look special but
    are ordinary tokens, which the trainer's decode keeps). A record whose stored response is not the full hashed
    text: the stored hash only."""
    if t["response_sha256"] == r["response_sha256"]:
        return True
    text = r.get("response")
    if not isinstance(text, str) or rollout_log.text_sha256(text) != r["response_sha256"]:
        return False
    return t["response_sha256"] in (rollout_log.text_sha256(SPECIAL.sub("", text)),
                                    rollout_log.text_sha256(TURN_END.sub("", text)))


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
    neutral, others = [], collections.defaultdict(list)   # failed_call neutral: (group, id, reward); the rest
    trained_groups, untrained = set(), collections.defaultdict(list)   # (run_id, batch step, dataset index)
    staleness = collections.Counter()

    def meta_of(run):
        if run not in metas:
            metas[run] = rollout_log.meta(d, run)
        return metas[run]

    only = set(steps) if steps else None
    for j in rollout_log.joined(d):
        r, t = j["rollout"], j["trainer"]
        if t is not None and r is not None:
            trained_groups.add((r["run_id"], rollout_log.batch_step(r), r["index"]))   # whatever the --steps
        if only is not None and (t["step"] if t is not None else rollout_log.batch_step(r)) not in only:
            continue
        if r is None:
            problems.append("{}: trainer record without a rollout record".format(t["id"]))
            continue
        rid = r["id"]
        s["rollouts"] += 1
        for kind in ("correctness", "chunks"):
            for c in r[kind]:
                s["judge_calls"] += 1
                if not (c.get("reasoning") or "").strip():
                    s["empty_reasoning"] += 1
                    problems.append("{}: {} call {} has no reasoning text".format(rid, kind, c.get("run", c.get("chunk"))))
        group = (r["run_id"], rollout_log.batch_step(r), r["index"])
        if t is None:
            s["no_trainer_record"] += 1
            if r.get("phase") in (None, "train"):
                untrained[group].append(rid)
            continue
        step, gen = t["step"], rollout_log.gen_step(t)
        if not (rollout_log.batch_step(r) is None or rollout_log.batch_step(r) <= gen <= step):
            problems.append("{}: steps out of order: batch_step {}, gen_step {}, step {} (want batch_step <= gen_step "
                            "<= step)".format(rid, rollout_log.batch_step(r), gen, step))
        staleness[step - gen] += 1
        meta = meta_of(r["run_id"])
        if meta is None:
            problems.append("{}: no runs/{}/meta.json: cannot recompute the length penalty".format(rid, r["run_id"]))
            continue
        lp = meta["reward"]["length_penalty"]
        if t.get("response_sha256") is None:
            s["no_hash"] += 1
            problems.append("{}: the trainer record has no response hash (no tokenizer?): cannot tell that it is the "
                            "same response".format(rid))
        elif not same_response(r, t):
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
            neutral.append(((r["run_id"], step, r["index"]), rid, t["reward_final"]))
        else:
            others[(r["run_id"], step, r["index"])].append(t["reward_final"])
        diff, want = before - r["reward_env"], -(penalty if ok or everyone else 0.0) - t["overlong_penalty"]
        if abs(diff - want) > TOL:
            problems.append("{}: final - env reward = {:.6f}, expected {:.6f} ({})".format(
                rid, diff, want, "-length penalty" if ok or everyone else "not correct: 0"))
        s["negative"] += t["reward_final"] < 0
        s["penalised"] += penalty > 0
        s["overlong"] += t["overlong_penalty"] > 0
    for group, rid, got in neutral:
        rest = others[group]
        want = sum(rest) / len(rest) if rest else 0.0
        if abs(got - want) > TOL:
            problems.append("{}: failed_call neutral reward {} but the other {} of its group average {}".format(
                rid, got, len(rest), want))
    for group, rids in untrained.items():
        if group in trained_groups:
            problems.extend("{}: no trainer record, but other rollouts of its group have one".format(rid) for rid in rids)
        elif (meta_of(group[0]) or {}).get("fully_async"):
            s["never_trained_groups"] += 1          # still generating when the run ended
            s["never_trained"] += len(rids)
        else:
            problems.extend("{}: no trainer record (step not finished?)".format(rid) for rid in rids)
    s["staleness"] = dict(sorted(staleness.items()))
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
    if s.get("never_trained"):
        print("{} rollouts ({} groups) generated but never trained (fully-async: still generating when the run "
              "ended)".format(s["never_trained"], s["never_trained_groups"]))
    if set(s.get("staleness") or {}) - {0}:
        print("trained at a later step than generated (step - gen_step: rollouts): {}".format(
            ", ".join("{}: {}".format(k, v) for k, v in s["staleness"].items())))
    for p in problems[: 0 if args.quiet else 50]:
        print("PROBLEM " + p)
    print("{}: {} problem(s)".format("FAIL" if problems else "OK", len(problems)))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
