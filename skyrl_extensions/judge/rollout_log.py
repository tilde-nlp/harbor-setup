"""
Rollout log of the judge env: every rollout and every judge call, on disk. Standard library only (the reading tools
use it too). On with judge.save_rollouts: true (render.py sets JUDGE_ROLLOUTS_DIR).

Where: <paths.runs>/rollouts/<project_name>/, the same directory for every submission of the run, so a resumed run
(a new run dir) continues the same files; each run dir links to it as <run dir>/rollouts. Per submission,
runs/<run_id>/ holds config.yaml, skyrl_args, git.txt (the commit), git.diff and meta.json (the reward settings;
fully_async: whether the trainer was SkyRL's fully-async one).

    step_000001.jsonl.gz    JSON lines, two kinds of record joined by "id":
        "record": "rollout"   written by the env as each rollout finishes: ids, prompt, full response, precheck, answer
                              and format, every correctness and chunk call (reasoning text, raw reply, parsed result,
                              tries, tokens, seconds), n, the reasoning and format penalties, the env's reward.
                              batch_step: the global_step in the batch metadata the generator got. It names the file
                              the record is in (step_<batch_step>) and is part of the id.
        "record": "trainer"   written by the trainer when it trains on the rollout: step (the training step that used
                              it), gen_step, batch_step, generated token count, stop reason (at the cap or not), the
                              reward that came in, the length ramp and penalty, the DAPO overlong term, the final reward
                              (the one the advantage is computed from), and response_sha256 / response_chars of
                              tokenizer.decode(response_ids, skip_special_tokens=True). The env's text (the rollout
                              record's response and response_sha256) keeps the special tokens (SkyRL's HTTP inference
                              client decodes with skip_special_tokens=False: it ends in e.g. <|assistant|><|endoftext|>),
                              the trainer's does not: tools/so_openq_verify.py takes the two records for the same
                              response when the hashes are equal modulo special tokens. It is in step_<step>.
    id = <run_id>:<batch_step>:<dataset index>:<sample>. The generator hands every env its id and returns the same ids
    with its output (postprocess.RolloutMetaMixin), so the trainer writes the id the env used. A step that is run again
    after a resume appends records with another run_id: nothing is overwritten.

    The steps. Sync trainer: batch_step = gen_step = step, and both records of a rollout are in the same file.
    Fully-async trainer (trainer.fully_async.enabled): a group is generated while earlier steps train and is trained
    at a later step. batch_step is taken when the worker takes the prompt, gen_step after it got its staleness slot
    (SkyRL's global_step_when_scheduled: step - gen_step is the staleness SkyRL logs as async/staleness_*), so
    batch_step <= gen_step <= step. The rollout record is then in an earlier file than the trainer record: tools
    read the log with joined() (every rollout, streaming) or trained() (the rollouts of one training step). Groups
    still generating when the run ended have rollout records and no trainer record ("never trained").

    Logs written before gen_step existed (sync only): the rollout record has "step" instead of "batch_step", the
    trainer record no gen_step / batch_step; the readers take step for both (sync: they are equal).

Each record is its own gzip member, appended under one lock and closed at once: the file is valid gzip after every
record, many env threads (and the trainer, in the same process) can write, and a crash loses at most the record being
written. read() reads member by member and skips a damaged one (a crash in the middle of a write, then a resumed run
appending after it). A failed write prints a warning and is counted (failures()); it never stops training.
"""
import gzip
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import uuid
import zlib

_lock = threading.Lock()
_failures = 0
_RUN_FILES = ("config.yaml", "skyrl_args", "git.txt", "git.diff")


def directory():
    return os.environ.get("JUDGE_ROLLOUTS_DIR") or None


def enabled():
    return directory() is not None


def run_id():
    return os.path.basename((os.environ.get("RUN_DIR") or "").rstrip("/")) or "local"


def rollout_id(step, index, sample):
    return "{}:{}:{}:{}".format(run_id(), step, index, sample)


def step_path(d, step):
    return os.path.join(d, "step_{:06d}.jsonl.gz".format(step) if isinstance(step, int) else "step_unknown.jsonl.gz")


def text_sha256(text):
    """The id of a response's text: env record (the text env.step judged) = trainer record (its response_ids decoded)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def failures():
    return _failures


def _warn(what, e):
    global _failures
    _failures += 1
    if _failures <= 5 or _failures % 100 == 0:
        print("WARNING rollout log: {} failed ({} so far): {}: {}".format(what, _failures, type(e).__name__, e),
              file=sys.stderr, flush=True)


def write(step, record, d=None):
    """Append one record to the step's file. -> True if written. Never raises."""
    d = d or directory()
    if not d:
        return False
    try:
        data = gzip.compress((json.dumps(record, ensure_ascii=False, default=str) + "\n").encode("utf-8"), compresslevel=6)
        with _lock:
            with open(step_path(d, step), "ab") as f:
                f.write(data)
                f.flush()
        return True
    except Exception as e:  # noqa: BLE001 - a log must not stop training
        _warn("write to {}".format(step_path(d, step)), e)
        return False


def setup(meta, d=None):
    """Once per submission, in the driver: the directory, runs/<run_id>/ (run files, meta.json), <run dir>/rollouts."""
    d = d or directory()
    if not d:
        return
    run_dir, here, commit = os.environ.get("RUN_DIR"), os.path.join(d, "runs", run_id()), None
    try:   # each part on its own: one that fails does not take the others with it
        os.makedirs(here, exist_ok=True)
        if run_dir and os.path.exists(os.path.join(run_dir, "git.txt")):
            first = open(os.path.join(run_dir, "git.txt")).readline().strip()
            commit = first.split(":", 1)[1].strip() if first.startswith("commit:") else None
        with open(os.path.join(here, "meta.json"), "w") as f:
            json.dump({"run_id": run_id(), "job_id": os.environ.get("SLURM_JOB_ID"),
                       "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit, **meta}, f, indent=2, default=str)
    except Exception as e:  # noqa: BLE001
        _warn("meta.json in {}".format(here), e)
    for name in _RUN_FILES if run_dir else ():
        try:
            if os.path.exists(os.path.join(run_dir, name)):
                shutil.copy2(os.path.join(run_dir, name), os.path.join(here, name))
        except Exception as e:  # noqa: BLE001
            _warn("copy of {}".format(name), e)
    try:
        link = os.path.join(run_dir or "", "rollouts")
        if run_dir and not os.path.lexists(link):
            os.symlink(d, link)
    except Exception as e:  # noqa: BLE001
        _warn("link {}".format(link), e)
    print("rollout log: {} (this run: runs/{})".format(d, run_id()), flush=True)


def ids(extras):
    """(id, batch_step, phase, index, sample) of an env's rollout, from extras["rollout_meta"] (postprocess.
    RolloutMetaMixin; its "step" is the batch metadata's global_step)."""
    m = (extras or {}).get("rollout_meta") or {}
    step, index, sample = m.get("step"), m.get("index"), m.get("sample")
    rid = rollout_id(step, index, sample) if step is not None and index is not None else "{}:?:{}".format(run_id(), uuid.uuid4().hex)
    return rid, step, m.get("phase"), index, sample


def write_rollout(extras, prompt, response, judge_record, seconds):
    """The env's record of one rollout, into step_<batch_step>. judge_record: a callable -> the judge's part
    (judges.SoOpenQ.record), called here so that an error in it is a warning, like a failed write. Never raises."""
    try:
        rid, step, phase, index, sample = ids(extras)
        info = (extras or {}).get("extra_info") or {}
        judge_part = judge_record()
    except Exception as e:  # noqa: BLE001
        _warn("rollout record", e)
        return False
    record = {"record": "rollout", "id": rid, "run_id": run_id(), "job_id": os.environ.get("SLURM_JOB_ID"),
              "batch_step": step, "phase": phase, "uuid": info.get("uuid"), "data_source": (extras or {}).get("data_source"),
              "index": index, "sample": sample, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "prompt": prompt, "response": response, "response_chars": len(response),
              "response_sha256": text_sha256(response),
              **judge_part, "judge_seconds": seconds}
    return write(step, record)


# ---------------------------------------------------------------- reading
_MAGIC = b"\x1f\x8b\x08"


def read(path):
    """Records of one file, member by member. A damaged member (a crash while writing it: truncated, or followed by
    the members a resumed run appended) is reported and skipped; reading goes on at the next member."""
    out = []
    try:
        with open(path, "rb") as f:
            data = f.read()
    except FileNotFoundError:
        return out
    view, pos, skipped = memoryview(data), 0, []
    while pos < len(data):
        d, parts, end = zlib.decompressobj(wbits=31), [], pos     # one gzip member, fed in pieces: no copy of the rest
        try:
            while not d.eof and end < len(data):
                piece = view[end:end + 65536]
                end += len(piece)
                parts.append(d.decompress(piece))
            if not d.eof:
                raise EOFError("truncated")
            text = b"".join(parts).decode("utf-8")
            out.extend(json.loads(line) for line in text.split("\n") if line.strip())   # not splitlines: \u2028
            pos = end - len(d.unused_data)
        except (zlib.error, EOFError, UnicodeDecodeError, json.JSONDecodeError) as e:
            nxt = data.find(_MAGIC, pos + 1)
            skipped.append("byte {}: {}: {}".format(pos, type(e).__name__, e))
            pos = len(data) if nxt < 0 else nxt
    if skipped:
        print("{}: skipped {} damaged gzip member(s) ({} records read): {}".format(
            path, len(skipped), len(out), "; ".join(skipped[:3])), file=sys.stderr)
    return out


def steps(d):
    """The step numbers of the files in d, sorted."""
    return sorted(int(n[5:11]) for n in os.listdir(d) if n.startswith("step_") and n[5:11].isdigit())


def load(d, step=None):
    """All records of a step's file (or of every file), as written: rollout records by batch_step, trainer records by
    training step. trained() / joined() pair them."""
    return [r for s in ([step] if step is not None else steps(d)) for r in read(step_path(d, s))]


def join(records):
    """id -> {"rollout": record or None, "trainer": record or None}, in file order."""
    out = {}
    for r in records:
        out.setdefault(r["id"], {"rollout": None, "trainer": None})[r["record"]] = r
    return out


def batch_step(r):
    """The step of the file a record's rollout record is in: batch_step (logs before it: step, = the training step)."""
    return r["batch_step"] if "batch_step" in r else r.get("step")


def gen_step(t):
    """A trainer record's gen_step (logs before it: sync, = step)."""
    return t["gen_step"] if t.get("gen_step") is not None else t["step"]


def trained(d, step):
    """The rollouts of one training step: [{"rollout": record or None, "trainer": record}] for its trainer records,
    each rollout record from its batch_step's file, in the order of the rollout records (batch step, then file
    order; sync: the file's order); then the rollout records of step_<step> that no trainer record of this step claims
    ({"trainer": None}: eval rollouts, groups trained at a later step or never), in file order."""
    here = read(step_path(d, step))
    trainers = {t["id"]: t for t in here if t.get("record") == "trainer" and t.get("step", step) == step}
    rollouts, where = {}, {}
    for i, r in enumerate(r for r in here if r.get("record") == "rollout"):
        rollouts[r["id"]], where[r["id"]] = r, (step, i)
    wanted = set(trainers) - set(rollouts)
    for s in sorted({batch_step(trainers[k]) for k in wanted} - {step, None}):
        for i, r in enumerate(r for r in read(step_path(d, s)) if r.get("record") == "rollout"):
            if r["id"] in wanted:
                rollouts[r["id"]], where[r["id"]] = r, (s, i)
    paired = sorted((k for k in trainers if k in rollouts and k in where), key=lambda k: where[k])
    return ([{"rollout": rollouts[k], "trainer": trainers[k]} for k in paired]
            + [{"rollout": None, "trainer": t} for k, t in trainers.items() if k not in rollouts]
            + [{"rollout": r, "trainer": None} for r in here if r.get("record") == "rollout" and r["id"] not in trainers])


def find_trainer(d, rid, after):
    """The trainer record with id rid in step_<after> or a later file, or None (reads files until it is found)."""
    for s in steps(d):
        if after is not None and s < after:
            continue
        for t in read(step_path(d, s)):
            if t.get("record") == "trainer" and t["id"] == rid:
                return t
    return None


def joined(d):
    """
    Every rollout of the log, one file at a time in step order: yields {"rollout": record or None, "trainer": record
    or None}. A trainer record is paired with its rollout record when the trainer record is read (the rollout record
    is in the same or an earlier file: batch_step <= step); rollout records of another phase (eval) come at once
    with trainer None; rollout records that no trainer record claimed come at the end (never trained, or a lost
    record). Memory: the rollouts waiting for their training step, not the whole log.
    """
    pending = {}
    for s in steps(d):
        recs = read(step_path(d, s))
        for r in recs:
            if r.get("record") != "rollout":
                continue
            if r.get("phase") not in (None, "train"):
                yield {"rollout": r, "trainer": None}
            else:
                pending[r["id"]] = r
        for t in recs:
            if t.get("record") == "trainer":
                yield {"rollout": pending.pop(t["id"], None), "trainer": t}
    for r in pending.values():
        yield {"rollout": r, "trainer": None}


def meta(d, rid):
    p = os.path.join(d, "runs", rid, "meta.json")
    return json.load(open(p)) if os.path.exists(p) else None
