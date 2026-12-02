"""
Rollout log of the judge env: every rollout and every judge call, on disk. Standard library only (the reading tools
use it too). On with judge.save_rollouts: true (render.py sets JUDGE_ROLLOUTS_DIR).

Where: <paths.runs>/rollouts/<project_name>/, the same directory for every submission of the run, so a resumed run
(a new run dir) continues the same files; each run dir links to it as <run dir>/rollouts. Per submission,
runs/<run_id>/ holds config.yaml, skyrl_args, git.txt (the commit), git.diff and meta.json (the reward settings).

    step_000001.jsonl.gz    one per training step, JSON lines, two kinds of record joined by "id":
        "record": "rollout"   written by the env as each rollout finishes: ids, prompt, full response, precheck, answer
                              and format, every correctness and chunk call (reasoning text, raw reply, parsed result,
                              tries, tokens, seconds), n, the reasoning and format penalties, the env's reward
        "record": "trainer"   written by the trainer once the step's rollouts are in: generated token count, stop reason
                              (at the cap or not), the reward that came in, the length ramp and penalty, the DAPO
                              overlong term, the final reward (the one the advantage is computed from), and
                              response_sha256 / response_chars of tokenizer.decode(response_ids, skip_special_tokens=True)
                              (SkyRL guarantees that this is the text env.step got): equal to the rollout record's
                              response_sha256 when both records belong to the same response (tools/so_openq_verify.py)
    id = <run_id>:<step>:<dataset index>:<sample>. A step that is run again after a resume appends records with
    another run_id: nothing is overwritten.

Each record is its own gzip member, appended under one lock and closed at once: the file is valid gzip after every
record, many env threads can write, and a crash loses at most the record being written. gzip.open reads the
concatenation. A failed write prints a warning and is counted (failures()); it never stops training.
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
    """(id, step, phase, index, sample) of an env's rollout, from extras["rollout_meta"] (postprocess.RolloutMetaMixin)."""
    m = (extras or {}).get("rollout_meta") or {}
    step, index, sample = m.get("step"), m.get("index"), m.get("sample")
    rid = rollout_id(step, index, sample) if step is not None and index is not None else "{}:?:{}".format(run_id(), uuid.uuid4().hex)
    return rid, step, m.get("phase"), index, sample


def write_rollout(extras, prompt, response, judge_record, seconds):
    """The env's record of one rollout. judge_record: a callable -> the judge's part (judges.SoOpenQ.record), called
    here so that an error in it is a warning, like a failed write. Never raises."""
    try:
        rid, step, phase, index, sample = ids(extras)
        info = (extras or {}).get("extra_info") or {}
        judge_part = judge_record()
    except Exception as e:  # noqa: BLE001
        _warn("rollout record", e)
        return False
    record = {"record": "rollout", "id": rid, "run_id": run_id(), "job_id": os.environ.get("SLURM_JOB_ID"),
              "step": step, "phase": phase, "uuid": info.get("uuid"), "data_source": (extras or {}).get("data_source"),
              "index": index, "sample": sample, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "prompt": prompt, "response": response, "response_chars": len(response),
              "response_sha256": text_sha256(response),
              **judge_part, "judge_seconds": seconds}
    return write(step, record)


# ---------------------------------------------------------------- reading
def read(path):
    """Records of one file. A truncated last record (crash while writing) is reported and skipped."""
    out = []
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
    except (EOFError, gzip.BadGzipFile, json.JSONDecodeError) as e:
        print("{}: stopped after {} records: {}: {}".format(path, len(out), type(e).__name__, e), file=sys.stderr)
    return out


def steps(d):
    return sorted(int(n[5:11]) for n in os.listdir(d) if n.startswith("step_") and n[5:11].isdigit())


def load(d, step=None):
    """All records of a step (or of every step)."""
    return [r for s in ([step] if step is not None else steps(d)) for r in read(step_path(d, s))]


def join(records):
    """id -> {"rollout": record or None, "trainer": record or None}, in file order."""
    out = {}
    for r in records:
        out.setdefault(r["id"], {"rollout": None, "trainer": None})[r["record"]] = r
    return out


def meta(d, rid):
    p = os.path.join(d, "runs", rid, "meta.json")
    return json.load(open(p)) if os.path.exists(p) else None
