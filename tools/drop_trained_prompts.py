#!/usr/bin/env python3
"""
Write the training parquet without the prompts a run has already trained on, to continue that run from an HF export
(no full checkpoint: SkyRL's own resume, which skips them itself, is not possible).

    python tools/drop_trained_prompts.py <in.parquet> <out.parquet> --rollouts <rollouts dir> --run-id ID --through STEP

    <rollouts dir>  <paths.runs>/rollouts/<project_name> (skyrl_extensions/judge/rollout_log.py)
    --run-id        the run (several runs of one project share the directory)
    --through       prompts trained at steps 1..STEP are dropped (trainer records, so async runs are right too)
Needs pyarrow (the container's /opt/venv). Row order and schema are kept. Every dropped row is checked by uuid against
the log; an existing <out.parquet> is never overwritten. The "index" in the new run's rollout log is the row in
<out.parquet>: use the uuid to match prompts across the two runs.
"""
import argparse
import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from skyrl_extensions.judge import rollout_log  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--through", type=int, required=True)
    a = ap.parse_args()
    if os.path.exists(a.dst):
        sys.exit("{} already exists".format(a.dst))

    trained, uuid_of = {}, {}                  # step -> row indices; row index -> uuid in the log
    for step in range(1, a.through + 1):
        for r in rollout_log.read(rollout_log.step_path(a.rollouts, step)):
            if r["run_id"] != a.run_id or r.get("index") is None:
                continue
            if r["record"] == "trainer":
                trained.setdefault(r["step"], set()).add(int(r["index"]))
            elif r["record"] == "rollout" and r.get("phase") in (None, "train"):
                uuid_of[int(r["index"])] = r["uuid"]
    missing = [s for s in range(1, a.through + 1) if s not in trained]
    if missing:
        sys.exit("no trainer records of {} at steps {}".format(a.run_id, missing))
    drop = set().union(*(trained[s] for s in range(1, a.through + 1)))

    table = pq.read_table(a.src)
    uuids = [x["uuid"] for x in table.column("extra_info").to_pylist()]
    bad = [i for i in drop if i >= len(uuids) or uuid_of.get(i) != uuids[i]]
    if bad:
        sys.exit("{} trained prompts do not match {} by uuid, e.g. row {}".format(len(bad), a.src, bad[0]))
    keep = [i for i in range(table.num_rows) if i not in drop]
    os.makedirs(os.path.dirname(os.path.abspath(a.dst)), exist_ok=True)
    pq.write_table(table.take(pa.array(keep)), a.dst)
    print("{}: {} rows, {} trained at steps 1-{} dropped, {} left -> {}".format(
        a.src, table.num_rows, len(drop), a.through, len(keep), a.dst))


if __name__ == "__main__":
    main()
