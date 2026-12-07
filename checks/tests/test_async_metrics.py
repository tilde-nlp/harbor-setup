"""
The metric readers (tools/collect_metrics.py, checks/runlog.py behind ./check.sh run) on a fully-async log:
one row per step with reward, policy and timing together, progress read, truncated logs handled, and a
real sync log read as before. Plain Python:   python -m pytest checks/tests/test_async_metrics.py

fixtures/async_console.log is SYNTHETIC (no async run existed when it was written; see its header).
fixtures/sync_console.log is an excerpt of a real sync log (steps 11-12 of 20261203-181914-so_openq_points).
"""
import importlib.util
import os

import pytest

from checks import runlog

HERE = os.path.dirname(os.path.abspath(__file__))
ASYNC_LOG = os.path.join(HERE, "fixtures", "async_console.log")
SYNC_LOG = os.path.join(HERE, "fixtures", "sync_console.log")


def _collect_metrics():
    spec = importlib.util.spec_from_file_location(
        "collect_metrics", os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools", "collect_metrics.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cm = _collect_metrics()


def _expected(step):
    """The per-step values the fixture was written with (make them distinct so a shifted row shows)."""
    return {"reward/avg_raw_reward": 0.2 + step / 100 + 0.001234, "policy/grad_norm": 0.3 + step / 10,
            "timing/step": 300.0 + 10 * step, "timing/wait_for_generation_buffer": 200.0 + step,
            "async/staleness_mean": 0.25 * ((step - 1) % 4)}


def _cut(tmp_path, keep):
    """The async fixture up to and including the first line for which keep(lines so far, line) says stop."""
    out = []
    with open(ASYNC_LOG, errors="replace") as f:
        for line in f:
            out.append(line)
            if keep(out, line):
                break
    p = tmp_path / "slurm-1.out"
    p.write_text("".join(out))
    return str(p)


def _nth(marker, n):
    """keep() for _cut: stop at the n-th line containing marker."""
    return lambda lines, line: marker in line and sum(marker in x for x in lines) == n


# ---------------------------------------------------------------- full async run
def test_collect_metrics_puts_both_async_blocks_on_one_row():
    rows, info = cm.parse_out(ASYNC_LOG)
    assert [r["trainer/global_step"] for r in rows] == [1, 2, 3, 4, 5, 6]
    for r in rows:
        step = r["trainer/global_step"]
        for key, value in _expected(step).items():
            assert r[key] == pytest.approx(value, abs=1e-4), (step, key)
        assert "timing/generate" not in r
        assert r["ray/node.0.cpu_ram_used_gb"] == pytest.approx(200.0 + step)   # ray/* comes in the timing block
    assert ("timing/save_hf_model" in rows[1]) and ("timing/save_hf_model" not in rows[0])   # saves of even steps
    assert rows[2]["async/staleness_violation_count"] == 1
    # full-precision values from log lines still land on their own step, not on the timing block's
    assert rows[0]["reward/avg_raw_reward"] == pytest.approx(0.211234, abs=1e-9)
    assert rows[1]["time/step_start"] == "2026-12-08 10:05:16.000"     # logged after step 1's timing block
    assert rows[1]["log/example_total_reward"] == pytest.approx(0.2)
    assert info["steps_logged"] == 6 and info["last_step"] == 6


def test_runlog_puts_both_async_blocks_on_one_step_and_reads_the_progress():
    steps, errors, progress = runlog.parse(ASYNC_LOG)
    assert [int(s[runlog.STEP]) for s in steps] == [1, 2, 3, 4, 5, 6]
    for s in steps:
        for key, value in _expected(int(s[runlog.STEP])).items():
            assert s[key] == pytest.approx(value, abs=1e-4), (s[runlog.STEP], key)
    assert progress == (6, 6)
    assert errors == []
    table = runlog.table(steps)
    assert table[0].split()[-2:] == ["reward", "step_s"]
    assert table[1].split()[-2:] == ["0.211", "310"]          # step 1: its own reward and its own step time
    assert table[-1].split()[-2:] == ["0.261", "360"]


def test_check_run_on_async_log(tmp_path):
    from checks.lib import PASS, Ctx
    ctx = Ctx("/nonexistent", run_dir=str(tmp_path), log=ASYNC_LOG)
    res = runlog.run_steps(ctx)
    assert res.status == PASS and "steps 1..6 of 6" in res.summary
    assert runlog.run_errors(ctx).status == PASS


# ---------------------------------------------------------------- truncated async logs
def test_log_ending_inside_a_timing_block(tmp_path):
    """Job killed while step 4's timing block was being written: step 4 keeps its metrics, no timings."""
    log = _cut(tmp_path, _nth("'timing/run_training'", 4))
    rows, _ = cm.parse_out(log)
    steps, _, progress = runlog.parse(log)
    for got in (rows, steps):
        assert [int(r[runlog.STEP]) for r in got] == [1, 2, 3, 4]
        assert got[3]["reward/avg_raw_reward"] == pytest.approx(_expected(4)["reward/avg_raw_reward"], abs=1e-4)
        assert "timing/step" not in got[3] and "timing/compute_advantages_and_returns" not in got[3]
        assert got[2]["timing/step"] == pytest.approx(330.0)
    assert progress == (4, 6)


def test_log_ending_with_a_timing_block(tmp_path):
    """Log ends right after step 3's timing block (running job): every step complete."""
    log = _cut(tmp_path, _nth("'vllm/train/num_requests_running'", 3))
    rows, _ = cm.parse_out(log)
    steps, _, progress = runlog.parse(log)
    for got in (rows, steps):
        assert [int(r[runlog.STEP]) for r in got] == [1, 2, 3]
        assert got[2]["timing/step"] == pytest.approx(330.0)
        assert got[2]["policy/grad_norm"] == pytest.approx(0.6)
    assert progress == (3, 6)


def test_log_ending_between_the_two_blocks(tmp_path):
    """Log ends after step 2's metrics block, before its timings: the metrics are there."""
    log = _cut(tmp_path, _nth("'trainer/global_step'", 2))
    rows, _ = cm.parse_out(log)
    steps, _, _ = runlog.parse(log)
    for got in (rows, steps):
        assert [int(r[runlog.STEP]) for r in got] == [1, 2]
        assert "timing/step" not in got[1] and got[0]["timing/step"] == pytest.approx(310.0)


# ---------------------------------------------------------------- sync log: as before
def test_sync_log_reads_as_before():
    rows, info = cm.parse_out(SYNC_LOG)
    assert [r["trainer/global_step"] for r in rows] == [11, 12]
    assert rows[0]["timing/generate"] == pytest.approx(458.2677) and rows[1]["timing/generate"] == pytest.approx(683.4734)
    assert rows[0]["timing/step"] == pytest.approx(609.5103)
    assert rows[0]["reward/avg_raw_reward"] == pytest.approx(0.221470833984375, abs=1e-12)   # full precision
    assert rows[1]["time/step_start"] == "2026-12-03 19:00:08.538"
    assert rows[0]["trainer/tokens_per_second_per_gpu"] == pytest.approx(209.4194)
    assert info["steps_logged"] == 2 and "timing/wait_for_generation_buffer" not in rows[0]

    steps, errors, progress = runlog.parse(SYNC_LOG)
    assert [int(s[runlog.STEP]) for s in steps] == [11, 12]
    assert steps[0]["timing/generate"] == pytest.approx(458.2677) and steps[1]["timing/step"] == pytest.approx(777.896)
    assert progress == (12, 88) and errors == []
    # as before: what follows trainer/global_step in a sync block is counted towards the next step
    assert "trainer/tokens_per_second_per_gpu" not in steps[0] and steps[1]["trainer/tokens_per_second_per_gpu"] == pytest.approx(209.4194)
