"""
The so_openq rollout log end to end with a fake judge (no model): JudgeEnv.step -> HTTP -> a fake OpenAI-compatible server
that answers like vLLM with a reasoning parser (the thinking in message.reasoning_content, apart from the JSON reply),
then the trainer hook (postprocess.JudgePostprocessMixin) -> step_000001.jsonl.gz. Checks that every field of the record
is there, that tools/so_openq_verify.py passes and tools/so_openq_show.py prints, that a resumed run appends, that
writes from many threads all land, and that a failed write only warns.
Needs openai, pydantic and skyrl_gym (the container has them; skipped elsewhere):
    ./check.sh selftest -k rollout_log
"""
import io
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

pytest.importorskip("openai")
pytest.importorskip("skyrl_gym")

from skyrl_extensions.judge import env as judge_env  # noqa: E402
from skyrl_extensions.judge import rollout_log  # noqa: E402
from skyrl_extensions.judge.dataset import so_openq_row  # noqa: E402
from skyrl_extensions.judge.judges import SoOpenQ  # noqa: E402
from skyrl_extensions.judge.postprocess import JudgePostprocessMixin  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "tools"))
import so_openq_show  # noqa: E402
import so_openq_verify  # noqa: E402

MODEL = "Thinklite-27B"
REWARD = {"reasoning_penalty": [0, 0.3, 0.45, 0.6], "format_penalty": 0.1,
          "length_penalty": {"applies_to": "all", "max": 0.2, "start": 4096, "end": 61440}}
STATED = {"points": [{"n": 1, "evidence": "4", "explanation": "The answer gives 4.", "status": "stated"}]}
MISSING = {"points": [{"n": 1, "evidence": "", "explanation": "Not given.", "status": "missing"}]}
CHUNK = {"issues": [{"evidence": "2 + 2 = 4", "kind": "wrong_step", "correction": "x"},
                    {"evidence": "a sentence the response does not contain", "kind": "invented", "correction": "y"}]}
PROMPT = "Put your final answer in \\boxed{}.\n\nWhat is 2 + 2?"
GOOD = "We add the numbers: 2 + 2 = 4.\n\nSo the sum is 4.\n\n\\boxed{4}<|endoftext|>"
CASES = {  # sample -> (response, correctness reply, what happens)
    0: (GOOD, STATED, "ok"),
    1: (GOOD.replace("\\boxed{4}", "\\boxed{5}"), MISSING, "wrong"),
    2: ("Let me think. " + "ab" * 150 + "\n\\boxed{4}", None, "precheck"),
    3: ("The sum is 4.", None, "no_answer"),
}
TOKENS = {0: 10000, 1: 61440, 2: 3000, 3: 200}


class FakeVLLM:
    """Correctness: the reply of the rollout (by its answer); first try of the first call: not JSON (one retry). Chunk:
    one issue whose evidence is in the chunk, one whose evidence is not. Every reply has reasoning_content and usage."""

    def __init__(self):
        self.requests, self.broken_once = [], False
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj):
                body = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._send({"data": [{"id": MODEL}]})

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(req)
                user = req["messages"][1]["content"]
                if "<chunk>" in user:
                    reply = json.dumps(CHUNK)
                elif not outer.broken_once:
                    outer.broken_once, reply = True, '{"points": [ cut off'
                else:
                    reply = json.dumps(MISSING if "<answer>\n5\n</answer>" in user else STATED)   # the wrong rollout's answer
                self._send({"id": "x", "object": "chat.completion", "created": 0, "model": MODEL,
                            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                                "role": "assistant", "content": reply,
                                "reasoning_content": "Thinking about the request ({} characters).".format(len(user))}}],
                            "usage": {"prompt_tokens": len(user) // 4, "completion_tokens": 321, "total_tokens": 0,
                                      "completion_tokens_details": {"reasoning_tokens": 300}}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:{}/v1".format(self.server.server_address[1])
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def run(monkeypatch, tmp_path):
    fake = FakeVLLM()
    run_dir = tmp_path / "previous_runs" / "20261202-120000-so_openq_points_smoke"
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text("judge: {name: so_openq}\n")
    (run_dir / "git.txt").write_text("commit: 0123abcd\ncommand: ./submit.sh x\n")
    (run_dir / "git.diff").write_text("")
    logdir = tmp_path / "previous_runs" / "rollouts" / "so_openq_points_smoke"
    monkeypatch.setattr(judge_env, "_client", None)
    monkeypatch.setattr(SoOpenQ, "_config", None)
    for k, v in {"JUDGE_NAME": "so_openq", "JUDGE_SERVED_NAME": MODEL, "JUDGE_URL": fake.url, "JUDGE_RETRIES": "0",
                 "JUDGE_TEMPERATURE": "0.6", "JUDGE_MAX_TOKENS": "16384", "JUDGE_REWARD": json.dumps(REWARD),
                 "JUDGE_EXTRA_BODY": json.dumps({"top_p": 0.95, "top_k": 20, "reasoning_effort": "medium"}),
                 "JUDGE_ROLLOUTS_DIR": str(logdir), "RUN_DIR": str(run_dir), "SLURM_JOB_ID": "777"}.items():
        monkeypatch.setenv(k, v)
    yield SimpleNamespace(fake=fake, logdir=str(logdir), run_dir=run_dir)
    fake.server.shutdown()


def env_step(sample, response, step=1):
    import skyrl_gym
    from skyrl_gym.envs.registration import register, registry

    if "judge" not in registry:
        register(id="judge", entry_point="skyrl_extensions.judge.env:JudgeEnv")
    row = so_openq_row({"uuid": "row-uuid-1", "prompt": [{"role": "user", "content": PROMPT}], "expected_answer": "4",
                        "answer_format": "boxed", "points_final": ["The sum is 4."]}, "so_openq", "test")
    extras = {k: v for k, v in row.items() if k not in ("prompt", "env_class")}
    extras["rollout_meta"] = {"step": step, "phase": "train", "index": "0", "sample": sample}   # RolloutMetaMixin
    e = skyrl_gym.make("judge", env_config={}, extras=extras)
    e.init(row["prompt"])
    out = e.step(response)
    return out["reward"], e.get_metrics()


class Trainer(JudgePostprocessMixin):
    def __init__(self, step):
        self.cfg = SimpleNamespace(
            trainer=SimpleNamespace(algorithm=SimpleNamespace(overlong_buffer_len=0, overlong_buffer_penalty_factor=1.0)),
            generator=SimpleNamespace(sampling_params=SimpleNamespace(max_generate_length=61440)))
        self.all_metrics, self.global_step = {}, step


class Base:
    def postprocess_generator_output(self, generator_output, uids, *args, **kwargs):
        return generator_output, uids


class FakeTokenizer:
    """decode(ids, skip_special_tokens=True) -> the response whose ids these are (first id = 1000 + sample)."""

    def decode(self, ids, skip_special_tokens=False):
        assert skip_special_tokens        # as SkyRL makes the text the env gets
        return CASES[ids[0] - 1000][0]


class FullTrainer(Trainer, Base):
    tokenizer = FakeTokenizer()


def one_step(step=1, swap=None):
    """Every case through the env, then the trainer hook with made-up token counts. -> {sample: env reward}.
    swap=(a, b): the trainer sees samples a and b under each other's trajectory ids (a broken join)."""
    rewards, metrics = {}, {}
    for sample, (response, _, _) in CASES.items():
        rewards[sample], metrics[sample] = env_step(sample, response, step)
    samples = sorted(CASES)
    tid = {s: s for s in samples}
    if swap:
        tid[swap[0]], tid[swap[1]] = swap[1], swap[0]
    FullTrainer(step).postprocess_generator_output({
        "rewards": [rewards[s] for s in samples], "env_metrics": [metrics[s] for s in samples],
        "response_ids": [[1000 + s] + [1] * (TOKENS[s] - 1) for s in samples],
        "stop_reasons": ["length" if TOKENS[s] >= 61440 else "stop" for s in samples],
        "trajectory_ids": [SimpleNamespace(instance_id="0", repetition_id=tid[s]) for s in samples]}, ["0"] * len(samples))
    return rewards


ROLLOUT_FIELDS = {"record", "id", "run_id", "job_id", "batch_step", "phase", "uuid", "data_source", "index", "sample", "time",
                  "prompt", "response", "response_chars", "response_sha256", "precheck", "answer", "answer_format", "correct", "correct_runs",
                  "correctness", "chunks", "chunks_basis", "n", "n_measure", "bin", "penalties", "partial", "reward_env", "reason",
                  "failed_calls", "judge_calls", "cancelled_calls", "judge_wall_seconds", "judge_seconds", "ended"}
CALL_FIELDS = {"reasoning", "reply", "error", "finish_reason", "server", "retries", "prompt_tokens", "completion_tokens",
               "reasoning_tokens", "seconds", "earlier_tries", "ended", "repetition"}
TRY_FIELDS = {"attempt", "error", "reply", "reasoning", "finish_reason", "prompt_tokens", "completion_tokens",
              "reasoning_tokens", "seconds", "server", "ended", "repetition"}
TRAINER_FIELDS = {"record", "id", "run_id", "step", "gen_step", "batch_step", "index", "sample", "tokens", "stop_reason", "at_cap",
                  "max_generate_length", "reward_in", "ok", "ramp", "length_penalty", "overlong_penalty", "reward_final",
                  "failed_call_neutral", "reward_before_neutral",
                  "response_sha256", "response_chars"}


def test_every_field_is_saved(run):
    rollout_log.setup({**SoOpenQ.settings_meta(), "max_generate_length": 61440})
    rewards = one_step()
    joined = rollout_log.join(rollout_log.load(run.logdir, 1))
    assert len(joined) == 4                                        # precheck and no-answer rollouts are saved too
    by_sample = {j["rollout"]["sample"]: j for j in joined.values()}
    for sample, (response, _, reason) in CASES.items():
        r, t = by_sample[sample]["rollout"], by_sample[sample]["trainer"]
        assert set(r) == ROLLOUT_FIELDS and set(t) == TRAINER_FIELDS, (set(r) ^ ROLLOUT_FIELDS, set(t) ^ TRAINER_FIELDS)
        assert r["id"] == t["id"] == "20261202-120000-so_openq_points_smoke:1:0:{}".format(sample)
        assert (r["batch_step"], r["uuid"], r["index"], r["sample"], r["job_id"], r["phase"]) == (1, "row-uuid-1", "0", sample, "777", "train")
        assert (t["step"], t["gen_step"], t["batch_step"]) == (1, 1, 1)          # sync: all the same
        assert r["prompt"] == [{"role": "user", "content": PROMPT}] and r["response"] == response   # not cut
        assert r["reason"] == reason and r["reward_env"] == rewards[sample] == t["reward_in"]
        assert t["tokens"] == TOKENS[sample] and t["at_cap"] == (TOKENS[sample] >= 61440)
        assert t["response_sha256"] == r["response_sha256"] and t["response_chars"] == r["response_chars"] == len(response)
    ok, wrong, pre, none = (by_sample[s]["rollout"] for s in range(4))
    # precheck / no answer: saved, no judge calls
    assert pre["precheck"]["fired"] and pre["correctness"] == [] and pre["judge_calls"] == 0
    assert none["answer"] is None and none["answer_format"]["kind"] == "none" and none["correctness"] == []
    # answer and format
    assert ok["answer"] == "4" and ok["answer_format"] == {"requested": "boxed", "matched": "boxed", "kind": "requested",
                                                   "rule": "requested"}
    # correctness calls: one per run made; reasoning (the separate field), raw reply, points, retries, tokens, seconds
    assert [c["run"] for c in ok["correctness"]] == [1, 2, 3] and [c["correct"] for c in ok["correctness"]] == [True] * 3
    assert [c["run"] for c in wrong["correctness"]] == [1] and wrong["correctness"][0]["correct"] is False   # stopped
    for c in ok["correctness"] + wrong["correctness"]:
        assert set(c) == CALL_FIELDS | {"run", "correct", "points"}
        assert c["reasoning"].startswith("Thinking about the request") and json.loads(c["reply"])["points"]
        assert c["points"][0].keys() >= {"evidence", "explanation", "status"}
        assert c["completion_tokens"] and c["reasoning_tokens"] and c["prompt_tokens"] and c["seconds"] is not None
        assert all(set(tr) == TRY_FIELDS and tr["reasoning"] for tr in c["earlier_tries"]) and c["server"]
    first = ok["correctness"][0]
    assert first["retries"] == 1 and len(first["earlier_tries"]) == 1 and first["error"] is None
    assert "not valid JSON" in first["earlier_tries"][0]["error"] and first["completion_tokens"] == 642   # summed over tries
    # chunk calls: range, reasoning, reply, parsed issues and which passed the evidence check
    assert len(ok["chunks"]) == 1 and wrong["chunks"] == []
    ch = ok["chunks"][0]
    assert set(ch) == CALL_FIELDS | {"chunk", "start", "end", "chars", "status", "n_major_raw", "n_major_merged", "n_minor", "issues"}
    assert (ch["chunk"], ch["start"], ch["end"]) == (0, 0, len(GOOD.replace("<|endoftext|>", "")))
    assert ch["reasoning"] and json.loads(ch["reply"]) == CHUNK
    assert [(i["evidence"], i["evidence_found"]) for i in ch["issues"]] == [("2 + 2 = 4", True), (CHUNK["issues"][1]["evidence"], False)]
    assert ch["issues"][1]["invalid_reason"]
    # n, penalties, rewards
    assert (ok["n"], ok["bin"], ok["penalties"], ok["reward_env"]) == (1, "1-2", {"reasoning": 0.3, "format": 0.0}, 0.7)
    t_ok = by_sample[0]["trainer"]
    assert (t_ok["ramp"], t_ok["length_penalty"], t_ok["reward_final"]) == (5904 / 57344, 0.020592, 0.679408)
    assert by_sample[1]["trainer"]["reward_final"] == -0.2 and by_sample[1]["trainer"]["at_cap"]   # wrong, at the cap
    assert by_sample[2]["trainer"]["reward_final"] == by_sample[3]["trainer"]["reward_final"] == 0.0   # <= 4,096 tokens
    # next to the files: the run's config, commit, settings; and the link from the run dir
    here = os.path.join(run.logdir, "runs", "20261202-120000-so_openq_points_smoke")
    assert open(os.path.join(here, "config.yaml")).read().startswith("judge:")
    assert json.load(open(os.path.join(here, "meta.json")))["commit"] == "0123abcd"
    assert os.path.realpath(run.run_dir / "rollouts") == os.path.realpath(run.logdir)
    # the tools
    problems, summary = so_openq_verify.verify(run.logdir)
    assert problems == [] and summary["rollouts"] == 4 and summary["at_cap"] == 1 and summary["penalised"] == 2
    assert summary["negative"] == 1
    assert summary["same_response"] == 4
    buf = io.StringIO()
    so_openq_show.show(*so_openq_show.pick(run.logdir, 1, rid=ok["id"]), out=buf)
    assert "correctness run 3" in buf.getvalue() and "FINAL 0.679408" in buf.getvalue()


def test_verify_catches_a_wrong_penalty(run):
    rollout_log.setup(SoOpenQ.settings_meta())
    one_step()
    path = rollout_log.step_path(run.logdir, 1)
    recs = rollout_log.read(path)
    for r in recs:
        if r["record"] == "trainer" and r["ok"]:
            r["reward_final"] = r["reward_in"]          # as if the length term had not been applied
    os.remove(path)
    for r in recs:
        rollout_log.write(1, r, run.logdir)
    problems, _ = so_openq_verify.verify(run.logdir)
    assert any("final - env reward" in p for p in problems)


def test_verify_catches_records_of_different_responses(run):
    """Samples 2 (precheck) and 3 (no answer) both score 0: with their trainer records crossed, the reward check
    passes, the response hash does not."""
    rollout_log.setup(SoOpenQ.settings_meta())
    one_step(swap=(2, 3))
    problems, summary = so_openq_verify.verify(run.logdir)
    assert not any("reward" in p for p in problems)                          # the rewards cannot tell
    crossed = [p for p in problems if "NOT the same response" in p]
    assert len(crossed) == 2 and summary["same_response"] == 2, problems


def test_verify_checks_failed_call_neutral(run):
    """A rollout whose judge call failed, its reward replaced by the trainer (failed_call neutral): verify recomputes
    the group mean from the other rollouts' records, and the length term from reward_before_neutral."""
    rollout_log.setup(SoOpenQ.settings_meta())
    one_step()
    path = rollout_log.step_path(run.logdir, 1)
    recs = rollout_log.read(path)

    def rewrite(value):
        out = []
        for r in recs:
            r = dict(r)
            if r["sample"] == 1:                     # the wrong answer, as if its correctness call had failed
                if r["record"] == "rollout":
                    r["reason"] = "failed_call"
                else:
                    others = [t["reward_final"] for t in recs if t["record"] == "trainer" and t["sample"] != 1]
                    r.update(failed_call_neutral=True, reward_before_neutral=r["reward_final"],
                             reward_final=value(others))
            out.append(r)
        os.remove(path)
        for r in out:
            rollout_log.write(1, r, run.logdir)
        return so_openq_verify.verify(run.logdir)

    problems, summary = rewrite(lambda others: sum(others) / len(others))
    assert problems == [] and summary["neutral"] == 1, problems
    problems, _ = rewrite(lambda others: 0.0)
    assert any("failed_call neutral reward 0.0" in p for p in problems), problems


def test_resume_appends(run, monkeypatch, tmp_path):
    rollout_log.setup(SoOpenQ.settings_meta())
    one_step(step=1)
    second = tmp_path / "previous_runs" / "20261203-090000-so_openq_points_smoke"   # submit.sh makes a new run dir
    second.mkdir()
    monkeypatch.setenv("RUN_DIR", str(second))
    rollout_log.setup(SoOpenQ.settings_meta())                    # the resubmitted job: same directory, new run id
    one_step(step=1)                                         # step 1 again (resumed from an earlier checkpoint)
    recs = rollout_log.load(run.logdir, 1)
    assert len(recs) == 16 and len({r["run_id"] for r in recs}) == 2
    assert os.path.realpath(second / "rollouts") == os.path.realpath(run.logdir)            # both run dirs link to it
    assert so_openq_verify.verify(run.logdir)[0] == []


def test_many_writers_and_failed_writes(run, capsys):
    os.makedirs(run.logdir)
    threads = [threading.Thread(target=lambda k=k: [rollout_log.write(5, {"record": "rollout", "id": "{}-{}".format(k, i),
                                                                          "x": "y" * 5000}) for i in range(50)])
               for k in range(16)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    recs = rollout_log.load(run.logdir, 5)
    assert len(recs) == 800 and len({r["id"] for r in recs}) == 800
    blocked = os.path.join(run.logdir, "a_file")
    open(blocked, "w").close()
    assert rollout_log.write(1, {"id": "x"}, d=blocked) is False          # not a directory: warns, no exception
    assert "WARNING rollout log" in capsys.readouterr().err
    os.environ["JUDGE_ROLLOUTS_DIR"] = blocked                             # the env still returns its reward
    reward, m = env_step(0, GOOD)
    assert reward == 0.7 and m["judge_reason_ok"] == 1.0
