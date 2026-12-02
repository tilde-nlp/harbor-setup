"""
The so_openq reward inside the judge env, end to end: dataset row (dataset.py so_openq, through parquet) -> JudgeEnv.step
-> RoundRobinJudge -> OpenAI client -> HTTP -> a fake judge server that answers with the stored Thinklite-27B replies
of test_parity (found by the sha256 of the request's messages). The rewards must be the 41 expected ones (chunk run 1).
Also checks what is sent (model = JUDGE_SERVED_NAME, sampling from the JUDGE_* settings) and the failed-call path.
Needs openai, pyarrow, pydantic and skyrl_gym (the container has them; skipped elsewhere):
    ./check.sh selftest -k so_openq
"""
import collections
import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("openai")
pytest.importorskip("pyarrow")
pytest.importorskip("skyrl_gym")

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from skyrl_extensions.judge import env as judge_env  # noqa: E402
from skyrl_extensions.judge.dataset import so_openq_row  # noqa: E402
from skyrl_extensions.judge.judges import SoOpenQ  # noqa: E402

HERE = Path(__file__).resolve().parent
KEPT = HERE.parents[2] / "data/so_openq_step2v4/so_openq.step2v4.kept.jsonl"
MODEL = "Thinklite-27B"
EXTRA_BODY = {"top_p": 0.95, "top_k": 20, "reasoning_effort": "medium"}


def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def sha(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class ReplayServer:
    """OpenAI-compatible: the stored reply for exactly these messages; 400 for any other request (or always: down)."""

    def __init__(self, replies):
        self.queue, self.requests, self.down, self.lock = collections.defaultdict(collections.deque), [], False, threading.Lock()
        for r in replies:
            self.queue[r["messages_sha256"]].append(r["content"])
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._send(200, {"data": [{"id": MODEL}]})

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with outer.lock:
                    outer.requests.append(req)
                    q = outer.queue.get(sha(req["messages"]))
                    reply = q.popleft() if q and not outer.down else None
                if reply is None:
                    return self._send(400, {"error": {"message": "no stored reply for these messages"}})
                self._send(200, {"id": "x", "object": "chat.completion", "created": 0, "model": MODEL,
                                 "choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": reply}}]})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:{}/v1".format(self.server.server_address[1])
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    """The 41 rollouts with their SkyRL rows, written to parquet and read back as SkyRL does."""
    expected = load(HERE / "data/expected.jsonl")
    want = {e["uuid"] for e in expected}
    rows = [so_openq_row(rec, "so_openq", "kept") for rec in load(KEPT) if rec["uuid"] in want]
    path = tmp_path_factory.mktemp("so_openq") / "train.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    rows = {r["extra_info"]["uuid"]: r for r in pq.read_table(path).to_pylist()}
    responses = {r["uuid"]: r["response"] for r in load(HERE / "data/rollouts.jsonl")}
    replies = [r for r in load(HERE / "data/thinklite_replies.jsonl") if r["call"] == "correctness" or r["run"] == 1]
    replies.sort(key=lambda r: (r["call"], r["run"]))   # correctness runs 1, 2, 3 in order (the rule is order-free)
    return expected, rows, responses, replies


@pytest.fixture
def server(cases, monkeypatch, tmp_path):
    fake = ReplayServer(cases[3])
    monkeypatch.setattr(judge_env, "_client", None)
    monkeypatch.setattr(SoOpenQ, "_config", None)   # the package defaults: JUDGE_REWARD is not set
    monkeypatch.delenv("JUDGE_REWARD", raising=False)
    for k, v in {"JUDGE_NAME": "so_openq", "JUDGE_SERVED_NAME": MODEL, "JUDGE_URL": fake.url + "," + fake.url,
                 "JUDGE_TEMPERATURE": "0.6", "JUDGE_MAX_TOKENS": "16384", "JUDGE_EXTRA_BODY": json.dumps(EXTRA_BODY),
                 "JUDGE_RETRIES": "0", "RUN_DIR": str(tmp_path)}.items():
        monkeypatch.setenv(k, v)
    yield fake
    fake.server.shutdown()


def step(row, completion):
    import skyrl_gym
    from skyrl_gym.envs.registration import register, registry

    if "judge" not in registry:
        register(id="judge", entry_point="skyrl_extensions.judge.env:JudgeEnv")
    extras = {k: v for k, v in row.items() if k not in ("prompt", "env_class")}   # SkyRL's PromptDataset
    e = skyrl_gym.make("judge", env_config={}, extras=extras)
    e.init(row["prompt"])
    out = e.step(completion)
    assert out["done"] and out["observations"] == []
    return out["reward"], e.get_metrics()


def test_parity_through_the_env(cases, server):
    expected, rows, responses, _ = cases
    got = []
    for e in expected:
        reward, m = step(rows[e["uuid"]], responses[e["uuid"]])
        got.append((e["step"], reward, m["judge_calls"]))
        assert m["reward_so_openq"] == reward and m["judge_reason_failed_call"] == 0.0
    want = []
    for e in expected:   # correctness runs stop at the first that is not correct
        runs = e["correct_runs"]
        made = 0 if e["precheck_fired"] or e["answer"] is None else (runs.index(False) + 1 if False in runs else 3)
        want.append((e["step"], e["reward_by_chunk_run"][0], made + (e["n_chunks"] if e["correct"] else 0)))
    assert got == want
    req = server.requests[0]
    assert req["model"] == MODEL and req["temperature"] == 0.6 and req["max_tokens"] == 16384
    assert (req["top_p"], req["top_k"], req["reasoning_effort"]) == (0.95, 20, "medium")
    assert req["response_format"]["json_schema"]["strict"] is True


def test_failed_calls_score_failed_call_reward_and_are_logged(cases, server, tmp_path):
    expected, rows, responses, _ = cases
    e = next(e for e in expected if e["correct"])
    server.down = True
    reward, m = step(rows[e["uuid"]], responses[e["uuid"]])
    assert reward == 0.0 and m["judge_reason_failed_call"] == 1.0 and m["judge_calls"] == 1
    assert len(server.requests) == 3                                       # correctness run 1, 3 tries; then it stops
    lines = load(tmp_path / "judge_unparsed.jsonl")
    assert len(lines) == 1 and lines[0]["uuid"] == e["uuid"] and lines[0]["failed_calls"] == ["correctness_1"]


def test_row_without_points_is_an_error(cases, server):
    _, rows, responses, _ = cases
    row = next(iter(rows.values()))
    bad = dict(row, reward_spec={k: v for k, v in row["reward_spec"].items() if k != "points"})
    with pytest.raises(ValueError, match="points"):
        step(bad, responses[row["extra_info"]["uuid"]])
