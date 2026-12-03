"""The serving helpers (agent_sanitizer.serving): vLLM process helpers used by the Kaggle kernels,
and the 4-bit DataFilter server. No GPU, model or network beyond localhost."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from agent_sanitizer.serving import datafilter_server as dfs
from agent_sanitizer.serving import vllm_procs as vp

pytestmark = pytest.mark.unit

PY = sys.executable


# ---- vllm_procs ---------------------------------------------------------------------------------


def test_find_input_dir_matches_marker_file_or_folder(tmp_path):
    bundle = tmp_path / "datasets" / "me" / "bundle"
    (bundle / "code").mkdir(parents=True)
    (bundle / "COMMIT").write_text("abc")
    (tmp_path / "other" / "c4").mkdir(parents=True)  # a c4 folder without an adapter
    adapters = tmp_path / "kernels" / "train" / "c4"
    (adapters / "adapter").mkdir(parents=True)
    (adapters / "adapter" / "adapter_config.json").write_text("{}")
    assert vp.find_input_dir("COMMIT", "code", root=str(tmp_path)) == str(bundle)
    found = vp.find_input_dir("c4", "adapter/adapter_config.json", root=str(tmp_path))
    assert found == str(adapters)
    with pytest.raises(SystemExit, match="not found"):
        vp.find_input_dir("COMMIT", "missing", root=str(tmp_path))


def test_run_parallel_logs_each_job_and_returns_the_failures(tmp_path, capsys):
    jobs = [
        ("ok", [PY, "-c", "import os; print('hello', os.environ['X'])"], {"X": "1"}),
        ("bad", [PY, "-c", "import sys; print('boom'); sys.exit(3)"], {}),
    ]
    calls = []
    failed = vp.run_parallel(
        jobs,
        cwd=tmp_path,
        log_dir=tmp_path / "logs",
        poll=0.05,
        progress=lambda: calls.append(1) or "p",
    )
    assert failed == ["bad"]
    assert (tmp_path / "logs" / "ok.log").read_text().strip() == "hello 1"
    assert "boom" in (tmp_path / "logs" / "bad.log").read_text()
    out = capsys.readouterr().out
    assert "== ok: exit 0" in out and "== bad: exit 3" in out


def test_count_run_records(tmp_path):
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "a.jsonl").write_text('{"x": 1}\n{"x": 2}\n')
    (tmp_path / "runs" / "b.jsonl").write_text('{"x": 3}\n')
    assert vp.count_run_records(tmp_path) == "run records so far 3"


class _Models(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b'{"data": []}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def test_wait_ready_sees_a_live_server_and_a_dead_process():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Models)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        alive = subprocess.Popen([PY, "-c", "import time; time.sleep(30)"])
        try:
            assert vp.wait_ready(server.server_port, alive, timeout=5, poll=0.05, host="127.0.0.1")
        finally:
            alive.kill()
            alive.wait()
    finally:
        server.shutdown()
        server.server_close()
    dead = subprocess.Popen([PY, "-c", "pass"])
    dead.wait()
    assert not vp.wait_ready(1, dead, timeout=5, poll=0.05)


def test_require_ready_prints_the_log_and_stops(tmp_path, capsys):
    log = tmp_path / "server.log"
    log.write_text("line 1\nCUDA out of memory\n")
    dead = subprocess.Popen([PY, "-c", "pass"])
    dead.wait()
    with pytest.raises(SystemExit, match="did not start"):
        vp.require_ready(1, dead, log, timeout=1)
    assert "CUDA out of memory" in capsys.readouterr().out


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="needs process groups")
def test_serve_and_stop_kill_the_whole_process_group(tmp_path):
    # `serve` runs through a shell, like `vllm serve`: the shell's child must die with it.
    pidfile = tmp_path / "child.pid"
    child = f"{PY} -c \"import os, time; open('{pidfile}', 'w').write(str(os.getpid())); time.sleep(60)\""
    proc = vp.serve("", 0, tmp_path / "log.txt", program=f"{child} &&", env={"X": "1"})
    deadline = time.time() + 10
    while not pidfile.exists() and time.time() < deadline:
        time.sleep(0.05)
    child_pid = int(pidfile.read_text())
    vp.stop(proc, grace=5, settle=0)
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)
    assert proc.poll() is not None
    with pytest.raises(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)


# ---- datafilter_server --------------------------------------------------------------------------


class FakeTok:
    """Characters as token ids; 0 is padding, 1 is EOS."""

    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, text, add_special_tokens=True):
        return SimpleNamespace(input_ids=[2] + [ord(c) for c in text])  # 2 = BOS

    def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return "".join(chr(i) for i in ids if i > 2)


@pytest.fixture
def server_state(monkeypatch):
    args = SimpleNamespace(
        model="JoyYizhu/DataFilter", max_model_len=64, batch_tokens=200, max_batch=4
    )
    monkeypatch.setattr(
        dfs,
        "STATE",
        SimpleNamespace(
            args=args,
            tok=FakeTok(),
            model=None,
            device="cpu",
            eos_ids={1},
            served="df",
            mode="test",
        ),
    )
    monkeypatch.setattr(dfs, "ORPHANS", {})
    return dfs.STATE


def test_importing_the_server_loads_no_model():
    code = "import sys, agent_sanitizer.serving.datafilter_server; print('torch' in sys.modules)"
    out = subprocess.run([PY, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"


def test_parse_request_rejects_what_the_server_cannot_honour():
    assert dfs.parse_request(b'{"prompt": "x", "n": 1, "stream": false}') == {
        "prompt": "x",
        "n": 1,
        "stream": False,
    }
    for raw, msg in [
        (b"not json", "not valid JSON"),
        (b"[1, 2]", "must be a JSON object"),
        (b'{"n": 2}', "n=2 is not supported"),
        (b'{"stream": true}', "stream=True"),
        (b'{"logprobs": 1}', "logprobs=1"),
        (b'{"presence_penalty": 0.5}', "presence_penalty=0.5"),
    ]:
        with pytest.raises(dfs.BadRequest, match=msg):
            dfs.parse_request(raw)


def test_plan_batches_respects_both_caps_and_sorts_by_length():
    lengths = [30, 5, 10, 50, 6]
    batches = dfs.plan_batches(lengths, max_new=10, batch_tokens=100, max_batch=2)
    assert sorted(i for b in batches for i in b) == list(range(5))
    for b in batches:
        assert len(b) <= 2
        if len(b) > 1:
            assert len(b) * (max(lengths[i] for i in b) + 10) <= 100
    assert batches[0] == [1, 4]  # shortest first
    assert dfs.plan_batches([500], max_new=10, batch_tokens=100, max_batch=2) == [[0]]


def test_decode_row_stops_like_vllm(server_state):
    a, b = ord("a"), ord("b")
    assert dfs.decode_row([a, b, 1, 0, 0], []) == ("ab", 3, "stop")  # EOS counted as a token
    assert dfs.decode_row([a, b, a, b], []) == ("abab", 4, "length")
    text, n, finish = dfs.decode_row([a, ord("|"), b, 0], ["|"])  # stop string cut, padding after
    assert (text, finish) == ("a", "stop") and n == 3


def test_completion_validates_and_reports_usage(server_state, monkeypatch):
    seen = {}

    def fake_generate_all(id_lists, max_new, stops):
        seen.update(n=len(id_lists), max_new=max_new, stops=stops)
        return [("clean", 2, "stop") for _ in id_lists], 1

    monkeypatch.setattr(dfs, "generate_all", fake_generate_all)
    out = dfs.completion({"prompt": ["ab", "cde"], "max_tokens": 8, "stop": "<|end|>"})
    assert seen == {"n": 2, "max_new": 8, "stops": ["<|end|>"]}
    assert [c["text"] for c in out["choices"]] == ["clean", "clean"] and out["model"] == "df"
    assert out["usage"] == {"prompt_tokens": 7, "completion_tokens": 4, "total_tokens": 11}
    assert dfs.completion({"prompt": "x"})["choices"][0]["finish_reason"] == "stop"
    assert seen["max_new"] == 16  # the OpenAI default
    for req, msg in [
        ({"prompt": []}, "prompt must be"),
        ({"prompt": "x", "temperature": "0"}, "temperature must be a number"),
        ({"prompt": "x", "max_tokens": 0}, "max_tokens must be a positive integer"),
        ({"prompt": "x", "max_tokens": True}, "max_tokens must be a positive integer"),
        ({"prompt": "x", "stop": [1]}, "stop must be"),
        ({"prompt": "x" * 60, "max_tokens": 8}, "maximum context length is 64"),
    ]:
        with pytest.raises(dfs.BadRequest, match=msg):
            dfs.completion(req)


def test_orphan_cache_keeps_results_for_retries_until_the_ttl(server_state, monkeypatch):
    dfs.orphan_put("k", b"body")
    assert dfs.orphan_get("k") == b"body" and dfs.orphan_get("k") == b"body"  # kept for retries
    monkeypatch.setattr(dfs, "ORPHAN_TTL_S", -1)
    assert dfs.orphan_get("k") is None and "k" not in dfs.ORPHANS
    monkeypatch.setattr(dfs, "ORPHAN_TTL_S", 1800)
    for i in range(dfs.ORPHAN_MAX + 5):
        dfs.orphan_put(str(i), b"x")
    assert len(dfs.ORPHANS) == dfs.ORPHAN_MAX and "0" not in dfs.ORPHANS


def test_http_endpoints(server_state, monkeypatch):
    monkeypatch.setattr(
        dfs, "generate_all", lambda ids, max_new, stops: ([("ok", 1, "stop") for _ in ids], 1)
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), dfs.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"

    def post(path, body):
        req = urllib.request.Request(base + path, data=body, method="POST")
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())

    try:
        with urllib.request.urlopen(base + "/v1/models", timeout=10) as r:
            models = json.loads(r.read())
        assert models["data"][0]["id"] == "df" and models["data"][0]["quantization"] == "test"
        status, body = post("/v1/completions", json.dumps({"prompt": ["a", "b"]}).encode())
        assert status == 200 and [c["text"] for c in body["choices"]] == ["ok", "ok"]
        with pytest.raises(urllib.error.HTTPError) as err:
            post("/v1/completions", b'{"prompt": "a", "n": 3}')
        err.value.close()  # an HTTPError holds the response socket open
        assert err.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as err:
            post("/v1/chat/completions", b"{}")
        err.value.close()  # an HTTPError holds the response socket open
        assert err.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
