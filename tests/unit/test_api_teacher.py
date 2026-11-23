"""The OpenAI-compatible API teacher in scripts/generate_samples.py (no network)."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def gen():
    spec = importlib.util.spec_from_file_location(
        "generate_samples", ROOT / "scripts" / "generate_samples.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["generate_samples"] = module
    spec.loader.exec_module(module)
    return module


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_env_or_dotenv_prefers_environment_then_reads_dotenv(gen, tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("OTHER=1\nexport GEMINI_API_KEY='from-file'\n", encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert gen.env_or_dotenv("GEMINI_API_KEY", env) == "from-file"
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    assert gen.env_or_dotenv("GEMINI_API_KEY", env) == "from-env"
    assert gen.env_or_dotenv("MISSING_KEY", env) is None


def test_api_teacher_sends_the_schema_and_parses_the_reply(gen, monkeypatch):
    monkeypatch.setenv("TEST_KEY", "k")
    sent = {}

    def fake_urlopen(req, timeout):
        sent["url"], sent["body"] = req.full_url, json.loads(req.data)
        sent["auth"] = req.get_header("Authorization")
        reply = {
            "choices": [{"message": {"content": '{"records": []}'}}],
            "usage": {"prompt_tokens": 123},
        }
        return FakeResponse(json.dumps(reply).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    teacher = gen.ApiTeacher("gemini-3.1-flash-lite", gen.GEMINI_OPENAI_URL, "TEST_KEY", 30)
    schema = {"type": "object", "properties": {"records": {"type": "array"}}}
    reply = teacher.ask("write records", schema)
    assert reply.data == {"records": []} and reply.input_tokens == 123
    assert (reply.backend, reply.model) == ("api", "gemini-3.1-flash-lite")
    assert sent["url"].endswith("/v1beta/openai/chat/completions")
    assert sent["auth"] == "Bearer k"
    assert sent["body"]["messages"] == [{"role": "user", "content": "write records"}]
    assert sent["body"]["response_format"]["json_schema"]["schema"] == schema


def test_api_teacher_flags_rate_limits_and_missing_keys(gen, monkeypatch):
    monkeypatch.setenv("TEST_KEY", "k")

    def limited(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many", {}, io.BytesIO(b"quota"))

    monkeypatch.setattr("urllib.request.urlopen", limited)
    teacher = gen.ApiTeacher("m", "https://example.invalid/v1", "TEST_KEY", 30)
    with pytest.raises(gen.TeacherError) as err:
        teacher.ask("p", {"type": "object"})
    assert err.value.rate_limited
    monkeypatch.delenv("NO_SUCH_KEY", raising=False)
    monkeypatch.chdir(ROOT / "tests")  # no .env here
    with pytest.raises(gen.TeacherError, match="NO_SUCH_KEY is not set"):
        gen.ApiTeacher("m", "https://example.invalid/v1", "NO_SUCH_KEY", 30)


def test_api_teacher_paces_requests_to_the_rpm_limit(gen, monkeypatch):
    monkeypatch.setenv("TEST_KEY", "k")
    clock = {"t": 1000.0}
    sleeps = []

    def fake_sleep(s):
        sleeps.append(round(s, 3))
        clock["t"] += s

    monkeypatch.setattr(gen.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(gen.time, "sleep", fake_sleep)
    teacher = gen.ApiTeacher("m", "https://example.invalid/v1", "TEST_KEY", 30, rpm=15)
    for _ in range(3):
        teacher._pace()
    assert sleeps == [4.0, 4.0]  # 60 / 15 s between request starts
    unpaced = gen.ApiTeacher("m", "https://example.invalid/v1", "TEST_KEY", 30, rpm=0)
    unpaced._pace()
    assert sleeps == [4.0, 4.0]
