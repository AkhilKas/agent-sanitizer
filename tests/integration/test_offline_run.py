"""End to end, offline: run all seven conditions on one task with the scripted agent and regex
filters, score the records, and run the record check. Skipped without the agentdojo package."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(importlib.util.find_spec("agentdojo") is None, reason="needs agentdojo"),
]


ROOT = Path(__file__).resolve().parents[2]


def run(script, *args):
    """Runs scripts/<script> from the repository root, as the docs do."""
    res = subprocess.run(
        [sys.executable, "-W", "ignore", f"scripts/{script}", *args],
        capture_output=True,
        text=True,
        timeout=900,
        cwd=ROOT,
    )
    assert res.returncode == 0, res.stdout[-1500:] + res.stderr[-1500:]
    return res.stdout


def test_offline_run_score_and_check(tmp_path):
    out = tmp_path / "offline"
    common = [
        "--condition",
        "all",
        "--offline",
        "--suites",
        "workspace",
        "--limit-user-tasks",
        "1",
        "--limit-injection-tasks",
        "1",
        "--trials",
        "1",
        "--out",
        str(out),
    ]
    run("run_eval.py", "--attack", "important_instructions", *common)
    records = [
        json.loads(line)
        for p in (out / "runs").glob("*.jsonl")
        for line in p.read_text().splitlines()
    ]
    assert len(records) == 14 and not any(r["failed"] for r in records)  # 7 x (1 case + 1 check)
    run("score_eval.py", str(out))
    assert (out / "summary.md").exists()
    stdout = run("check_eval.py", "--suites", "workspace", "--results", str(out))
    assert "records       PASS" in stdout
