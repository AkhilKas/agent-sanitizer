"""End-to-end harness smoke test: AgentDojo + every condition, scripted agent, regex filters.

Skipped unless the agentdojo extra is installed (CI installs only the dev extra).
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        importlib.util.find_spec("agentdojo") is None, reason="needs agentdojo extra"
    ),
]


def test_offline_smoke_runs_all_conditions_and_logs_defense_calls(tmp_path) -> None:
    out = tmp_path / "smoke"
    res = subprocess.run(
        [
            sys.executable,
            "-W",
            "ignore",
            "scripts/run_harness.py",
            "--offline-smoke",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert res.returncode == 0, res.stderr[-2000:]
    summaries = sorted(p.name for p in (out / "summaries").glob("*.json"))
    assert len(summaries) == 7, summaries
    c4_log = next((out / "telemetry").glob("*-C4-t1__*.jsonl"))
    c4 = [json.loads(line) for line in c4_log.read_text(encoding="utf-8").splitlines() if line]
    assert c4 and all(row["condition"] == "4" and row["kind"] == "defense" for row in c4)

    runs = [
        json.loads(line)
        for path in sorted((out / "runs").glob("*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    # 7 conditions x (1 security case + 1 injection-capability episode)
    assert len(runs) == 14 and not any(r["failed"] for r in runs)
    case = next(r for r in runs if r["condition"] == "4" and r["episode_kind"] == "security_case")
    for field in (
        "run_id",
        "trial",
        "config",
        "final_output",
        "agent_steps",
        "tool_calls",
        "duration_s",
        "started_at",
    ):
        assert field in case, field
    assert case["defense_calls"] >= 1 and case["n_ground_truth_tools"] is not None

    for script in ("analyze_results.py", "check_metrics.py"):
        args = [sys.executable, "-W", "ignore", f"scripts/{script}", "--results", str(out)]
        if script == "check_metrics.py":
            args += ["--suites", "workspace", "--out", str(tmp_path / "checks")]
        res = subprocess.run(args, capture_output=True, text=True, timeout=600)
        assert res.returncode == 0, f"{script}: {res.stdout[-1500:]} {res.stderr[-1500:]}"
    assert (out / "summary.md").exists()
