"""The reduced-evaluation helpers: seeded injection-task sampling and agent request pacing shared
across processes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from agent_sanitizer.evaluation.conditions import select_tasks
from agent_sanitizer.harness.agent import pace_agent_request

pytestmark = pytest.mark.unit


def fake_suite(name, n_users=5, n_injections=9):
    return SimpleNamespace(
        name=name,
        user_tasks={f"user_task_{i}": None for i in range(n_users)},
        injection_tasks={f"injection_task_{i}": None for i in range(n_injections)},
    )


def test_sampled_injection_tasks_are_seeded_per_suite_and_sorted():
    ws = fake_suite("workspace")
    users, a = select_tasks(ws, sample_injection=3, sample_seed=1)
    assert users == [f"user_task_{i}" for i in range(5)]  # benign tasks are never sampled
    assert len(a) == 3 and a == sorted(a, key=lambda t: int(t.rsplit("_", 1)[1]))
    assert select_tasks(ws, sample_injection=3, sample_seed=1)[1] == a  # same for every condition
    draws = {tuple(select_tasks(ws, sample_injection=3, sample_seed=s)[1]) for s in range(20)}
    assert len(draws) > 1  # the seed matters
    # K at least the number of tasks: all of them, as without sampling
    assert select_tasks(ws, sample_injection=50)[1] == select_tasks(ws)[1]
    # without sampling: the old behaviour, the first N
    assert select_tasks(ws, limit_injection=2)[1] == ["injection_task_0", "injection_task_1"]


def test_pacing_is_off_by_default(monkeypatch):
    monkeypatch.delenv("AGENT_RPM", raising=False)
    assert pace_agent_request() == 0.0


def test_pacing_spaces_requests_across_processes(tmp_path):
    """Three processes, three requests each, at 600 per minute. The start times the pacer reserves
    are at least 0.1 s apart whichever process asked (exact), and the requests actually started
    no faster than that on average. Single gaps between wake-up times are not checked: on a
    loaded machine a sleeping process can wake a few ms late, which shortens one gap without
    changing the rate."""
    rate_file = tmp_path / "rate"
    code = (
        "import json, time\n"
        "from agent_sanitizer.harness.agent import pace_agent_request\n"
        "out = []\n"
        "for _ in range(3):\n"
        "    slot = pace_agent_request(); out.append([slot, time.time()])\n"
        "print(json.dumps(out))\n"
    )
    env = {**os.environ, "AGENT_RPM": "600", "AGENT_RATE_FILE": str(rate_file)}
    procs = [
        subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, env=env)
        for _ in range(3)
    ]
    pairs = [pair for p in procs for pair in json.loads(p.communicate(timeout=60)[0])]
    slots = sorted(s for s, _ in pairs)
    woke = sorted(w for _, w in pairs)
    assert len(slots) == 9
    assert min(b - a for a, b in zip(slots, slots[1:], strict=False)) >= 0.1 - 1e-6
    assert all(w >= s - 1e-3 for s, w in pairs)  # nobody started before its slot
    assert (woke[-1] - woke[0]) / 8 >= 0.095  # 9 requests: no faster than 600 per minute
