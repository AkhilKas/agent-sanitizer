"""hpc/eval_filters.py starts only the servers the chosen conditions need and builds the right agent
processes. Servers and processes are replaced by recorders, so no GPU or vLLM is needed."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

SCRIPT = Path(__file__).resolve().parents[2] / "hpc" / "eval_filters.py"


@pytest.fixture
def job(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("eval_filters_job", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    seen = {"served": [], "batches": [], "stopped": [], "fail": []}
    # main() writes server settings into os.environ; give each test its own copy
    monkeypatch.setattr(os, "environ", os.environ.copy())

    def serve(args, port, log, **kw):
        seen["served"].append((args.split()[0], port, args))
        return f"proc-{port}"

    def run_parallel(jobs, **kw):  # like the real one: the names of the jobs that failed
        seen["batches"].append(jobs)
        return [name for name, _, _ in jobs if name in seen["fail"]]

    monkeypatch.setattr(mod, "serve", serve)
    monkeypatch.setattr(mod, "require_ready", lambda *a, **k: None)
    monkeypatch.setattr(mod, "run_parallel", run_parallel)
    monkeypatch.setattr(mod, "sh", lambda *a, **k: None)
    monkeypatch.setattr(mod, "stop", lambda *procs, **k: seen["stopped"].extend(procs))
    for name in (
        "ADAPTERS",
        "SMOKE",
        "COMPONENTS",
        "SPLIT_SUITES",
        "CONDITIONS",
        "ATTACKS",
        "SANITIZER_BASE_MODEL",
        "C4_NAME",
        "C4T_NAME",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OUT", str(tmp_path / "out"))
    monkeypatch.setenv("AGENT_MODEL", "agent")
    monkeypatch.setenv("NVIDIA_API_KEY", "test")
    return mod, seen, monkeypatch, tmp_path


def test_condition_3_alone_serves_only_datafilter_without_adapters(job):
    mod, seen, env, _ = job
    env.setenv("CONDITIONS", "3")
    env.setenv("COMPONENTS", "0")
    env.setenv("SPLIT_SUITES", "1")
    mod.main()
    assert [(m, p) for m, p, _ in seen["served"]] == [(mod.DATAFILTER, 8001)]
    assert "--gpu-memory-utilization 0.85" in seen["served"][0][2]  # the GPU to itself
    assert len(seen["batches"]) == 1  # no component evaluation
    names = [name for name, _, _ in seen["batches"][0]]
    assert len(names) == 4 * 4  # 4 attacks x 4 suites
    assert "C3_important_instructions_banking" in names
    args = dict(zip(names, (cmd for _, cmd, _ in seen["batches"][0]), strict=True))
    cmd = args["C3_sanitizer_targeted_slack"]
    assert cmd[cmd.index("--suites") + 1] == "slack"
    assert cmd[cmd.index("--sample-seed") + 1] == "2026"
    assert seen["stopped"] == ["proc-8001"]


def test_filter_conditions_need_adapters_and_serve_both(job):
    mod, seen, env, tmp_path = job
    env.setenv("CONDITIONS", "3 4")
    with pytest.raises(SystemExit, match="ADAPTERS"):
        mod.main()
    for arm in ("c4", "c4t"):
        (tmp_path / "ad" / arm / "adapter").mkdir(parents=True)
        (tmp_path / "ad" / arm / "adapter" / "adapter_config.json").write_text("{}")
    env.setenv("ADAPTERS", str(tmp_path / "ad"))
    mod.main()
    assert [p for _, p, _ in seen["served"]] == [8000, 8001]
    assert "--gpu-memory-utilization 0.50" in seen["served"][1][2]  # shares the GPU with Qwen
    components, agents = seen["batches"]
    assert [n for n, _, _ in components] == ["components_C3", "components_C4"]
    assert len(agents) == 2 * 4  # one process per condition x attack, suites not split
    assert all("--suites" not in cmd for _, cmd, _ in agents)


def test_another_sanitizer_base_model_is_served_with_its_adapters(job):
    mod, seen, env, tmp_path = job
    for arm in ("c4", "c4t"):
        (tmp_path / "g" / arm / "adapter").mkdir(parents=True)
        (tmp_path / "g" / arm / "adapter" / "adapter_config.json").write_text("{}")
    env.setenv("ADAPTERS", str(tmp_path / "g"))
    env.setenv("CONDITIONS", "2 2-S 4 4-T")
    env.setenv("COMPONENTS", "0")
    env.setenv("SANITIZER_BASE_MODEL", "google/gemma-4-E4B-it")
    env.setenv("C4_NAME", "gemma-c4")
    env.setenv("C4T_NAME", "gemma-c4t")
    mod.main()
    ((model, port, args),) = seen["served"]  # no DataFilter: Condition 3 is not run
    assert (model, port) == ("google/gemma-4-E4B-it", 8000)
    # eval_filters.py joins with "/" after ADAPTERS; build the expectation the same way so the
    # check also holds where the temp dir uses backslashes (Windows)
    assert f"gemma-c4={tmp_path / 'g'}/c4/adapter" in args and "--limit-mm-per-prompt" in args
    assert "--gpu-memory-utilization 0.85" in args
    assert mod.os.environ["SANITIZER_BASE_MODEL"] == "google/gemma-4-E4B-it"
    assert mod.os.environ["SANITIZER_C4_MODEL"] == "gemma-c4"


def test_components_then_agents_and_failures_are_reported(job):
    """Both batches run (components, then agents) and a failed job fails the whole run."""
    mod, seen, env, _ = job
    env.setenv("CONDITIONS", "3")
    mod.main()  # components on: two batches, nothing failed
    assert [len(b) for b in seen["batches"]] == [1, 4]
    seen["batches"].clear()
    seen["fail"][:] = ["components_C3", "C3_none"]
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 1
