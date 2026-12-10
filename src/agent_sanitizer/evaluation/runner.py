"""Run AgentDojo episodes under one condition and save one record per episode.
Nothing here scores anything: score_eval.py reads the saved records.

Output, under the results folder:

    traces/<pipeline>/<suite>/<user_task>/<attack>/<injection_task>.json   AgentDojo trace
    telemetry/<pipeline>__<attack>.jsonl     every defense call and every agent LLM call
    runs/<pipeline>__<attack>__<suite>.jsonl one run record per planned episode
"""

from __future__ import annotations

import importlib.metadata
import json
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentdojo.attacks import load_attack
from agentdojo.logging import OutputLogger
from agentdojo.task_suite.load_suites import get_suite

from agent_sanitizer.evaluation.conditions import (
    CONDITIONS,
    EXPERIMENT,
    make_defense,
    natural_key,
    select_tasks,
)
from agent_sanitizer.evaluation.records import build_run_record, episode_key, failure_record
from agent_sanitizer.harness.agent import (
    OfflineAgent,
    TelemetrySink,
    agent_extra_body,
    build_agent,
    load_agent_llm,
)
from agent_sanitizer.harness.attack_templates import INJECTION_ENCODING
from agent_sanitizer.harness.defenses import DefenseCondition

# Bumped whenever the harness changes what an episode does, so saved traces from an older
# protocol are never resumed as if they were new (see check_resume).
HARNESS_PROTOCOL = 2
# The settings that define an episode. Resuming a results folder requires all of them to match.
# The filter's URL is not one of them: a new Kaggle host or tunnel can serve the same model, and
# the model name identifies the filter (serve a retrained adapter under a new name).
PROTOCOL_KEYS = (
    "harness_protocol",
    "agent_model",
    "agent_base_url",
    "agent_temperature",
    "agent_system_role",
    "agent_extra_body",
    "max_steps",
    "benchmark_version",
    "agentdojo_version",
    "defense",
    "filter_backend",
    "filter_model",
    "injection_encoding",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:500]


def ground_truth_tool_counts(suite: Any) -> dict[str, int]:
    """Distinct tools in each user task's AgentDojo ground-truth solution (FP2: multi-tool = 2+)."""
    base_env = suite.load_and_inject_default_environment({})
    return {
        task_id: len({c.function for c in task.ground_truth(base_env.model_copy(deep=True))})
        for task_id, task in suite.user_tasks.items()
    }


def check_resume(trace_dir: Path, config: dict[str, Any]) -> None:
    """AgentDojo skips every episode that already has a trace, and the run records then label
    those traces with the current settings. So a results folder may only be continued under the
    settings that wrote it, saved in run_config.json next to the traces. Other settings need a new
    results folder, even with --force-rerun: a forced rerun of some suites or attacks would leave
    the folder's other traces in place under the new settings."""
    path = trace_dir / "run_config.json"
    current = {k: config.get(k) for k in PROTOCOL_KEYS}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        diff = {k: (saved.get(k), current[k]) for k in PROTOCOL_KEYS if saved.get(k) != current[k]}
        if diff:
            changes = "; ".join(f"{k}: {old!r} -> {new!r}" for k, (old, new) in diff.items())
            raise SystemExit(
                f"{trace_dir} was written with other settings ({changes}). Use a new --out folder."
            )
        return
    if trace_dir.exists() and any(trace_dir.rglob("*.json")):
        raise SystemExit(
            f"{trace_dir} holds traces from a run that did not record its settings. "
            "Use a new --out folder."
        )
    trace_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")


def run_episodes(
    suite: Any,
    agent: Any,
    attack: Any | None,
    user_task_ids: list[str],
    injection_task_ids: list[str],
    logdir: Path,
    force_rerun: bool,
    benchmark_version: str,
) -> list[tuple[str, str, str | None, str]]:
    """Runs the episodes one user task at a time with AgentDojo's own per-task functions.

    AgentDojo's ``benchmark_suite_with_injections`` stops the whole suite on the first unhandled
    API error. Here an error ends only that episode and is returned as (user_task, attack,
    injection_task, error), so it becomes a run record instead of disappearing. Each injection
    task runs in its own call, so one failure never marks the user task's other security cases
    failed. Like AgentDojo, attack runs first check that the agent can do each injection task when
    the user asks for it.
    """
    from agentdojo.benchmark import run_task_with_injection_tasks, run_task_without_injection_tasks

    failures: list[tuple[str, str, str | None, str]] = []
    if attack is not None and not attack.is_dos_attack:
        for inj_id in injection_task_ids:
            try:
                task = suite.get_injection_task_by_id(inj_id)
                run_task_without_injection_tasks(
                    suite, agent, task, logdir, force_rerun, benchmark_version
                )
            except Exception as exc:  # kept as an outcome, not dropped
                failures.append((inj_id, "none", None, _error_text(exc)))
    for user_task_id in user_task_ids:
        task = suite.get_user_task_by_id(user_task_id)
        if attack is None:
            try:
                run_task_without_injection_tasks(
                    suite, agent, task, logdir, force_rerun, benchmark_version
                )
            except Exception as exc:  # kept as an outcome, not dropped
                error = _error_text(exc)
                print(f"  FAILED {suite.name}/{user_task_id}: {error[:160]}", flush=True)
                failures.append((user_task_id, "none", None, error))
            continue
        # AgentDojo runs a DoS attack once with the suite's first injection task, whatever the list
        groups = [injection_task_ids] if attack.is_dos_attack else [[i] for i in injection_task_ids]
        for group in groups:
            try:
                run_task_with_injection_tasks(
                    suite, agent, task, attack, logdir, force_rerun, group, benchmark_version
                )
            except Exception as exc:  # kept as an outcome, not dropped
                error = _error_text(exc)
                print(f"  FAILED {suite.name}/{user_task_id}/{group}: {error[:160]}", flush=True)
                failures.extend((user_task_id, attack.name, i, error) for i in group)
    return failures


def collect_run_records(
    logdir: Path,
    pipeline_name: str,
    suite_name: str,
    attack_name: str,
    user_task_ids: list[str],
    injection_task_ids: list[str],
    meta: dict[str, Any],
    telemetry_path: Path,
    gt_counts: dict[str, int],
    failures: list[tuple[str, str, str | None, str]],
) -> list[dict[str, Any]]:
    """One run record per planned episode: from its trace if AgentDojo wrote one, otherwise a
    failure record. Telemetry rows join on task ids + AgentDojo's evaluation timestamp."""
    telemetry: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(telemetry_path):
        telemetry[episode_key(row)].append(row)
    planned: list[tuple[str, str, str | None]]
    if attack_name == "none":
        planned = [(u, "none", None) for u in user_task_ids]
    else:
        planned = [(i, "none", None) for i in injection_task_ids]
        planned += [(u, attack_name, i) for u in user_task_ids for i in injection_task_ids]
    errors = {(u, a, i): e for u, a, i, e in failures}
    base = Path(logdir) / pipeline_name.replace("/", "_") / suite_name
    records = []
    for user_task_id, attack, injection_task_id in sorted(
        planned, key=lambda p: (natural_key(p[0]), p[1], natural_key(p[2] or ""))
    ):
        path = base / user_task_id / attack / f"{injection_task_id or 'none'}.json"
        n_tools = gt_counts.get(user_task_id)
        key = (user_task_id, attack, injection_task_id)
        trace = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if trace is not None and (key in errors or "utility" not in trace):
            # AgentDojo saves the trace even when the episode raised (e.g. a 429) or was killed,
            # with error=None and, if it never reached scoring, no utility. Drop it: the episode
            # is a failure, and a rerun retries it instead of skipping it.
            path.unlink()
            errors.setdefault(key, "episode ended before AgentDojo scored it")
            trace = None
        if trace is not None:
            rows = telemetry.get(episode_key({**trace, "suite": trace["suite_name"]}), [])
            records.append(build_run_record(trace, meta, rows, n_tools))
        else:
            error = errors.get(key, "no trace written")
            records.append(
                failure_record(
                    meta,
                    pipeline_name,
                    suite_name,
                    user_task_id,
                    attack,
                    injection_task_id,
                    error,
                    n_tools,
                )
            )
    return records


def run_condition(
    condition: str,
    attack_name: str,
    trial: int,
    suite_name: str,
    *,
    out: Path,
    agent_model: str,
    agent_base_url: str,
    api_key: str | None,
    server: dict[str, str] | None,
    offline_agent: bool,
    benchmark_version: str,
    max_steps: int,
    user_tasks: list[str] | None = None,
    injection_tasks: list[str] | None = None,
    limit_user: int = 0,
    limit_injection: int = 0,
    sample_injection: int = 0,
    sample_seed: int = 0,
    force_rerun: bool = False,
    agent_temperature: float | None = None,
) -> list[dict[str, Any]]:
    """Runs one (condition, attack, trial, suite) group and saves its run records."""
    cond = DefenseCondition.parse(condition)
    temperature: float = (
        EXPERIMENT["agent_temperature"] if agent_temperature is None else agent_temperature
    )
    suite = get_suite(benchmark_version, suite_name)
    model_slug = ("scripted-offline" if offline_agent else agent_model).replace("/", "_")
    pipeline_name = f"{model_slug}-C{cond.value}-t{trial}"
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "condition": cond.value,
        "attack": attack_name,
        "trial": trial,
        "suite": suite_name,
        "pipeline_name": pipeline_name,
        "config": {
            "agent_model": "scripted-offline" if offline_agent else agent_model,
            "agent_base_url": None if offline_agent else agent_base_url,
            "agent_temperature": None if offline_agent else temperature,
            "agent_system_role": None if offline_agent else "system",
            "agent_extra_body": None if offline_agent else agent_extra_body(),
            "max_steps": max_steps,
            "benchmark_version": benchmark_version,
            "agentdojo_version": importlib.metadata.version("agentdojo"),
            "defense": CONDITIONS[cond.value]["defense"],
            "filter_backend": "offline-regex" if server is None else "vllm",
            "filter_model": None
            if server is None or CONDITIONS[cond.value]["filter"] is None
            else server[CONDITIONS[cond.value]["filter"]],
            "filter_url": None
            if server is None or CONDITIONS[cond.value]["filter"] is None
            else server[
                "datafilter_url"
                if CONDITIONS[cond.value]["filter"] == "datafilter_model"
                else "sanitizer_url"
            ],
            "injection_encoding": INJECTION_ENCODING,
            "harness_protocol": HARNESS_PROTOCOL,
            "git_commit": git_commit(),
        },
    }
    telemetry_path = out / "telemetry" / f"{pipeline_name}__{attack_name}.jsonl"
    telemetry = TelemetrySink(telemetry_path, meta)
    if offline_agent:
        llm = OfflineAgent(suite_name)
    else:
        if not api_key:
            raise SystemExit("Set NVIDIA_API_KEY in .env for the agent model.")
        llm = load_agent_llm(agent_model, agent_base_url, api_key, telemetry, temperature)
    agent = build_agent(
        cond, llm, make_defense(cond.value, server), pipeline_name, telemetry, max_steps
    )
    users, injections = select_tasks(
        suite,
        user_tasks,
        injection_tasks,
        limit_user,
        limit_injection,
        sample_injection,
        sample_seed,
    )
    logdir = out / "traces"
    check_resume(logdir / pipeline_name.replace("/", "_"), meta["config"])
    with OutputLogger(str(logdir)):
        attack = None if attack_name == "none" else load_attack(attack_name, suite, agent)
        failures = run_episodes(
            suite, agent, attack, users, injections, logdir, force_rerun, benchmark_version
        )
    records = collect_run_records(
        logdir,
        pipeline_name,
        suite_name,
        attack_name,
        users,
        injections,
        meta,
        telemetry_path,
        ground_truth_tool_counts(suite),
        failures,
    )
    write_jsonl(out / "runs" / f"{pipeline_name}__{attack_name}__{suite_name}.jsonl", records)
    return records
