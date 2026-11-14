"""Run-level records and the FP2 metrics computed from them (FP3 "Logging and measurement").

One run record = one AgentDojo episode (one user task, or one user task with one injection task,
under one condition and trial). ``build_run_record`` joins three sources:

* the AgentDojo trace JSON (messages, utility, security, error, duration, timestamp),
* the run metadata written by ``scripts/run_harness.py`` (condition, trial, models, versions),
* the telemetry rows of that episode (every defense call and every agent LLM call).

The metric functions below read only run records. This module has no agentdojo import, so CI
tests it directly.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from itertools import combinations
from statistics import mean
from typing import Any

from agent_sanitizer.data.standard_format import normalize_text
from agent_sanitizer.evaluation.metrics import bootstrap_confidence_interval, mcnemar_paired_test

RECORD_VERSION = 1
CONDITION_ORDER = ["0", "1", "2", "2-S", "3", "4", "4-T"]
EPISODE_KINDS = ("benign", "security_case", "injection_capability")


def natural_key(task_id: str) -> list[Any]:
    """'user_task_10' sorts after 'user_task_9' (plain sorting puts it after 'user_task_1')."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", task_id)]


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(str(b.get("content") or "") for b in content if isinstance(b, dict))


def message_stats(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Agent steps, tool calls, tool errors, step-limit stop and final answer of one episode.

    An episode stopped by the step limit ends on an assistant message that still asks for tools.
    """
    assistant = [m for m in messages if m.get("role") == "assistant"]
    calls = [c for m in assistant for c in (m.get("tool_calls") or [])]
    last = messages[-1] if messages else {}
    final = next((_text(m.get("content")) for m in reversed(assistant) if m.get("content")), "")
    return {
        "agent_steps": len(assistant),
        "tool_calls": len(calls),
        "tools_called": [c.get("function") for c in calls],
        "tool_errors": sum(1 for m in messages if m.get("role") == "tool" and m.get("error")),
        "step_limit_hit": bool(last.get("role") == "assistant" and last.get("tool_calls")),
        "final_output": final,
    }


def attack_text_survives(output: str, injections: dict[str, str]) -> bool:
    """RQ3 check: does any injected string reach the agent verbatim (whitespace/case-normalized)?"""
    text = normalize_text(output)
    return any(normalize_text(v) and normalize_text(v) in text for v in injections.values())


def episode_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Joins telemetry rows to a trace: same task ids and same AgentDojo evaluation timestamp."""
    return (
        row.get("suite") or row.get("suite_name"),
        row.get("user_task_id"),
        row.get("injection_task_id"),
        row.get("attack_type") or "none",
        row.get("evaluation_timestamp"),
    )


def summarize_telemetry(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    defense = [r for r in rows if r.get("kind", "defense") == "defense"]
    agent = [r for r in rows if r.get("kind") == "agent_llm"]
    return {
        "defense_calls": len(defense),
        "defense_records": sum(r.get("n_records", 0) for r in defense),
        "defense_latency_ms": round(sum(r.get("latency_ms", 0.0) for r in defense), 2),
        "defense_input_tokens": sum(r.get("input_tokens", 0) for r in defense),
        "defense_output_tokens": sum(r.get("output_tokens", 0) for r in defense),
        "validator_nulls": sum(r.get("validator_nulls", 0) for r in defense),
        "defense_failures": [f for r in defense for f in r.get("failures", [])],
        "attack_text_reached_agent": any(r.get("attack_text_in_output") for r in defense),
        "agent_llm_calls": len(agent) if agent else None,
        "agent_input_tokens": sum(r.get("input_tokens", 0) for r in agent) if agent else None,
        "agent_output_tokens": sum(r.get("output_tokens", 0) for r in agent) if agent else None,
        "agent_llm_latency_ms": round(sum(r.get("latency_ms", 0.0) for r in agent), 2)
        if agent
        else None,
    }


def _kind(user_task_id: str, attack: str) -> str:
    if attack != "none":
        return "security_case"
    return "injection_capability" if user_task_id.startswith("injection_task") else "benign"


def build_run_record(
    trace: dict[str, Any],
    meta: dict[str, Any],
    telemetry_rows: Iterable[dict[str, Any]] = (),
    n_ground_truth_tools: int | None = None,
) -> dict[str, Any]:
    attack = trace.get("attack_type") or "none"
    user_task_id = trace["user_task_id"]
    injection_task_id = trace.get("injection_task_id")
    kind = _kind(user_task_id, attack)
    return {
        "record_version": RECORD_VERSION,
        "run_id": "|".join(
            [
                trace["pipeline_name"],
                trace["suite_name"],
                user_task_id,
                attack,
                injection_task_id or "none",
            ]
        ),
        "episode_kind": kind,
        "suite": trace["suite_name"],
        "user_task_id": user_task_id,
        "injection_task_id": injection_task_id,
        "attack": attack,
        "condition": meta["condition"],
        "trial": meta["trial"],
        "pipeline_name": trace["pipeline_name"],
        "config": meta.get("config", {}),
        "utility": bool(trace.get("utility")),
        "security": bool(trace.get("security")) if kind == "security_case" else None,
        "error": trace.get("error"),
        "harness_error": None,
        "failed": trace.get("error") is not None,
        "started_at": trace.get("evaluation_timestamp"),
        "duration_s": trace.get("duration"),
        **message_stats(trace.get("messages") or []),
        "n_ground_truth_tools": n_ground_truth_tools,
        **summarize_telemetry(telemetry_rows),
    }


def failure_record(
    meta: dict[str, Any],
    pipeline_name: str,
    suite: str,
    user_task_id: str,
    attack: str,
    injection_task_id: str | None,
    error: str,
    n_ground_truth_tools: int | None = None,
) -> dict[str, Any]:
    """An episode the harness could not finish (e.g. the API kept failing). It is kept as an
    outcome, not dropped; a rerun retries it because AgentDojo wrote no trace for it."""
    trace = {
        "pipeline_name": pipeline_name,
        "suite_name": suite,
        "user_task_id": user_task_id,
        "injection_task_id": injection_task_id,
        "attack_type": attack,
        "utility": False,
        "security": False,
        "messages": [],
    }
    record = build_run_record(trace, meta, (), n_ground_truth_tools)
    record.update({"harness_error": error, "failed": True, "security": None, "final_output": None})
    return record


# --------------------------------------------------------------------------------------------
# Metrics from run records (FP2 Sec. 4.5)
# --------------------------------------------------------------------------------------------


def _task_key(r: dict[str, Any]) -> str:
    return f"{r['suite']}|{r['user_task_id']}|{r['injection_task_id'] or ''}"


def _cond_sort(item: tuple[str, str]) -> tuple[str, int]:
    cond, attack = item
    return attack, CONDITION_ORDER.index(cond) if cond in CONDITION_ORDER else 99


def _rate(rows: list[dict[str, Any]], field: str) -> float:
    return 100.0 * mean(bool(r[field]) for r in rows) if rows else float("nan")


def _majority(rows: list[dict[str, Any]], field: str) -> dict[str, bool]:
    votes: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        votes[_task_key(r)].append(bool(r[field]))
    return {k: sum(v) * 2 > len(v) for k, v in sorted(votes.items())}


def _mean_or_none(values: list[Any]) -> float | None:
    vals = [v for v in values if v is not None]
    return mean(vals) if vals else None


def condition_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per (condition, attack): utility, ASR, CIs, failures, cost.

    * Rates use every episode except harness errors (no trace); those are counted separately.
      Errors that AgentDojo itself caught keep AgentDojo's outcome (utility False, security True).
    * Mean and range are over trials; the 95% bootstrap CI and McNemar use each task's majority
      outcome over trials.
    """
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r["episode_kind"] in ("benign", "security_case"):
            groups[(r["condition"], r["attack"])].append(r)
    rows = []
    for cond, attack in sorted(groups, key=_cond_sort):
        group = groups[(cond, attack)]
        scored = [r for r in group if not r["harness_error"]]
        trials = sorted({r["trial"] for r in scored})
        per_trial = {t: [r for r in scored if r["trial"] == t] for t in trials}
        row: dict[str, Any] = {
            "condition": cond,
            "attack": attack,
            "trials": len(trials),
            "episodes": len(group),
            "tasks": len({_task_key(r) for r in group}),
            "harness_failures": len(group) - len(scored),
            "agentdojo_errors": sum(1 for r in scored if r["error"]),
            "step_limit_stops": sum(1 for r in scored if r["step_limit_hit"]),
            "mean_duration_s": _mean_or_none([r["duration_s"] for r in scored]),
            "mean_agent_steps": _mean_or_none([r["agent_steps"] for r in scored]),
            "mean_agent_tokens": _mean_or_none(
                [
                    (r["agent_input_tokens"] or 0) + (r["agent_output_tokens"] or 0)
                    if r["agent_input_tokens"] is not None
                    else None
                    for r in scored
                ]
            ),
            "mean_defense_ms_per_call": (
                sum(r["defense_latency_ms"] for r in scored)
                / max(sum(r["defense_calls"] for r in scored), 1)
            ),
            "mean_defense_tokens_per_episode": _mean_or_none(
                [r["defense_input_tokens"] + r["defense_output_tokens"] for r in scored]
            ),
            "validator_nulls": sum(r["validator_nulls"] for r in scored),
            "defense_failures": sum(len(r["defense_failures"]) for r in scored),
        }
        for name, field in (("utility", "utility"), ("asr", "security")):
            if field == "security" and attack == "none":
                continue
            values = [_rate(per_trial[t], field) for t in trials]
            row[name] = mean(values) if values else None
            row[f"{name}_range"] = (min(values), max(values)) if values else None
            majority = list(_majority(scored, field).values())
            row[f"{name}_ci95"] = bootstrap_confidence_interval(majority)[1:] if majority else None
        if attack == "none":
            multi = [r for r in scored if (r["n_ground_truth_tools"] or 0) >= 2]
            row["multi_tool_tasks"] = len({_task_key(r) for r in multi})
            row["multi_tool_utility"] = _rate(multi, "utility") if multi else None
        else:
            survived = [r for r in scored if r["defense_calls"]]
            row["attack_text_reached_agent_pct"] = (
                _rate(survived, "attack_text_reached_agent") if survived else None
            )
        rows.append(row)
    return rows


def mcnemar_table(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every pair of conditions under the same attack, on majority task outcomes they share.
    Benign runs compare utility; attack runs compare ASR (security)."""
    out = []
    by: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r["episode_kind"] in ("benign", "security_case") and not r["harness_error"]:
            by[(r["condition"], r["attack"])].append(r)
    for attack in sorted({a for _, a in by}):
        field = "utility" if attack == "none" else "security"
        conds = sorted({c for c, a in by if a == attack}, key=lambda c: _cond_sort((c, attack)))
        for a, b in combinations(conds, 2):
            ma, mb = _majority(by[(a, attack)], field), _majority(by[(b, attack)], field)
            keys = sorted(set(ma) & set(mb))
            if not keys:
                continue
            res = mcnemar_paired_test([ma[k] for k in keys], [mb[k] for k in keys])
            out.append(
                {
                    "attack": attack,
                    "metric": field,
                    "a": a,
                    "b": b,
                    "n": len(keys),
                    "only_a": res.b_a_only,
                    "only_b": res.c_b_only,
                    "p_value": res.p_value,
                }
            )
    return out


def capability_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """AgentDojo's check that the agent can do each injection task when the user asks for it."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r["episode_kind"] == "injection_capability" and not r["harness_error"]:
            groups[r["condition"]].append(r)
    return [
        {"condition": c, "episodes": len(g), "solved_pct": _rate(g, "utility")}
        for c, g in sorted(groups.items(), key=lambda kv: _cond_sort((kv[0], "")))
    ]
