"""Run records: one JSON line per AgentDojo episode. Nothing here scores anything.

``build_run_record`` joins three sources for one episode:

* the AgentDojo trace JSON (messages, utility, security, error, duration, start time),
* the run metadata written by the runner (condition, trial, models, versions),
* the telemetry rows of that episode (every defense call and every agent LLM call).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

RECORD_VERSION = 2  # 2: adds attack_goal_reached_agent


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(str(b.get("content") or "") for b in content if isinstance(b, dict))


def message_stats(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Agent steps, tool calls, tool errors, step-limit stop and final answer of one episode.
    An episode stopped by the step limit ends on an assistant message that still asks for tools."""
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
        # RQ3, escape-aware match of the attacker's goal; score_eval.py recomputes it from the
        # saved telemetry and traces, so records written before version 2 are scored the same way
        "attack_goal_reached_agent": any(r.get("attack_goal_in_output") for r in defense),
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
