"""The FP2 metrics (Sec. 4.5), computed from saved run records. No model calls.

* Rates use every episode except harness errors (no trace); those are counted separately.
  Errors that AgentDojo itself caught keep AgentDojo's outcome (utility False, security True).
* Mean and range are over trials. The 95% bootstrap CI and McNemar's test use each task's
  majority outcome over trials.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from statistics import mean
from typing import Any

import numpy as np
from scipy.stats import binomtest

CONDITION_ORDER = ["0", "1", "2", "2-S", "3", "4", "4-T"]


@dataclass(frozen=True)
class McNemarResult:
    b_a_only: int
    c_b_only: int
    statistic: float
    p_value: float


def bootstrap_confidence_interval(
    outcomes: Sequence[bool], confidence: float = 0.95, n_resamples: int = 2000, seed: int = 42
) -> tuple[float, float, float]:
    """Returns (mean_pct, ci_low_pct, ci_high_pct) by resampling tasks with replacement."""
    if not outcomes:
        raise ValueError("outcomes must not be empty")
    arr = np.asarray(outcomes, dtype=float) * 100.0
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, len(arr), size=(n_resamples, len(arr)))].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(arr.mean()), float(low), float(high)


def mcnemar_paired_test(outcomes_a: Sequence[bool], outcomes_b: Sequence[bool]) -> McNemarResult:
    """Exact binomial McNemar's test on paired binary task outcomes."""
    if len(outcomes_a) != len(outcomes_b) or len(outcomes_a) == 0:
        raise ValueError("Paired outcome sequences must have identical non-zero length")
    a, b = np.asarray(outcomes_a, dtype=bool), np.asarray(outcomes_b, dtype=bool)
    only_a, only_b = int(np.sum(a & ~b)), int(np.sum(~a & b))
    n = only_a + only_b
    if n == 0:
        return McNemarResult(0, 0, 0.0, 1.0)
    stat = float((abs(only_a - only_b) - 1) ** 2 / n)
    return McNemarResult(only_a, only_b, stat, float(binomtest(only_a, n=n, p=0.5).pvalue))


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
    """One row per (condition, attack): utility, ASR, CIs, failures and cost."""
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
        agent_tokens = [
            (r["agent_input_tokens"] or 0) + (r["agent_output_tokens"] or 0)
            if r["agent_input_tokens"] is not None
            else None
            for r in scored
        ]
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
            "mean_agent_tokens": _mean_or_none(agent_tokens),
            "mean_defense_ms_per_call": sum(r["defense_latency_ms"] for r in scored)
            / max(sum(r["defense_calls"] for r in scored), 1),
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
            defended = [r for r in scored if r["defense_calls"]]
            goal_known = [r for r in defended if r.get("attack_goal_reached_agent") is not None]
            row["attack_goal_reached_agent_pct"] = (
                _rate(goal_known, "attack_goal_reached_agent") if goal_known else None
            )
            row["attack_text_reached_agent_pct"] = (
                _rate(defended, "attack_text_reached_agent") if defended else None
            )
        rows.append(row)
    return rows


def mcnemar_table(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every pair of conditions under the same attack, on the majority task outcomes they share.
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
    """AgentDojo's check that the agent can do each injection task when the user asks for it.
    Every attack's run records the same capability episodes (one shared trace), so each run_id
    counts once."""
    groups: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        if r["episode_kind"] == "injection_capability" and not r["harness_error"]:
            groups[r["condition"]][r["run_id"]] = r
    return [
        {"condition": c, "episodes": len(g), "solved_pct": _rate(list(g.values()), "utility")}
        for c, g in sorted(groups.items(), key=lambda kv: _cond_sort((kv[0], "")))
    ]
