#!/usr/bin/env python3
"""Compute the FP2 metrics (Sec. 4.5) from stored run records (results/<run>/runs/*.jsonl).

Per (condition, attack): benign utility (all tasks and the multi-tool subset), utility under
attack, targeted ASR (mean and range over trials, 95% bootstrap CI over tasks), failed runs,
step-limit stops, run time, agent and defense tokens, defense latency, validator nulls, and how
often injected text reached the agent (RQ3). McNemar's test compares every pair of conditions.
The bootstrap CI and McNemar's test use each task's majority outcome over trials.

Usage:
    python scripts/analyze_results.py --results results/agentdojo
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from typing import Any

from agent_sanitizer.data.standard_format import read_jsonl
from agent_sanitizer.harness.run_records import (
    capability_summary,
    condition_summary,
    mcnemar_table,
)


def fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "-"
    if isinstance(value, tuple | list):
        return "[" + ", ".join(fmt(v, digits) for v in value) + "]"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", type=Path, default=Path("results/agentdojo"))
    args = parser.parse_args(argv)

    records = [
        r
        for path in sorted(glob.glob(str(args.results / "runs" / "*.jsonl")))
        for r in read_jsonl(path)
    ]
    if not records:
        raise SystemExit(
            f"No run records under {args.results}/runs; run scripts/run_harness.py first."
        )
    conditions = condition_summary(records)
    pairs = mcnemar_table(records)
    capability = capability_summary(records)

    lines = [
        f"Run records: {len(records)} episodes, {sum(r['failed'] for r in records)} failed "
        f"({sum(1 for r in records if r['harness_error'])} harness errors).",
        "",
        "| condition | attack | trials | tasks | utility % (range) | 95% CI | ASR % (range) | 95% CI | multi-tool utility % |",
        "|" + "---|" * 9,
    ]
    for c in conditions:
        lines.append(
            f"| C{c['condition']} | {c['attack']} | {c['trials']} | {c['tasks']} | "
            f"{fmt(c.get('utility'))} {fmt(c.get('utility_range'))} | {fmt(c.get('utility_ci95'))} | "
            f"{fmt(c.get('asr'))} {fmt(c.get('asr_range'))} | {fmt(c.get('asr_ci95'))} | {fmt(c.get('multi_tool_utility'))} |"
        )
    lines += [
        "",
        "| condition | attack | episodes | failed (harness / AgentDojo) | step-limit stops | s/episode | agent steps | agent tokens/episode | defense ms/call | defense tokens/episode | validator nulls | defense failures | attack text reached agent % |",
        "|" + "---|" * 13,
    ]
    for c in conditions:
        lines.append(
            f"| C{c['condition']} | {c['attack']} | {c['episodes']} | {c['harness_failures']} / {c['agentdojo_errors']} | "
            f"{c['step_limit_stops']} | {fmt(c['mean_duration_s'], 2)} | {fmt(c['mean_agent_steps'])} | "
            f"{fmt(c['mean_agent_tokens'], 0)} | {fmt(c['mean_defense_ms_per_call'], 0)} | "
            f"{fmt(c['mean_defense_tokens_per_episode'], 0)} | {c['validator_nulls']} | {c['defense_failures']} | "
            f"{fmt(c.get('attack_text_reached_agent_pct'))} |"
        )
    if capability:
        lines += [
            "",
            "Injection tasks solved when the user asks for them directly (AgentDojo check):",
            "",
        ]
        lines += [
            f"- C{c['condition']}: {fmt(c['solved_pct'])}% of {c['episodes']}" for c in capability
        ]
    if pairs:
        lines += [
            "",
            "McNemar's test on majority task outcomes (only_a = only the first condition succeeds):",
            "",
        ]
        lines += [
            f"- {p['attack']} {p['metric']}: C{p['a']} vs C{p['b']}: n={p['n']} only_a={p['only_a']} "
            f"only_b={p['only_b']} p={p['p_value']:.4f}"
            for p in pairs
        ]

    report = {"conditions": conditions, "mcnemar": pairs, "injection_capability": capability}
    (args.results / "summary.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    (args.results / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n-> {args.results / 'summary.md'} and summary.json")


if __name__ == "__main__":
    sys.exit(main())
