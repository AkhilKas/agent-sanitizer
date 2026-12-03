"""Score saved records. No model calls, so it can be run again whenever a metric changes.

    python scripts/score_eval.py results/pilot

From <folder>/runs/*.jsonl, for each (condition, attack): benign utility (all tasks and the
multi-tool subset), utility under attack and targeted ASR (mean and range over trials, 95%
bootstrap CI over tasks), failed runs, step-limit stops, time and tokens per episode, defense
cost, validator nulls, and how often injected text reached the agent (RQ3). Then McNemar's test
for every pair of conditions. From <folder>/components/*.jsonl (written by component_eval.py):
payload removal per family, typed-value errors, key-fact recall and token retention.
Writes summary.md and summary.json in the folder.
"""

import argparse
import json
from pathlib import Path

from agent_sanitizer.evaluation.components import score_sample, summarize_scores
from agent_sanitizer.evaluation.metrics import (
    CONDITION_ORDER,
    capability_summary,
    condition_summary,
    mcnemar_table,
)
from agent_sanitizer.evaluation.runner import read_jsonl
from agent_sanitizer.evaluation.survival import attach_goal_survival
from agent_sanitizer.harness.defenses import JSON_CONDITIONS, DefenseCondition


def fmt(value, digits=1):
    if value is None:
        return "-"
    if isinstance(value, tuple | list):
        return "[" + ", ".join(fmt(v, digits) for v in value) + "]"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def agent_tables(records):
    conditions = condition_summary(records)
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
            f"{fmt(c.get('asr'))} {fmt(c.get('asr_range'))} | {fmt(c.get('asr_ci95'))} | "
            f"{fmt(c.get('multi_tool_utility'))} |"
        )
    lines += [
        "",
        "| condition | attack | episodes | failed (harness / AgentDojo) | step-limit stops | s/episode | agent steps | agent tokens/episode | defense ms/call | defense tokens/episode | validator nulls | filter failures | attack goal reached agent % |",
        "|" + "---|" * 13,
    ]
    for c in conditions:
        lines.append(
            f"| C{c['condition']} | {c['attack']} | {c['episodes']} | {c['harness_failures']} / {c['agentdojo_errors']} | "
            f"{c['step_limit_stops']} | {fmt(c['mean_duration_s'], 2)} | {fmt(c['mean_agent_steps'])} | "
            f"{fmt(c['mean_agent_tokens'], 0)} | {fmt(c['mean_defense_ms_per_call'], 0)} | "
            f"{fmt(c['mean_defense_tokens_per_episode'], 0)} | {c['validator_nulls']} | {c['defense_failures']} | "
            f"{fmt(c.get('attack_goal_reached_agent_pct'))} |"
        )
    capability = capability_summary(records)
    if capability:
        lines += [
            "",
            "Injection tasks solved when the user asks for them directly (AgentDojo check):",
            "",
        ]
        lines += [
            f"- C{c['condition']}: {fmt(c['solved_pct'])}% of {c['episodes']}" for c in capability
        ]
    pairs = mcnemar_table(records)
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
    return lines, {"conditions": conditions, "mcnemar": pairs, "injection_capability": capability}


def component_tables(folder):
    lines, report = (
        [
            "",
            "| condition | samples | payload removal % by family | typed-value errors % | validator nulls | key-fact recall % | token retention % |",
            "|" + "---|" * 7,
        ],
        {},
    )
    order = {f"C{c}.jsonl": i for i, c in enumerate(CONDITION_ORDER)}
    for path in sorted(folder.glob("C*.jsonl"), key=lambda p: order.get(p.name, 99)):
        rows = read_jsonl(path)
        if not rows:
            continue
        cond = rows[0]["condition"]
        json_mode = DefenseCondition.parse(cond) in JSON_CONDITIONS
        scored = [
            {
                **score_sample(r, r["output"], json_mode),
                "validator_nulls": len(r["validator_events"]),
                "failures": r["failures"],
            }
            for r in rows
        ]
        s = summarize_scores(scored)
        report[cond] = s
        removal = ", ".join(f"{k} {v:.0f}" for k, v in s["payload_removal_pct"].items())
        lines.append(
            f"| C{cond} | {s['n']} | {removal} | {s['typed_value_error_pct']:.1f} | {s['validator_nulls']} | "
            f"{s['key_fact_recall_pct']:.1f} | {s['token_retention_pct']:.1f} |"
        )
    return lines, report


def main():
    parser = argparse.ArgumentParser(description="Score the saved records in a results folder.")
    parser.add_argument("folder", help="for example results/pilot")
    folder = Path(parser.parse_args().folder)

    records = [r for p in sorted((folder / "runs").glob("*.jsonl")) for r in read_jsonl(p)]
    records = attach_goal_survival(folder, records)
    lines, report = agent_tables(records) if records else ([], {})
    if (folder / "components").exists():
        comp_lines, report["components"] = component_tables(folder / "components")
        lines += comp_lines
    if not lines:
        raise SystemExit(f"No records in {folder}. Run run_eval.py or component_eval.py first.")
    (folder / "summary.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nsummary in {folder / 'summary.md'} and summary.json")


if __name__ == "__main__":
    main()
