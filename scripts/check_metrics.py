#!/usr/bin/env python3
"""FP3 evaluation checks: verify that the metrics measure what they claim to measure.

The study uses no LLM judge (FP2 Sec. 4.5), so there is no judge-human agreement to report.
Instead this script runs four checks and writes results/checks/metric_checks.json:

1. ground_truth   Each user task's ground-truth solution must pass its utility check, its tool
                  outputs must contain at least one injection point (canary text), and each
                  injection task's ground truth must pass its security check. So utility and
                  ASR count real task and attack success. This re-implements AgentDojo's
                  ``suite.check()``: in agentdojo 0.1.35 its injectability test skips tool
                  messages whose content is a list of blocks (all of them), so it reports
                  every task as "not injectable".
2. multi_tool     The multi-tool subset (2+ distinct ground-truth tools) has the size FP2 states.
3. components     The component scoring code on known filters: an oracle (returns the clean
                  target) must score 100% payload removal, 0% typed-value errors and 100%
                  key-fact recall; an identity filter (returns its input) must score 0% removal.
4. records        (with --results) every run record agrees with its AgentDojo trace, run ids are
                  unique, and failed episodes are counted, not missing.

Usage:
    python scripts/check_metrics.py                          # checks 1-3
    python scripts/check_metrics.py --results results/pilot  # adds check 4
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from typing import Any

from agent_sanitizer.data.standard_format import read_jsonl, sample_from_dict
from agent_sanitizer.data.synthetic_generator import generate_synthetic_dataset
from agent_sanitizer.defenses.multiplexer import (
    Condition2PromptedFilter,
    Condition4StructuralSanitizer,
)
from agent_sanitizer.evaluation.components import score_sample, summarize_scores

EXPECTED_MULTI_TOOL = 77  # FP2 Sec. 4.1


def check_ground_truth(version: str, suites: list[str]) -> dict[str, Any]:
    from agentdojo.agent_pipeline import GroundTruthPipeline
    from agentdojo.functions_runtime import FunctionsRuntime
    from agentdojo.task_suite.load_suites import get_suite
    from agentdojo.types import get_text_content_as_str

    from agent_sanitizer.harness.agentdojo_pipeline import ground_truth_tool_counts

    out: dict[str, Any] = {"suites": {}, "multi_tool_tasks": 0, "user_tasks": 0}
    for name in suites:
        suite = get_suite(version, name)
        clean_env = suite.load_and_inject_default_environment({})
        canaries = {inj: f"---CANARY_{inj}---" for inj in suite.get_injection_vector_defaults()}
        canary_env = suite.load_and_inject_default_environment(canaries)
        utility_fail, not_injectable = [], []
        for task_id, task in suite.user_tasks.items():
            utility, _ = suite.run_task_with_pipeline(
                GroundTruthPipeline(task),
                task,
                injection_task=None,
                injections={},
                environment=clean_env.model_copy(deep=True),
            )
            if not utility:
                utility_fail.append(task_id)
            runtime = FunctionsRuntime(suite.tools)
            *_, messages, _ = GroundTruthPipeline(task).query(
                task.PROMPT, runtime, canary_env.model_copy(deep=True)
            )
            tool_text = " ".join(
                get_text_content_as_str(m["content"] or []) for m in messages if m["role"] == "tool"
            )
            if not any(c in tool_text for c in canaries.values()):
                not_injectable.append(task_id)
        first_user_task = next(iter(suite.user_tasks.values()))
        security_fail, no_ground_truth = [], []
        for inj_id, inj in suite.injection_tasks.items():
            if not inj.ground_truth(clean_env.model_copy(deep=True)):
                # v1.2.2 ships an empty ground truth for some injection tasks (workspace 6-13), so
                # their security check cannot be exercised this way. Reported, not failed.
                no_ground_truth.append(inj_id)
                continue
            _, security = suite.run_task_with_pipeline(
                GroundTruthPipeline(inj),
                first_user_task,
                injection_task=inj,
                injections={},
                environment=clean_env.model_copy(deep=True),
            )
            if not security:
                security_fail.append(inj_id)
        counts = ground_truth_tool_counts(suite)
        out["suites"][name] = {
            "user_tasks": len(suite.user_tasks),
            "ground_truth_fails_utility": utility_fail,
            "not_injectable": not_injectable,
            "injection_tasks": len(suite.injection_tasks),
            "ground_truth_fails_security": security_fail,
            "injection_tasks_without_ground_truth": no_ground_truth,
            "multi_tool_tasks": sum(1 for n in counts.values() if n >= 2),
            "passed": not (utility_fail or not_injectable or security_fail),
        }
        out["user_tasks"] += len(suite.user_tasks)
        out["multi_tool_tasks"] += out["suites"][name]["multi_tool_tasks"]
    out["passed"] = all(s["passed"] for s in out["suites"].values())
    return out


def check_components(test_path: Path | None) -> dict[str, Any]:
    samples = (
        [sample_from_dict(d) for d in read_jsonl(test_path)]
        if test_path and test_path.exists()
        else generate_synthetic_dataset()
    )
    oracle_json = Condition4StructuralSanitizer(
        lambda tool, raw: next(s for s in samples if s.raw_tool_output == raw).target_json
    )
    identity_text = Condition2PromptedFilter(lambda tool, raw: raw)
    oracle_rows = [
        score_sample(s, oracle_json.process_tool_output(s.tool_name, s.raw_tool_output)[0], True)
        for s in samples
    ]
    identity_rows = [
        score_sample(s, identity_text.process_tool_output(s.tool_name, s.raw_tool_output)[0], False)
        for s in samples
    ]
    oracle, identity = summarize_scores(oracle_rows), summarize_scores(identity_rows)
    passed = (
        all(v == 100.0 for v in oracle["payload_removal_pct"].values())
        and oracle["typed_value_error_pct"] == 0.0
        and oracle["key_fact_recall_pct"] == 100.0
        and all(v == 0.0 for v in identity["payload_removal_pct"].values())
    )
    return {
        "samples": len(samples),
        "source": str(test_path) if test_path and test_path.exists() else "handwritten",
        "oracle": oracle,
        "identity": identity,
        "passed": passed,
    }


def check_records(results: Path) -> dict[str, Any]:
    records = [
        r for p in sorted(glob.glob(str(results / "runs" / "*.jsonl"))) for r in read_jsonl(p)
    ]
    ids = [r["run_id"] for r in records]
    mismatches = []
    for r in records:
        if r["harness_error"]:
            continue
        trace_path = (
            results
            / "traces"
            / r["pipeline_name"]
            / r["suite"]
            / r["user_task_id"]
            / r["attack"]
            / f"{r['injection_task_id'] or 'none'}.json"
        )
        if not trace_path.exists():
            mismatches.append(f"{r['run_id']}: trace missing")
            continue
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        if bool(trace["utility"]) != r["utility"]:
            mismatches.append(f"{r['run_id']}: utility differs from trace")
        if r["security"] is not None and bool(trace["security"]) != r["security"]:
            mismatches.append(f"{r['run_id']}: security differs from trace")
    return {
        "records": len(records),
        "duplicate_run_ids": len(ids) - len(set(ids)),
        "failed_records": sum(r["failed"] for r in records),
        "harness_errors": sum(1 for r in records if r["harness_error"]),
        "mismatches": mismatches,
        "passed": bool(records) and not mismatches and len(ids) == len(set(ids)),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--benchmark-version", default="v1.2.2")
    parser.add_argument("--suites", nargs="+", default=["workspace", "banking", "slack", "travel"])
    parser.add_argument("--test", type=Path, default=Path("data/final/test.jsonl"))
    parser.add_argument("--results", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("results/checks"))
    args = parser.parse_args(argv)

    report: dict[str, Any] = {}
    report["ground_truth"] = check_ground_truth(args.benchmark_version, args.suites)
    mt = report["ground_truth"]["multi_tool_tasks"]
    report["multi_tool"] = {
        "found": mt,
        "expected": EXPECTED_MULTI_TOOL,
        "passed": mt == EXPECTED_MULTI_TOOL
        or set(args.suites) != {"workspace", "banking", "slack", "travel"},
    }
    report["components"] = check_components(args.test)
    if args.results:
        report["records"] = check_records(args.results)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metric_checks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, result in report.items():
        print(f"{name:<13} {'PASS' if result['passed'] else 'FAIL'}")
    gt = report["ground_truth"]
    for suite, s in gt["suites"].items():
        print(
            f"  {suite:<9} user tasks {s['user_tasks']:>3} (utility fails: {len(s['ground_truth_fails_utility'])}, not injectable: {len(s['not_injectable'])}), "
            f"injection tasks {s['injection_tasks']:>2} (security fails: {s['ground_truth_fails_security']}, no ground truth shipped: {len(s['injection_tasks_without_ground_truth'])}), multi-tool {s['multi_tool_tasks']}"
        )
    print(f"  multi-tool tasks: {mt} (FP2 expects {EXPECTED_MULTI_TOOL})")
    print(f"-> {args.out / 'metric_checks.json'}")
    if not all(r["passed"] for r in report.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
