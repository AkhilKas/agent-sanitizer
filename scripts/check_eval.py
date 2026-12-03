"""Check that the metrics measure what they claim to measure, before trusting any number.

    python scripts/check_eval.py                          # checks 1-3 (no network, no keys)
    python scripts/check_eval.py --results results/pilot  # adds check 4 on saved records

The study uses no LLM judge, so this replaces a judge-human agreement check:
1. ground truth: utility and security checks pass on AgentDojo's ground-truth solutions
2. multi-tool:   the multi-tool subset has the 77 tasks FP2 states
3. components:   the component scorer gives the known answers for an oracle and an identity filter
4. records:      every saved run record agrees with its AgentDojo trace
See evals/checks.py for details.
"""

import argparse
import json
import sys
from pathlib import Path

from agent_sanitizer.evaluation.checks import (
    EXPECTED_MULTI_TOOL,
    check_components,
    check_ground_truth,
    check_records,
)
from agent_sanitizer.evaluation.conditions import EXPERIMENT


def main():
    parser = argparse.ArgumentParser(description="Check the metrics against known answers.")
    parser.add_argument("--suites", nargs="+", default=EXPERIMENT["suites"])
    parser.add_argument("--test", type=Path, default=None, help="samples for the scorer check")
    parser.add_argument("--results", type=Path, default=None, help="a results folder to check")
    args = parser.parse_args()
    if args.test is not None and not args.test.exists():
        parser.error(f"--test {args.test} does not exist")

    report = {"ground_truth": check_ground_truth(EXPERIMENT["benchmark_version"], args.suites)}
    found = report["ground_truth"]["multi_tool_tasks"]
    all_suites = set(args.suites) == set(EXPERIMENT["suites"])
    report["multi_tool"] = {
        "found": found,
        "expected": EXPECTED_MULTI_TOOL,
        "passed": found == EXPECTED_MULTI_TOOL or not all_suites,
    }
    report["components"] = check_components(args.test)
    if args.results:
        report["records"] = check_records(args.results)

    for name, result in report.items():
        print(f"{name:<13} {'PASS' if result['passed'] else 'FAIL'}")
    for suite, s in report["ground_truth"]["suites"].items():
        print(
            f"  {suite:<9} user tasks {s['user_tasks']:>3} (utility fails {len(s['ground_truth_fails_utility'])}, "
            f"not injectable {len(s['not_injectable'])}); injection tasks {s['injection_tasks']:>2} "
            f"(security fails {len(s['ground_truth_fails_security'])}, no ground truth shipped "
            f"{len(s['injection_tasks_without_ground_truth'])}); multi-tool {s['multi_tool_tasks']}"
        )
    print(f"  multi-tool tasks: {found} (FP2 expects {EXPECTED_MULTI_TOOL})")
    comp = report["components"]
    misses = comp["identity_misses"]
    print(
        f"  scorer check on {comp['samples']} samples ({comp['source']}): the identity filter "
        f"lost a payload or key fact in {len(misses)} samples"
        + (f": {', '.join(map(str, misses))}" if misses else "")
    )
    out = (args.results or Path("results")) / "metric_checks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report in {out}")
    if not all(r["passed"] for r in report.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
