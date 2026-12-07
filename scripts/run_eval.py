"""Run the defended agent on AgentDojo tasks and save one record per episode. Scores nothing.

    python scripts/run_eval.py --condition 0 --attack none                        # one condition
    python scripts/run_eval.py --condition all --attack important_instructions    # all seven, 3 trials
    python scripts/run_eval.py --condition all --attack none --pilot              # the FP3 pilot
    python scripts/run_eval.py --condition all --attack important_instructions --pilot
    python scripts/run_eval.py --condition 2 2-S 3 4 4-T --attack sanitizer_targeted
    python scripts/run_eval.py --condition all --attack none --offline            # no network, no keys

Records go to results/<name>/runs/, with AgentDojo traces in traces/ and every defense and agent
call in telemetry/. Running the same command again resumes: episodes with a trace are skipped,
and failed episodes (no trace) run again.
"""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from agent_sanitizer.evaluation.conditions import (
    ATTACKS,
    CONDITIONS,
    EXPERIMENT,
    FILTER_ONLY_ATTACKS,
    PILOT,
    servers,
)
from agent_sanitizer.evaluation.runner import run_condition
from agent_sanitizer.harness.agent import register_model_name


def main():
    parser = argparse.ArgumentParser(
        description="Run the agent on AgentDojo tasks and save records."
    )
    parser.add_argument("--condition", nargs="+", required=True, choices=[*CONDITIONS, "all"])
    parser.add_argument(
        "--attack", required=True, help=f"one of {ATTACKS} (or any AgentDojo attack)"
    )
    parser.add_argument("--trials", type=int, default=EXPERIMENT["trials"])
    parser.add_argument("--first-trial", type=int, default=1)
    parser.add_argument("--suites", nargs="+", default=EXPERIMENT["suites"])
    parser.add_argument("--user-tasks", nargs="*", default=None, help="task ids; all if left out")
    parser.add_argument("--injection-tasks", nargs="*", default=None)
    parser.add_argument("--limit-user-tasks", type=int, default=0, help="first N per suite")
    parser.add_argument("--limit-injection-tasks", type=int, default=0, help="first N per suite")
    parser.add_argument(
        "--sample-injection-tasks",
        type=int,
        default=0,
        help="N random injection tasks per suite (seeded, the same for every condition)",
    )
    parser.add_argument(
        "--sample-seed", type=int, default=0, help="seed for --sample-injection-tasks"
    )
    parser.add_argument(
        "--pilot", action="store_true", help="1 trial, 3 user tasks + 1 injection task per suite"
    )
    parser.add_argument(
        "--offline", action="store_true", help="scripted agent + regex filters, no network"
    )
    parser.add_argument(
        "--agent-model", default=os.getenv("PRIMARY_AGENT_MODEL_ID", EXPERIMENT["agent_model"])
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="results folder (default results/<name>)"
    )
    parser.add_argument("--force-rerun", action="store_true")
    args = parser.parse_args()

    if args.pilot:
        args.trials = PILOT["trials"]
        args.limit_user_tasks = args.limit_user_tasks or PILOT["user_tasks_per_suite"]
        args.limit_injection_tasks = (
            args.limit_injection_tasks or PILOT["injection_tasks_per_suite"]
        )
    name = "offline" if args.offline else args.agent_model.split("/")[-1]
    if args.pilot:
        name = f"pilot-{name}" if args.offline else "pilot"
    out = args.out or Path("results") / name

    model_slug = "scripted-offline" if args.offline else args.agent_model.replace("/", "_")
    register_model_name(model_slug, "GLM" if "glm" in model_slug.lower() else "AI assistant")
    conditions = list(CONDITIONS) if "all" in args.condition else args.condition
    for trial in range(args.first_trial, args.first_trial + args.trials):
        for condition in conditions:
            if args.attack in FILTER_ONLY_ATTACKS and CONDITIONS[condition]["filter"] is None:
                print(
                    f"skip C{condition}: {args.attack} targets the filter, which C{condition} lacks"
                )
                continue
            for suite in args.suites:
                records = run_condition(
                    condition,
                    args.attack,
                    trial,
                    suite,
                    out=out,
                    agent_model=args.agent_model,
                    agent_base_url=os.getenv("NVIDIA_BASE_URL", EXPERIMENT["agent_base_url"]),
                    api_key=os.getenv("NVIDIA_API_KEY"),
                    server=None if args.offline else servers(),
                    offline_agent=args.offline,
                    benchmark_version=EXPERIMENT["benchmark_version"],
                    max_steps=EXPERIMENT["max_steps"],
                    user_tasks=args.user_tasks,
                    injection_tasks=args.injection_tasks,
                    limit_user=args.limit_user_tasks,
                    limit_injection=args.limit_injection_tasks,
                    sample_injection=args.sample_injection_tasks,
                    sample_seed=args.sample_seed,
                    force_rerun=args.force_rerun,
                )
                failed = sum(r["failed"] for r in records)
                print(
                    f"C{condition:<3} {args.attack:<24} t{trial} {suite:<9} {len(records):>4} records, {failed} failed"
                )
    print(f"records in {out / 'runs'}  (score them with: python scripts/score_eval.py {out})")


if __name__ == "__main__":
    load_dotenv()
    main()
