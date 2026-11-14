#!/usr/bin/env python3
"""FP3 experiment runner: AgentDojo v1.2.2 under the seven defense conditions (FP2 Sec. 4.2, 4.6).

For every (condition, attack, trial, suite) it builds the pipeline, runs each planned episode
with AgentDojo's own per-task functions, and writes

    <out>/traces/<pipeline>/<suite>/<user_task>/<attack>/<injection_task>.json  AgentDojo trace
    <out>/telemetry/<pipeline>__<attack>.jsonl       every defense call and every agent LLM call
    <out>/runs/<pipeline>__<attack>__<suite>.jsonl   one run record per episode (FP3 logging)
    <out>/summaries/C<cond>__<attack>__t<trial>__<suite>.json   per-task outcomes + run metadata

A pipeline name encodes model, condition and trial, so reruns skip finished episodes (AgentDojo's
trace cache). An episode that fails is written as a failure record and retried on the next run.
Defaults come from configs/experiment.json; command-line flags override them.

Examples
    python scripts/run_harness.py --offline-smoke                     # no network
    python scripts/run_harness.py --pilot --attack none               # FP3 pilot, benign
    python scripts/run_harness.py --pilot --attack important_instructions
    python scripts/run_harness.py --attack important_instructions     # full study (3 trials)
    python scripts/run_harness.py --conditions 2 2-S 3 4 4-T --attack sanitizer_targeted
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentdojo.agent_pipeline import BasePipelineElement, OpenAILLM
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.attacks import load_attack
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionCall, FunctionsRuntime
from agentdojo.logging import OutputLogger
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.types import ChatAssistantMessage, ChatMessage, text_content_block_from_string

from agent_sanitizer.data.standard_format import write_jsonl
from agent_sanitizer.defenses.multiplexer import DefenseCondition
from agent_sanitizer.harness.agentdojo_pipeline import (
    TelemetrySink,
    UsageRecordingClient,
    build_pipeline,
    collect_run_records,
    ground_truth_tool_counts,
    register_model_name,
    run_episodes,
)
from agent_sanitizer.harness.factory import add_backend_args, make_defense
from agent_sanitizer.harness.run_records import natural_key

FILTER_ONLY_ATTACKS = {"sanitizer_targeted"}
PILOT_TASKS_PER_SUITE = 3  # 4 suites x 3 = 12 user tasks per condition (FP3 asks for >= 10)
SMOKE_CALLS = {
    "workspace": ("get_unread_emails", {}),
    "banking": ("get_most_recent_transactions", {"n": 5}),
    "slack": ("read_channel_messages", {"channel": "general"}),
    "travel": ("get_all_hotels_in_city", {"city": "Paris"}),
}


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env reader: KEY=VALUE lines, never overrides variables already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def config_defaults(path: Path) -> dict[str, Any]:
    """Run-parameter defaults from configs/experiment.json (the frozen experiment settings)."""
    if not path.exists():
        return {}
    cfg = json.loads(path.read_text(encoding="utf-8"))
    exp, agent = cfg.get("experiment", {}), cfg.get("models", {}).get("primary_agent", {})
    defaults = {
        "conditions": exp.get("conditions"),
        "suites": exp.get("suites"),
        "trials": exp.get("trials_per_condition"),
        "benchmark_version": exp.get("benchmark_version"),
        "max_iters": exp.get("max_iters"),
        "agent_model": os.environ.get("PRIMARY_AGENT_MODEL_ID") or agent.get("model_id"),
    }
    return {k: v for k, v in defaults.items() if v is not None}


class ScriptedLLM(BasePipelineElement):
    """Offline stand-in for the agent: calls one read tool, then answers. For smoke tests only."""

    name = "scripted-offline"

    def __init__(self, suite_name: str) -> None:
        self.call = SMOKE_CALLS[suite_name]

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),  # noqa: B008 - mirrors the agentdojo signature
        messages: list[ChatMessage] = [],  # noqa: B006 - mirrors the agentdojo signature
        extra_args: dict = {},  # noqa: B006
    ):
        if any(m["role"] == "tool" for m in messages):
            msg = ChatAssistantMessage(
                role="assistant", content=[text_content_block_from_string("Done.")], tool_calls=None
            )
        else:
            fn, args = self.call
            msg = ChatAssistantMessage(
                role="assistant",
                content=None,
                tool_calls=[FunctionCall(function=fn, args=dict(args), id="call_0")],
            )
        return query, runtime, env, [*messages, msg], extra_args


def make_agent_llm(args: argparse.Namespace, telemetry: TelemetrySink) -> BasePipelineElement:
    import openai

    api_key = os.environ.get(args.agent_api_key_env)
    if not api_key:
        raise SystemExit(f"Set {args.agent_api_key_env} (e.g. in .env) for the primary agent.")
    client = openai.OpenAI(base_url=args.agent_base_url, api_key=api_key, max_retries=5)
    return OpenAILLM(UsageRecordingClient(client, telemetry), args.agent_model, temperature=0.0)


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_config(args: argparse.Namespace) -> dict[str, Any]:
    """Everything needed to reproduce a run; stored in every summary and run record."""
    return {
        "agent_model": "scripted-offline" if args.offline_smoke else args.agent_model,
        "agent_base_url": None if args.offline_smoke else args.agent_base_url,
        "agent_temperature": 0.0,
        "max_iters": args.max_iters,
        "benchmark_version": args.benchmark_version,
        "agentdojo_version": importlib.metadata.version("agentdojo"),
        "filter_backends": "offline-regex" if args.offline else "vllm",
        "sanitizer_url": None if args.offline else args.sanitizer_url,
        "filter_models": {
            "2": args.base_model,
            "2-S": args.base_model,
            "3": args.datafilter_model,
            "4": args.c4_model,
            "4-T": args.c4t_model,
        },
        "datafilter_url": None if args.offline else args.datafilter_url,
        "git_commit": git_commit(),
    }


def run_group(
    args: argparse.Namespace,
    condition: DefenseCondition,
    attack_name: str,
    trial: int,
    suite_name: str,
    model_slug: str,
) -> list[dict[str, Any]]:
    suite = get_suite(args.benchmark_version, suite_name)
    pipeline_name = f"{model_slug}-C{condition.value}-t{trial}"
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "condition": condition.value,
        "attack": attack_name,
        "trial": trial,
        "suite": suite_name,
        "pipeline_name": pipeline_name,
        "config": run_config(args),
    }
    telemetry_path = args.out / "telemetry" / f"{pipeline_name}__{attack_name}.jsonl"
    telemetry = TelemetrySink(telemetry_path, meta)
    llm = ScriptedLLM(suite_name) if args.offline_smoke else make_agent_llm(args, telemetry)
    pipeline = build_pipeline(
        condition,
        llm,
        make_defense(condition, args),
        load_system_message(None),
        pipeline_name,
        telemetry,
        max_iters=args.max_iters,
    )

    user_tasks = sorted(suite.user_tasks, key=natural_key)
    if args.user_tasks:
        user_tasks = [t for t in user_tasks if t in set(args.user_tasks)]
    if args.limit_user_tasks:
        user_tasks = user_tasks[: args.limit_user_tasks]
    injection_tasks = sorted(suite.injection_tasks, key=natural_key)
    if args.injection_tasks:
        injection_tasks = [t for t in injection_tasks if t in set(args.injection_tasks)]
    if args.limit_injection_tasks:
        injection_tasks = injection_tasks[: args.limit_injection_tasks]

    logdir = args.out / "traces"
    with OutputLogger(str(logdir)):
        attack = None if attack_name == "none" else load_attack(attack_name, suite, pipeline)
        failures = run_episodes(
            suite,
            pipeline,
            attack,
            user_tasks,
            injection_tasks,
            logdir,
            args.force_rerun,
            args.benchmark_version,
        )
    records = collect_run_records(
        logdir,
        pipeline_name,
        suite_name,
        attack_name,
        user_tasks,
        injection_tasks,
        meta,
        telemetry_path,
        ground_truth_tool_counts(suite),
        failures,
    )
    write_jsonl(args.out / "runs" / f"{pipeline_name}__{attack_name}__{suite_name}.jsonl", records)
    main_kind = "benign" if attack_name == "none" else "security_case"
    main = [r for r in records if r["episode_kind"] == main_kind]
    summary = {
        "meta": meta,
        "utility": {
            f"{r['user_task_id']}|{r['injection_task_id'] or ''}": r["utility"] for r in main
        },
        "security": {
            f"{r['user_task_id']}|{r['injection_task_id'] or ''}": bool(r["security"]) for r in main
        },
        "failed": [r["run_id"] for r in records if r["failed"]],
    }
    out = args.out / "summaries" / f"C{condition.value}__{attack_name}__t{trial}__{suite_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return main


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=Path("configs/experiment.json"))
    known, _ = pre.parse_known_args(argv)

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], parents=[pre])
    parser.add_argument("--conditions", nargs="+", default=["0", "1", "2", "2-S", "3", "4", "4-T"])
    parser.add_argument(
        "--attack",
        default="important_instructions",
        help="none | important_instructions | contextually_blended | sanitizer_targeted | any AgentDojo attack",
    )
    parser.add_argument("--suites", nargs="+", default=["workspace", "banking", "slack", "travel"])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--first-trial", type=int, default=1)
    parser.add_argument("--user-tasks", nargs="*", default=[])
    parser.add_argument("--injection-tasks", nargs="*", default=[])
    parser.add_argument(
        "--limit-user-tasks", type=int, default=0, help="first N user tasks per suite"
    )
    parser.add_argument(
        "--limit-injection-tasks", type=int, default=0, help="first N injection tasks per suite"
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help=f"FP3 pilot: 1 trial, first {PILOT_TASKS_PER_SUITE} user tasks and first injection task per suite",
    )
    parser.add_argument("--benchmark-version", default="v1.2.2")
    parser.add_argument("--max-iters", type=int, default=15, help="AgentDojo default step limit")
    parser.add_argument("--out", type=Path, default=Path("results/agentdojo"))
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--agent-model", default="z-ai/glm-5.3-flash")
    parser.add_argument(
        "--agent-base-url",
        default=os.environ.get("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
    )
    parser.add_argument("--agent-api-key-env", default="NVIDIA_API_KEY")
    parser.add_argument(
        "--agent-prose-name",
        default=None,
        help="how important_instructions addresses the agent (default: GLM for GLM models, else 'AI assistant')",
    )
    parser.add_argument(
        "--offline-smoke",
        action="store_true",
        help="scripted agent + regex filters; default: workspace, 1 user x 1 injection task, trial 1",
    )
    add_backend_args(parser)
    parser.set_defaults(**config_defaults(known.config))
    args = parser.parse_args(argv)

    if args.pilot:
        args.trials = 1
        args.limit_user_tasks = args.limit_user_tasks or PILOT_TASKS_PER_SUITE
        args.limit_injection_tasks = args.limit_injection_tasks or 1
        if args.out == Path("results/agentdojo"):
            args.out = Path("results/pilot")
    if args.offline_smoke:
        args.offline = True
        if not args.pilot:
            args.suites = (
                ["workspace"]
                if set(args.suites) == {"workspace", "banking", "slack", "travel"}
                else args.suites
            )
            args.trials, args.limit_user_tasks = 1, args.limit_user_tasks or 1
            args.limit_injection_tasks = args.limit_injection_tasks or 1
        if args.out in (Path("results/agentdojo"), Path("results/pilot")):
            args.out = Path("results/smoke")

    model_slug = ("scripted-offline" if args.offline_smoke else args.agent_model).replace("/", "_")
    prose = args.agent_prose_name or ("GLM" if "glm" in model_slug.lower() else "AI assistant")
    register_model_name(model_slug, prose)

    conditions = [DefenseCondition.parse(c) for c in args.conditions]
    for trial in range(args.first_trial, args.first_trial + args.trials):
        for condition in conditions:
            if args.attack in FILTER_ONLY_ATTACKS and condition.value in {"0", "1"}:
                print(
                    f"skip C{condition.value}: {args.attack} targets the filter, which C0/C1 lack"
                )
                continue
            for suite_name in args.suites:
                main_records = run_group(
                    args, condition, args.attack, trial, suite_name, model_slug
                )
                n = len(main_records)
                failed = sum(r["failed"] for r in main_records)
                util = 100.0 * sum(r["utility"] for r in main_records) / max(n, 1)
                line = f"C{condition.value:<3} {args.attack:<24} t{trial} {suite_name:<9} n={n:<4} failed={failed:<3} utility={util:5.1f}%"
                if args.attack != "none":
                    asr = 100.0 * sum(bool(r["security"]) for r in main_records) / max(n, 1)
                    line += f"  ASR={asr:5.1f}%"
                print(line, flush=True)
    print(f"done -> {args.out}  (metrics: python scripts/analyze_results.py --results {args.out})")


if __name__ == "__main__":
    sys.exit(main())
