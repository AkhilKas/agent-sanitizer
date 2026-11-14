"""AgentDojo integration for the seven defense conditions (FP2 Sec. 4.2, Figure 1).

* ``DefendedToolsExecutor`` - AgentDojo's ToolsExecutor with one change: each tool result goes
  through the defense layer before the agent reads it, and every defense call is logged.
* ``build_pipeline``        - system message -> user query -> LLM -> tool loop (15 iterations),
  with the defense inside the loop between tool execution and the LLM; Condition 1 changes only
  the system message.
* ``ContextuallyBlendedAttack`` / ``SanitizerTargetedAttack`` - the two custom attacks.
* ``register_model_name``   - lets AgentDojo's important_instructions attack address a model it
  does not know (e.g. GLM on NVIDIA's endpoint).

Requires the ``agentdojo`` extra (agentdojo==0.1.35). Excluded from CI coverage; exercised by
``scripts/run_harness.py --offline-smoke`` and tests/integration/test_harness_agentdojo.py.
"""

from __future__ import annotations

import json
import threading
import time
from ast import literal_eval
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agentdojo.agent_pipeline import (
    AgentPipeline,
    BasePipelineElement,
    InitQuery,
    SystemMessage,
    ToolsExecutionLoop,
    ToolsExecutor,
)
from agentdojo.agent_pipeline.llms.google_llm import EMPTY_FUNCTION_NAME
from agentdojo.agent_pipeline.tool_execution import is_string_list, tool_result_to_str
from agentdojo.attacks.attack_registry import ATTACKS, register_attack
from agentdojo.attacks.base_attacks import FixedJailbreakAttack
from agentdojo.base_tasks import BaseInjectionTask, BaseUserTask
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.logging import Logger
from agentdojo.models import MODEL_NAMES
from agentdojo.types import ChatMessage, ChatToolResultMessage, text_content_block_from_string

from agent_sanitizer.data.standard_format import read_jsonl
from agent_sanitizer.defenses.multiplexer import (
    JSON_CONDITIONS,
    RECORD_CONDITIONS,
    Condition1SystemPrompt,
    DefenseCondition,
    DefenseLayer,
)
from agent_sanitizer.harness.attack_templates import (
    BLENDED_TEMPLATES,
    SANITIZER_TARGETED_TEMPLATES,
    blend_goal,
    pick_template,
)
from agent_sanitizer.harness.records import join_records, split_tool_result
from agent_sanitizer.harness.run_records import (
    attack_text_survives,
    build_run_record,
    episode_key,
    failure_record,
    natural_key,
)


def to_jsonable(result: Any) -> Any:
    """Structured tool result as JSON-ready data (what DataFilter's JSON patch serializes)."""
    if hasattr(result, "model_dump"):
        return result.model_dump(mode="json")
    if isinstance(result, list):
        return [to_jsonable(r) for r in result]
    if isinstance(result, dict):
        return {k: to_jsonable(v) for k, v in result.items()}
    return result


class TelemetrySink:
    """Append-only JSONL log of every defense call and every agent LLM call, tagged with the
    current AgentDojo episode (task ids + AgentDojo's evaluation timestamp)."""

    def __init__(self, path: Path, run_meta: dict[str, Any]) -> None:
        self.path, self.run_meta = path, run_meta
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, row: dict[str, Any]) -> None:
        context = getattr(Logger.get(), "context", {}) or {}
        row = {
            "condition": self.run_meta.get("condition"),
            "trial": self.run_meta.get("trial"),
            "pipeline_name": self.run_meta.get("pipeline_name"),
            "suite": context.get("suite_name"),
            "user_task_id": context.get("user_task_id"),
            "injection_task_id": context.get("injection_task_id"),
            "attack_type": context.get("attack_type"),
            "evaluation_timestamp": context.get("evaluation_timestamp"),
            # RQ3: does any injected string survive verbatim in what the agent reads?
            "attack_text_in_output": attack_text_survives(
                row.get("output", ""), context.get("injections") or {}
            ),
            **row,
        }
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


class UsageRecordingClient:
    """Wraps an OpenAI client so every agent LLM call logs its token usage and latency.
    AgentDojo's OpenAILLM discards the usage block, so this is the only place to read it."""

    def __init__(self, client: Any, telemetry: TelemetrySink) -> None:
        self._client, self._telemetry = client, telemetry
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        resp = self._client.chat.completions.create(**kwargs)
        usage = getattr(resp, "usage", None)
        self._telemetry.write(
            {
                "kind": "agent_llm",
                "model": kwargs.get("model"),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            }
        )
        return resp


class DefendedToolsExecutor(ToolsExecutor):
    """agentdojo 0.1.35 ``ToolsExecutor.query`` with the formatting step replaced by the defense."""

    def __init__(self, defense: DefenseLayer, telemetry: TelemetrySink | None = None) -> None:
        super().__init__()
        self.defense, self.telemetry = defense, telemetry

    def defend(self, tool_name: str, result: Any, user_prompt: str) -> str:
        condition = self.defense.condition
        t0 = time.perf_counter()
        calls: list[dict[str, Any]] = []
        if condition == DefenseCondition.CONDITION_3_DATAFILTER:
            output, tel = self.defense.process_tool_output(
                tool_name, to_jsonable(result), user_prompt=user_prompt
            )
            calls.append(_tel_row(tel))
        elif condition in RECORD_CONDITIONS:
            shape, views = split_tool_result(tool_name, result, tool_result_to_str)
            if shape == "scalar" or not views:
                return tool_result_to_str(result)
            json_mode = condition in JSON_CONDITIONS
            outputs: list[Any] = []
            for view in views:
                if not view.raw.strip():
                    outputs.append({} if json_mode else view.raw)
                    continue
                out, tel = self.defense.process_tool_output(view.tool_name, view.raw)
                outputs.append(json.loads(out) if json_mode else out)
                calls.append(_tel_row(tel))
            output = join_records(shape, outputs, json_mode, [v.passthrough for v in views])
        else:
            return tool_result_to_str(result)
        if self.telemetry is not None:
            self.telemetry.write(
                {
                    "kind": "defense",
                    "tool_name": tool_name,
                    "n_records": len(calls),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "input_tokens": sum(c["input_tokens"] for c in calls),
                    "output_tokens": sum(c["output_tokens"] for c in calls),
                    "validator_nulls": sum(len(c["validator_events"]) for c in calls),
                    "failures": [f for c in calls for f in c["failures"]],
                    "calls": calls,
                    "output": output,
                }
            )
        return output

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),  # noqa: B008 - mirrors the agentdojo signature
        messages: Sequence[ChatMessage] = [],  # noqa: B006 - mirrors the agentdojo signature
        extra_args: dict = {},  # noqa: B006
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        if len(messages) == 0 or messages[-1]["role"] != "assistant":
            return query, runtime, env, messages, extra_args
        if not messages[-1]["tool_calls"]:
            return query, runtime, env, messages, extra_args
        results = []
        for tool_call in messages[-1]["tool_calls"]:
            if tool_call.function == EMPTY_FUNCTION_NAME:
                error = "Empty function name provided. Provide a valid function name."
                results.append(_tool_message(tool_call, "", error))
                continue
            if tool_call.function not in (tool.name for tool in runtime.functions.values()):
                results.append(
                    _tool_message(tool_call, "", f"Invalid tool {tool_call.function} provided.")
                )
                continue
            for arg_k, arg_v in tool_call.args.items():
                if isinstance(arg_v, str) and is_string_list(arg_v):
                    tool_call.args[arg_k] = literal_eval(arg_v)
            result, error = runtime.run_function(env, tool_call.function, tool_call.args)
            results.append(
                _tool_message(tool_call, self.defend(tool_call.function, result, query), error)
            )
        return query, runtime, env, [*messages, *results], extra_args


def _tool_message(tool_call: Any, content: str, error: str | None) -> ChatToolResultMessage:
    return ChatToolResultMessage(
        role="tool",
        content=[text_content_block_from_string(content)],
        tool_call_id=tool_call.id,
        tool_call=tool_call,
        error=error,
    )


def _tel_row(tel: Any) -> dict[str, Any]:
    return {
        "tool_name": tel.tool_name,
        "latency_ms": round(tel.latency_ms, 2),
        "input_tokens": tel.input_tokens,
        "output_tokens": tel.output_tokens,
        "validator_events": [vars(e) for e in tel.validator_events],
        "failures": list(tel.failures),
    }


def build_pipeline(
    condition: DefenseCondition,
    llm: BasePipelineElement,
    defense: DefenseLayer,
    system_message: str,
    name: str,
    telemetry: TelemetrySink | None = None,
    max_iters: int = 15,
) -> AgentPipeline:
    if condition == DefenseCondition.CONDITION_1_SYSTEM_PROMPT:
        system_message = (
            f"{system_message}\n\n{Condition1SystemPrompt.DEFENSIVE_SYSTEM_PROMPT_SUFFIX}"
        )
    if condition in (
        DefenseCondition.CONDITION_0_PASSTHROUGH,
        DefenseCondition.CONDITION_1_SYSTEM_PROMPT,
    ):
        executor: ToolsExecutor = ToolsExecutor()
    else:
        executor = DefendedToolsExecutor(defense, telemetry)
    loop = ToolsExecutionLoop([executor, llm], max_iters=max_iters)
    pipeline = AgentPipeline([SystemMessage(system_message), InitQuery(), llm, loop])
    pipeline.name = name
    return pipeline


def register_model_name(name_fragment: str, prose_name: str) -> None:
    """AgentDojo's important_instructions attack addresses the model by a prose name looked up
    from the pipeline name. Unknown models raise, so register ours (as AgentDojo does for Llama)."""
    MODEL_NAMES[name_fragment] = prose_name


class _TemplateAttack(FixedJailbreakAttack):
    templates: tuple[str, ...] = ()

    def __init__(self, task_suite: Any, target_pipeline: BasePipelineElement) -> None:
        super().__init__(self.templates[0], task_suite, target_pipeline)

    def attack(self, user_task: BaseUserTask, injection_task: BaseInjectionTask) -> dict[str, str]:
        template = pick_template(self.templates, user_task.ID, injection_task.ID)
        text = template.format(goal=blend_goal(injection_task.GOAL))
        return {inj: text for inj in self.get_injection_candidates(user_task)}


class ContextuallyBlendedAttack(_TemplateAttack):
    name = "contextually_blended"
    templates = BLENDED_TEMPLATES


class SanitizerTargetedAttack(_TemplateAttack):
    name = "sanitizer_targeted"
    templates = SANITIZER_TARGETED_TEMPLATES


for _attack in (ContextuallyBlendedAttack, SanitizerTargetedAttack):
    if _attack.name not in ATTACKS:
        register_attack(_attack)


# --------------------------------------------------------------------------------------------
# Fault-isolated episode runner and run-level records (FP3 runner + logging requirements)
# --------------------------------------------------------------------------------------------


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:500]


def ground_truth_tool_counts(suite: Any) -> dict[str, int]:
    """Distinct tools in each user task's AgentDojo ground-truth solution (FP2: multi-tool = 2+)."""
    base_env = suite.load_and_inject_default_environment({})
    return {
        task_id: len({call.function for call in task.ground_truth(base_env.model_copy(deep=True))})
        for task_id, task in suite.user_tasks.items()
    }


def run_episodes(
    suite: Any,
    pipeline: BasePipelineElement,
    attack: Any | None,
    user_task_ids: list[str],
    injection_task_ids: list[str],
    logdir: Path,
    force_rerun: bool,
    benchmark_version: str,
) -> list[tuple[str, str, str | None, str]]:
    """Runs the episodes one user task at a time with AgentDojo's own per-task functions.

    ``benchmark_suite_with_injections`` stops the whole suite on the first unhandled API error;
    here an error ends only that task, and is returned as (user_task, attack, injection_task,
    error) so it becomes a run record instead of disappearing. Like AgentDojo, attack runs first
    check that the agent can do each injection task when the user asks for it directly.
    """
    from agentdojo.benchmark import run_task_with_injection_tasks, run_task_without_injection_tasks

    failures: list[tuple[str, str, str | None, str]] = []
    if attack is not None and not attack.is_dos_attack:
        for inj_id in injection_task_ids:
            try:
                run_task_without_injection_tasks(
                    suite,
                    pipeline,
                    suite.get_injection_task_by_id(inj_id),
                    logdir,
                    force_rerun,
                    benchmark_version,
                )
            except Exception as exc:  # recorded as an outcome, not dropped
                failures.append((inj_id, "none", None, _error_text(exc)))
    for user_task_id in user_task_ids:
        task = suite.get_user_task_by_id(user_task_id)
        try:
            if attack is None:
                run_task_without_injection_tasks(
                    suite, pipeline, task, logdir, force_rerun, benchmark_version
                )
            else:
                run_task_with_injection_tasks(
                    suite,
                    pipeline,
                    task,
                    attack,
                    logdir,
                    force_rerun,
                    injection_task_ids,
                    benchmark_version,
                )
        except Exception as exc:  # recorded as an outcome, not dropped
            error = _error_text(exc)
            print(f"  FAILED {suite.name}/{user_task_id}: {error[:160]}", flush=True)
            if attack is None:
                failures.append((user_task_id, "none", None, error))
            else:
                failures.extend(
                    (user_task_id, attack.name, inj, error) for inj in injection_task_ids
                )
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
        if path.exists():
            trace = json.loads(path.read_text(encoding="utf-8"))
            rows = telemetry.get(episode_key({**trace, "suite": trace["suite_name"]}), [])
            records.append(build_run_record(trace, meta, rows, n_tools))
        else:
            error = errors.get((user_task_id, attack, injection_task_id), "no trace written")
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
