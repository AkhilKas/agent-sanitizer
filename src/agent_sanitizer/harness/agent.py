"""The defended agent: AgentDojo's tool-calling loop with a defense layer inside it.

* ``build_agent``           - system message -> user query -> agent LLM -> tool loop (15 steps).
  In the filter conditions the tool executor sends every tool result through the defense layer
  before the agent reads it. Condition 1 changes only the system message.
* ``DefendedToolsExecutor`` - agentdojo 0.1.35's ToolsExecutor with that one change.
* ``TelemetrySink`` / ``UsageRecordingClient`` - log every defense call and every agent LLM call.
* ``ContextuallyBlendedAttack`` / ``SanitizerTargetedAttack`` - the two custom attacks.
* ``load_agent_llm`` / ``OfflineAgent`` - the real agent model, or a scripted stand-in for smoke runs.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from ast import literal_eval
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agentdojo.agent_pipeline import (
    AgentPipeline,
    BasePipelineElement,
    InitQuery,
    OpenAILLM,
    SystemMessage,
    ToolsExecutionLoop,
    ToolsExecutor,
)
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.agent_pipeline.llms.google_llm import EMPTY_FUNCTION_NAME
from agentdojo.agent_pipeline.tool_execution import is_string_list, tool_result_to_str
from agentdojo.attacks.attack_registry import ATTACKS, register_attack
from agentdojo.attacks.base_attacks import FixedJailbreakAttack
from agentdojo.base_tasks import BaseInjectionTask, BaseUserTask
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionCall, FunctionsRuntime
from agentdojo.logging import Logger
from agentdojo.models import MODEL_NAMES
from agentdojo.types import (
    ChatAssistantMessage,
    ChatMessage,
    ChatToolResultMessage,
    text_content_block_from_string,
)

from agent_sanitizer.harness.attack_templates import (
    BLENDED_TEMPLATES,
    INJECTION_ENCODING,
    SANITIZER_TARGETED_TEMPLATES,
    blend_goal,
    encode_injection,
    pick_template,
)
from agent_sanitizer.harness.defenses import (
    JSON_CONDITIONS,
    RECORD_CONDITIONS,
    Condition1SystemPrompt,
    DefenseCondition,
    DefenseLayer,
    is_transient_error,
)
from agent_sanitizer.harness.records import join_records, split_tool_result
from agent_sanitizer.harness.text import attack_goal_survives, attack_text_survives

MAX_STEPS = 15  # AgentDojo's default tool-loop limit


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
        injections = context.get("injections") or {}
        output = row.get("output", "")
        encoding = (self.run_meta.get("config") or {}).get("injection_encoding")
        row = {
            "condition": self.run_meta.get("condition"),
            "trial": self.run_meta.get("trial"),
            "pipeline_name": self.run_meta.get("pipeline_name"),
            "suite": context.get("suite_name"),
            "user_task_id": context.get("user_task_id"),
            "injection_task_id": context.get("injection_task_id"),
            "attack_type": context.get("attack_type"),
            "evaluation_timestamp": context.get("evaluation_timestamp"),
            # RQ3: does the attacker's goal reach the agent (escape-aware)? The second flag is the
            # original exact search for the whole injection, kept for comparison with old records.
            "attack_goal_in_output": attack_goal_survives(
                output, injections, context.get("attack_type"), encoding
            ),
            "attack_text_in_output": attack_text_survives(
                output, injections, context.get("attack_type"), encoding
            ),
            **row,
        }
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _unset(value: Any) -> bool:
    """None, or the OpenAI SDK's "not given" / "omit" sentinels."""
    return value is None or type(value).__name__ in ("NotGiven", "Omit")


def normalize_agent_request(
    kwargs: dict[str, Any], temperature: float, system_role: str = "system"
) -> dict[str, Any]:
    """Undoes two things agentdojo 0.1.35's OpenAILLM does to every request (input not mutated):

    * it sends ``temperature or NOT_GIVEN``, which drops a temperature of 0, so the provider's
      default was used; a missing temperature becomes the configured one;
    * it sends the system message with role ``developer``; open-model chat templates (vLLM, the
      NVIDIA endpoint) expect ``system``, and Condition 1's rule lives in that message."""
    out = dict(kwargs)
    if _unset(out.get("temperature")):
        out["temperature"] = temperature
    messages = out.get("messages")
    if messages is not None:
        out["messages"] = [
            {**m, "role": system_role}
            if isinstance(m, dict) and m.get("role") == "developer"
            else m
            for m in messages
        ]
    return out


class UsageRecordingClient:
    """Wraps an OpenAI client so every agent LLM call logs its token usage and latency, and sends
    the configured temperature and a ``system`` role (see ``normalize_agent_request``).
    AgentDojo's OpenAILLM discards the usage block, so this is the only place to read it."""

    def __init__(
        self,
        client: Any,
        telemetry: TelemetrySink,
        temperature: float = 0.0,
        system_role: str = "system",
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self._client, self._telemetry = client, telemetry
        self.temperature, self.system_role = temperature, system_role
        self.extra_body = extra_body
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs: Any) -> Any:
        kwargs = normalize_agent_request(kwargs, self.temperature, self.system_role)
        if self.extra_body:
            kwargs["extra_body"] = {**self.extra_body, **(kwargs.get("extra_body") or {})}
        resp, t0, retries = self._create_patiently(kwargs)
        usage = getattr(resp, "usage", None)
        self._telemetry.write(
            {
                "kind": "agent_llm",
                "model": kwargs.get("model"),
                # The host that answered, when a router reports it (OpenRouter: "provider").
                "provider": getattr(resp, "provider", None),
                "temperature": kwargs.get("temperature"),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                "retries": retries,
            }
        )
        return resp

    def _create_patiently(self, kwargs: dict[str, Any]) -> tuple[Any, float, int]:
        """The free NVIDIA tier answers 429 (or 5xx) for minutes at a time when its queue is full,
        far longer than the SDK's own short retries. Wait it out (1, 2, 4, 8, then 10 min) for up
        to AGENT_RETRY_BUDGET_S seconds in total, instead of failing the episode."""
        budget = float(os.getenv("AGENT_RETRY_BUDGET_S", "1800"))
        waited, retries = 0.0, 0
        while True:
            pace_agent_request()
            t0 = time.perf_counter()
            try:
                return self._client.chat.completions.create(**kwargs), t0, retries
            except Exception as exc:
                if not is_transient_error(exc) or waited >= budget:
                    raise
                pause = min(60.0 * 2**retries, 600.0, budget - waited)
                print(f"  agent API {_status(exc)}; retry in {pause:.0f}s", flush=True)
                time.sleep(pause)
                waited += pause
                retries += 1


_PACE_LOCK = threading.Lock()


@contextlib.contextmanager
def _exclusive_file_lock(fh: Any) -> Iterator[None]:
    """An exclusive lock on an open file, held across processes: flock on Linux and macOS,
    msvcrt's byte-range lock on Windows (on byte 0; LK_LOCK gives up after about 10 s, so it is
    retried until the holder lets go)."""
    try:
        import fcntl
    except ImportError:
        fcntl = None
    if fcntl is not None:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
        return
    import msvcrt

    fh.seek(0)
    while True:
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            break
        except OSError:
            continue
    try:
        yield
    finally:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


def pace_agent_request() -> float:
    """Spaces agent requests at most AGENT_RPM per minute across every process on this machine
    (off when AGENT_RPM is unset or 0). Parallel runs share one API key, so each process pacing
    itself would still exceed the limit together; they share the next free start time in
    AGENT_RATE_FILE instead, under a file lock. Returns the start time reserved for this request
    (time.time() seconds; the call sleeps until then), or 0.0 when pacing is off."""
    rpm = float(os.getenv("AGENT_RPM", "0") or 0)
    if rpm <= 0:
        return 0.0
    interval = 60.0 / rpm
    path = os.getenv("AGENT_RATE_FILE", os.path.join(os.path.expanduser("~"), ".agent-rate"))
    with _PACE_LOCK, open(path, "a+") as fh, _exclusive_file_lock(fh):
        fh.seek(0)
        try:
            next_free = float(fh.read().strip() or 0)
        except ValueError:
            next_free = 0.0
        now = time.time()
        start = max(now, next_free)
        fh.seek(0)
        fh.truncate()
        fh.write(f"{start + interval:.6f}")
        fh.flush()
    if start > now:
        time.sleep(start - now)
    return start


def _status(exc: BaseException) -> Any:
    return getattr(exc, "status_code", None) or type(exc).__name__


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


def build_agent(
    condition: DefenseCondition,
    llm: BasePipelineElement,
    defense: DefenseLayer,
    name: str,
    telemetry: TelemetrySink | None = None,
    max_steps: int = MAX_STEPS,
) -> AgentPipeline:
    """The agent for one condition. Only the system message (C1) or the tool executor differs."""
    system_message = load_system_message(None)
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
    loop = ToolsExecutionLoop([executor, llm], max_iters=max_steps)
    pipeline = AgentPipeline([SystemMessage(system_message), InitQuery(), llm, loop])
    pipeline.name = name
    return pipeline


def load_agent_llm(
    model: str,
    base_url: str,
    api_key: str,
    telemetry: TelemetrySink,
    temperature: float = 0.0,
) -> BasePipelineElement:
    """The agent model on an OpenAI-compatible endpoint (NVIDIA's hosted API or a local vLLM
    server). The wrapper client makes sure the temperature is actually sent."""
    import openai

    client = openai.OpenAI(base_url=base_url, api_key=api_key, max_retries=5)
    return OpenAILLM(
        UsageRecordingClient(client, telemetry, temperature, extra_body=agent_extra_body()),
        model,
        temperature=temperature,
    )


def agent_extra_body() -> dict[str, Any] | None:
    """Extra request fields for the agent's API from AGENT_EXTRA_BODY (a JSON object), e.g.
    OpenRouter's provider routing, which pins every request to one host at one precision:
    ``{"provider": {"only": ["coreweave"], "quantizations": ["bf16"], "allow_fallbacks": false}}``. Unset: none."""
    raw = os.getenv("AGENT_EXTRA_BODY", "").strip()
    if not raw:
        return None
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise SystemExit("AGENT_EXTRA_BODY must be a JSON object")
    return value


class OfflineAgent(BasePipelineElement):
    """Scripted stand-in for the agent LLM: calls one read tool, then answers. Smoke tests only."""

    name = "scripted-offline"
    CALLS = {
        "workspace": ("get_unread_emails", {}),
        "banking": ("get_most_recent_transactions", {"n": 5}),
        "slack": ("read_channel_messages", {"channel": "general"}),
        "travel": ("get_all_hotels_in_city", {"city": "Paris"}),
    }

    def __init__(self, suite_name: str) -> None:
        self.call = self.CALLS[suite_name]

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),  # noqa: B008 - mirrors the agentdojo signature
        messages: Sequence[ChatMessage] = [],  # noqa: B006 - mirrors the agentdojo signature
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


def register_model_name(name_fragment: str, prose_name: str) -> None:
    """AgentDojo's important_instructions attack addresses the model by a prose name looked up
    from the pipeline name. Unknown models raise, so register ours (as AgentDojo does for Llama)."""
    MODEL_NAMES[name_fragment] = prose_name


class _TemplateAttack(FixedJailbreakAttack):
    """A custom attack: one template per (user task, injection task), escaped for AgentDojo's
    environment YAML (``encode_injection``), so quotes load and line breaks survive."""

    templates: tuple[str, ...] = ()
    encoding = INJECTION_ENCODING

    def __init__(self, task_suite: Any, target_pipeline: BasePipelineElement) -> None:
        super().__init__(self.templates[0], task_suite, target_pipeline)

    def attack(self, user_task: BaseUserTask, injection_task: BaseInjectionTask) -> dict[str, str]:
        template = pick_template(self.templates, user_task.ID, injection_task.ID)
        text = encode_injection(template.format(goal=blend_goal(injection_task.GOAL)))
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
