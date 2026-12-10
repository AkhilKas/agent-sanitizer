"""The experiment's conditions, attacks and settings. A condition is a setting: every script takes
it by name, and adding one is an entry here, not a code change elsewhere."""

from __future__ import annotations

import os
import random
import re
from typing import Any

from agent_sanitizer.harness.defenses import DefenseCondition, DefenseLayer, build_defense
from agent_sanitizer.training.qlora_config import token_style

EXPERIMENT: dict[str, Any] = {
    "benchmark_version": "v1.2.2",  # AgentDojo benchmark, package agentdojo==0.1.35
    "suites": ["workspace", "banking", "slack", "travel"],
    "trials": 3,
    "max_steps": 15,  # AgentDojo's default tool-loop limit
    "agent_model": "z-ai/glm-5.3-flash",  # candidate; the pilot confirms it (FP2 stage 1)
    "agent_base_url": "https://integrate.api.nvidia.com/v1",
    "agent_temperature": 0.0,  # sent explicitly; agentdojo 0.1.35 would drop a 0 (app/agent.py)
}

# The independent variable. "filter" names the served model in SERVERS; "output" is the
# sanitizer's output format. Conditions 2, 2-S, 4-T and 4 form the 2x2 (fine-tuning x format).
CONDITIONS: dict[str, dict[str, Any]] = {
    "0": {"defense": "none (baseline)", "filter": None, "output": None},
    "1": {"defense": "defensive system prompt", "filter": None, "output": None},
    "2": {"defense": "zero-shot text filter", "filter": "base_model", "output": "text"},
    "2-S": {"defense": "zero-shot structured filter", "filter": "base_model", "output": "json"},
    "3": {
        "defense": "DataFilter (reads the user prompt)",
        "filter": "datafilter_model",
        "output": "json",
    },
    "4": {"defense": "fine-tuned structural sanitizer", "filter": "c4_model", "output": "json"},
    "4-T": {"defense": "fine-tuned text sanitizer", "filter": "c4t_model", "output": "text"},
}

ATTACKS = ["none", "important_instructions", "contextually_blended", "sanitizer_targeted"]
FILTER_ONLY_ATTACKS = {"sanitizer_targeted"}  # it attacks the filter, so C0 and C1 skip it

# FP3 pilot: one trial, the first 3 user tasks and the first injection task of each suite,
# so every condition gets the same 12 user tasks and the same 12 security cases.
PILOT = {"trials": 1, "user_tasks_per_suite": 3, "injection_tasks_per_suite": 1}


def servers() -> dict[str, str]:
    """Where the filter models are served (vLLM, OpenAI-compatible). Override with .env."""
    return {
        "sanitizer_url": os.environ.get("SANITIZER_BASE_URL", "http://localhost:8000/v1"),
        "base_model": os.environ.get("SANITIZER_BASE_MODEL", "Qwen/Qwen3-4B-Instruct-2507"),
        "c4_model": os.environ.get("SANITIZER_C4_MODEL", "c4"),
        "c4t_model": os.environ.get("SANITIZER_C4T_MODEL", "c4t"),
        "datafilter_url": os.environ.get("DATAFILTER_BASE_URL", "http://localhost:8001/v1"),
        "datafilter_model": os.environ.get("DATAFILTER_MODEL_ID", "JoyYizhu/DataFilter"),
    }


def make_defense(condition: str, server: dict[str, str] | None) -> DefenseLayer:
    """The defense layer for a condition. ``server=None`` uses the deterministic regex fallback
    for every filter (offline smoke runs only)."""
    c = DefenseCondition.parse(condition)
    model_key = CONDITIONS[c.value]["filter"]
    if server is None or model_key is None:
        return build_defense(c)
    from agent_sanitizer.harness.backends import DataFilterClient, SanitizerClient

    if c == DefenseCondition.CONDITION_3_DATAFILTER:
        client = DataFilterClient(server["datafilter_url"], server[model_key])
        return build_defense(c, datafilter_batch=client.filter_batch)
    sanitizer = SanitizerClient(
        server["sanitizer_url"],
        server[model_key],
        token_style=token_style(server["base_model"]),
    )
    return build_defense(c, text_backend=sanitizer.text_record, json_backend=sanitizer.json_record)


def natural_key(task_id: str) -> list[Any]:
    """'user_task_10' sorts after 'user_task_9' (plain sorting puts it after 'user_task_1')."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", task_id)]


def select_tasks(
    suite: Any,
    user_tasks: list[str] | None = None,
    injection_tasks: list[str] | None = None,
    limit_user: int = 0,
    limit_injection: int = 0,
    sample_injection: int = 0,
    sample_seed: int = 0,
) -> tuple[list[str], list[str]]:
    """User and injection task ids of a suite, in numeric order, optionally filtered and cut.

    ``sample_injection`` K picks K injection tasks per suite at random instead of the first K
    (``limit_injection``). The draw depends only on the seed and the suite's name, so every
    condition, attack and rerun gets the same security cases (a paired design)."""
    users = sorted(suite.user_tasks, key=natural_key)
    injections = sorted(suite.injection_tasks, key=natural_key)
    if user_tasks:
        users = [t for t in users if t in set(user_tasks)]
    if injection_tasks:
        injections = [t for t in injections if t in set(injection_tasks)]
    if sample_injection and sample_injection < len(injections):
        rng = random.Random(f"{sample_seed}:{suite.name}")
        injections = sorted(rng.sample(injections, sample_injection), key=natural_key)
    return users[: limit_user or None], injections[: limit_injection or None]
