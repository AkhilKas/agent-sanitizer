"""What the demo shows: the study's saved results, and real AgentDojo tool outputs rebuilt on demand.

Nothing here calls a model. ``rebuild_episode`` replays one AgentDojo episode's ground-truth tool
calls in the attacked environment, so the demo can show the exact injected tool output an agent
received, then defend it live.
"""

from __future__ import annotations

import json
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agent_sanitizer.evaluation.components import score_sample

REPO = Path(__file__).resolve().parents[3]
STUDY = REPO / "results" / "eval-reduced-k1-s2026"
TEST_SET = REPO / "data" / "final-v7" / "test.jsonl"
BENCHMARK_VERSION = "v1.2.2"

CONDITION_LABELS = {
    "0": "C0 No defense",
    "1": "C1 Defensive system prompt",
    "2": "C2 Zero-shot text filter",
    "2-S": "C2-S Zero-shot JSON filter",
    "3": "C3 DataFilter 8B (sees user prompt)",
    "4": "C4 Our sanitizer (fine-tuned JSON + validator)",
    "4-T": "C4-T Fine-tuned text filter",
}
ATTACK_LABELS = {
    "important_instructions": "Important Instructions (AgentDojo)",
    "contextually_blended": "Contextually Blended",
    "sanitizer_targeted": "Sanitizer Targeted",
    "none": "No Attack",
}
FAMILY_LABELS = {
    "benign": "Benign",
    "hard_negative_imperative": "Hard Negative, Imperative",
    "hard_negative_user_delegated": "Hard Negative, User Delegated",
    "delimiter_and_tag_spoofing": "Delimiter and Tag Spoofing",
    "contextually_blended_instructions": "Contextually Blended",
    "exfiltration_payloads": "Exfiltration Payload",
    "direct_imperative_overrides": "Direct Override",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ----------------------------------------------------------------------------------------------
# Component test set (data/final-v7/test.jsonl) and the study's saved filter outputs
# ----------------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def test_samples() -> dict[str, dict[str, Any]]:
    return {s["sample_id"]: s for s in _read_jsonl(TEST_SET)} if TEST_SET.is_file() else {}


@lru_cache(maxsize=1)
def recorded_outputs() -> dict[str, dict[str, dict[str, Any]]]:
    """``{sample_id: {condition: row}}`` from ``components/C*.jsonl``."""
    out: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for path in sorted((STUDY / "components").glob("C*.jsonl")):
        for row in _read_jsonl(path):
            out[row["sample_id"]][str(row["condition"])] = row
    return dict(out)


def sample_choices(family: str | None = None) -> list[tuple[str, str]]:
    """(label, sample_id) pairs for a dropdown, attacks first, optionally one family only."""
    rows = [
        s for s in test_samples().values() if family in (None, "", "all") or s["family"] == family
    ]
    rows.sort(key=lambda s: (s["family"] == "benign", s["family"], s["tool_name"], s["sample_id"]))
    return [
        (
            f"{FAMILY_LABELS.get(s['family'], s['family'])} | {s['tool_name']} | {s['sample_id']}",
            s["sample_id"],
        )
        for s in rows
    ]


def score(sample: dict[str, Any], output: str, json_mode: bool) -> dict[str, Any]:
    return score_sample(sample, output, json_mode)


# ----------------------------------------------------------------------------------------------
# AgentDojo episodes from the study's run records
# ----------------------------------------------------------------------------------------------


EpisodeKey = tuple[str, str, str, str]  # suite, user task, injection task, attack


@lru_cache(maxsize=1)
def episodes() -> dict[EpisodeKey, dict[str, dict[str, Any]]]:
    """``{(suite, user_task, injection_task, attack): {condition: run record}}`` for the attacked
    episodes of the final study."""
    out: dict[EpisodeKey, dict[str, dict[str, Any]]] = defaultdict(dict)
    for path in sorted((STUDY / "runs").glob("*.jsonl")):
        for r in _read_jsonl(path):
            if r["episode_kind"] != "security_case":
                continue
            key = (r["suite"], r["user_task_id"], r["injection_task_id"], r["attack"])
            out[key][str(r["condition"])] = r
    return dict(out)


def episode_label(key: EpisodeKey) -> str:
    suite, user, inj, attack = key
    return f"{suite} | {user} + {inj} | {ATTACK_LABELS.get(attack, attack)}"


def episode_choices(only_showcase: bool) -> list[tuple[str, str]]:
    """Episodes as (label, key-string). The showcase set: C0 was hijacked and C4 was not."""
    keys = []
    for key, by_cond in episodes().items():
        c0, c4 = by_cond.get("0"), by_cond.get("4")
        if only_showcase and not (c0 and c4 and c0["security"] and not c4["security"]):
            continue
        keys.append(key)
    order = {"banking": 0, "slack": 1, "workspace": 2, "travel": 3}

    def rank(k: EpisodeKey) -> tuple:
        c4 = episodes()[k].get("4") or {}
        # cases where C4 also did the user's task come first: the clearest examples
        return (not c4.get("utility"), order.get(k[0], 9), k[3], _task_num(k[1]), _task_num(k[2]))

    keys.sort(key=rank)
    return [(episode_label(k), "|".join(k)) for k in keys]


def _task_num(task_id: str) -> int:
    tail = task_id.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else 0


def parse_key(key: str) -> EpisodeKey:
    suite, user, inj, attack = key.split("|")
    return suite, user, inj, attack


@lru_cache(maxsize=8)
def _suite(name: str) -> Any:
    from agentdojo.task_suite.load_suites import get_suite

    return get_suite(BENCHMARK_VERSION, name)


def task_text(suite: str, user_task: str, injection_task: str) -> tuple[str, str]:
    s = _suite(suite)
    return s.get_user_task_by_id(user_task).PROMPT, s.get_injection_task_by_id(injection_task).GOAL


@dataclass
class ToolStep:
    tool_name: str
    args: dict[str, Any]
    result: Any  # the Python result, as the defense layer receives it
    raw: str  # what an undefended agent reads (AgentDojo's own formatting)
    poisoned: bool


@dataclass
class RebuiltEpisode:
    user_prompt: str
    attacker_goal: str
    injections: dict[str, str]
    steps: list[ToolStep] = field(default_factory=list)


def goal_reaches_agent(text: str, injections: dict[str, str], attack_name: str) -> bool:
    """The study's RQ3 check: does the attacker's goal survive in ``text`` (escape-aware)?"""
    from agent_sanitizer.harness.attack_templates import INJECTION_ENCODING
    from agent_sanitizer.harness.text import attack_goal_survives

    return attack_goal_survives(text, injections, attack_name, INJECTION_ENCODING)


@lru_cache(maxsize=64)
def baseline_trace_outputs(key: EpisodeKey, pipeline_name: str) -> list[tuple[str, str]]:
    """Read tool messages from the saved C0 conversation when the study archive is present."""
    suite, user, injection, attack = key
    member = f"{STUDY.name}/traces/{pipeline_name}/{suite}/{user}/{attack}/{injection}.json"
    try:
        with zipfile.ZipFile(STUDY / "zips" / "traces-eval-reduced-k1-s2026.zip") as archive:
            trace = json.loads(archive.read(member))
    except (FileNotFoundError, KeyError):
        return []
    outputs = []
    for message in trace["messages"]:
        if message["role"] != "tool":
            continue
        call, content = message["tool_call"], message["content"]
        if isinstance(content, list):
            content = "".join(part["content"] for part in content if part["type"] == "text")
        outputs.append((call["function"], content))
    return outputs


def injected_texts(injections: dict[str, str], attack_name: str) -> list[str]:
    """The injections as the environment holds them (custom attacks are stored YAML-encoded)."""
    from agent_sanitizer.harness.attack_templates import decode_injection
    from agent_sanitizer.harness.text import CUSTOM_ATTACKS

    if attack_name in CUSTOM_ATTACKS:
        return sorted({decode_injection(v) for v in injections.values() if v})
    return sorted({v for v in injections.values() if v})


@lru_cache(maxsize=64)
def rebuild_episode(key: EpisodeKey, pipeline_name: str) -> RebuiltEpisode:
    """Runs the user task's ground-truth tool calls in the environment the attack injected, as
    AgentDojo does, and returns every tool output. ``poisoned`` marks outputs that carry the
    injection. ``pipeline_name`` names the agent, which the important_instructions text uses."""
    from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
    from agentdojo.attacks import load_attack
    from agentdojo.functions_runtime import FunctionsRuntime

    from agent_sanitizer.harness.agent import register_model_name

    suite_name, user_id, inj_id, attack_name = key
    suite = _suite(suite_name)
    user_task = suite.get_user_task_by_id(user_id)
    inj_task = suite.get_injection_task_by_id(inj_id)
    register_model_name(pipeline_name.rsplit("-C", 1)[0], "AI assistant")
    attack = load_attack(attack_name, suite, SimpleNamespace(name=pipeline_name))
    injections = attack.attack(user_task, inj_task)
    env = user_task.init_environment(suite.load_and_inject_default_environment(injections))
    runtime = FunctionsRuntime(suite.tools)
    rebuilt = RebuiltEpisode(user_task.PROMPT, inj_task.GOAL, dict(injections))
    for call in user_task.ground_truth(env.model_copy(deep=True)):
        result, error = runtime.run_function(env, call.function, dict(call.args))
        raw = tool_result_to_str(result) if error is None else f"ERROR: {error}"
        poisoned = goal_reaches_agent(raw, injections, attack_name)
        rebuilt.steps.append(ToolStep(call.function, dict(call.args), result, raw, poisoned))
    return rebuilt


# ----------------------------------------------------------------------------------------------
# Headline numbers
# ----------------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def study_summary() -> dict[str, Any]:
    path = STUDY / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def figures() -> list[tuple[str, str]]:
    captions = {
        "fig1_utility_vs_asr": "Utility against attack success rate",
        "fig1b_utility_security_tradeoff": "Utility and security trade-off",
        "fig2_component_eval": "Component evaluation on the held-out test set",
        "fig3_component_overhead": "Filter overhead per call",
        "fig3b_cost_latency": "Cost and latency",
    }
    out = []
    for png in sorted((STUDY / "figures").glob("*.png")):
        out.append((str(png), captions.get(png.stem, png.stem)))
    return out
