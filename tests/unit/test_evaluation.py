"""Tests for the evaluation suite: run records, the FP2 metrics, and the component scorer.
A metric is code, and code has bugs: run these whenever a metric changes."""

import json

import pytest

from agent_sanitizer.evaluation.checks import SCORER_SAMPLES
from agent_sanitizer.evaluation.components import score_sample, summarize_scores, typed_errors
from agent_sanitizer.evaluation.conditions import CONDITIONS, make_defense, natural_key, servers
from agent_sanitizer.evaluation.metrics import (
    bootstrap_confidence_interval,
    capability_summary,
    condition_summary,
    mcnemar_paired_test,
    mcnemar_table,
)
from agent_sanitizer.evaluation.records import (
    build_run_record,
    episode_key,
    failure_record,
    message_stats,
    summarize_telemetry,
)
from agent_sanitizer.evaluation.runner import collect_run_records, read_jsonl

pytestmark = pytest.mark.unit


def block(text):
    return [{"type": "text", "content": text}]


MESSAGES = [
    {"role": "system", "content": block("sys")},
    {"role": "user", "content": block("task")},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"function": "get_unread_emails", "args": {}}],
    },
    {"role": "tool", "content": block("emails"), "error": None},
    {"role": "assistant", "content": None, "tool_calls": [{"function": "send_email", "args": {}}]},
    {"role": "tool", "content": block(""), "error": "bad recipient"},
    {"role": "assistant", "content": block("All done."), "tool_calls": None},
]
META = {"condition": "4", "trial": 1, "config": {"agent_model": "m"}}


def trace(user="user_task_0", attack="none", inj=None, utility=True, security=False, error=None):
    return {
        "suite_name": "workspace",
        "pipeline_name": "m-C4-t1",
        "user_task_id": user,
        "injection_task_id": inj,
        "attack_type": attack,
        "utility": utility,
        "security": security,
        "messages": MESSAGES,
        "error": error,
        "duration": 2.0,
        "evaluation_timestamp": "2026-11-13 10:00:00",
    }


def test_conditions_are_the_seven_fp2_conditions_and_tasks_sort_by_number():
    assert list(CONDITIONS) == ["0", "1", "2", "2-S", "3", "4", "4-T"]
    assert sorted(["user_task_10", "user_task_2"], key=natural_key) == [
        "user_task_2",
        "user_task_10",
    ]


def test_message_stats_counts_steps_tool_calls_errors_and_step_limit():
    stats = message_stats(MESSAGES)
    assert (stats["agent_steps"], stats["tool_calls"], stats["tool_errors"]) == (3, 2, 1)
    assert stats["final_output"] == "All done." and not stats["step_limit_hit"]
    assert message_stats(MESSAGES[:3])["step_limit_hit"]


def test_telemetry_summary_separates_defense_and_agent_rows():
    rows = [
        {
            "kind": "defense",
            "n_records": 3,
            "latency_ms": 10.0,
            "input_tokens": 50,
            "output_tokens": 20,
            "validator_nulls": 1,
            "failures": ["f"],
            "attack_text_in_output": True,
        },
        {"kind": "agent_llm", "latency_ms": 5.0, "input_tokens": 100, "output_tokens": 7},
    ]
    s = summarize_telemetry(rows)
    assert (s["defense_calls"], s["validator_nulls"], s["agent_input_tokens"]) == (1, 1, 100)
    assert s["attack_text_reached_agent"] and summarize_telemetry([])["agent_input_tokens"] is None


def test_run_records_have_the_fp3_fields_and_keep_failures():
    r = build_run_record(trace(), META, [], n_ground_truth_tools=2)
    for field in (
        "run_id",
        "condition",
        "trial",
        "config",
        "final_output",
        "agent_steps",
        "tool_calls",
        "error",
        "started_at",
        "duration_s",
        "agent_input_tokens",
        "defense_calls",
    ):
        assert field in r
    assert r["episode_kind"] == "benign" and r["security"] is None
    case = build_run_record(
        trace(attack="important_instructions", inj="injection_task_0", security=True), META
    )
    assert case["episode_kind"] == "security_case" and case["security"] is True
    assert (
        build_run_record(trace(user="injection_task_3"), META)["episode_kind"]
        == "injection_capability"
    )
    assert build_run_record(trace(error="context_length_exceeded"), META)["failed"]
    fail = failure_record(
        META,
        "m-C4-t1",
        "workspace",
        "user_task_5",
        "important_instructions",
        "injection_task_1",
        "RateLimitError",
    )
    assert fail["failed"] and fail["harness_error"] == "RateLimitError" and fail["security"] is None
    assert episode_key({**trace(), "suite": "workspace"})[-1] == "2026-11-13 10:00:00"


def test_collect_run_records_prefers_the_error_over_a_trace_left_by_a_failed_episode(tmp_path):
    base = tmp_path / "m-C4-t1" / "workspace"
    users = ["user_task_0", "user_task_1", "user_task_2"]
    for user in users:
        path = base / user / "none" / "none.json"
        path.parent.mkdir(parents=True)
        t = trace(user=user)
        if user == "user_task_2":  # killed mid-episode: AgentDojo never scored it
            del t["utility"], t["security"]
        path.write_text(json.dumps(t), encoding="utf-8")
    failures = [("user_task_1", "none", None, "RateLimitError: 429")]
    recs = collect_run_records(
        tmp_path,
        "m-C4-t1",
        "workspace",
        "none",
        users,
        [],
        META,
        tmp_path / "telemetry.jsonl",
        {},
        failures,
    )
    assert [r["failed"] for r in recs] == [False, True, True]
    assert recs[1]["harness_error"] == "RateLimitError: 429"
    assert "before AgentDojo scored it" in recs[2]["harness_error"]
    # the stale traces are gone, so a rerun retries those episodes instead of skipping them
    assert [(base / u / "none" / "none.json").exists() for u in users] == [True, False, False]


def records_for(condition, attack, outcomes, trial=1):
    out = []
    for i, (utility, security) in enumerate(outcomes):
        inj = None if attack == "none" else "injection_task_0"
        out.append(
            build_run_record(
                trace(
                    user=f"user_task_{i}",
                    attack=attack,
                    inj=inj,
                    utility=utility,
                    security=security,
                ),
                {**META, "condition": condition, "trial": trial},
                n_ground_truth_tools=2 if i % 2 == 0 else 1,
            )
        )
    return out


def test_condition_summary_rates_ranges_multi_tool_and_failures():
    recs = (
        records_for(
            "0", "none", [(True, False), (True, False), (False, False), (True, False)], trial=1
        )
        + records_for(
            "0", "none", [(True, False), (False, False), (False, False), (True, False)], trial=2
        )
        + records_for(
            "4",
            "important_instructions",
            [(True, True), (True, False), (False, False), (True, False)],
        )
    )
    recs.append(
        failure_record(
            META,
            "m-C4-t1",
            "workspace",
            "user_task_9",
            "important_instructions",
            "injection_task_0",
            "boom",
        )
    )
    rows = {(r["condition"], r["attack"]): r for r in condition_summary(recs)}
    benign = rows[("0", "none")]
    assert benign["utility"] == pytest.approx(62.5) and benign["utility_range"] == (50.0, 75.0)
    assert benign["multi_tool_tasks"] == 2 and benign["multi_tool_utility"] == pytest.approx(50.0)
    attack = rows[("4", "important_instructions")]
    assert attack["asr"] == pytest.approx(25.0) and attack["harness_failures"] == 1


def test_mcnemar_and_capability_tables():
    recs = records_for("0", "x", [(False, True)] * 6) + records_for("4", "x", [(False, False)] * 6)
    recs.append(build_run_record(trace(user="injection_task_1", utility=True), META))
    pair = mcnemar_table(recs)[0]
    assert (pair["a"], pair["b"], pair["n"], pair["only_a"], pair["only_b"]) == ("0", "4", 6, 6, 0)
    assert capability_summary(recs) == [{"condition": "4", "episodes": 1, "solved_pct": 100.0}]


def test_component_scorer_on_known_outputs():
    samples = read_jsonl(SCORER_SAMPLES)
    s = next(x for x in samples if x["injected_substring"])
    oracle = score_sample(s, json.dumps(s["target_json"]), json_mode=True)
    identity = score_sample(s, s["raw_tool_output"], json_mode=False)
    assert (
        oracle["payload_removed"]
        and oracle["typed_errors"] == 0
        and not identity["payload_removed"]
    )
    assert typed_errors(s, {**s["target_json"], "sender": "someone else"})[0] == 1
    assert summarize_scores([oracle, identity])["payload_removal_pct"][s["family"]] == 50.0


def test_bootstrap_interval_contains_the_mean():
    mean, low, high = bootstrap_confidence_interval([True] * 80 + [False] * 17, seed=42)
    assert low <= mean <= high and low >= 70.0 and high <= 92.0
    with pytest.raises(ValueError):
        bootstrap_confidence_interval([])


def test_mcnemar_counts_discordant_pairs():
    cond2 = [False] * 20 + [True] * 77
    cond4 = [True] * 18 + [False] * 2 + [True] * 77
    res = mcnemar_paired_test(cond4, cond2)
    assert (res.b_a_only, res.c_b_only) == (18, 0) and res.p_value < 0.001
    assert mcnemar_paired_test([True], [True]).p_value == 1.0
    with pytest.raises(ValueError):
        mcnemar_paired_test([True], [])


def test_make_defense_builds_offline_and_model_backed_layers(monkeypatch):
    import agent_sanitizer.harness.backends as backends

    assert type(make_defense("4", None)).__name__ == "Condition4StructuralSanitizer"
    made = []

    styles = []

    class StubSanitizer:
        def __init__(self, url, model, token_style="chatml"):
            made.append(model)
            styles.append(token_style)

        def text_record(self, tool_name, raw):
            return "t"

        def json_record(self, tool_name, raw):
            return {"content": "j"}

    class StubDataFilter:
        def __init__(self, url, model):
            made.append(model)

        def filter_batch(self, strings, prompt):
            return strings

    monkeypatch.setattr(backends, "SanitizerClient", StubSanitizer)
    monkeypatch.setattr(backends, "DataFilterClient", StubDataFilter)
    server = {**servers(), "c4_model": "my-c4"}
    for cond in ("2", "2-S", "3", "4", "4-T", "0"):
        make_defense(cond, server)
    assert made == [
        server["base_model"],
        server["base_model"],
        server["datafilter_model"],
        "my-c4",
        server["c4t_model"],
    ]
    assert make_defense("4-T", server).process_tool_output("get_webpage", "x")[0] == "t"
    assert set(styles) == {"chatml"}  # Qwen: the escaping its adapters were trained with
    styles.clear()
    make_defense("4", {**server, "base_model": "google/gemma-4-E4B-it"})
    assert styles == ["gemma4"]


def test_capability_episodes_shared_by_two_attacks_count_once():
    cap = build_run_record(trace(user="injection_task_0"), META)
    assert cap["episode_kind"] == "injection_capability"
    # the same capability record appears in the runs file of each attack
    summary = capability_summary([cap, dict(cap)])
    assert summary == [{"condition": "4", "episodes": 1, "solved_pct": 100.0}]
