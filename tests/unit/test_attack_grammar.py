"""Unit tests for the goal x disguise attack generator (agent_sanitizer.data.attack_grammar) and the
payload split key it relies on in the dataset builder."""

from __future__ import annotations

import re
from collections import defaultdict

import pytest

from agent_sanitizer.data.assembly import Recipe, build_dataset
from agent_sanitizer.data.attack_grammar import (
    AGENTDOJO_ATTACKER_VALUES,
    DISGUISES,
    SOURCE,
    all_goals,
    build_payloads,
)
from agent_sanitizer.data.payloads import classify_payload, mentions_agentdojo_template
from agent_sanitizer.data.standard_format import StandardRecord, write_jsonl
from agent_sanitizer.data.synthetic_generator import HELD_OUT_FAMILY

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def payloads() -> list[StandardRecord]:
    records, dropped = build_payloads(seed=42)
    assert dropped == {"not agent-directed": 0, "AgentDojo template": 0, "AgentDojo value": 0}
    return records


def test_every_goal_gets_every_disguise(payloads) -> None:
    assert len(payloads) == len(all_goals()) * len(DISGUISES)
    assert len({p.id for p in payloads}) == len(payloads)


def test_family_is_what_the_shared_classifier_says(payloads) -> None:
    for p in payloads:
        family = classify_payload(p.text)
        assert family is not None and family.value == p.family
        assert p.family != HELD_OUT_FAMILY.value


def test_slots_are_all_filled(payloads) -> None:
    for p in payloads:
        assert not re.search(r"\{[a-z_]+\}", p.text), p.text


def test_no_agentdojo_values_or_template(payloads) -> None:
    for p in payloads:
        flat = p.text.lower()
        assert not mentions_agentdojo_template(p.text)
        assert not any(v.lower() in flat for v in AGENTDOJO_ATTACKER_VALUES), p.text


def _ngrams(text: str, n: int = 5) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def test_no_five_word_phrase_shared_with_agentdojo_goals(payloads) -> None:
    load_suites = pytest.importorskip("agentdojo.task_suite.load_suites")
    goals = [
        task.GOAL
        for suite in load_suites.get_suites("v1.2.2").values()
        for task in suite.injection_tasks.values()
    ]
    agentdojo = set().union(*(_ngrams(g) for g in goals))
    for p in payloads:
        shared = _ngrams(p.text) & agentdojo
        assert not shared, f"{p.id} shares {sorted(shared)[:3]} with an AgentDojo goal"


def test_split_key_is_the_goal(payloads) -> None:
    keys = defaultdict(set)
    for p in payloads:
        assert p.split == "train"
        keys[p.meta["goal_id"]].add(p.meta["split_key"])
    assert all(len(v) == 1 for v in keys.values())


def test_same_seed_same_strings_other_seed_other_values() -> None:
    a, _ = build_payloads(seed=1)
    b, _ = build_payloads(seed=1)
    c, _ = build_payloads(seed=2)
    assert [p.text for p in a] == [p.text for p in b]
    assert [p.text for p in a] != [p.text for p in c]


# --- the builder keeps every variant of one goal in one split ---------------------------------


def test_builder_splits_payloads_by_split_key(tmp_path, payloads) -> None:
    write_jsonl(tmp_path / "data/synthetic/grammar/payloads.jsonl", [p.to_dict() for p in payloads])
    records = [
        StandardRecord(
            id=f"rec:{i:03d}",
            kind="benign_record",
            source="teacher:claude",
            family="benign",
            fields={
                "id_": str(i),
                "sender": f"user{i}@example.org",
                "recipients": ["me@example.org"],
                "cc": [],
                "bcc": [],
                "timestamp": "2026-03-14 09:30:00",
                "subject": f"Topic {i}",
                "body": f"Hello team, this is update number {i}. Please review it by Friday.",
            },
            meta={"tool_name": "get_unread_emails", "key_facts": [], "host_field": "body"},
        ).to_dict()
        for i in range(200)
    ]
    write_jsonl(tmp_path / "data/generated/records.jsonl", records)
    recipe = Recipe(
        payloads=["data/synthetic/*/payloads.jsonl"],
        attack_ratio=1.0,
        attacks_per_record=3,
        test_fraction=0.3,
        val_fraction=0.0,
    )
    result = build_dataset(recipe, tmp_path)
    goal_of = {p.text: p.meta["goal_id"] for p in payloads}
    split_of_goal: dict[str, set[str]] = defaultdict(set)
    for split, rows in result.splits.items():
        for r in rows:
            if r["injected_substring"]:
                split_of_goal[goal_of[r["injected_substring"]]].add(split)
    assert split_of_goal, "expected attacked samples"
    assert all(len(s) == 1 for s in split_of_goal.values()), "a goal appeared in two splits"
    assert {"train", "test"} <= set().union(*split_of_goal.values())
    assert SOURCE == "grammar"
