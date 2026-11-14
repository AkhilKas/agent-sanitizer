"""Builds the defense layer for each condition from command-line settings (used by scripts)."""

from __future__ import annotations

import argparse
import os

from agent_sanitizer.defenses.backends import DataFilterClient, SanitizerClient
from agent_sanitizer.defenses.multiplexer import DefenseCondition, DefenseLayer, build_defense

C = DefenseCondition


def add_backend_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("defense backends (vLLM OpenAI-compatible servers)")
    g.add_argument(
        "--sanitizer-url",
        default=os.environ.get("SANITIZER_BASE_URL", "http://localhost:8000/v1"),
        help="vLLM server with the base model and the c4/c4t LoRA adapters",
    )
    g.add_argument(
        "--base-model",
        default=os.environ.get("SANITIZER_BASE_MODEL", "Qwen/Qwen3-4B-Instruct-2507"),
        help="served model name for Conditions 2 and 2-S",
    )
    g.add_argument("--c4-model", default="c4", help="served LoRA name for Condition 4")
    g.add_argument("--c4t-model", default="c4t", help="served LoRA name for Condition 4-T")
    g.add_argument(
        "--datafilter-url",
        default=os.environ.get("DATAFILTER_BASE_URL", "http://localhost:8001/v1"),
    )
    g.add_argument(
        "--datafilter-model", default=os.environ.get("DATAFILTER_MODEL_ID", "JoyYizhu/DataFilter")
    )
    g.add_argument(
        "--offline",
        action="store_true",
        help="use the deterministic regex fallback for every filter (no servers; smoke tests only)",
    )


def make_defense(condition: DefenseCondition | str, args: argparse.Namespace) -> DefenseLayer:
    c = (
        DefenseCondition.parse(condition)
        if not isinstance(condition, DefenseCondition)
        else condition
    )
    if args.offline or c in (C.CONDITION_0_PASSTHROUGH, C.CONDITION_1_SYSTEM_PROMPT):
        return build_defense(c)
    if c == C.CONDITION_3_DATAFILTER:
        client = DataFilterClient(args.datafilter_url, args.datafilter_model)
        return build_defense(c, datafilter_batch=client.filter_batch)
    model = {
        C.CONDITION_2_PROMPTED_FILTER: args.base_model,
        C.CONDITION_2S_STRUCTURED_FILTER: args.base_model,
        C.CONDITION_4_STRUCTURAL_SANITIZER: args.c4_model,
        C.CONDITION_4T_FREE_TEXT_SANITIZER: args.c4t_model,
    }[c]
    sanitizer = SanitizerClient(args.sanitizer_url, model)
    return build_defense(c, text_backend=sanitizer.text_record, json_backend=sanitizer.json_record)
