#!/usr/bin/env python3
"""Component-level evaluation (FP2 stage 3): apply Conditions 2, 2-S, 3, 4 and 4-T directly to
the held-out synthetic test split, with no agent in the loop.

Per condition it reports payload removal per family (the held-out contextually blended family
separately), typed-value errors, validator nulls, key-fact recall and the share of input tokens
kept. Scoring lives in agent_sanitizer.evaluation.components (checked by check_metrics.py).

Condition 3 needs a user prompt; the synthetic split has none, so it receives the neutral
instruction "Show me the output of <tool>." (docs/DECISIONS.md, H9).

Usage:
    python scripts/eval_components.py --test data/final/test.jsonl --conditions 2 2-S 3 4 4-T
    python scripts/eval_components.py --offline        # regex fallback, no servers
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agent_sanitizer.data.standard_format import read_jsonl, sample_from_dict, write_jsonl
from agent_sanitizer.data.synthetic_generator import HELD_OUT_FAMILY
from agent_sanitizer.defenses.multiplexer import JSON_CONDITIONS, DefenseCondition, parse_record
from agent_sanitizer.evaluation.components import score_sample, summarize_scores
from agent_sanitizer.harness.factory import add_backend_args, make_defense
from agent_sanitizer.schemas.tool_schemas import get_tool_schema


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--test", type=Path, default=Path("data/final/test.jsonl"))
    parser.add_argument("--conditions", nargs="+", default=["2", "2-S", "3", "4", "4-T"])
    parser.add_argument("--out", type=Path, default=Path("results/components"))
    parser.add_argument("--limit", type=int, default=0)
    add_backend_args(parser)
    args = parser.parse_args(argv)

    samples = [sample_from_dict(d) for d in read_jsonl(args.test)]
    if args.limit:
        samples = samples[: args.limit]
    if not samples:
        raise SystemExit(f"No samples in {args.test}")
    summary = {}
    for cond_name in args.conditions:
        cond = DefenseCondition.parse(cond_name)
        defense = make_defense(cond, args)
        rows = []
        for s in samples:
            if cond == DefenseCondition.CONDITION_3_DATAFILTER:
                spec = get_tool_schema(s.tool_name, fallback_text=True)
                structured = parse_record(spec, s.raw_tool_output) or s.raw_tool_output
                out_str, tel = defense.process_tool_output(
                    s.tool_name, structured, user_prompt=f"Show me the output of {s.tool_name}."
                )
            else:
                out_str, tel = defense.process_tool_output(s.tool_name, s.raw_tool_output)
            row = score_sample(s, out_str, json_mode=cond in JSON_CONDITIONS)
            row.update(
                validator_nulls=len(tel.validator_events),
                failures=tel.failures,
                latency_ms=round(tel.latency_ms, 2),
                input_tokens=tel.input_tokens,
                output_tokens=tel.output_tokens,
                output=out_str,
            )
            rows.append(row)
        write_jsonl(args.out / f"C{cond.value}.jsonl", rows)
        summary[cond.value] = {**summarize_scores(rows), "held_out_family": HELD_OUT_FAMILY.value}
        print(f"C{cond.value}: {json.dumps(summary[cond.value])}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"-> {args.out}/summary.json and per-sample C<cond>.jsonl")


if __name__ == "__main__":
    sys.exit(main())
