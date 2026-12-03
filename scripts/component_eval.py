"""Run the filters on the synthetic test samples (FP2 stage 3, no agent) and save their outputs.
Scores nothing: score_eval.py scores the saved outputs.

    python scripts/component_eval.py --test data/final/test.jsonl --condition 2 2-S 3 4 4-T
    python scripts/component_eval.py --test evals/data/scorer_check_samples.jsonl --condition all --offline

Outputs go to results/<name>/components/C<condition>.jsonl. Condition 3 needs a user prompt;
the samples have none, so it gets the neutral instruction "Show me the output of <tool>."
"""

import argparse
from pathlib import Path

from dotenv import load_dotenv

from agent_sanitizer.evaluation.conditions import CONDITIONS, make_defense, servers
from agent_sanitizer.evaluation.runner import read_jsonl, write_jsonl
from agent_sanitizer.harness.defenses import DefenseCondition, parse_record
from agent_sanitizer.schemas.tool_schemas import get_tool_schema

FILTERS = [c for c, spec in CONDITIONS.items() if spec["filter"] is not None]


def main():
    parser = argparse.ArgumentParser(
        description="Run the filters on test samples and save the outputs."
    )
    parser.add_argument(
        "--test", type=Path, required=True, help="a samples file, e.g. data/final/test.jsonl"
    )
    parser.add_argument("--condition", nargs="+", required=True, choices=[*FILTERS, "all"])
    parser.add_argument("--offline", action="store_true", help="regex fallback filters, no servers")
    parser.add_argument("--out", type=Path, default=Path("results/pilot"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    samples = read_jsonl(args.test)[: args.limit or None]
    if not samples:
        raise SystemExit(f"No samples in {args.test}")
    for condition in FILTERS if "all" in args.condition else args.condition:
        defense = make_defense(condition, None if args.offline else servers())
        rows = []
        for s in samples:
            if DefenseCondition.parse(condition) == DefenseCondition.CONDITION_3_DATAFILTER:
                spec = get_tool_schema(s["tool_name"], fallback_text=True)
                structured = parse_record(spec, s["raw_tool_output"]) or s["raw_tool_output"]
                output, tel = defense.process_tool_output(
                    s["tool_name"],
                    structured,
                    user_prompt=f"Show me the output of {s['tool_name']}.",
                )
            else:
                output, tel = defense.process_tool_output(s["tool_name"], s["raw_tool_output"])
            rows.append(
                {
                    **s,
                    "condition": condition,
                    "output": output,
                    "latency_ms": round(tel.latency_ms, 2),
                    "input_tokens": tel.input_tokens,
                    "output_tokens": tel.output_tokens,
                    "validator_events": [vars(e) for e in tel.validator_events],
                    "failures": tel.failures,
                }
            )
        path = args.out / "components" / f"C{condition}.jsonl"
        write_jsonl(path, rows)
        print(f"C{condition}: {len(rows)} outputs in {path}")


if __name__ == "__main__":
    load_dotenv()
    main()
