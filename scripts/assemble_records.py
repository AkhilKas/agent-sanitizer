#!/usr/bin/env python3
"""Build clean tool records without a teacher (agent_sanitizer.data.record_assembler).

Reads the benign seed emails written by format_datasets.py and the teacher's records, and writes

    <out>/records.jsonl   StandardRecord rows (kind "benign_record")
    <out>/manifest.json   counts per kind, tool, family and source

    python scripts/assemble_records.py                      # -> data/synthetic/records/
    python scripts/assemble_records.py --transactions 200 --messages-per-seed 2

The output folder is outside data/generated on purpose, so the original recipe
(configs/dataset.json) does not pick it up; configs/dataset-v4.json does.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from agent_sanitizer.data.record_assembler import (
    distinct_seeds,
    emails_from_seeds,
    messages_from_seeds,
    template_transactions,
    tool_aliases,
)
from agent_sanitizer.data.standard_format import read_jsonl, write_jsonl


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seeds", default="data/processed/*/seeds.jsonl")
    parser.add_argument("--teacher-records", default="data/generated/records.jsonl")
    parser.add_argument("--out", type=Path, default=Path("data/synthetic/records"))
    parser.add_argument("--transactions", type=int, default=100)
    parser.add_argument("--messages-per-seed", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    all_seeds = [
        row
        for path in sorted(glob.glob(args.seeds))
        for row in read_jsonl(path)
        if row.get("kind") == "benign_seed"
    ]
    seeds = distinct_seeds(all_seeds)
    teacher = list(read_jsonl(args.teacher_records))
    parts = {
        "email": emails_from_seeds(seeds, seed=args.seed),
        "message": messages_from_seeds(seeds, seed=args.seed, per_seed=args.messages_per_seed),
        "transaction": template_transactions(args.transactions, seed=args.seed),
        "alias": tool_aliases(teacher, seed=args.seed),
    }
    records = [r for rows in parts.values() for r in rows]
    write_jsonl(args.out / "records.jsonl", [r.to_dict() for r in records])
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "inputs": {
            "seed_emails": len(all_seeds),
            "distinct_seed_emails": len(seeds),
            "teacher_records": len(teacher),
        },
        "records": len(records),
        "by_kind": {k: len(v) for k, v in parts.items()},
        "by_tool": dict(sorted(Counter(r.meta["tool_name"] for r in records).items())),
        "by_family": dict(Counter(r.family for r in records)),
        "by_source": dict(Counter(r.source for r in records)),
        "without_key_facts": sum(1 for r in records if not r.meta["key_facts"]),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"-> {args.out}/records.jsonl")


if __name__ == "__main__":
    sys.exit(main())
