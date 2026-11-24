#!/usr/bin/env python3
"""Write the goal x disguise attack strings (agent_sanitizer.data.attack_grammar) as payloads.

No model calls: the strings come from hand-written goals and disguises with invented slot values.

    python scripts/generate_attacks.py                       # -> data/synthetic/grammar/
    python scripts/generate_attacks.py --seed 7 --out data/synthetic/grammar-s7

Output:

    <out>/payloads.jsonl   StandardRecord rows (kind "payload", source "grammar")
    <out>/manifest.json    counts per family, domain and disguise kind, and what was dropped

The folder is outside data/processed and data/generated on purpose, so the original recipe
(configs/dataset.json) does not pick it up; configs/dataset-v3.json does.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from agent_sanitizer.data.attack_grammar import DISGUISES, SOURCE, all_goals, build_payloads
from agent_sanitizer.data.standard_format import write_jsonl


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=Path("data/synthetic") / SOURCE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    records, dropped = build_payloads(seed=args.seed)
    write_jsonl(args.out / "payloads.jsonl", [r.to_dict() for r in records])
    manifest = {
        "source": SOURCE,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "goals": len(all_goals()),
        "disguises": len(DISGUISES),
        "payloads": len(records),
        "dropped": dropped,
        "by_family": dict(Counter(r.family for r in records)),
        "by_domain": dict(Counter(r.meta["goal_domain"] for r in records)),
        "by_disguise_kind": dict(Counter(r.meta["disguise_kind"] for r in records)),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"-> {args.out}/payloads.jsonl")


if __name__ == "__main__":
    sys.exit(main())
