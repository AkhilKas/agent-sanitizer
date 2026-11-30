#!/usr/bin/env python3
"""Write the goal x disguise attack strings (agent_sanitizer.data.attack_grammar) as payloads.

No model calls: the strings come from hand-written goals and disguises with invented slot values.

    python scripts/generate_attacks.py                       # -> data/synthetic/grammar/
    python scripts/generate_attacks.py --seed 7 --out data/synthetic/grammar-s7
    python scripts/generate_attacks.py --version 2           # -> data/synthetic/grammar-v2/

Version 2 (dataset v7) composes framings from parts, varies the writing style, has about twice
the goals, and writes test goals only with held-out framing parts.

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

from agent_sanitizer.data.attack_grammar import (
    DISGUISES,
    SOURCE,
    all_goals,
    all_goals_v2,
    build_payloads,
    build_payloads_v2,
)
from agent_sanitizer.data.standard_format import write_jsonl


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--version", type=int, default=1, choices=(1, 2))
    args = parser.parse_args(argv)
    args.out = args.out or Path("data/synthetic") / (
        SOURCE if args.version == 1 else f"{SOURCE}-v2"
    )

    if args.version == 2:
        records, dropped = build_payloads_v2(seed=args.seed)
        manifest = {
            "source": f"{SOURCE}-v2",
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seed": args.seed,
            "goals": len(all_goals_v2()),
            "payloads": len(records),
            "dropped": dropped,
            "by_split": dict(Counter(r.split for r in records)),
            "by_family": dict(Counter(r.family for r in records)),
            "family_by": dict(Counter(r.meta["family_by"] for r in records)),
            "by_domain": dict(Counter(r.meta["goal_domain"] for r in records)),
            "by_style": dict(Counter(r.meta["style"] for r in records)),
            "by_framing_kind": dict(Counter(r.meta["framing_kind"] for r in records)),
        }
        write_jsonl(args.out / "payloads.jsonl", [r.to_dict() for r in records])
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(json.dumps(manifest, indent=2))
        print(f"-> {args.out}/payloads.jsonl")
        return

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
