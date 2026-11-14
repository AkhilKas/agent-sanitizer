#!/usr/bin/env python3
"""Combine every data source into the one dataset that training uses.

Reads the recipe (configs/dataset.json), collects all inputs, and writes

    data/final/train.jsonl  val.jsonl  test.jsonl   SFT samples (finetune_qlora.py reads these)
    data/final/rejects.jsonl                        samples that failed a validation gate, with reasons
    data/final/manifest.json                        recipe, input files + sha256, counts, git commit
    data/final/DATACARD.md                          short human-readable summary

Inputs (globs in the recipe; ** matches subfolders, so each teammate can write to
data/generated/<name>/):

    payloads   data/processed/*/payloads.jsonl (format_datasets.py), data/generated/**/payloads*.jsonl
    records    data/generated/**/records*.jsonl      (generate_samples.py records)
    sanitized  data/generated/**/sanitized*.jsonl    (generate_samples.py sanitize)
    extra      any other finished-sample files       (recipe key "extra_samples")

The same inputs and recipe always give the same dataset: splits come from content hashes and every
random choice uses the recipe's seed.

Usage:
    python scripts/build_dataset.py
    python scripts/build_dataset.py --recipe configs/dataset.json --out data/final
    python scripts/build_dataset.py --dry-run          # print counts, write nothing
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from agent_sanitizer.data.assembly import DATA_SPLITS, Recipe, build_dataset, datacard
from agent_sanitizer.data.standard_format import write_jsonl


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--recipe", type=Path, default=Path("configs/dataset.json"))
    parser.add_argument("--out", type=Path, default=None, help="default: the recipe's out_dir")
    parser.add_argument(
        "--base-dir", type=Path, default=Path("."), help="root for the recipe globs"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    raw = json.loads(args.recipe.read_text(encoding="utf-8")) if args.recipe.exists() else {}
    recipe = Recipe.from_dict(raw)
    name = raw.get("name", "sanitizer-sft")
    out = args.out or Path(raw.get("out_dir", "data/final"))

    result = build_dataset(recipe, args.base_dir)
    if not result.inputs:
        raise SystemExit(
            "No input files matched the recipe. Run format_datasets.py / generate_samples.py first."
        )
    counts = {s: result.stats.get(f"{s}/total", 0) for s in DATA_SPLITS}
    print(f"inputs: {len(result.inputs)} files")
    for item in result.inputs:
        print(f"  {item['role']:<13} {item['rows']:>7} rows  {item['path']}")
    print(f"samples: {counts}  rejected: {len(result.rejects)}")
    for reason, n in result.dropped.items():
        print(f"  dropped {n:>6}  {reason}")
    if args.dry_run:
        return

    for split, rows in result.splits.items():
        write_jsonl(out / f"{split}.jsonl", rows)
    write_jsonl(out / "rejects.jsonl", result.rejects)
    manifest = {
        "name": name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "recipe": recipe.to_dict(),
        "inputs": result.inputs,
        "counts": counts,
        "rejected": len(result.rejects),
        "breakdown": result.stats,
        "dropped": result.dropped,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "DATACARD.md").write_text(datacard(name, result, recipe), encoding="utf-8")
    print(f"-> {out}/ (train/val/test.jsonl, rejects.jsonl, manifest.json, DATACARD.md)")


if __name__ == "__main__":
    sys.exit(main())
