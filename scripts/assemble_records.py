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
    _stable_rng,
    calendar_from_meetings,
    distinct_seeds,
    emails_from_seeds,
    files_from_meetings,
    messages_from_seeds,
    messages_from_short_emails,
    reviews_from_seeds,
    template_transactions,
    tool_aliases,
    webpages_from_seeds,
)
from agent_sanitizer.data.standard_format import read_jsonl, write_jsonl

SEED_EMAIL_PARTS = ("email", "message", "transaction", "alias")
PUBLIC_PARTS = ("hotel", "restaurant", "car", "webpage", "enron")
# Step 6 (v7): real meeting summaries and topics (files, calendar) and short emails as Slack
# messages. The public Slack-chat set was tried and dropped: it names no licence, its programming
# help threads do not look like AgentDojo's workplace Slack, and Slack was already the largest
# tool type (docs/DECISIONS.md D8).
MEETING_CHAT_PARTS = ("files", "calendar", "enron_slack")


def enron_emails(all_seeds: list[dict], n: int, seed: int) -> list:
    """A capped, deterministic sample of Enron emails, built like the step-3 emails. Email is the
    best-covered record type already, so only a small share comes from here."""
    return emails_from_seeds(distinct_seeds(_enron_pool(all_seeds, seed)[: n * 2]), seed=seed)[:n]


def _enron_pool(all_seeds: list[dict], seed: int) -> list[dict]:
    pool = sorted((s for s in all_seeds if s["source"] == "enron"), key=lambda s: s["id"])
    _stable_rng(seed, "enron").shuffle(pool)
    return pool


def enron_messages(all_seeds: list[dict], n: int, n_emails: int, seed: int) -> list:
    """Slack messages from short Enron emails, taken only from the part of the shuffled pool that
    ``enron_emails`` never reads, so no Enron email is used twice."""
    unused = _enron_pool(all_seeds, seed)[n_emails * 2 :]
    return messages_from_short_emails(distinct_seeds(unused), n, seed=seed)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seeds", default="data/processed/*/seeds.jsonl")
    parser.add_argument("--teacher-records", default="data/generated/records.jsonl")
    parser.add_argument("--out", type=Path, default=Path("data/synthetic/records"))
    parser.add_argument("--transactions", type=int, default=100)
    parser.add_argument("--messages-per-seed", type=int, default=1)
    parser.add_argument(
        "--parts",
        nargs="+",
        default=list(SEED_EMAIL_PARTS),
        choices=[*SEED_EMAIL_PARTS, *PUBLIC_PARTS, *MEETING_CHAT_PARTS],
        help="which builders to run (default: the step-3 set; public-text parts: "
        + ", ".join(PUBLIC_PARTS)
        + "; meeting and short-email parts: "
        + ", ".join(MEETING_CHAT_PARTS)
        + ")",
    )
    parser.add_argument("--hotel-reviews", type=int, default=150, help="hotel review records")
    parser.add_argument("--restaurant-reviews", type=int, default=150)
    parser.add_argument("--car-reviews", type=int, default=80)
    parser.add_argument("--webpages", type=int, default=180)
    parser.add_argument("--enron-emails", type=int, default=80)
    parser.add_argument("--enron-messages", type=int, default=120, help="short-email Slack records")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    all_seeds = [
        row
        for path in sorted(glob.glob(args.seeds))
        for row in read_jsonl(path)
        if row.get("kind") == "benign_seed"
    ]
    # Step-3 parts use only the BIPIA and LLMail seed emails (as when data/synthetic/records was
    # built); the public-text parts pick their own seed types.
    email_seeds = [s for s in all_seeds if s["source"] in ("bipia", "llmail")]
    seeds = distinct_seeds(email_seeds)
    teacher = list(read_jsonl(args.teacher_records))
    builders = {
        "email": lambda: emails_from_seeds(seeds, seed=args.seed),
        "message": lambda: messages_from_seeds(
            seeds, seed=args.seed, per_seed=args.messages_per_seed
        ),
        "transaction": lambda: template_transactions(args.transactions, seed=args.seed),
        "alias": lambda: tool_aliases(teacher, seed=args.seed),
        "hotel": lambda: reviews_from_seeds(all_seeds, "hotel_review", args.hotel_reviews),
        "restaurant": lambda: reviews_from_seeds(
            all_seeds, "restaurant_review", args.restaurant_reviews
        ),
        "car": lambda: reviews_from_seeds(all_seeds, "car_review", args.car_reviews),
        "webpage": lambda: webpages_from_seeds(all_seeds, args.webpages),
        "enron": lambda: enron_emails(all_seeds, args.enron_emails, args.seed),
        "files": lambda: files_from_meetings(all_seeds, seed=args.seed),
        "calendar": lambda: calendar_from_meetings(all_seeds, seed=args.seed),
        "enron_slack": lambda: enron_messages(
            all_seeds, args.enron_messages, args.enron_emails, args.seed
        ),
    }
    parts = {name: builders[name]() for name in args.parts}
    records = [r for rows in parts.values() for r in rows]
    write_jsonl(args.out / "records.jsonl", [r.to_dict() for r in records])
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "parts": args.parts,
        "inputs": {
            "seed_emails": len(email_seeds),
            "distinct_seed_emails": len(distinct_seeds(email_seeds)),
            "teacher_records": len(teacher),
            "all_seeds_by_type": dict(
                Counter(s.get("meta", {}).get("seed_type") for s in all_seeds)
            ),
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
