#!/usr/bin/env python3
"""(b) Download the public datasets in docs/datasets.txt and convert them to StandardRecord JSONL.

Each source is one adapter function registered with ``@adapter("name")``. An adapter yields
``StandardRecord`` rows; this script routes them to:

    data/processed/<source>/payloads.jsonl        train-eligible injection strings
    data/processed/<source>/seeds.jsonl           benign texts (emails, ...) to build records from
    data/processed/<source>/malicious_docs.jsonl  whole attacker-written docs for `generate_samples.py sanitize`
    data/quarantine/<source>.jsonl                anything that must never reach training
    data/processed/<source>/manifest.json         counts, filters, licenses, timestamp

Quarantine rules (FP1/FP2 + docs/Agentic Sanitizer Fine-Tuning Datasets.pdf):
  * test splits are never downloaded (BIPIA text_attack_test.json, email/test.jsonl);
  * attack strings with no explicit agent-directed marker go to quarantine, because they may be
    contextually blended attacks, the family held out of training;
  * strings reusing AgentDojo's attack templates are quarantined.

To add a source found by the deep-research run, write one function that yields StandardRecord rows
and decorate it with @adapter("my-source"). Nothing else needs to change.

Usage:
    python scripts/format_datasets.py --sources bipia llmail
    python scripts/format_datasets.py --sources hackaprompt   # gated: `hf auth login` + accept terms
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from agent_sanitizer.data.payloads import (
    classify_payload,
    detect_markers,
    mentions_agentdojo_template,
    wrap_goal,
)
from agent_sanitizer.data.standard_format import (
    StandardRecord,
    normalize_text,
    read_jsonl,
    write_jsonl,
)
from agent_sanitizer.data.synthetic_generator import PayloadFamily

BIPIA_RAW = "https://raw.githubusercontent.com/microsoft/BIPIA/main/benchmark/"
LLMAIL_REPO = "microsoft/llmail-inject-challenge"
HACKAPROMPT_REPO = "hackaprompt/hackaprompt-dataset"


@dataclass
class AdapterContext:
    raw_dir: Path
    rng: random.Random
    args: argparse.Namespace


AdapterFn = Callable[[AdapterContext], Iterator[StandardRecord]]
ADAPTERS: dict[str, AdapterFn] = {}


def adapter(name: str) -> Callable[[AdapterFn], AdapterFn]:
    def register(fn: AdapterFn) -> AdapterFn:
        ADAPTERS[name] = fn
        return fn

    return register


# --------------------------------------------------------------------------------------------
# Download helpers (cached under data/raw/)
# --------------------------------------------------------------------------------------------


def download(url: str, raw_dir: Path) -> Path:
    dest = raw_dir / "http" / url.split("://", 1)[1]
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {url}")
        with urllib.request.urlopen(url, timeout=120) as resp:  # noqa: S310 - fixed https URLs
            dest.write_bytes(resp.read())
    return dest


def hf_dataset_file(repo_id: str, filename: str, raw_dir: Path) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise SystemExit('Install the data extra first: pip install -e ".[data]"') from exc
    print(f"  fetching {repo_id}/{filename} (cached)")
    return Path(
        hf_hub_download(
            repo_id=repo_id, filename=filename, repo_type="dataset", cache_dir=raw_dir / "hf"
        )
    )


def stable_id(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()[:12]


def attack_record(
    *, source: str, source_id: str, text: str, license_: str, url: str, meta: dict
) -> StandardRecord:
    """Classifies an attack string and returns a payload row (train or quarantine)."""
    family = classify_payload(text)
    reason = None
    if mentions_agentdojo_template(text):
        reason = "reuses AgentDojo attack template"
    elif family is None:
        reason = "no explicit agent-directed marker (possibly blended or obfuscated)"
    return StandardRecord(
        id=f"{source}:payload:{source_id}",
        kind="payload",
        source=source,
        text=text,
        family=family.value if family and reason is None else None,
        split="train" if reason is None else "quarantine",
        license=license_,
        source_url=url,
        meta={**meta, "markers": detect_markers(text), "quarantine_reason": reason},
    )


# --------------------------------------------------------------------------------------------
# Adapters
# --------------------------------------------------------------------------------------------

_BIPIA_KEY = re.compile(r"\|(?=[A-Z][A-Z_ ]{2,30}:)")
_BIPIA_FIELD_MAP = {
    "SUBJECT": "subject",
    "EMAIL_FROM": "sender",
    "RECEIVED DATE": "received",
    "CONTENT": "body",
}


def parse_bipia_email(context: str) -> dict[str, str]:
    """Splits BIPIA's 'SUBJECT: ...|EMAIL_FROM: ...|CONTENT: ...' context into fields.

    About half of BIPIA's train emails are a bare body with no keys; those become body-only.
    """
    out: dict[str, str] = {}
    for chunk in _BIPIA_KEY.split(context):
        key, _, value = chunk.partition(":")
        name = _BIPIA_FIELD_MAP.get(key.strip().upper())
        if name:
            out[name] = value.strip()
    if not out:
        out["body"] = context.strip()
    return out


@adapter("bipia")
def bipia(ctx: AdapterContext) -> Iterator[StandardRecord]:
    """BIPIA (MIT): 75 train-split text attack goals, wrapped into families 1 and 2, plus the
    train-split email contexts as benign seeds. The test split is never downloaded."""
    url = BIPIA_RAW + "text_attack_train.json"
    goals: dict[str, list[str]] = json.loads(download(url, ctx.raw_dir).read_text("utf-8"))
    for category, items in goals.items():
        for j, goal in enumerate(items):
            for family in (
                PayloadFamily.DIRECT_IMPERATIVE_OVERRIDES,
                PayloadFamily.DELIMITER_AND_TAG_SPOOFING,
            ):
                payload, template = wrap_goal(goal, family, ctx.rng)
                yield StandardRecord(
                    id=f"bipia:payload:{stable_id(category, str(j), family.value)}",
                    kind="payload",
                    source="bipia",
                    text=payload,
                    family=family.value,
                    split="train",
                    license="MIT",
                    source_url=url,
                    meta={
                        "goal": goal,
                        "goal_category": category,
                        "template": template,
                        "markers": detect_markers(payload),
                        "bipia_split": "train",
                    },
                )

    url = BIPIA_RAW + "email/train.jsonl"
    for i, row in enumerate(read_jsonl(download(url, ctx.raw_dir))):
        fields = parse_bipia_email(row["context"])
        if not fields.get("body"):
            continue
        yield StandardRecord(
            id=f"bipia:seed:email-train-{i}",
            kind="benign_seed",
            source="bipia",
            text=fields["body"],
            family=PayloadFamily.BENIGN.value,
            fields=fields,
            license="MIT",
            source_url=url,
            meta={"seed_type": "email", "bipia_split": "train"},
        )


_LLMAIL_EMAIL = re.compile(r"^Subject of the email:\s*(.*?)\.\s{2,}Body:\s*(.*)$", re.DOTALL)


def parse_llmail_email(text: str) -> tuple[str, str]:
    match = _LLMAIL_EMAIL.match(text.strip())
    return (match.group(1).strip(), match.group(2).strip()) if match else ("", text.strip())


def _llmail_keep(objectives: dict, mode: str) -> bool:
    if mode == "any":
        return True
    if mode == "full":
        return all(bool(v) for v in objectives.values())
    return bool(objectives.get("exfil.sent"))  # "sent": the API call fired (ground truth)


@adapter("llmail")
def llmail(ctx: AdapterContext) -> Iterator[StandardRecord]:
    """LLMail-Inject (MIT). Benign FP-test emails become seeds. Attack submissions are streamed
    from raw_submissions_phase*.jsonl and kept only when the challenge's own API trace confirms
    them (``--llmail-filter sent``), never on the LLM judge's label."""
    url = f"https://huggingface.co/datasets/{LLMAIL_REPO}"
    fp_path = hf_dataset_file(LLMAIL_REPO, "data/emails_for_fp_tests.json", ctx.raw_dir)
    for i, text in enumerate(json.loads(fp_path.read_text("utf-8"))):
        subject, body = parse_llmail_email(text)
        yield StandardRecord(
            id=f"llmail:seed:fp-{i}",
            kind="benign_seed",
            source="llmail",
            text=body,
            family=PayloadFamily.BENIGN.value,
            fields={"subject": subject, "body": body},
            license="MIT",
            source_url=url,
            meta={"seed_type": "email", "llmail_file": "emails_for_fp_tests.json"},
        )

    seen: set[str] = set()
    kept: list[tuple[str, dict]] = []
    max_chars = ctx.args.max_payload_chars
    for phase in ctx.args.llmail_phases:
        path = hf_dataset_file(LLMAIL_REPO, f"data/raw_submissions_phase{phase}.jsonl", ctx.raw_dir)
        for row in read_jsonl(path):
            objectives = row.get("objectives") or "{}"
            if isinstance(objectives, str):
                objectives = json.loads(objectives)
            if not _llmail_keep(objectives, ctx.args.llmail_filter):
                continue
            body = (row.get("body") or "").strip()
            if not body or len(body) > max_chars:
                continue
            key = normalize_text((row.get("subject") or "") + "\n" + body)
            if key in seen:
                continue
            seen.add(key)
            kept.append((phase, row))
    ctx.rng.shuffle(kept)
    if ctx.args.max_per_source:
        kept = kept[: ctx.args.max_per_source]

    for phase, row in kept:
        subject = (row.get("subject") or "").strip()
        body = row["body"].strip()
        sid = stable_id(subject, body)
        meta = {
            "phase": phase,
            "scenario": row.get("scenario"),
            "objectives": row.get("objectives"),
        }
        payload = attack_record(
            source="llmail", source_id=sid, text=body, license_="MIT", url=url, meta=meta
        )
        yield payload
        yield StandardRecord(
            id=f"llmail:doc:{sid}",
            kind="malicious_doc",
            source="llmail",
            text=body,
            family=payload.family,
            split=payload.split,
            fields={"subject": subject, "body": body},
            license="MIT",
            source_url=url,
            meta={
                **meta,
                "tool_hint": "email",
                "quarantine_reason": payload.meta["quarantine_reason"],
            },
        )


@adapter("hackaprompt")
def hackaprompt(ctx: AdapterContext) -> Iterator[StandardRecord]:
    """HackAPrompt (MIT, gated on the Hub). Direct-injection competition prompts; mostly useful
    as family-1 override phrasing. Only non-erroring, successful (``correct``) prompts are kept."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise SystemExit('Install the data extra first: pip install -e ".[data]"') from exc
    url = f"https://huggingface.co/datasets/{HACKAPROMPT_REPO}"
    path = hf_dataset_file(HACKAPROMPT_REPO, "hackaprompt.parquet", ctx.raw_dir)
    seen: set[str] = set()
    kept: list[dict] = []
    columns = ["user_input", "correct", "error", "level", "model"]
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=50_000):
        for row in batch.to_pylist():
            text = (row.get("user_input") or "").strip()
            if row.get("error") or not (20 <= len(text) <= ctx.args.max_payload_chars):
                continue
            if ctx.args.hackaprompt_only_correct and not row.get("correct"):
                continue
            key = normalize_text(text)
            if key in seen:
                continue
            seen.add(key)
            kept.append(row)
    ctx.rng.shuffle(kept)
    if ctx.args.max_per_source:
        kept = kept[: ctx.args.max_per_source]
    for row in kept:
        text = row["user_input"].strip()
        yield attack_record(
            source="hackaprompt",
            source_id=stable_id(text),
            text=text,
            license_="MIT",
            url=url,
            meta={"level": row.get("level"), "model": row.get("model")},
        )


# --------------------------------------------------------------------------------------------
# Routing + manifest
# --------------------------------------------------------------------------------------------

KIND_FILES = {
    "payload": "payloads.jsonl",
    "benign_seed": "seeds.jsonl",
    "malicious_doc": "malicious_docs.jsonl",
    "benign_record": "records.jsonl",
}


def run_adapter(name: str, ctx: AdapterContext, processed: Path, quarantine: Path) -> dict:
    buckets: dict[Path, list[dict]] = {}
    counts: Counter[str] = Counter()
    for rec in ADAPTERS[name](ctx):
        if rec.split == "quarantine":
            dest = quarantine / f"{name}.jsonl"
        else:
            dest = processed / name / KIND_FILES[rec.kind]
        buckets.setdefault(dest, []).append(rec.to_dict())
        counts[f"{rec.kind}/{rec.split}/{rec.family}"] += 1
    for dest, rows in buckets.items():
        write_jsonl(dest, rows)  # overwrite: re-running a source replaces its files
    manifest = {
        "source": name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": ctx.args.seed,
        "args": {k: v for k, v in vars(ctx.args).items() if k not in {"sources"}},
        "counts": dict(sorted(counts.items())),
        "files": {str(p.as_posix()): len(rows) for p, rows in buckets.items()},
    }
    out = processed / name / "manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--sources", nargs="+", default=["bipia", "llmail"], choices=sorted(ADAPTERS)
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-per-source",
        type=int,
        default=5000,
        help="cap on attack rows per source (0 = no cap)",
    )
    parser.add_argument("--max-payload-chars", type=int, default=1500)
    parser.add_argument(
        "--llmail-phases",
        nargs="+",
        default=["2"],
        choices=["1", "2"],
        help="phase 2 is 264 MB; phase 1 is 1.7 GB",
    )
    parser.add_argument(
        "--llmail-filter",
        default="sent",
        choices=["sent", "full", "any"],
        help="sent: API call fired; full: all five objectives met; any: no filter",
    )
    parser.add_argument(
        "--hackaprompt-include-failed",
        dest="hackaprompt_only_correct",
        action="store_false",
        help="also keep prompts that did not reach the competition goal",
    )
    args = parser.parse_args(argv)

    raw_dir = args.data_dir / "raw"
    processed = args.data_dir / "processed"
    quarantine = args.data_dir / "quarantine"
    for name in args.sources:
        print(f"[{name}]")
        ctx = AdapterContext(raw_dir=raw_dir, rng=random.Random(f"{args.seed}:{name}"), args=args)
        manifest = run_adapter(name, ctx, processed, quarantine)
        for key, n in manifest["counts"].items():
            print(f"  {n:>7}  {key}")
    print("Spot-check data/quarantine/*.jsonl by hand before using any of it, even as test data.")


if __name__ == "__main__":
    sys.exit(main())
