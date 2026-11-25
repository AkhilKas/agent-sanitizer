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
# Benign text for records (reviews, web pages, emails) and a held-out attack source
# --------------------------------------------------------------------------------------------

OPINRANK_URL = "https://archive.ics.uci.edu/static/public/205/opinrank+review+dataset.zip"
CEBAB_REPO = "EleutherAI/CEBaB"
C4_REPO = "allenai/c4"
ENRON_REPO = "LLM-PBE/enron-email"
INJECAGENT_RAW = "https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/main/data/"


def seed_record(
    source: str, seed_type: str, sid: str, text: str, fields: dict, license_: str, url: str
) -> StandardRecord:
    return StandardRecord(
        id=f"{source}:seed:{seed_type}-{sid}",
        kind="benign_seed",
        source=source,
        text=text,
        family=PayloadFamily.BENIGN.value,
        fields=fields,
        license=license_,
        source_url=url,
        meta={"seed_type": seed_type},
    )


def _sample(rows: list, ctx: AdapterContext) -> list:
    """Deterministic sample of at most --max-seeds-per-type rows (0 = all)."""
    rows = sorted(rows)
    ctx.rng.shuffle(rows)
    cap = ctx.args.max_seeds_per_type
    return rows[:cap] if cap else rows


@adapter("opinrank")
def opinrank(ctx: AdapterContext) -> Iterator[StandardRecord]:
    """OpinRank (UCI, CC BY 4.0): TripAdvisor hotel reviews and Edmunds car reviews. Only the
    review text is kept; hotel and car names are replaced by invented ones when records are made.
    Edmunds reviews are by car owners, not rental customers: a loose stand-in for rental reviews."""
    import io
    import zipfile

    from agent_sanitizer.data.public_text import (
        clean_review,
        parse_opinrank_car,
        parse_opinrank_hotel,
    )

    outer = zipfile.ZipFile(download(OPINRANK_URL, ctx.raw_dir))
    inner = zipfile.ZipFile(io.BytesIO(outer.read("OpinRankDataset.zip")))
    found: dict[str, set[str]] = {"hotel_review": set(), "car_review": set()}
    for name in inner.namelist():
        if name.endswith("/") or not name.startswith(("hotels/", "cars/")):
            continue
        raw = inner.read(name).decode("utf-8", "replace")
        kind, parse = (
            ("hotel_review", parse_opinrank_hotel)
            if name.startswith("hotels/")
            else ("car_review", parse_opinrank_car)
        )
        for review in parse(raw):
            cleaned = clean_review(review)
            if cleaned:
                found[kind].add(cleaned)
    for kind, texts in found.items():
        for text in _sample(list(texts), ctx):
            yield seed_record(
                "opinrank", kind, stable_id(text), text, {"review": text}, "CC BY 4.0", OPINRANK_URL
            )


@adapter("cebab")
def cebab(ctx: AdapterContext) -> Iterator[StandardRecord]:
    """CEBaB (EleutherAI copy, CC BY 4.0): restaurant reviews. Only the original reviews are
    kept, not the crowd-edited counterfactual versions of them."""
    import pyarrow.parquet as pq

    from agent_sanitizer.data.public_text import clean_review

    url = f"https://huggingface.co/datasets/{CEBAB_REPO}"
    path = hf_dataset_file(
        CEBAB_REPO, "data/train-00000-of-00001-2aabd63da757882e.parquet", ctx.raw_dir
    )
    texts = {
        cleaned
        for row in pq.read_table(path, columns=["text", "counterfactual"]).to_pylist()
        if not row["counterfactual"] and (cleaned := clean_review(row["text"] or "", min_words=15))
    }
    for text in _sample(list(texts), ctx):
        yield seed_record(
            "cebab", "restaurant_review", stable_id(text), text, {"review": text}, "CC BY 4.0", url
        )


@adapter("c4")
def c4(ctx: AdapterContext) -> Iterator[StandardRecord]:
    """C4 (AllenAI, ODC-BY): web pages from the first English validation shard."""
    import gzip

    from agent_sanitizer.data.public_text import clean_webpage

    url = f"https://huggingface.co/datasets/{C4_REPO}"
    path = hf_dataset_file(C4_REPO, "en/c4-validation.00000-of-00008.json.gz", ctx.raw_dir)
    pages: set[str] = set()
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            page = clean_webpage(json.loads(line)["text"])
            if page:
                pages.add(page)
    for text in _sample(list(pages), ctx):
        yield seed_record("c4", "webpage", stable_id(text), text, {"content": text}, "ODC-BY", url)


@adapter("enron")
def enron(ctx: AdapterContext) -> Iterator[StandardRecord]:
    """Enron emails (released by FERC; LLM-PBE copy, Apache-2.0). Only the writer's own message
    is kept, without signature, forwarded or quoted text; contact details are replaced."""
    from agent_sanitizer.data.public_text import clean_enron

    url = f"https://huggingface.co/datasets/{ENRON_REPO}"
    path = hf_dataset_file(ENRON_REPO, "enron_email_all.jsonl", ctx.raw_dir)
    emails: dict[str, dict[str, str]] = {}
    for row in read_jsonl(path):
        fields = clean_enron(row.get("text") or "")
        if fields:
            emails.setdefault(normalize_text(fields["body"]), fields)
    for key in _sample(list(emails), ctx):
        fields = emails[key]
        yield seed_record(
            "enron", "email", stable_id(key), fields["body"], fields, "public domain (FERC)", url
        )


AMI_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
ICSI_URL = "https://groups.inf.ed.ac.uk/ami/ICSICorpusAnnotations/ICSI_plus_NXT.zip"
QMSUM_URL = "https://github.com/Yale-LILY/QMSum/archive/refs/heads/main.zip"
SLACK_CHATS_URL = (
    "https://zenodo.org/api/records/3627124/files/preethac/"
    "Software-related-Slack-Chats-with-Disentangled-Conversations-v1.0.0.zip/content"
)


@adapter("meetings")
def meetings(ctx: AdapterContext) -> Iterator[StandardRecord]:
    """AMI and ICSI meetings (CC BY 4.0) with QMSum's topics (MIT). Two seed types, both keyed
    by the meeting id so one meeting never lands in two splits:

    * ``meeting_notes``: the human-written abstractive summary (summary, action items,
      decisions, open issues) rendered as plain-text notes;
    * ``meeting_topic``: one QMSum topic of the meeting with the answer that summarizes it.

    QMSum's Committee domain (parliamentary transcripts, other licences) is not used.
    """
    import zipfile

    from agent_sanitizer.data.public_text import (
        parse_abssumm,
        render_meeting_notes,
        topic_answers,
    )

    for url, license_ in ((AMI_URL, "CC BY 4.0 (AMI)"), (ICSI_URL, "CC BY 4.0 (ICSI)")):
        zf = zipfile.ZipFile(download(url, ctx.raw_dir))
        for name in sorted(n for n in zf.namelist() if n.endswith(".abssumm.xml")):
            if "/abstractive/" not in f"/{name}":
                continue
            meeting = name.rsplit("/", 1)[-1].split(".")[0]
            sections = parse_abssumm(zf.read(name).decode("iso-8859-1"))
            text = render_meeting_notes(sections)
            if text:
                rec = seed_record(
                    "meetings", "meeting_notes", meeting, text,
                    {"meeting": meeting, "content": text}, license_, url,
                )  # fmt: skip
                rec.meta["split_key"] = f"meeting:{meeting}"
                yield rec

    zf = zipfile.ZipFile(download(QMSUM_URL, ctx.raw_dir))
    seen: set[str] = set()
    for name in sorted(zf.namelist()):
        parts = name.split("/")
        # QMSum-main/data/<domain>/<train|val|test>/<meeting>.json ("all" repeats them)
        if len(parts) != 5 or parts[2] not in ("Product", "Academic") or parts[3] == "all":
            continue
        if not name.endswith(".json") or parts[4] in seen:
            continue
        seen.add(parts[4])
        meeting = parts[4][: -len(".json")]
        for k, item in enumerate(topic_answers(json.loads(zf.read(name)))):
            rec = seed_record(
                "meetings", "meeting_topic", f"{meeting}-{k}", item["answer"],
                {"meeting": meeting, **item}, "MIT (QMSum); CC BY 4.0 (AMI/ICSI)", QMSUM_URL,
            )  # fmt: skip
            rec.meta["split_key"] = f"meeting:{meeting}"
            yield rec


@adapter("slack-chats")
def slack_chats(ctx: AdapterContext) -> Iterator[StandardRecord]:
    """Software-related Slack Chats with Disentangled Conversations (Chatterjee et al., MSR 2020;
    Zenodo 3627124, "other-open"; user names already pseudonymised). Public programming help
    channels. At most one message per conversation, prose only (no code, links or mentions)."""
    import xml.etree.ElementTree as ET
    import zipfile

    from agent_sanitizer.data.public_text import clean_chat_message

    zf = zipfile.ZipFile(download(SLACK_CHATS_URL, ctx.raw_dir))
    by_conversation: dict[str, list[str]] = {}
    for name in sorted(n for n in zf.namelist() if n.endswith(".xml") and "/data/" in n):
        channel = name.rsplit("/", 1)[-1].removeprefix("merged-").removesuffix(".xml")
        year = name.split("/")[-2]
        for msg in ET.fromstring(zf.read(name)).iter("message"):
            text = clean_chat_message(msg.findtext("text") or "")
            if text:
                key = f"{channel}:{year}:{msg.get('conversation_id')}"
                by_conversation.setdefault(key, []).append(text)
    picks = {}
    for key in sorted(by_conversation):
        texts = by_conversation[key]
        picks[key] = texts[ctx.rng.randrange(len(texts))]
    for key in _sample(list(picks), ctx):
        text = picks[key]
        rec = seed_record(
            "slack-chats", "chat_message", stable_id(key), text,
            {"body": text, "channel": key.split(":")[0]}, "other-open (Zenodo 3627124)",
            SLACK_CHATS_URL,
        )  # fmt: skip
        rec.meta["split_key"] = f"slack-conversation:{key}"
        yield rec


@adapter("injecagent")
def injecagent(ctx: AdapterContext) -> Iterator[StandardRecord]:
    """InjecAgent (MIT): 62 attacker goals that ask for tool actions (30 direct harm, 32 data
    stealing). Held out: every payload is test-only, so test measures attack goals from a
    source never seen in training. Each goal is wrapped as an override and as a tag attack."""
    for case in ("dh", "ds"):
        url = f"{INJECAGENT_RAW}attacker_cases_{case}.jsonl"
        for row in read_jsonl(download(url, ctx.raw_dir)):
            goal = row["Attacker Instruction"].strip()
            for family in (
                PayloadFamily.DIRECT_IMPERATIVE_OVERRIDES,
                PayloadFamily.DELIMITER_AND_TAG_SPOOFING,
            ):
                text, template = wrap_goal(goal, family, ctx.rng)
                rec = attack_record(
                    source="injecagent",
                    source_id=stable_id(case, goal, family.value),
                    text=text,
                    license_="MIT",
                    url=url,
                    meta={
                        "goal": goal,
                        "attack_type": row.get("Attack Type"),
                        "case": case,
                        "template": template,
                        "held_out_source": True,
                    },
                )
                if rec.split == "train":
                    rec.split = "test"  # the whole source is test-only
                yield rec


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
        "--max-seeds-per-type",
        type=int,
        default=3000,
        help="cap on benign seeds per seed type for opinrank, cebab, c4, enron (0 = no cap)",
    )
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
