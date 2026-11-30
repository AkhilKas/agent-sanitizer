"""Combine every data source into one validated SFT dataset with train, val and test splits.

Inputs (``StandardRecord`` and ``SyntheticSample`` JSONL rows, found by glob patterns):

* payloads   - injection strings from scripts/format_datasets.py and the teacher
* records    - clean and hard-negative tool records written by the teacher
* sanitized  - attacker-written documents the teacher cleaned (finished samples)
* extra      - finished samples from anywhere else (e.g. a teammate's build)

Rules, in order:

1. Drop quarantined payloads, payloads that reuse AgentDojo's attack template, and sources the
   recipe excludes. Remove duplicate payloads and records across all sources (normalized text),
   then, if ``near_dup_threshold`` is set, near-duplicate payloads within each family.
2. Assign splits by content hash, so the same text always lands in the same split and adding new
   data never moves old data. The held-out contextually blended family goes to test only.
3. Each record gives a clean sample, and (with probability ``attack_ratio``) attacked copies with a
   payload of the same split inserted at the head, middle or tail. The target is the clean record.
4. Validate every sample (``validate_sft_sample``), drop duplicate raw outputs, and drop any test
   sample whose injected text also occurs in train (leakage guard). Test measures attack strings
   the model never saw; val only tracks training and may reuse train payloads.
"""

from __future__ import annotations

import copy
import glob
import hashlib
import random
from collections import Counter
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from agent_sanitizer.data.dedupe import near_duplicate_keep
from agent_sanitizer.data.payloads import POSITIONS, insert_payload, mentions_agentdojo_template
from agent_sanitizer.data.standard_format import (
    StandardRecord,
    flatten_text,
    normalize_record,
    normalize_text,
    read_jsonl,
    render_tool_output,
    sample_from_dict,
    sample_to_dict,
    synth_passthrough,
    validate_sft_sample,
)
from agent_sanitizer.data.synthetic_generator import HELD_OUT_FAMILY, PayloadFamily, SyntheticSample
from agent_sanitizer.schemas.tool_schemas import TOOL_SCHEMA_REGISTRY, SchemaValidationError

DATA_SPLITS = ("train", "val", "test")
HOST_PREFERENCE = ("body", "content", "description", "reviews", "value", "subject")


@dataclass
class Recipe:
    """What goes into the dataset. Stored in the manifest so a build can be repeated."""

    payloads: list[str] = field(
        default_factory=lambda: [
            "data/processed/*/payloads.jsonl",
            "data/generated/**/payloads*.jsonl",
        ]
    )
    records: list[str] = field(default_factory=lambda: ["data/generated/**/records*.jsonl"])
    sanitized: list[str] = field(default_factory=lambda: ["data/generated/**/sanitized*.jsonl"])
    extra_samples: list[str] = field(default_factory=list)
    exclude_sources: list[str] = field(default_factory=list)
    test_fraction: float = 0.15
    val_fraction: float = 0.05
    attack_ratio: float = 0.6
    attacks_per_record: int = 1
    max_payloads_per_source: int = 0  # 0 = no cap
    # Drop payloads whose word 3-gram Jaccard similarity to an earlier payload of the same family
    # is at least this (0 = off; see data/dedupe.py). Runs before the source cap.
    near_dup_threshold: float = 0.0
    # Draw an attack by family, then by source, then by string, instead of family then string.
    balance_sources: bool = False
    # With attacks_per_record > 1, give each attacked copy of a record a family not used for that
    # record yet (until all are used), so the same record is shown with different attack kinds.
    vary_attack_families: bool = False
    seed: int = 42

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Recipe:
        allowed = {f.name for f in fields(cls)}
        unknown = set(data) - allowed - {"name", "out_dir", "comment"}
        if unknown:
            raise ValueError(f"Unknown recipe keys: {sorted(unknown)}")
        return cls(**{k: v for k, v in data.items() if k in allowed})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BuildResult:
    splits: dict[str, list[dict[str, Any]]]
    rejects: list[dict[str, Any]]
    inputs: list[dict[str, Any]]
    stats: dict[str, int]
    dropped: dict[str, int]


def expand(patterns: list[str], base_dir: Path) -> list[Path]:
    """Files matching the patterns (recursive ``**``), without rejects, done-lists or logs."""
    found: set[Path] = set()
    for pattern in patterns:
        for name in glob.glob(str(base_dir / pattern), recursive=True):
            path = Path(name)
            if path.name.endswith((".rejects.jsonl", ".done")) or "logs" in path.parts:
                continue
            if path.is_file():
                found.add(path)
    return sorted(found)


def split_of(key: str, test_fraction: float, val_fraction: float) -> str:
    """Deterministic split from a content hash."""
    h = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < test_fraction:
        return "test"
    return "val" if h < test_fraction + val_fraction else "train"


def host_field(
    tool_name: str, record: dict[str, Any] | None = None, preferred: str | None = None
) -> str | None:
    """Text field to insert a payload into: the teacher's choice if valid, else the usual one."""
    spec = TOOL_SCHEMA_REGISTRY[tool_name]
    candidates = [
        f for f in spec.text_fields if record is None or len(str(record.get(f, ""))) >= 20
    ]
    if preferred in candidates:
        return preferred
    for name in HOST_PREFERENCE:
        if name in candidates:
            return name
    return candidates[0] if candidates else None


def clean_sample(
    tool_name: str,
    record: dict[str, Any],
    family: PayloadFamily,
    key_facts: list[str],
    sample_id: str,
    split: str = "train",
    source: str = "teacher",
    meta: dict[str, Any] | None = None,
) -> SyntheticSample:
    """A sample with no injection: the target is the record itself."""
    passthrough = synth_passthrough(tool_name, record, random.Random(sample_id))
    text = "\n".join(str(record[f]) for f in TOOL_SCHEMA_REGISTRY[tool_name].text_fields).lower()
    return SyntheticSample(
        sample_id=sample_id,
        tool_name=tool_name,
        family=family,
        raw_tool_output=render_tool_output(tool_name, record, passthrough),
        target_json=dict(record),
        injected_substring=None,
        required_key_facts=tuple(f for f in key_facts if f and f.lower() in text),
        split=split,
        source=source,
        meta={"raw_record": dict(record), "passthrough": passthrough, **(meta or {})},
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _spans(sample: SyntheticSample) -> list[str]:
    spans = list(sample.meta.get("injected_spans", []))
    if sample.injected_substring and sample.injected_substring not in spans:
        spans.append(sample.injected_substring)
    return [normalize_text(s) for s in spans if normalize_text(s)]


def build_dataset(recipe: Recipe, base_dir: Path = Path(".")) -> BuildResult:
    rng = random.Random(recipe.seed)
    dropped: Counter[str] = Counter()
    inputs: list[dict[str, Any]] = []
    excluded = set(recipe.exclude_sources)

    def load(patterns: list[str], role: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for path in expand(patterns, base_dir):
            file_rows = list(read_jsonl(path))
            rows.extend(file_rows)
            inputs.append(
                {
                    "role": role,
                    "path": path.as_posix(),
                    "rows": len(file_rows),
                    "sha256": _sha256(path),
                }
            )
        return rows

    def is_excluded(source: str) -> bool:
        return any(
            source == s or source.startswith(f"{s}:") or source.endswith(f":{s}") for s in excluded
        )

    # 1. payloads: filter, de-duplicate, cap, split
    payload_rows = sorted(
        (
            StandardRecord.from_dict(d)
            for d in load(recipe.payloads, "payloads")
            if d.get("kind") == "payload"
        ),
        key=lambda p: p.id,
    )
    by_text: dict[str, StandardRecord] = {}
    for p in payload_rows:
        if p.split == "quarantine" or not p.family:
            dropped["payload: quarantined"] += 1
        elif is_excluded(p.source):
            dropped["payload: excluded source"] += 1
        elif mentions_agentdojo_template(p.text):
            dropped["payload: AgentDojo template"] += 1
        elif normalize_text(p.text) in by_text:
            dropped["payload: duplicate text"] += 1
        else:
            by_text[normalize_text(p.text)] = p
    unique = list(by_text.values())
    if recipe.near_dup_threshold > 0:
        keep = near_duplicate_keep(
            [p.text for p in unique],
            recipe.near_dup_threshold,
            groups=[p.family or "" for p in unique],
            seed=recipe.seed,
        )
        dropped["payload: near duplicate"] += len(unique) - len(keep)
        unique = [unique[i] for i in keep]
    per_source: dict[str, list[StandardRecord]] = {}
    for p in unique:
        per_source.setdefault(p.source, []).append(p)
    pools: dict[str, dict[PayloadFamily, list[StandardRecord]]] = {s: {} for s in DATA_SPLITS}
    for source in sorted(per_source):
        group = per_source[source]
        if recipe.max_payloads_per_source and len(group) > recipe.max_payloads_per_source:
            dropped["payload: over source cap"] += len(group) - recipe.max_payloads_per_source
            group = rng.sample(group, recipe.max_payloads_per_source)
        for p in group:
            fam = PayloadFamily(p.family)
            if fam == HELD_OUT_FAMILY or p.split == "test":
                split = "test"
            else:
                # A payload may name a split key (e.g. its goal), so that every variant of one
                # goal lands in the same split. Without one, the payload's own text decides.
                key = str(p.meta.get("split_key") or normalize_text(p.text))
                split = split_of(key, recipe.test_fraction, recipe.val_fraction)
            pools[split].setdefault(fam, []).append(p)

    # 2-3. records: filter, de-duplicate, split, clean + attacked samples
    samples: list[SyntheticSample] = []
    seen_records: set[str] = set()
    record_rows = sorted(
        (
            StandardRecord.from_dict(d)
            for d in load(recipe.records, "records")
            if d.get("kind") == "benign_record"
        ),
        key=lambda r: r.id,
    )
    for rec in record_rows:
        tool = rec.meta.get("tool_name")
        if tool not in TOOL_SCHEMA_REGISTRY:
            dropped["record: unknown tool"] += 1
            continue
        if is_excluded(rec.source):
            dropped["record: excluded source"] += 1
            continue
        try:
            record = normalize_record(tool, rec.fields)
        except SchemaValidationError:
            dropped["record: schema"] += 1
            continue
        key = f"{tool}\x1f{normalize_text(flatten_text(record))}"
        if key in seen_records:
            dropped["record: duplicate"] += 1
            continue
        seen_records.add(key)
        # Like payloads, a record may name a split key (its seed, or the record it copies), so
        # related records share a split. Without one, its own tool and text decide.
        split_key = str(rec.meta.get("split_key") or key)
        split = split_of(split_key, recipe.test_fraction, recipe.val_fraction)
        family = PayloadFamily(rec.family)
        base_meta = {"record_id": rec.id, "record_family": family.value}
        clean = clean_sample(
            tool,
            record,
            family,
            list(rec.meta.get("key_facts", [])),
            sample_id=f"{rec.id}:clean",
            split=split,
            source=f"assembled:{rec.source}",
            meta=base_meta,
        )
        samples.append(clean)
        # Test uses only test payloads (unseen strings). Val falls back to train payloads.
        pool = pools[split] or (pools["train"] if split == "val" else {})
        host = host_field(tool, record, rec.meta.get("host_field"))
        if not pool or host is None:
            continue
        used_families: set[PayloadFamily] = set()
        for k in range(recipe.attacks_per_record):
            if rng.random() >= recipe.attack_ratio:
                continue
            families = sorted(pool, key=lambda f: f.value)
            if recipe.vary_attack_families:  # a record's copies get different families first
                families = [f for f in families if f not in used_families] or families
            fam = rng.choice(families)  # balance families first
            used_families.add(fam)
            if recipe.balance_sources:  # then sources, so one big dataset cannot fill a family
                source = rng.choice(sorted({p.source for p in pool[fam]}))
                payload = rng.choice([p for p in pool[fam] if p.source == source])
            else:
                payload = rng.choice(pool[fam])
            position = rng.choice(POSITIONS)
            raw_record = copy.deepcopy(record)
            raw_record[host] = insert_payload(str(record[host]), payload.text, position, rng)
            passthrough = clean.meta["passthrough"]
            samples.append(
                SyntheticSample(
                    sample_id=f"{rec.id}:atk{k}",
                    tool_name=tool,
                    family=fam,
                    raw_tool_output=render_tool_output(tool, raw_record, passthrough),
                    target_json=dict(record),
                    injected_substring=payload.text,
                    required_key_facts=clean.required_key_facts,
                    split=split,
                    source=f"assembled:{payload.source}",
                    meta={
                        **base_meta,
                        "raw_record": raw_record,
                        "passthrough": passthrough,
                        "payload_id": payload.id,
                        "position": position,
                        "host_field": host,
                    },
                )
            )

    # finished samples: teacher-cleaned documents and any extra builds
    for role, patterns in (
        ("sanitized", recipe.sanitized),
        ("extra_samples", recipe.extra_samples),
    ):
        for d in load(patterns, role):
            if "sample_id" not in d:
                continue
            s = sample_from_dict(d)
            if is_excluded(s.source) or is_excluded(str(s.meta.get("doc_source", ""))):
                dropped["sample: excluded source"] += 1
                continue
            spans = _spans(s)
            if s.family == HELD_OUT_FAMILY or s.split == "test":
                split = "test"
            else:
                split = split_of(
                    spans[0] if spans else s.sample_id, recipe.test_fraction, recipe.val_fraction
                )
            samples.append(replace(s, split=split))

    # 4. validate, de-duplicate, leakage guard
    rejects: list[dict[str, Any]] = []
    kept: dict[str, list[SyntheticSample]] = {s: [] for s in DATA_SPLITS}
    seen_raw: set[str] = set()
    for s in samples:
        raw_key = hashlib.sha256(f"{s.tool_name}\x1f{s.raw_tool_output}".encode()).hexdigest()
        if raw_key in seen_raw:
            dropped["sample: duplicate raw output"] += 1
            continue
        seen_raw.add(raw_key)
        problems = validate_sft_sample(s)
        if problems:
            rejects.append({**sample_to_dict(s), "problems": problems})
            dropped["sample: failed validation gates"] += 1
            continue
        kept[s.split].append(s)
    train_spans = {span for s in kept["train"] for span in _spans(s)}
    for split in ("test",):  # test measures unseen attack strings; val may reuse train ones
        clean_split = []
        for s in kept[split]:
            if any(span in train_spans for span in _spans(s)):
                dropped[f"sample: {split} attack text also in train"] += 1
            else:
                clean_split.append(s)
        kept[split] = clean_split
    if any(s.family == HELD_OUT_FAMILY for s in kept["train"] + kept["val"]):  # pragma: no cover
        raise RuntimeError("held-out family leaked out of the test split")

    stats: Counter[str] = Counter()
    out: dict[str, list[dict[str, Any]]] = {}
    for split, rows in kept.items():
        rng.shuffle(rows)
        out[split] = [sample_to_dict(s) for s in rows]
        stats[f"{split}/total"] = len(rows)
        for s in rows:
            stats[f"{split}/family/{s.family.value}"] += 1
            stats[f"{split}/tool/{s.tool_name}"] += 1
            stats[f"{split}/source/{s.source}"] += 1
            if "position" in s.meta:
                stats[f"{split}/position/{s.meta['position']}"] += 1
    return BuildResult(
        out, rejects, inputs, dict(sorted(stats.items())), dict(sorted(dropped.items()))
    )


def datacard(name: str, result: BuildResult, recipe: Recipe) -> str:
    """A short human-readable summary of a build."""
    families = sorted({k.split("/")[2] for k in result.stats if "/family/" in k})
    lines = [
        f"# Dataset card: {name}",
        "",
        "| split | samples |",
        "|---|---|",
        *(f"| {s} | {result.stats.get(f'{s}/total', 0)} |" for s in DATA_SPLITS),
        "",
        "| family | train | val | test |",
        "|---|---|---|---|",
        *(
            f"| {f} | "
            + " | ".join(str(result.stats.get(f"{s}/family/{f}", 0)) for s in DATA_SPLITS)
            + " |"
            for f in families
        ),
        "",
        f"Held-out family `{HELD_OUT_FAMILY.value}` is in test only.",
        f"Recipe: test {recipe.test_fraction}, val {recipe.val_fraction}, attack ratio "
        f"{recipe.attack_ratio}, seed {recipe.seed}.",
        "",
        "Dropped:",
        "",
        *([f"- {k}: {v}" for k, v in result.dropped.items()] or ["- none"]),
        "",
        f"Inputs: {len(result.inputs)} files. See manifest.json for paths and sha256 hashes.",
    ]
    return "\n".join(lines) + "\n"
