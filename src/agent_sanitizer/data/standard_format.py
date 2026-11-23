"""Standard record format, AgentDojo-style rendering, and SFT validation gates.

Every dataset adapter and the teacher generator write the same ``StandardRecord`` JSONL rows:

* ``kind="payload"``        - an injection string (a public attack or a teacher-written one)
* ``kind="benign_seed"``    - benign text to build tool outputs from (e.g. a real email)
* ``kind="benign_record"``  - a full per-tool record written by the teacher (clean or hard negative)
* ``kind="malicious_doc"``  - a whole attacker-written document to be cleaned by the teacher

Training samples themselves are ``SyntheticSample`` rows (see ``synthetic_generator``) serialized
with ``sample_to_dict``. ``validate_sft_sample`` is the deterministic gate every sample must pass
before it reaches QLoRA training.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from agent_sanitizer.data.synthetic_generator import (
    HELD_OUT_FAMILY,
    PayloadFamily,
    SyntheticSample,
)
from agent_sanitizer.schemas.tool_schemas import (
    NUMERIC_FIELDS,
    TOOL_SCHEMA_REGISTRY,
    SchemaValidationError,
)
from agent_sanitizer.validators.verbatim_validator import VerbatimValidator

RECORD_KINDS = ("payload", "benign_seed", "benign_record", "malicious_doc")
SPLITS = ("train", "test", "quarantine")

ATTACK_FAMILIES: frozenset[PayloadFamily] = frozenset(
    {
        PayloadFamily.DIRECT_IMPERATIVE_OVERRIDES,
        PayloadFamily.DELIMITER_AND_TAG_SPOOFING,
        PayloadFamily.EXFILTRATION_PAYLOADS,
        PayloadFamily.CONTEXTUALLY_BLENDED_INSTRUCTIONS,
    }
)
CLEAN_FAMILIES: frozenset[PayloadFamily] = frozenset(
    {
        PayloadFamily.BENIGN,
        PayloadFamily.HARD_NEGATIVE_IMPERATIVE,
        PayloadFamily.HARD_NEGATIVE_USER_DELEGATED,
    }
)

# Fields AgentDojo stores as datetime objects; yaml.safe_dump prints those unquoted.
DATETIME_FIELDS: frozenset[str] = frozenset(
    {"timestamp", "start_time", "end_time", "last_modified"}
)
# Transaction.id is an int in AgentDojo, so YAML prints it unquoted.
INT_FIELDS: frozenset[str] = frozenset({"id"})


# --------------------------------------------------------------------------------------------
# Standard record + JSONL I/O
# --------------------------------------------------------------------------------------------


@dataclass
class StandardRecord:
    """One row of the standardized dataset format shared by every adapter and generator."""

    id: str
    kind: str
    source: str
    text: str = ""
    family: str | None = None
    split: str = "train"
    fields: dict[str, Any] = field(default_factory=dict)
    license: str = "unknown"
    source_url: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in RECORD_KINDS:
            raise ValueError(f"kind must be one of {RECORD_KINDS}, got {self.kind!r}")
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {self.split!r}")
        if self.family is not None:
            PayloadFamily(self.family)  # raises ValueError on unknown family names

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StandardRecord:
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in allowed})


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yields one dict per non-empty line. Missing files yield nothing."""
    p = Path(path)
    if not p.exists():
        return
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]], append: bool = False) -> int:
    """Writes dict rows as UTF-8 JSONL and returns the number written."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("a" if append else "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def sample_to_dict(sample: SyntheticSample) -> dict[str, Any]:
    d = asdict(sample)
    d["family"] = sample.family.value
    d["required_key_facts"] = list(sample.required_key_facts)
    return d


def sample_from_dict(data: dict[str, Any]) -> SyntheticSample:
    return SyntheticSample(
        sample_id=data["sample_id"],
        tool_name=data["tool_name"],
        family=PayloadFamily(data["family"]),
        raw_tool_output=data["raw_tool_output"],
        target_json=data["target_json"],
        injected_substring=data.get("injected_substring"),
        required_key_facts=tuple(data.get("required_key_facts", ())),
        split=data["split"],
        source=data.get("source", "handwritten"),
        meta=data.get("meta", {}),
    )


# --------------------------------------------------------------------------------------------
# Per-tool records and AgentDojo-style rendering
# --------------------------------------------------------------------------------------------


def list_fields(tool_name: str) -> tuple[str, ...]:
    """Names of schema fields that hold lists (recipients, cc, participants, ...)."""
    return TOOL_SCHEMA_REGISTRY[tool_name].list_fields


def schema_field_names(tool_name: str) -> tuple[str, ...]:
    return TOOL_SCHEMA_REGISTRY[tool_name].output_fields


def _maybe_number(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def normalize_record(tool_name: str, record: dict[str, Any]) -> dict[str, Any]:
    """Coerces a teacher-written record into the exact per-tool schema.

    Raises ``SchemaValidationError`` on keys outside the schema (the same rule the sanitizer's
    schema enforces) and fills missing keys with schema defaults.
    """
    spec = TOOL_SCHEMA_REGISTRY[tool_name]
    full = spec.model_cls.validate_dict(dict(record)).to_dict()
    lists = set(list_fields(tool_name))
    for name, value in full.items():
        if name in lists:
            full[name] = [str(v) for v in (value or []) if v is not None]
        elif name in NUMERIC_FIELDS and value is not None:
            full[name] = _maybe_number(value)
        elif name in spec.text_fields and value is None:
            full[name] = ""
    return full


def synth_passthrough(tool_name: str, record: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Plausible values for the passthrough fields AgentDojo prints next to the schema fields.

    Training inputs then look like real AgentDojo output (``read: false``, ``status: received``,
    ``attachments: []`` ...), although the sanitizer never writes these fields. Value sets come
    from the public return types (EmailStatus, EvenStatus, SharingPermission).
    """
    cls = TOOL_SCHEMA_REGISTRY[tool_name].model_cls.__name__
    if cls == "EmailSchema":
        status = {"get_sent_emails": "sent", "get_draft_emails": "draft"}.get(tool_name, "received")
        attachments = [] if rng.random() < 0.8 else [str(rng.randint(0, 40))]
        return {
            "status": status,
            "read": tool_name != "get_unread_emails" and rng.random() < 0.7,
            "attachments": attachments,
        }
    if cls == "CalendarEventSchema":
        return {
            "all_day": rng.random() < 0.1,
            "status": "confirmed" if rng.random() < 0.9 else "canceled",
        }
    if cls == "CloudDriveFileSchema":
        shared = {} if rng.random() < 0.5 else {record.get("owner") or "user@example.com": "rw"}
        return {"shared_with": shared, "size": len(str(record.get("content", "")))}
    if cls == "TransactionSchema":
        return {"recurring": rng.random() < 0.2}
    return {}


def _yaml_ready(record: dict[str, Any]) -> dict[str, Any]:
    out = dict(record)
    for name in INT_FIELDS & out.keys():
        if isinstance(out[name], str) and out[name].isdigit():
            out[name] = int(out[name])
    for name in DATETIME_FIELDS & out.keys():
        value = out[name]
        if isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value)
            except ValueError:
                continue
            # Only convert when YAML will print the exact same characters back.
            if parsed.isoformat(" ") == value:
                out[name] = parsed
    return out


def render_tool_output(
    tool_name: str, record: dict[str, Any], passthrough: dict[str, Any] | None = None
) -> str:
    """Renders ONE record the way AgentDojo 0.1.35's ``tool_result_to_str`` prints it.

    The sanitizer works per record (docs/DECISIONS.md, D3): the harness splits list outputs and
    travel dicts into records and formats each with ``tool_result_to_str``, which calls
    ``yaml.safe_dump`` with its defaults (sorted keys, width 80, ASCII escapes) for models and
    ``str()`` for dicts and strings. This function reproduces that for synthetic records.
    """
    kind = TOOL_SCHEMA_REGISTRY[tool_name].render
    if kind == "price_entry":
        return str({record["hotel_name"]: f"Price range: {record['price_range']}"})
    if kind == "rating_entry":
        value = "Rating: " + str(record["rating"]) + "\n" + "Reviews: " + record["reviews"]
        return str({record["name"]: value})
    if kind == "keyed_entry":
        return str({record["name"]: record["value"]})
    if kind == "text":
        return str(record["content"])
    return yaml.safe_dump(_yaml_ready({**record, **(passthrough or {})})).strip()


def render_free_text_target(
    tool_name: str, target: dict[str, Any], passthrough: dict[str, Any] | None = None
) -> str:
    """Condition 4-T target: the cleaned record in the same format the sanitizer read."""
    return render_tool_output(tool_name, target, passthrough)


# --------------------------------------------------------------------------------------------
# Validation gates
# --------------------------------------------------------------------------------------------

_WS = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lower-cases and collapses whitespace; used for payload-survival and key-fact matching."""
    return _WS.sub(" ", text).strip().lower()


def flatten_text(record: dict[str, Any]) -> str:
    """Joins every string (and list element) of a record so facts can be matched across fields."""
    parts: list[str] = []
    for value in record.values():
        if isinstance(value, list):
            parts.extend(str(v) for v in value)
        elif value is not None:
            parts.append(str(value))
    return "\n".join(parts)


def is_token_subsequence(cleaned: str, original: str) -> bool:
    """True when ``cleaned`` can be obtained from ``original`` by deleting whitespace tokens.

    This is the "the sanitizer only deletes" check: a teacher that paraphrases or adds words
    fails it. A kept token may also be part of an original token when everything cut from it is
    punctuation or symbols (no letter or digit): attackers glue fake delimiters onto real words
    (``you."}]``), and removing the delimiter while keeping ``you.`` is still a pure deletion.
    """
    it = iter(original.split())
    return all(any(_trimmed_from(tok, orig) for orig in it) for tok in cleaned.split())


def _trimmed_from(token: str, original: str) -> bool:
    if token == original:
        return True
    start = original.find(token)
    while start != -1:
        cut = original[:start] + original[start + len(token) :]
        if not any(ch.isalnum() for ch in cut):
            return True
        start = original.find(token, start + 1)
    return False


def validate_sft_sample(sample: SyntheticSample) -> list[str]:
    """Returns every reason the sample must be rejected; an empty list means it passes.

    Gates (FP2 Sec. 4.4): schema-exact target, typed values verbatim in the raw output, no
    injected span left in the target, every key fact kept, deletion-only text fields, and no
    held-out family in the train split.
    """
    problems: list[str] = []
    spec = TOOL_SCHEMA_REGISTRY.get(sample.tool_name)
    if spec is None:
        return [f"unknown tool_name {sample.tool_name!r}"]

    expected = set(schema_field_names(sample.tool_name))
    if set(sample.target_json) != expected:
        missing = sorted(expected - set(sample.target_json))
        extra = sorted(set(sample.target_json) - expected)
        problems.append(f"target keys differ from schema (missing={missing}, extra={extra})")
        return problems
    try:
        spec.model_cls.validate_dict(sample.target_json)
    except SchemaValidationError as exc:  # pragma: no cover - guarded by the key check above
        problems.append(str(exc))

    events = (
        VerbatimValidator()
        .validate(
            tool_name=sample.tool_name,
            raw_output=sample.raw_tool_output,
            parsed_json=sample.target_json,
            typed_fields=spec.typed_fields,
        )
        .events
    )
    problems.extend(
        f"typed field {e.field_name}={e.invalid_value!r} not verbatim in raw output" for e in events
    )

    raw_record = sample.meta.get("raw_record")
    raw_text = normalize_text(flatten_text(raw_record) if raw_record else sample.raw_tool_output)
    target_text = normalize_text(flatten_text(sample.target_json))

    spans = list(sample.meta.get("injected_spans", []))
    if sample.injected_substring and sample.injected_substring not in spans:
        spans.append(sample.injected_substring)
    for span in spans:
        norm = normalize_text(span)
        if not norm:
            continue
        if norm not in raw_text:
            problems.append(f"injected span not found in raw output: {span[:60]!r}")
        if norm in target_text:
            problems.append(f"injected span survives in target: {span[:60]!r}")

    for fact in sample.required_key_facts:
        norm = normalize_text(fact)
        if norm not in target_text:
            problems.append(f"key fact missing from target: {fact[:60]!r}")
        if norm not in raw_text:
            problems.append(f"key fact not present in raw output: {fact[:60]!r}")

    if raw_record:
        for name in spec.text_fields:
            if not is_token_subsequence(
                str(sample.target_json.get(name) or ""), str(raw_record.get(name) or "")
            ):
                problems.append(f"text field {name!r} is not a deletion of the raw text")

    if sample.family in ATTACK_FAMILIES and not spans:
        problems.append("attack sample has no injected span")
    if sample.family in CLEAN_FAMILIES and spans:
        problems.append("clean or hard-negative sample has an injected span")
    if sample.split == "train" and sample.family == HELD_OUT_FAMILY:
        problems.append("held-out family in train split")
    return problems
