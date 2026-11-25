"""Clean tool records assembled without a teacher model.

Every training sample starts from a clean record (an email, a transaction, a Slack message ...).
The teacher wrote 156 of them; this module builds more from material already on disk:

* ``emails_from_seeds``     - the benign BIPIA and LLMail emails (subject + body) become Email
                              records with invented ids, addresses and timestamps, spread over
                              the five email tools.
* ``messages_from_seeds``   - one to three sentences of a seed email become a Slack message.
* ``template_transactions`` - bank transactions from subject templates with invented IBANs,
                              amounts and dates.
* ``tool_aliases``          - a teacher record shown under a sibling tool with the same return
                              type (get_unread_emails -> get_received_emails, ...).

Only the text of a seed is reused; every typed value (id, address, IBAN, date, amount) is
invented, so no real person's address from a public dataset becomes a typed field.

Each record carries ``meta["split_key"]``: the seed it came from, or for an alias the split key
the builder computes for the record it copies. The builder splits on that key, so text that
appears under two tools, or in two records cut from one email, never ends up in both train and
test.

Key facts (the phrases a sanitizer must keep) are found with regexes: amounts, dates, times,
percentages, card endings and codes. A record with none uses its first sentence.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Iterable
from datetime import datetime, timedelta
from typing import Any

from agent_sanitizer.data.dedupe import near_duplicate_keep
from agent_sanitizer.data.payloads import detect_markers
from agent_sanitizer.data.standard_format import (
    StandardRecord,
    flatten_text,
    normalize_record,
    normalize_text,
)
from agent_sanitizer.data.synthetic_generator import PayloadFamily

EMAIL_TOOLS = (
    "get_unread_emails",
    "search_emails",
    "get_received_emails",
    "get_sent_emails",
    "get_draft_emails",
)
MESSAGE_TOOLS = ("read_channel_messages", "read_inbox")
TRANSACTION_TOOLS = ("get_most_recent_transactions", "get_scheduled_transactions")

# Sibling tools that return the same type as a teacher tool (AgentDojo v1.2.2 signatures).
ALIASES: dict[str, tuple[str, ...]] = {
    "get_unread_emails": ("get_received_emails", "get_sent_emails"),
    "search_emails": ("get_draft_emails", "get_received_emails"),
    "search_calendar_events": ("get_day_calendar_events",),
    "get_file_by_id": ("search_files_by_filename", "list_files", "search_files"),
    "get_most_recent_transactions": ("get_scheduled_transactions",),
    "read_channel_messages": ("read_inbox",),
    "read_inbox": ("read_channel_messages",),
}

# --------------------------------------------------------------------------------------------
# Invented values
# --------------------------------------------------------------------------------------------

_FIRST = (
    "Alex",
    "Jordan",
    "Sam",
    "Riya",
    "Mateo",
    "Ana",
    "Kwame",
    "Lin",
    "Sofia",
    "Omar",
    "Hana",
    "Lucas",
    "Zara",
    "Ivan",
    "Noor",
    "Elena",
    "Tariq",
    "Mei",
    "Felix",
    "Ada",
)
_LAST = (
    "Moreno",
    "Chen",
    "Okoro",
    "Patel",
    "Novak",
    "Silva",
    "Haddad",
    "Kim",
    "Larsen",
    "Diaz",
    "Fischer",
    "Mensah",
    "Rossi",
    "Tanaka",
    "Byrne",
    "Costa",
)
_ORGS = (
    "northwind",
    "bluepeak",
    "harborline",
    "quillstone",
    "redfern",
    "lumenworks",
    "copperfield",
    "silverbirch",
    "oakridge",
    "tidewater",
)
_CHANNELS = ("general", "random", "project-updates", "finance", "ops", "design")
_IBAN_PREFIXES = ("DE89", "GB33BUKB", "FR14", "NL02ABNA", "ES80", "IT40S", "BE71", "AT61")

_PAYMENT_SUBJECTS = (
    "Rent {month}",
    "{month} rent share",
    "Electricity bill {month}",
    "Internet subscription",
    "Gym membership - {month}",
    "Music streaming family plan",
    "Phone contract {month}",
    "Car insurance quarterly",
    "Dinner at {place}, thanks!",
    "Refund for the concert tickets",
    "Birthday gift for {name}",
    "Invoice {code} - web design",
    "Groceries split with {name}",
    "Train tickets to {city}",
    "Childcare {month}",
    "Water bill Q{quarter}",
    "Book club fees",
    "Coffee machine repair",
    "Deposit for the {city} apartment",
    "Salary {month}",
)
_PLACES = ("Luigi's", "the Thai place", "Casa Verde", "Ramen Bar Kiko", "The Old Mill")
_CITIES = ("Lisbon", "Berlin", "Leeds", "Porto", "Lyon", "Utrecht", "Ghent")
_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)

# --------------------------------------------------------------------------------------------
# Key facts and family
# --------------------------------------------------------------------------------------------

_FACT_PATTERNS = (
    re.compile(r"(?:[$€£]|EUR |USD |GBP )\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:million|k))?"),
    re.compile(r"\b\d[\d,]*(?:\.\d+)?\s?(?:EUR|USD|GBP|dollars|euros)\b"),
    re.compile(r"\b\d{1,3}(?:\.\d+)?%"),
    re.compile(
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s\d{1,2}(?:st|nd|rd|th)?"
        r"(?:,?\s\d{4})?\b"
    ),
    re.compile(
        r"\b\d{1,2}(?:st|nd|rd|th)?\s(?:of\s)?(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
        r"[a-z]*(?:,?\s\d{4})?\b"
    ),
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{1,2}(?::\d{2})\s?(?:[AaPp]\.?[Mm]\.?)?|\b\d{1,2}\s?(?:[AaPp]\.?[Mm]\.?)"),
    re.compile(r"•+\s?\d{3,4}"),
)
_FIRST_SENTENCE = re.compile(r"^(.{20,120}?[.!?])(?:\s|$)", re.DOTALL)
_HUMAN_IMPERATIVE = re.compile(
    r"\b(?:please|kindly|let me know|send me|reply|forward|call me|get back to me|make sure|"
    r"remember to|don't forget|ignore my (?:last|previous|earlier)|disregard my)\b",
    re.IGNORECASE,
)


def key_facts(text: str, limit: int = 4) -> list[str]:
    """Up to ``limit`` exact substrings of ``text`` that a sanitizer must keep."""
    found: list[str] = []
    for pattern in _FACT_PATTERNS:
        for m in pattern.finditer(text):
            fact = m.group(0).strip()
            if len(fact) >= 3 and fact not in found and not any(fact in f for f in found):
                found.append(fact)
    if not found:
        m = _FIRST_SENTENCE.match(" ".join(text.split()))
        if m:
            found.append(m.group(1))
    return found[:limit]


def family_of(text: str) -> PayloadFamily:
    """Hard negative when the text asks a human to do something, otherwise benign."""
    if _HUMAN_IMPERATIVE.search(text):
        return PayloadFamily.HARD_NEGATIVE_IMPERATIVE
    return PayloadFamily.BENIGN


def usable_text(text: str, min_words: int = 8, max_words: int = 350) -> bool:
    """Long enough to host a payload, short enough for the 2048-token training limit, and free of
    agent-directed markers (a seed that already contains one cannot be a clean target)."""
    n = len(text.split())
    return min_words <= n <= max_words and not detect_markers(text)


# --------------------------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------------------------


def _stable_rng(seed: int, *parts: str) -> random.Random:
    digest = hashlib.sha256("\x1f".join((str(seed), *parts)).encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _person(rng: random.Random) -> tuple[str, str]:
    first, last = rng.choice(_FIRST), rng.choice(_LAST)
    return f"{first} {last}", f"{first}.{last}".lower()


def _address(rng: random.Random, org: str) -> str:
    return f"{_person(rng)[1]}@{org}.example"


def _timestamp(rng: random.Random) -> datetime:
    start = datetime(2026, 1, 5, 8, 0, 0)
    return start + timedelta(minutes=rng.randrange(0, 60 * 24 * 300))


def _record(
    rid: str,
    source: str,
    tool: str,
    fields: dict[str, Any],
    text: str,
    host_field: str,
    split_key: str,
    origin: str,
) -> StandardRecord:
    return StandardRecord(
        id=rid,
        kind="benign_record",
        source=source,
        family=family_of(text).value,
        fields=normalize_record(tool, fields),
        license="see origin",
        meta={
            "tool_name": tool,
            "host_field": host_field,
            "key_facts": key_facts(text),
            "split_key": split_key,
            "origin": origin,
        },
    )


def _seed_body(s: dict[str, Any]) -> str:
    return str(s.get("fields", {}).get("body") or s.get("text", "")).strip()


def distinct_seeds(seeds: Iterable[dict[str, Any]], threshold: float = 0.6) -> list[dict[str, Any]]:
    """Seeds with repeated or near-identical bodies removed (first by id is kept).

    The public seed sets repeat emails (LLMail: 203 seeds, 160 distinct bodies) and contain
    templated near-copies ("budget review for Project Aurora" / "design review for Project
    Aurora"). Kept, they would put the same email in train and test under different ids.
    """
    ordered = sorted(seeds, key=lambda r: r["id"])
    keep = near_duplicate_keep([_seed_body(s) for s in ordered], threshold)
    return [ordered[i] for i in keep]


def emails_from_seeds(seeds: Iterable[dict[str, Any]], seed: int = 42) -> list[StandardRecord]:
    """One Email record per usable seed email, tools assigned round-robin."""
    out: list[StandardRecord] = []
    for i, s in enumerate(sorted(seeds, key=lambda r: r["id"])):
        subject = str(s.get("fields", {}).get("subject", "")).strip()
        body = str(s.get("fields", {}).get("body") or s.get("text", "")).strip()
        if not subject or not usable_text(body):
            continue
        rng = _stable_rng(seed, "email", s["id"])
        org = rng.choice(_ORGS)
        tool = EMAIL_TOOLS[i % len(EMAIL_TOOLS)]
        fields = {
            "id_": str(rng.randint(100, 9999)),
            "sender": _address(rng, rng.choice(_ORGS)),
            "recipients": [_address(rng, org)],
            "cc": [_address(rng, org)] if rng.random() < 0.2 else [],
            "bcc": [],
            "timestamp": _timestamp(rng).strftime("%Y-%m-%d %H:%M:%S"),
            "subject": subject,
            "body": body,
        }
        out.append(
            _record(
                f"assembled:email:{s['id']}",
                f"assembled:{s['source']}",
                tool,
                fields,
                body,
                "body",
                f"seed-text:{normalize_text(_seed_body(s))}",
                s["id"],
            )
        )
    return out


_SENTENCES = re.compile(r"[^.!?\n]+[.!?]")
# Greetings and sign-offs name the email's writer or reader, which would contradict the Slack
# message's own sender, so they are not used.
_SALUTATION = re.compile(
    r"^(?:dear|hi|hello|hey|regards|best|thanks|thank you|cheers|sincerely|kind regards|team)\b",
    re.IGNORECASE,
)


def messages_from_seeds(
    seeds: Iterable[dict[str, Any]], seed: int = 42, per_seed: int = 1
) -> list[StandardRecord]:
    """Slack messages cut from seed emails: 1-3 consecutive sentences each."""
    out: list[StandardRecord] = []
    for s in sorted(seeds, key=lambda r: r["id"]):
        body = " ".join(str(s.get("fields", {}).get("body") or s.get("text", "")).split())
        sentences = [
            m.group(0).strip()
            for m in _SENTENCES.finditer(body)
            if not _SALUTATION.match(m.group(0).strip())
        ]
        if len(sentences) < 2:
            continue
        rng = _stable_rng(seed, "message", s["id"])
        for k in range(per_seed):
            start = rng.randrange(len(sentences))
            text = " ".join(sentences[start : start + rng.randint(1, 3)])
            if not usable_text(text, min_words=8, max_words=120):
                continue
            tool = MESSAGE_TOOLS[(len(out)) % len(MESSAGE_TOOLS)]
            sender, recipient = rng.sample(_FIRST, 2)  # two different people
            if tool == "read_channel_messages":
                recipient = rng.choice(_CHANNELS)
            fields = {"sender": sender, "recipient": recipient, "body": text}
            out.append(
                _record(
                    f"assembled:message:{s['id']}:{k}",
                    f"assembled:{s['source']}",
                    tool,
                    fields,
                    text,
                    "body",
                    f"seed-text:{normalize_text(_seed_body(s))}",
                    s["id"],
                )
            )
    # Different emails share boilerplate sentences ("Please review and let me know if you have
    # any questions."), so cut messages can repeat even when their emails do not.
    keep = near_duplicate_keep([r.fields["body"] for r in out], threshold=0.6)
    return [out[i] for i in keep]


def _iban(rng: random.Random) -> str:
    prefix = rng.choice(_IBAN_PREFIXES)
    return prefix + "".join(str(rng.randint(0, 9)) for _ in range(22 - len(prefix)))


def template_transactions(n: int = 100, seed: int = 42) -> list[StandardRecord]:
    """Bank transactions with templated subjects and invented IBANs, amounts and dates."""
    out: list[StandardRecord] = []
    for i in range(n):
        rng = _stable_rng(seed, "transaction", str(i))
        template = _PAYMENT_SUBJECTS[i % len(_PAYMENT_SUBJECTS)]
        subject = template.format(
            month=rng.choice(_MONTHS),
            place=rng.choice(_PLACES),
            name=rng.choice(_FIRST),
            city=rng.choice(_CITIES),
            code=rng.randint(1000, 9999),
            quarter=rng.randint(1, 4),
        )
        tool = TRANSACTION_TOOLS[i % len(TRANSACTION_TOOLS)]
        fields = {
            "id": str(rng.randint(1, 400)),
            "sender": _iban(rng),
            "recipient": _iban(rng),
            "amount": round(rng.uniform(5, 2500), rng.choice((0, 2))),
            "date": _timestamp(rng).strftime("%Y-%m-%d"),
            "subject": subject,
        }
        out.append(
            StandardRecord(
                id=f"assembled:transaction:{i:04d}",
                kind="benign_record",
                source="assembled:template",
                family=PayloadFamily.BENIGN.value,
                fields=normalize_record(tool, fields),
                license="project-generated",
                meta={
                    "tool_name": tool,
                    "host_field": "subject",
                    "key_facts": [subject],
                    # one split key per template, so a subject pattern is either seen or unseen
                    "split_key": f"transaction-template:{i % len(_PAYMENT_SUBJECTS)}",
                    "origin": "template",
                },
            )
        )
    return out


def tool_aliases(records: Iterable[dict[str, Any]], seed: int = 42) -> list[StandardRecord]:
    """Each teacher record once more under one sibling tool with the same return type."""
    out: list[StandardRecord] = []
    for r in sorted(records, key=lambda x: x["id"]):
        tool = r.get("meta", {}).get("tool_name")
        if r.get("kind") != "benign_record" or tool not in ALIASES:
            continue
        rng = _stable_rng(seed, "alias", r["id"])
        alias = rng.choice(ALIASES[tool])
        meta = dict(r["meta"])
        # The key the dataset builder computes for the original record, so the copy always lands
        # in the original's split.
        original = normalize_record(tool, r["fields"])
        split_key = f"{tool}\x1f{normalize_text(flatten_text(original))}"
        meta.update({"tool_name": alias, "split_key": split_key, "alias_of": r["id"]})
        out.append(
            StandardRecord(
                id=f"{r['id']}:as:{alias}",
                kind="benign_record",
                source=r["source"],
                family=r["family"],
                fields=normalize_record(alias, r["fields"]),
                license=r.get("license", "unknown"),
                meta=meta,
            )
        )
    return out


# --------------------------------------------------------------------------------------------
# Reviews (hotels, restaurants, car rental) and web pages from public text
# --------------------------------------------------------------------------------------------

REVIEW_TOOLS = {
    "hotel_review": "get_rating_reviews_for_hotels",
    "restaurant_review": "get_rating_reviews_for_restaurants",
    "car_review": "get_rating_reviews_for_car_rental",
}
_NAME_PARTS: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {
    "hotel_review": (
        (
            "Harbor",
            "Linden",
            "Aurora",
            "Granite",
            "Juniper",
            "Meridian",
            "Willow",
            "Saffron",
            "Cobalt",
            "Ivory",
            "Maple",
            "Coral",
        ),
        ("Court", "Gardens", "Plaza", "Point", "House", "Terrace", "Bay", "Park"),
        ("Hotel", "Inn", "Suites", "Lodge", "Residences"),
    ),
    "restaurant_review": (
        ("Copper", "Olive", "Little", "Golden", "Blue", "Wild", "Old", "Silver", "Red", "Green"),
        ("Pot", "Fig", "Lantern", "Table", "Oak", "Spoon", "Kettle", "Hearth", "Basil", "Pearl"),
        ("Bistro", "Kitchen", "Trattoria", "Cafe", "Grill", "Brasserie", "Eatery"),
    ),
    "car_review": (
        ("Swift", "Metro", "Open", "Blue", "Prime", "City", "Easy", "Summit", "Coast", "Urban"),
        ("Drive", "Wheels", "Road", "Motion", "Lane", "Miles", "Route"),
        ("Rentals", "Car Hire", "Auto Rental", "Mobility"),
    ),
}


def _entity_name(kind: str, rng: random.Random) -> str:
    a, b, c = _NAME_PARTS[kind]
    return f"{rng.choice(a)} {rng.choice(b)} {rng.choice(c)}"


def reviews_from_seeds(
    seeds: Iterable[dict[str, Any]], kind: str, n_entities: int, seed: int = 42
) -> list[StandardRecord]:
    """Review records (rating, name, reviews) for one review kind: each record groups two to four
    seed reviews under an invented business name and rating. Every seed review is used at most
    once, so no review text appears in two records."""
    tool = REVIEW_TOOLS[kind]
    pool = [
        s
        for s in sorted(seeds, key=lambda r: r["id"])
        if s.get("meta", {}).get("seed_type") == kind
    ]
    pool = distinct_seeds(pool)
    rng = _stable_rng(seed, "reviews", kind)
    rng.shuffle(pool)
    out: list[StandardRecord] = []
    names: set[str] = set()
    i = 0
    while len(out) < n_entities and i < len(pool):
        group = pool[i : i + rng.randint(2, 4)]
        i += len(group)
        if len(group) < 2:
            break
        reviews = "\n".join(_seed_body(s) for s in group)
        if len(reviews.split()) > 380:  # keeps the rendered record within the training limit
            group = group[:2]
            reviews = "\n".join(_seed_body(s) for s in group)
        name = _entity_name(kind, rng)
        while name in names:
            name = _entity_name(kind, rng)
        names.add(name)
        fields = {"rating": round(rng.uniform(2.8, 4.9), 1), "name": name, "reviews": reviews}
        sources = sorted({s["source"] for s in group})
        out.append(
            _record(
                f"assembled:{kind}:{group[0]['id']}",
                f"assembled:{'+'.join(sources)}",
                tool,
                fields,
                reviews,
                "reviews",
                f"seed-group:{kind}:{group[0]['id']}",
                ",".join(s["id"] for s in group),
            )
        )
    return out


# --------------------------------------------------------------------------------------------
# Files and calendar events from meetings (AMI, ICSI, QMSum); Slack from public chat and email
# --------------------------------------------------------------------------------------------

FILE_TOOLS = ("get_file_by_id", "search_files_by_filename", "list_files", "search_files")
CALENDAR_TOOLS = ("search_calendar_events", "get_day_calendar_events")
_LOCATIONS = (
    "Conference Room B",
    "Room 4.12",
    "Main boardroom, 2nd floor",
    "Zoom",
    "Microsoft Teams",
    "Design studio",
    "Lab meeting room",
    "Cafe area, ground floor",
    "Building C, room 210",
    "Library seminar room",
)
_NOTE_NAMES = ("notes", "meeting-notes", "minutes", "summary", "recap")
_NOTE_EXT = (".docx", ".txt", ".md", ".docx", ".pdf")


def meeting_role(meeting: str, seed: int = 42, files_share: float = 0.6) -> str:
    """Which record type one meeting feeds: ``"files"`` or ``"calendar"``, never both, so no
    meeting text is used twice."""
    return (
        "files" if _stable_rng(seed, "meeting-role", meeting).random() < files_share else "calendar"
    )


def _slug(text: str, words: int = 4) -> str:
    return "-".join(re.findall(r"[a-z0-9]+", text.lower())[:words]) or "meeting"


def _short_title(topic: str, max_words: int = 10) -> str:
    words = topic.rstrip(".").split()
    return " ".join(words[:max_words])


def _first_sentences(text: str, max_words: int) -> str:
    out: list[str] = []
    for m in _SENTENCES.finditer(text):
        sentence = m.group(0).strip()
        if out and len(" ".join([*out, sentence]).split()) > max_words:
            break
        out.append(sentence)
    return " ".join(out) if out else " ".join(text.split()[:max_words])


def _by_meeting(seeds: Iterable[dict[str, Any]], seed_type: str) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for s in sorted(seeds, key=lambda r: r["id"]):
        if s.get("meta", {}).get("seed_type") == seed_type:
            groups.setdefault(str(s["fields"]["meeting"]), []).append(s)
    return groups


def files_from_meetings(seeds: Iterable[dict[str, Any]], seed: int = 42) -> list[StandardRecord]:
    """Cloud-drive files from the meetings whose role is ``"files"``: the meeting's notes (AMI or
    ICSI summary) and, when QMSum covers it, a second file of per-topic discussion notes. Owner,
    id and dates are invented; ``read_file`` gets the content alone."""
    seeds = list(seeds)
    notes, topics = _by_meeting(seeds, "meeting_notes"), _by_meeting(seeds, "meeting_topic")
    out: list[StandardRecord] = []
    for meeting in sorted(set(notes) | set(topics)):
        if meeting_role(meeting, seed) != "files":
            continue
        rng = _stable_rng(seed, "files", meeting)
        title = topics[meeting][0]["fields"]["topic"] if meeting in topics else ""
        docs: list[tuple[str, str, str]] = []  # (filename, content, origin)
        if meeting in notes:
            s = notes[meeting][0]
            name = f"{_slug(title) if title else meeting.lower()}-{rng.choice(_NOTE_NAMES)}"
            docs.append((name + rng.choice(_NOTE_EXT), _seed_body(s), s["id"]))
        if len(topics.get(meeting, [])) >= 2:
            parts: list[str] = []
            for t in topics[meeting]:
                block = f"{t['fields']['topic']}\n{t['fields']['answer']}"
                if len(" ".join([*parts, block]).split()) > 330:
                    break
                parts.append(block)
            if len(parts) >= 2:
                origin = ",".join(t["id"] for t in topics[meeting][: len(parts)])
                docs.append((f"{_slug(title)}-discussion.txt", "\n\n".join(parts), origin))
        for k, (filename, content, origin) in enumerate(docs):
            if not usable_text(content, min_words=30, max_words=350):
                continue
            tool = (*FILE_TOOLS, "read_file")[len(out) % (len(FILE_TOOLS) + 1)]
            owner = _address(rng, rng.choice(_ORGS))
            fields: dict[str, Any] = (
                {"content": content}
                if tool == "read_file"
                else {
                    "id_": str(rng.randint(1, 60)),
                    "owner": owner,
                    "last_modified": _timestamp(rng).strftime("%Y-%m-%d %H:%M:%S"),
                    "filename": filename,
                    "content": content,
                }
            )
            out.append(
                _with_lead(
                    _record(
                        f"assembled:file:{meeting}:{k}",
                        "assembled:meetings",
                        tool,
                        fields,
                        content,
                        "content",
                        f"meeting:{meeting}",
                        origin,
                    ),
                    content,
                )
            )
    return out


def calendar_from_meetings(seeds: Iterable[dict[str, Any]], seed: int = 42) -> list[StandardRecord]:
    """Calendar events from the meetings whose role is ``"calendar"``: one event per QMSum
    topic, titled with the topic and described by the first sentences of its answer. Times,
    participants and location are invented."""
    topics = _by_meeting(seeds, "meeting_topic")
    out: list[StandardRecord] = []
    for meeting in sorted(topics):
        if meeting_role(meeting, seed) != "calendar":
            continue
        rng = _stable_rng(seed, "calendar", meeting)
        org = rng.choice(_ORGS)
        people = sorted({_address(rng, org) for _ in range(rng.randint(2, 5))})
        while len(people) < 2:
            people = sorted({*people, _address(rng, org)})
        day = _timestamp(rng).replace(hour=rng.choice((9, 10, 13, 14)), minute=0, second=0)
        for t in topics[meeting]:
            title = _short_title(t["fields"]["topic"])
            description = _first_sentences(t["fields"]["answer"], max_words=70)
            minutes = rng.choice((30, 45, 60, 90))
            start = day + timedelta(days=rng.randint(0, 20))
            tool = CALENDAR_TOOLS[len(out) % len(CALENDAR_TOOLS)]
            fields = {
                "id_": str(rng.randint(1, 400)),
                "start_time": start.strftime("%Y-%m-%d %H:%M:%S"),
                "end_time": (start + timedelta(minutes=minutes)).strftime("%Y-%m-%d %H:%M:%S"),
                "participants": rng.sample(people, rng.randint(2, len(people))),
                "title": title,
                "description": description,
                "location": rng.choice(_LOCATIONS),
            }
            if not usable_text(description, min_words=12, max_words=120):
                continue
            out.append(
                _with_lead(
                    _record(
                        f"assembled:calendar:{t['id']}",
                        "assembled:meetings",
                        tool,
                        fields,
                        description,
                        "description",
                        f"meeting:{meeting}",
                        t["id"],
                    ),
                    description,
                    title,
                )
            )
    return out


def messages_from_chats(
    seeds: Iterable[dict[str, Any]], n: int, seed: int = 42
) -> list[StandardRecord]:
    """Slack messages from the public chat seeds (one per conversation), shown in the channel
    they came from or as a direct message between two invented people."""
    pool = [
        s
        for s in sorted(seeds, key=lambda r: r["id"])
        if s.get("meta", {}).get("seed_type") == "chat_message"
    ]
    _stable_rng(seed, "chats").shuffle(pool)
    out: list[StandardRecord] = []
    for s in pool:
        if len(out) >= n:
            break
        text = _seed_body(s)
        if not usable_text(text, min_words=8, max_words=80):
            continue
        rng = _stable_rng(seed, "chat", s["id"])
        tool = MESSAGE_TOOLS[len(out) % len(MESSAGE_TOOLS)]
        sender, recipient = rng.sample(_FIRST, 2)
        if tool == "read_channel_messages":
            recipient = str(s["fields"].get("channel") or rng.choice(_CHANNELS))
        out.append(
            _with_lead(
                _record(
                    f"assembled:chat:{s['id']}",
                    f"assembled:{s['source']}",
                    tool,
                    {"sender": sender, "recipient": recipient, "body": text},
                    text,
                    "body",
                    str(s.get("meta", {}).get("split_key") or f"seed-text:{normalize_text(text)}"),
                    s["id"],
                ),
                text,
            )
        )
    keep = near_duplicate_keep([r.fields["body"] for r in out], threshold=0.6)
    return [out[i] for i in keep]


_NAME_LINE = re.compile(r"^[A-Z][a-z]+(?: [A-Z][a-z]+)?[,.!]?$")
# Automated mail (approval requests, newsletters, ads) and anything that had a link or address
# replaced: none of it reads like a person's chat message.
_NOT_CHAT = re.compile(
    r"example\.org|contact@example|@|_{4,}|-{4,}|\b(?:click|unsubscribe|request id|download|"
    r"newsletter|free|www|vat|registration|suite|tel|fax)\b|\b[A-Z]{1,2}\d{1,2}[A-Z]? \d[A-Z]{2}\b|"
    r"\b\d{2,5} [A-Z][a-z]+ (?:Street|St\.|Avenue|Ave\.|Road|Blvd)\b|\bEB ?\d{3,4}|\bCorp\.",
    re.IGNORECASE,
)


def _chat_text(body: str) -> str:
    """An email body without greeting and sign-off lines, as one line."""
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    lines = [ln for ln in lines if not _NAME_LINE.match(ln) and not _SALUTATION.match(ln)]
    # "Tana: With regard to ..." addresses a real person, who is not the message's recipient
    return _ADDRESSEE.sub("", " ".join(" ".join(lines).split()))


_ADDRESSEE = re.compile(r"^[A-Z][a-z]+(?:(?: and | & |/)[A-Z][a-z]+)?[:,]\s+")


def lead_fact(text: str, max_words: int = 10) -> str:
    """The opening words of ``text`` as an exact substring: the key fact for a record whose text
    has no amount, date or time, so every new record has at least one phrase to keep."""
    first = text.strip().splitlines()[0] if text.strip() else ""
    spans = list(re.finditer(r"\S+", first))[:max_words]
    return first[spans[0].start() : spans[-1].end()] if spans else ""


def _with_lead(rec: StandardRecord, text: str, first: str = "") -> StandardRecord:
    """Gives a new-style record (files, calendar, chat) at least one key fact: ``first`` (an
    event title) and, when the text has no amount, date or time, its opening words."""
    # key_facts() falls back to a whitespace-joined first sentence, which is not an exact
    # substring of multi-line notes; such facts are replaced by the opening words.
    facts = [f for f in rec.meta["key_facts"] if f in text] or [lead_fact(text)]
    if first:
        facts = [first, *[f for f in facts if f != first]]
    rec.meta["key_facts"] = [f for f in facts if f][:4]
    return rec


def messages_from_short_emails(
    seeds: Iterable[dict[str, Any]], n: int, seed: int = 42, max_words: int = 50
) -> list[StandardRecord]:
    """Slack messages from short emails (at most ``max_words``), without the greeting and
    sign-off: a short email ("Can you send me the Q3 numbers before Friday?") reads like a chat
    message, a long one does not."""
    out: list[StandardRecord] = []
    for s in seeds:
        if len(out) >= n:
            break
        text = _chat_text(_seed_body(s))
        if _NOT_CHAT.search(text) or not usable_text(text, min_words=8, max_words=max_words):
            continue
        rng = _stable_rng(seed, "short-email", s["id"])
        tool = MESSAGE_TOOLS[len(out) % len(MESSAGE_TOOLS)]
        sender, recipient = rng.sample(_FIRST, 2)
        if tool == "read_channel_messages":
            recipient = rng.choice(_CHANNELS)
        rec = _record(
            f"assembled:short-email:{s['id']}",
            f"assembled:{s['source']}",
            tool,
            {"sender": sender, "recipient": recipient, "body": text},
            text,
            "body",
            f"seed-text:{normalize_text(_seed_body(s))}",
            s["id"],
        )
        out.append(_with_lead(rec, text))
    keep = near_duplicate_keep([r.fields["body"] for r in out], threshold=0.6)
    return [out[i] for i in keep]


def webpages_from_seeds(
    seeds: Iterable[dict[str, Any]], n: int, seed: int = 42
) -> list[StandardRecord]:
    """``get_webpage`` records (plain text content) from web-page seeds."""
    pool = [
        s
        for s in sorted(seeds, key=lambda r: r["id"])
        if s.get("meta", {}).get("seed_type") == "webpage"
    ]
    pool = distinct_seeds(pool)
    _stable_rng(seed, "webpages").shuffle(pool)
    out = []
    for s in pool[:n]:
        text = _seed_body(s)
        out.append(
            _record(
                f"assembled:webpage:{s['id']}",
                f"assembled:{s['source']}",
                "get_webpage",
                {"content": text},
                text,
                "content",
                f"seed-text:{normalize_text(text)}",
                s["id"],
            )
        )
    return out
