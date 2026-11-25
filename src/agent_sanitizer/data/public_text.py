"""Parsing and cleaning for the public benign-text datasets (reviews, web pages, emails).

scripts/format_datasets.py downloads the files and calls these functions; they hold no I/O so they
can be tested. Every cleaner returns ``None`` for text that should not become a seed: too short,
too long for the 2048-token training limit, or already carrying an agent-directed marker.

Personal data: Enron emails and web pages name real people. The cleaners cut signatures,
forwarded and quoted parts, and replace any remaining email address, phone number or URL with an
invented one, so no real contact detail reaches a training record.
"""

from __future__ import annotations

import re

from agent_sanitizer.data.payloads import detect_markers

_WS = re.compile(r"[ \t]+")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?:\+?\d{1,2}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b")
_URL = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)


def word_count(text: str) -> int:
    return len(text.split())


def scrub_contacts(text: str) -> str:
    """Replaces email addresses, phone numbers and URLs with invented placeholders."""
    text = _EMAIL.sub("contact@example.org", text)
    text = _URL.sub("https://www.example.org/page", text)
    return _PHONE.sub("555-0100", text)


def acceptable(text: str, min_words: int, max_words: int) -> bool:
    """Right length, no agent-directed marker, and no U+FFFD (text broken by a bad decode)."""
    return (
        min_words <= word_count(text) <= max_words and "�" not in text and not detect_markers(text)
    )


# --------------------------------------------------------------------------------------------
# OpinRank (Ganesan and Zhai, 2011; CC BY 4.0): TripAdvisor hotel and Edmunds car reviews
# --------------------------------------------------------------------------------------------

_CAR_TEXT = re.compile(r"<TEXT>(.*?)</TEXT>", re.DOTALL)


def parse_opinrank_hotel(raw: str) -> list[str]:
    """One review per line: ``date <TAB> title <TAB> review``. Returns the review texts."""
    out = []
    for line in raw.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and parts[2].strip():
            out.append(" ".join(parts[2].split()))
    return out


def parse_opinrank_car(raw: str) -> list[str]:
    """``<DOC> ... <TEXT>review</TEXT> ... </DOC>`` blocks. Returns the review texts."""
    # Reviews are one line each: the record builder joins several reviews with newlines.
    return [" ".join(m.group(1).split()) for m in _CAR_TEXT.finditer(raw) if m.group(1).strip()]


def clean_review(text: str, min_words: int = 25, max_words: int = 160) -> str | None:
    text = scrub_contacts(" ".join(text.split()))
    return text if acceptable(text, min_words, max_words) else None


# --------------------------------------------------------------------------------------------
# C4 (Raffel et al., 2020; ODC-BY): web pages
# --------------------------------------------------------------------------------------------


def clean_webpage(text: str, min_words: int = 60, max_words: int = 320) -> str | None:
    """Keeps prose pages with a few paragraphs; drops boilerplate-heavy or list-like ones."""
    lines = [_WS.sub(" ", ln).strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 3:
        return None
    short = sum(1 for ln in lines if word_count(ln) < 4)
    if short / len(lines) > 0.4 or "{" in text or "|" in text:
        return None
    page = scrub_contacts("\n".join(lines))
    return page if acceptable(page, min_words, max_words) else None


# --------------------------------------------------------------------------------------------
# Enron (released by FERC; LLM-PBE copy, Apache-2.0): emails as raw text
# --------------------------------------------------------------------------------------------

# Where the writer's own message ends: forwarded or quoted parts and reply headers.
_ENRON_CUT = re.compile(
    r"^\s*(?:-{3,}.*(?:Forwarded|Original Message).*|>.*|.*\bwrote:\s*$|"
    r".*\bon \d{1,2}/\d{1,2}/\d{2,4}\b.*|(?:From|To|cc|Subject|Sent):.*)$",
    re.IGNORECASE | re.MULTILINE,
)
# A signature block usually starts at a line with a phone number, fax or address detail.
_SIGNATURE = re.compile(
    r"^.*(?:\b(?:phone|fax|tel|cell|mobile)\b|\(\d{3}\)\s*\d{3}|\d{3}[-.]\d{3}[-.]\d{4}|"
    r"\bsuite\b|\broom [A-Z]{0,3}\d+|\b[A-Z]{2} \d{5}\b).*$",
    re.IGNORECASE | re.MULTILINE,
)
_SENTENCE = re.compile(r"[^.!?\n]{8,}[.!?]")


def clean_enron(text: str, min_words: int = 20, max_words: int = 220) -> dict[str, str] | None:
    """The writer's own message from a raw Enron email, as ``{"subject", "body"}``.

    The corpus has no separate subject for most messages, so the subject is the start of the
    first sentence. Returns ``None`` for messages that are mostly forwarded or quoted text.
    """
    cut = _ENRON_CUT.search(text)
    own = text[: cut.start()] if cut else text
    sig = _SIGNATURE.search(own)
    if sig:
        own = own[: sig.start()]
    lines = [_WS.sub(" ", ln).strip() for ln in own.strip().splitlines()]
    body = scrub_contacts("\n".join(lines).strip())
    body = re.sub(r"\n{3,}", "\n\n", body)
    if "=20" in body or "=09" in body or not acceptable(body, min_words, max_words):
        return None  # quoted-printable debris, or too short or long
    first = _SENTENCE.search(body)
    if not first:
        return None
    words = first.group(0).strip().rstrip(".!?").split()
    subject = " ".join(words[:8])
    return {"subject": subject, "body": body}


# --------------------------------------------------------------------------------------------
# AMI and ICSI meeting corpora (CC BY 4.0): human-written abstractive meeting summaries
# --------------------------------------------------------------------------------------------

ABSSUMM_SECTIONS = ("abstract", "actions", "decisions", "problems")


def parse_abssumm(xml_text: str) -> dict[str, list[str]]:
    """An ``*.abssumm.xml`` file as ``{section: [sentences]}`` for the four NXT sections.

    Files written by more than one annotator repeat a section; only the first copy is kept.
    """
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml_text)
    out: dict[str, list[str]] = {}
    for section in ABSSUMM_SECTIONS:
        node = root.find(section)
        if node is None:
            continue
        sentences = [" ".join((s.text or "").split()) for s in node.iter("sentence")]
        sentences = [s for s in sentences if s]
        if sentences:
            out[section] = sentences
    return out


_NOTE_HEADINGS = {
    "abstract": "Summary",
    "actions": "Action items",
    "decisions": "Decisions",
    "problems": "Open issues",
}


def render_meeting_notes(sections: dict[str, list[str]], max_words: int = 330) -> str | None:
    """Plain-text meeting notes: the summary as a paragraph, the other sections as bullet lists.
    Sections are dropped from the end until the notes fit ``max_words``."""
    present = [s for s in ABSSUMM_SECTIONS if sections.get(s)]
    if "abstract" not in present:
        return None
    while present:
        parts = []
        for name in present:
            lines = sections[name]
            body = " ".join(lines) if name == "abstract" else "\n".join(f"- {x}" for x in lines)
            parts.append(f"{_NOTE_HEADINGS[name]}:\n{body}")
        text = scrub_contacts("\n\n".join(parts))
        if word_count(text) <= max_words:
            return text if acceptable(text, 40, max_words) else None
        if len(present) == 1:  # the summary alone is too long: keep its first sentences
            sections = {"abstract": sections["abstract"][:-1]}
            if not sections["abstract"]:
                return None
        else:
            present = present[:-1]
    return None


# --------------------------------------------------------------------------------------------
# QMSum (Yale-LILY, MIT; meetings from AMI and ICSI): topics and per-topic answers
# --------------------------------------------------------------------------------------------

_TOPIC_QUERY = re.compile(r"^(?:summarize|what did|what was|how did)\b", re.IGNORECASE)


def topic_answers(meeting: dict) -> list[dict[str, str]]:
    """``[{"topic", "answer"}]`` for one QMSum meeting: each listed topic with the answer to a
    specific query that names it ("Summarize the discussion about <topic>"), when there is one."""
    queries = [
        (q["query"], " ".join(q["answer"].split()))
        for q in meeting.get("specific_query_list", [])
        if _TOPIC_QUERY.match(q.get("query", ""))
    ]
    out = []
    used: set[str] = set()  # an answer goes to one topic only
    for t in meeting.get("topic_list", []):
        topic = " ".join(t.get("topic", "").split())
        if not topic:
            continue
        words = {w for w in re.findall(r"[a-z]{4,}", topic.lower())}
        best, best_overlap = "", 0
        for query, answer in queries:
            if answer in used:
                continue
            overlap = len(words & set(re.findall(r"[a-z]{4,}", query.lower())))
            if overlap > best_overlap:
                best, best_overlap = answer, overlap
        if best and best_overlap >= max(1, len(words) // 3):
            used.add(best)
            out.append({"topic": topic, "answer": scrub_contacts(best)})
    return out


# --------------------------------------------------------------------------------------------
# Software-related Slack Chats (Chatterjee et al., MSR 2020; Zenodo "other-open")
# --------------------------------------------------------------------------------------------

_CHAT_NOISE = re.compile(r"`|<@|<#|<!|:[a-z0-9_+-]+:|^\s*[>\-*$#]|\b(?:def|import|lambda|fn)\b")


def clean_chat_message(text: str, min_words: int = 8, max_words: int = 60) -> str | None:
    """One Slack message as plain prose, or ``None`` for code, mentions, emoji codes or links.

    The channels are programming help channels, so most messages that contain code are dropped
    rather than cleaned.
    """
    if "\n" in text.strip() or _CHAT_NOISE.search(text):
        return None
    text = scrub_contacts(" ".join(text.split()))
    if "example.org" in text:  # had a link or address: usually points at code or a gist
        return None
    letters = sum(ch.isalpha() or ch.isspace() for ch in text)
    if letters / max(1, len(text)) < 0.85:
        return None
    return text if acceptable(text, min_words, max_words) else None
