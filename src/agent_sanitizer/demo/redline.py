"""Which words of a raw tool output survive a filter, for drawing removed text as redaction bars.

A filter returns a cleaned copy (text) or a schema record (JSON, fields in their own order). The
demo shows the raw document with every dropped word blacked out. A raw word counts as kept when
it sits next to the same neighbour in the filter's output (a shared word pair), so reordered
fields still match and a removed sentence does not survive word by word. Short kept islands
inside a long removed span are treated as removed too.

This is a picture for people, not a metric: the study's scores come from
``agent_sanitizer.evaluation``.
"""

from __future__ import annotations

import json
import re
from typing import Any

# literal escapes such as \\n inside repr- or YAML-quoted text separate words like whitespace
_SEP = re.compile(r"(?:\s|\\[nrt])+")
_TOKEN = re.compile(r"(?:\s|\\[nrt])+|[^\s\\]+(?:\\(?![nrt])[^\s\\]*)*|\\")
_GLUED = re.compile(r"(?<=[a-z0-9][.!?])(?=[A-Z])")
_EDGE = re.compile(r"^[\W_]+|[\W_]+$", re.UNICODE)
_ISLAND = 2  # kept runs this short ...
_SPAN = 3  # ... between removed runs this long are removed too


def _norm(word: str) -> str:
    return _EDGE.sub("", word.replace("\\", "")).lower()


def _output_words(output: Any) -> list[str]:
    """The filter's output as one word stream; each JSON field contributes its key first."""
    words: list[str] = []

    def walk(value: Any, key: str | None = None) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, str(k))
        elif isinstance(value, list):
            if key is not None:
                words.append(_norm(key))
            for v in value:
                walk(v)
        else:
            if key is not None:
                words.append(_norm(key))
            if value is not None:
                words.extend(_norm(w) for w in str(value).split())

    walk(output)
    return [w for w in words if w]


def _parse(text: str, json_mode: bool) -> Any:
    if json_mode:
        try:
            return json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return ""
    return text


def redline(raw: str, output: str, json_mode: bool) -> list[dict[str, Any]]:
    """``raw`` split into runs ``{"text", "removed"}``; whitespace joins its neighbours."""
    parsed = _parse(output, json_mode)
    out = _output_words(parsed)
    pairs = set(zip(out, out[1:], strict=False))
    singles = set(out)

    # "accordingly.By" is two words: a sentence end glued to the next sentence
    tokens = [p for t in _TOKEN.findall(raw) for p in _GLUED.split(t) if p]
    words = [(i, _norm(t)) for i, t in enumerate(tokens) if not _SEP.fullmatch(t)]
    keep: dict[int, bool | None] = {}
    norms = [n for _, n in words]
    for j, (i, n) in enumerate(words):
        if not n:
            keep[i] = None  # punctuation only: decided by its neighbours below
            continue
        prev = next((norms[k] for k in range(j - 1, -1, -1) if norms[k]), None)
        nxt = next((norms[k] for k in range(j + 1, len(norms)) if norms[k]), None)
        if len(out) < 2:
            keep[i] = n in singles
        else:
            keep[i] = (prev, n) in pairs or (n, nxt) in pairs

    order = [i for i, _ in words]
    flags = [keep[i] for i in order]
    # punctuation-only words follow the previous decided word
    last = True
    for j, f in enumerate(flags):
        if f is None:
            flags[j] = last
        else:
            last = f
    # remove short kept islands inside long removed spans
    runs: list[list[int]] = []
    for j, f in enumerate(flags):
        if runs and flags[runs[-1][0]] == f:
            runs[-1].append(j)
        else:
            runs.append([j])
    for r in range(1, len(runs) - 1):
        run = runs[r]
        island = flags[run[0]] and len(run) <= _ISLAND
        if island and len(runs[r - 1]) >= _SPAN and len(runs[r + 1]) >= _SPAN:
            for j in run:
                flags[j] = False
    removed = {order[j]: not f for j, f in enumerate(flags)}

    segs: list[dict[str, Any]] = []
    for i, t in enumerate(tokens):
        if _SEP.fullmatch(t):
            # whitespace inside a removed span stays removed, so the bar is unbroken
            before = removed.get(i - 1, False)
            after = removed.get(i + 1, False)
            gone = before and after
        else:
            gone = removed[i]
        if segs and segs[-1]["removed"] == gone:
            segs[-1]["text"] += t
        else:
            segs.append({"text": t, "removed": gone})
    return segs


def removed_words(segs: list[dict[str, Any]]) -> int:
    return sum(len(s["text"].split()) for s in segs if s["removed"])
