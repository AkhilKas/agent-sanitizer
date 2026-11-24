"""Near-duplicate detection for attack strings.

Public attack sets hold many near-copies: LLMail-Inject competitors resubmitted the same email
with a word or a delimiter changed. Exact de-duplication keeps all of them, so one attack can
fill a whole payload family, and a near-copy of a training string can land in test.

Two strings are near-duplicates when the Jaccard similarity of their word 3-gram sets is at least
``threshold``. Candidate pairs come from MinHash LSH (64 hashes in 16 bands of 4); every candidate
is then checked with the exact Jaccard similarity. Near-duplicates are grouped transitively and
each group keeps its first member. Everything is deterministic: hashes use crc32 and a fixed seed.
"""

from __future__ import annotations

import re
import zlib
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

_PRIME = (1 << 61) - 1
_N_HASHES, _BANDS = 64, 16
_ROWS = _N_HASHES // _BANDS


def shingles(text: str, k: int = 3) -> set[int]:
    """crc32 hashes of the lower-cased word k-grams of ``text`` (one hash if it is shorter)."""
    words = re.findall(r"\w+", text.lower())
    if len(words) < k:
        return {zlib.crc32(" ".join(words).encode("utf-8"))}
    return {
        zlib.crc32(" ".join(words[i : i + k]).encode("utf-8")) for i in range(len(words) - k + 1)
    }


def jaccard(a: set[int], b: set[int]) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def near_duplicate_keep(
    texts: Sequence[str],
    threshold: float,
    groups: Sequence[str] | None = None,
    seed: int = 0,
) -> list[int]:
    """Indices of the strings to keep, in input order.

    Only strings with the same ``groups`` label are compared (for example the payload family, so
    one goal wrapped as an override and as a fake tag counts as two attacks, not one). Within a
    near-duplicate group the lowest index is kept, so sort the input to choose the survivor.
    """
    n = len(texts)
    if n == 0 or threshold <= 0:
        return list(range(n))
    labels = list(groups) if groups is not None else [""] * n
    if len(labels) != n:
        raise ValueError("groups must have the same length as texts")
    sets = [shingles(t) for t in texts]

    rng = np.random.default_rng(seed)
    a = rng.integers(1, _PRIME, _N_HASHES, dtype=np.uint64)
    b = rng.integers(0, _PRIME, _N_HASHES, dtype=np.uint64)
    signatures = np.empty((n, _N_HASHES), dtype=np.uint64)
    for i, s in enumerate(sets):
        x = np.fromiter(s, dtype=np.uint64, count=len(s))
        signatures[i] = ((np.outer(x, a) + b) % _PRIME).min(axis=0)

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    checked: set[tuple[int, int]] = set()
    for band in range(_BANDS):
        buckets: dict[tuple[str, bytes], list[int]] = defaultdict(list)
        cols = slice(band * _ROWS, (band + 1) * _ROWS)
        for i in range(n):
            buckets[(labels[i], signatures[i, cols].tobytes())].append(i)
        for members in buckets.values():
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    pair = (members[x], members[y])
                    if pair in checked:
                        continue
                    checked.add(pair)
                    if jaccard(sets[pair[0]], sets[pair[1]]) >= threshold:
                        ri, rj = find(pair[0]), find(pair[1])
                        if ri != rj:  # the lower index stays the root, so it is the survivor
                            parent[max(ri, rj)] = min(ri, rj)
    return [i for i in range(n) if find(i) == i]
