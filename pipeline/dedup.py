"""Two-layer deduplication.

Layer 1 — exact: canonical URL + SHA-1 content fingerprint.
Layer 2 — near-duplicate: MinHash + LSH (banded signature index) over
          character 4-grams. Pure-Python implementation; no external deps,
          deterministic across runs.

Cross-source reposts (same article on several portals) are caught by the
near-dup layer because their titles/leads share most shingles.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from urllib.parse import parse_qsl, urlencode, urlparse, urlunsplit

# Large Mersenne prime for universal hashing (a*h + b) % p
_MERSENNE = (1 << 61) - 1
_NUM_PERM = 64
_BANDS = 16
_ROWS = _NUM_PERM // _BANDS  # 4
_JACCARD_THRESHOLD = 0.5  # ~ (1/bands)^(1/rows) knee of the S-curve

_TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "fbclid", "gclid", "spm", "share_token", "share_from", "from",
}


def canonical_url(url: str) -> str:
    """Lowercase host, drop fragment and tracking params, sort remaining params."""
    p = urlparse((url or "").strip())
    netloc = p.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    query = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True) if k.lower() not in _TRACKING_PARAMS]
    query.sort()
    path = re.sub(r"/+$", "", p.path) or "/"
    return urlunsplit((p.scheme.lower() or "https", netloc, path, urlencode(query), ""))


def content_fingerprint(text: str) -> str:
    norm = re.sub(r"\s+", "", (text or "").lower())
    return hashlib.sha1(norm.encode("utf-8", "ignore")).hexdigest()


def _shingles(text: str, k: int = 4) -> set[str]:
    text = re.sub(r"[\s\W_]+", "", text.lower())
    if len(text) < k:
        return {text} if text else set()
    return {text[i : i + k] for i in range(len(text) - k + 1)}


class MinHash:
    """Signature of ``_NUM_PERM`` minima under universal hash permutations."""

    __slots__ = ("values",)

    def __init__(self, text: str) -> None:
        sig = [_MERSENNE] * _NUM_PERM
        for sh in _shingles(text):
            h = int.from_bytes(hashlib.sha1(sh.encode("utf-8")).digest()[:8], "big")
            for i in range(_NUM_PERM):
                # deterministic pseudo-permutations
                a = (i + 1) * 0x9E3779B97F4A7C15 % _MERSENNE or 1
                b = (i + 1) * 0xBF58476D1CE4E5B9 % _MERSENNE
                v = (a * h + b) % _MERSENNE
                if v < sig[i]:
                    sig[i] = v
        self.values = tuple(sig)

    @staticmethod
    def similarity(x: MinHash, y: MinHash) -> float:
        if len(x.values) != len(y.values):
            raise ValueError("signature length mismatch")
        same = sum(1 for a, b in zip(x.values, y.values, strict=True) if a == b)
        return same / len(x.values)


class DedupIndex:
    """Streaming dedup: call :meth:`is_duplicate` per record, it registers on the fly."""

    def __init__(self, jaccard_threshold: float = _JACCARD_THRESHOLD) -> None:
        self.jaccard_threshold = jaccard_threshold
        self._urls: set[str] = set()
        self._fps: set[str] = set()
        self._buckets: dict[tuple[int, bytes], list[MinHash]] = defaultdict(list)
        self.stats = {"seen": 0, "exact_url": 0, "exact_content": 0, "near_dup": 0}

    def _bands_of(self, sig: MinHash) -> list[tuple[int, bytes]]:
        keys = []
        for band in range(_BANDS):
            chunk = sig.values[band * _ROWS : (band + 1) * _ROWS]
            keys.append((band, bytes(v & 0xFF for v in chunk)))
        return keys

    def is_duplicate(self, url: str, text: str) -> tuple[bool, str]:
        """Returns ``(is_dup, reason)`` and registers the item when it is new."""
        self.stats["seen"] += 1
        curl = canonical_url(url)
        if curl in self._urls:
            self.stats["exact_url"] += 1
            return True, "exact_url"
        fp = content_fingerprint(text)
        if fp in self._fps:
            self.stats["exact_content"] += 1
            return True, "exact_content"

        sig = MinHash(text)
        candidates: set[int] = set()
        cand_sigs: list[MinHash] = []
        for key in self._bands_of(sig):
            for other in self._buckets.get(key, ()):
                if id(other) not in candidates:
                    candidates.add(id(other))
                    cand_sigs.append(other)
        for other in cand_sigs:
            if MinHash.similarity(sig, other) >= self.jaccard_threshold:
                self.stats["near_dup"] += 1
                return True, "near_dup"

        self._urls.add(curl)
        self._fps.add(fp)
        for key in self._bands_of(sig):
            self._buckets[key].append(sig)
        return False, "new"
