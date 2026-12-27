"""Exact and near-duplicate fingerprints for cleaned document bodies."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from heapq import nsmallest
from typing import Any

from src.document_text import QUANTITY_RE

_TOKEN_RE = re.compile(r"[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+")
_NUMBER_RE = re.compile(r"[+\-−]?\d+(?:[.,]\d+)*(?:[eE][+\-]?\d+)?")
_SAMPLE_SIZE = 128
_MIN_TOKENS = 80
_NEAR_SIMILARITY = 0.88


def document_fingerprint(text: str, *, preserve_layout: bool = False) -> str:
    """Serialize a compact bottom-k sketch of 4-token shingles plus exact hashes."""
    normalized = text if preserve_layout else " ".join(text.split())
    if not normalized:
        return ""
    tokens = _TOKEN_RE.findall(normalized.casefold())
    sample = []
    if not preserve_layout and len(tokens) >= _MIN_TOKENS:
        shingles = {
            hashlib.blake2b(" ".join(parts).encode(), digest_size=8).hexdigest()
            for parts in zip(tokens, tokens[1:], tokens[2:], tokens[3:])
        }
        sample = nsmallest(_SAMPLE_SIZE, shingles)
    quantities = [
        match["number"] + match["unit"] for match in QUANTITY_RE.finditer(normalized)
    ]
    # Require matching reported numbers and quantities before treating close text as a copy.
    facts = _NUMBER_RE.findall(normalized) + quantities
    return json.dumps([
        hashlib.sha256(normalized.encode()).hexdigest(),
        hashlib.sha256("\n".join(facts).encode()).hexdigest(),
        sample,
    ], separators=(",", ":"))


@dataclass(frozen=True)
class _Fingerprint:
    digest: str
    facts: str
    sample: frozenset[str]

    @classmethod
    def parse(cls, value: str) -> _Fingerprint | None:
        try:
            digest, facts, sample = json.loads(value)
            if isinstance(digest, str) and isinstance(facts, str) and isinstance(sample, list):
                return cls(digest, facts, frozenset(sample))
        except (TypeError, ValueError):
            pass
        return None


class FingerprintIndex:
    """Compare the same group of document signatures before embedding or summarizing."""

    def __init__(self, values: Iterable[str] = ()) -> None:
        self._digests: set[str] = set()
        self._by_facts: dict[str, list[frozenset[str]]] = {}
        for value in values:
            self.add(value)

    def add(self, value: str) -> None:
        entry = _Fingerprint.parse(value)
        if entry is None or entry.digest in self._digests:
            return
        self._digests.add(entry.digest)
        if entry.sample:
            self._by_facts.setdefault(entry.facts, []).append(entry.sample)

    def contains(self, value: str) -> bool:
        entry = _Fingerprint.parse(value)
        if entry is None:
            return False
        if entry.digest in self._digests:
            return True
        if entry.sample:
            for candidate in self._by_facts.get(entry.facts, ()):
                union_sample = nsmallest(_SAMPLE_SIZE, entry.sample | candidate)
                common = entry.sample & candidate
                if sum(digest in common for digest in union_sample) / len(union_sample) >= _NEAR_SIMILARITY:
                    return True
        return False


def chroma_document_fingerprints(collection: Any, group: str) -> list[str]:
    result = collection.get(where={"document_group": group}, include=["metadatas"])
    return [
        meta["document_fingerprint"] for meta in (result["metadatas"] or [])
        if meta and meta.get("document_fingerprint")
    ]


def web_document_metadata(entry: dict[str, Any], extracted: str) -> dict[str, str]:
    """Stamp real page content, keeping search snippets outside document deduplication."""
    fingerprint = entry.get("document_fingerprint") or document_fingerprint(extracted)
    if not fingerprint:
        return {}
    return {"document_group": "web", "document_fingerprint": fingerprint}


def unique_web_items(
    items: Iterable[dict[str, Any]], known: Iterable[str] = (),
) -> list[dict[str, Any]]:
    index = FingerprintIndex(known)
    unique = []
    for item in items:
        fingerprint = item.get("metadata", {}).get("document_fingerprint", "")
        if not index.contains(fingerprint):
            index.add(fingerprint)
            unique.append(item)
    return unique
