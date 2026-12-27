"""Structure-aware semantic boundaries for RAG documents."""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from src.document_text import TABLE_RE

logger = logging.getLogger(__name__)
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
_MIN_TOPIC_CHARS = 150
_TARGET_UNIT_CHARS = 240
_HEADING = re.compile(r"^(#{1,6})[ \t]+\S[^\n]*$", re.M)
_FENCE = re.compile(r"^[ \t]{0,3}(?P<fence>\x60{3,}|~{3,})[^\n]*\n.*?(?:^[ \t]{0,3}(?P=fence)[ \t]*$|\Z)", re.M | re.S)
_FIGURE = re.compile(
    r"^(?:\[Figure(?:[^\]\n]*)\]|(?:Figure|Fig\.?|图)\s*\d)[^\n]*"
    r"(?:\n(?![ \t]*(?:\n|$)|#|\||\[Figure)[^\n]*)*"
    r"(?:\n\n\[Figure OCR\][^\n]*)?",
    re.I | re.M,
)
_TABLE_CAPTION = re.compile(r"(?im)^(?:\[Table\]|Table\s+\d|表\s*\d)[^\n]*\s*\Z")
_PARAGRAPH = re.compile(r"\n[ \t]*\n+")
_SENTENCE_END = re.compile(
    r"(?P<punct>[。！？]+[”’」』】）》）]*|[.!?]+[\"'”’)\]]*(?=\s|$))(?P<space>[ \t\n]*)"
)
_ABBREVIATION = re.compile(r"(?:\b(?:Fig|Eq|Sec|Ref|Dr|Prof|vs|al)|\be\.g|\bi\.e)\.$", re.I)

EmbedDocuments = Callable[[list[str]], list[list[float]]]


@dataclass(frozen=True)
class _Part:
    kind: str
    text: str
    heading: str
    caption: str = ""


@dataclass(frozen=True)
class _Unit:
    text: str
    separator: str


def _parts(text: str) -> Iterator[_Part]:
    events = sorted(
        (match.start(), kind, match)
        for kind, pattern in (("heading", _HEADING), ("code", _FENCE), ("table", TABLE_RE), ("figure", _FIGURE))
        for match in pattern.finditer(text)
    )
    headings: list[tuple[int, str]] = []
    cursor = 0
    for start, kind, match in events:
        if start < cursor:
            continue
        heading = "\n".join(value for _, value in headings)
        prose = text[cursor:start].strip()
        caption = ""
        if kind == "table" and (label := _TABLE_CAPTION.search(prose)):
            caption = label[0].strip()
            prose = prose[:label.start()].rstrip()
        if prose:
            yield _Part("prose", prose, heading)
        if kind == "heading":
            level = len(match[1])
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, match[0]))
        else:
            yield _Part(kind, match[0].strip(), heading, caption)
        cursor = match.end()
    if trailing := text[cursor:].strip():
        yield _Part("prose", trailing, "\n".join(value for _, value in headings))


def _sentences(paragraph: str) -> Iterator[_Unit]:
    start = 0
    separator = "\n\n"
    for match in _SENTENCE_END.finditer(paragraph):
        end = match.end("punct")
        if _ABBREVIATION.search(paragraph[max(start, end - 12):end]):
            continue
        yield _Unit(paragraph[start:end], separator)
        start = match.end()
        separator = match["space"]
    if start < len(paragraph):
        yield _Unit(paragraph[start:], separator)


def _cap_unit(unit: _Unit, limit: int) -> Iterator[_Unit]:
    text = unit.text
    separator = unit.separator
    while len(text) > limit:
        space = max(text.rfind(" ", limit // 2, limit + 1), text.rfind("\n", limit // 2, limit + 1))
        cut = space if space > 0 else limit
        yield _Unit(text[:cut], separator)
        separator = text[cut] if space > 0 else ""
        text = text[cut + bool(separator):]
    if text:
        yield _Unit(text, separator)


def _units(text: str, limit: int) -> list[_Unit]:
    units = []
    for paragraph in _PARAGRAPH.split(text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= min(_TARGET_UNIT_CHARS, limit):
            units.append(_Unit(paragraph, "\n\n"))
            continue
        pending = _Unit("", "\n\n")
        for sentence in _sentences(paragraph):
            for part in _cap_unit(sentence, limit):
                if pending.text and len(pending.text) + len(part.separator) + len(part.text) > _TARGET_UNIT_CHARS:
                    units.append(pending)
                    pending = _Unit("", part.separator)
                pending = _Unit(
                    pending.text + (part.separator if pending.text else "") + part.text,
                    pending.separator,
                )
        if pending.text:
            units.append(pending)
    return units


def _cosines(units: list[_Unit], embed: EmbedDocuments | None) -> list[float]:
    if embed is None or len(units) < 2 or sum(len(unit.text) for unit in units) < 2 * _MIN_TOPIC_CHARS:
        return []
    try:
        vectors = embed([unit.text for unit in units])
        if len(vectors) != len(units):
            raise ValueError("Embedding count does not match text unit count")
        similarities = []
        for a, b in zip(vectors, vectors[1:]):
            divisor = math.hypot(*a) * math.hypot(*b)
            similarities.append(sum(x * y for x, y in zip(a, b)) / divisor if divisor else 1.0)
        return similarities
    except Exception as exc:
        logger.warning("Semantic embeddings unavailable, using structural chunk boundaries: %s", type(exc).__name__)
        return []


def _changed_topic(similarities: list[float], index: int, *, paragraph_boundary: bool) -> bool:
    if not similarities:
        return False
    score = similarities[index]
    neighbors = similarities[max(0, index - 1):index] + similarities[index + 1:index + 2]
    return score < (0.58 if paragraph_boundary else 0.52) or (
        score < 0.72 and bool(neighbors) and min(neighbors) - score >= 0.13
    )


def _render(units: list[_Unit]) -> str:
    return units[0].text + "".join(unit.separator + unit.text for unit in units[1:])


def _overlap(units: list[_Unit], following: _Unit, limit: int) -> list[_Unit]:
    budget = min(CHUNK_OVERLAP, limit - len(following.text) - len(following.separator))
    tail = []
    for unit in reversed(units):
        if len(unit.text) + len(unit.separator) > budget:
            break
        tail.append(unit)
        budget -= len(unit.text) + len(unit.separator)
    return tail[::-1]


def _prose_chunks(text: str, limit: int, embed: EmbedDocuments | None) -> Iterator[str]:
    units = _units(text, limit)
    if not units:
        return
    similarities = _cosines(units, embed)
    remaining = sum(len(unit.text) for unit in units)
    fresh = 0
    current: list[_Unit] = []
    size = 0
    for index, unit in enumerate(units):
        semantic_boundary = (
            current and fresh >= _MIN_TOPIC_CHARS and remaining >= _MIN_TOPIC_CHARS
            and _changed_topic(similarities, index - 1, paragraph_boundary=bool(_PARAGRAPH.search(unit.separator)))
        )
        if current and (semantic_boundary or size + len(unit.separator) + len(unit.text) > limit):
            yield _render(current)
            current = [] if semantic_boundary else _overlap(current, unit, limit)
            size = len(_render(current)) if current else 0
            fresh = 0
        size += len(unit.text) + (len(unit.separator) if current else 0)
        current.append(unit)
        fresh += len(unit.text)
        remaining -= len(unit.text)
    if current:
        yield _render(current)


def _table_chunks(text: str, limit: int) -> Iterator[str]:
    header, separator, *rows = text.splitlines()
    heading = f"{header}\n{separator}"
    current = heading
    for row in rows:
        if current != heading and len(current) + len(row) + 1 > limit:
            yield current
            current = heading
        current += f"\n{row}"
    yield current


def split_document(
    text: str, embed: EmbedDocuments | None = None, *, preserve_layout: bool = False,
) -> list[str]:
    """Keep hard document boundaries and split prose at coherent topic intervals."""
    if not text.strip():
        return []
    if preserve_layout:
        chunks = []
        current = ""
        for line in text.splitlines(keepends=True):
            if current and len(current) + len(line) > CHUNK_SIZE:
                chunks.append(current)
                current = ""
            current += line
        return chunks + ([current] if current else [])
    chunks = []
    for part in _parts(text):
        context = "\n\n".join(filter(None, (part.heading, part.caption)))
        limit = max(1, CHUNK_SIZE - (len(context) + 2 if context else 0))
        if part.kind == "prose":
            bodies = _prose_chunks(part.text, limit, embed)
        elif part.kind == "table":
            bodies = _table_chunks(part.text, limit)
        else:
            bodies = iter((part.text,))
        chunks.extend(f"{context}\n\n{body}" if context else body for body in bodies)
    return chunks or [text.strip()]


def chunk_web_items(
    items: list[dict[str, Any]], embed: EmbedDocuments | None = None,
) -> list[dict[str, Any]]:
    """Prepare individually searchable, verbatim chunks of deduplicated web documents."""
    chunks = []
    for item in items:
        body = item["text"]
        metadata = item["metadata"]
        title = metadata.get("title", "")
        url = metadata.get("url", "")
        version = hashlib.sha256(body.encode()).hexdigest()[:16]
        document_id = f"{item['id']}-{version}"
        for index, chunk in enumerate(split_document(body, embed)):
            provenance = {**metadata, "chunk_index": index, "document_id": document_id}
            if index:
                provenance.pop("document_group", None)
                provenance.pop("document_fingerprint", None)
            chunks.append({
                "id": f"{document_id}_chunk_{index}",
                "text": "\n\n".join(filter(None, (title, chunk, f"URL: {url}" if url else ""))),
                "metadata": provenance,
            })
    return chunks
