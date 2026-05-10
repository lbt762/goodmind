"""Derived content indexes for fine-grained workspace collaboration signals."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from src.utils import clean_text, extract_evidence_ids

_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")
_SENTENCE_RE = re.compile(r"[^。！？!?。\n]+[。！？!?.]?")


def build_content_index(
    text: str,
    *,
    target_id: str,
    target_type: str,
    max_blocks: int = 12,
    max_claims: int = 24,
) -> dict[str, Any]:
    """Build a compact block/claim index from reader-facing content."""
    text = str(text or "")
    blocks = _blocks(text, target_id=target_id, target_type=target_type, max_blocks=max_blocks)
    claims = _claims(blocks, max_claims=max_claims)
    return {
        "schema_version": 1,
        "target_type": target_type,
        "target_id": target_id,
        "content_hash": _hash(text),
        "char_count": len(text),
        "block_count": len(blocks),
        "claim_count": len(claims),
        "evidence_ids": extract_evidence_ids(text),
        "blocks": blocks,
        "claims": claims,
    }


def compact_content_index(index: dict[str, Any] | None, *, max_blocks: int = 6, max_claims: int = 8) -> dict[str, Any]:
    if not isinstance(index, dict):
        return {}
    return {
        "content_hash": index.get("content_hash", ""),
        "block_count": index.get("block_count", 0),
        "claim_count": index.get("claim_count", 0),
        "evidence_ids": index.get("evidence_ids", []),
        "blocks": (index.get("blocks", []) or [])[:max_blocks],
        "claims": (index.get("claims", []) or [])[:max_claims],
    }


def _blocks(
    text: str,
    *,
    target_id: str,
    target_type: str,
    max_blocks: int,
) -> list[dict[str, Any]]:
    raw_blocks = [
        item.strip()
        for item in _PARAGRAPH_SPLIT_RE.split(text)
        if item.strip()
    ]
    if not raw_blocks and text.strip():
        raw_blocks = [text.strip()]
    blocks: list[dict[str, Any]] = []
    line_cursor = 1
    for index, block in enumerate(raw_blocks[:max_blocks], start=1):
        line_count = max(1, block.count("\n") + 1)
        eids = extract_evidence_ids(block)
        block_id = f"{target_id}#b{index:03d}"
        blocks.append({
            "id": block_id,
            "target_type": target_type,
            "target_id": target_id,
            "ordinal": index,
            "line_start": line_cursor,
            "line_end": line_cursor + line_count - 1,
            "hash": _hash(block),
            "summary": clean_text(block, 260),
            "evidence_ids": eids,
            "has_citation": bool(eids),
        })
        line_cursor += line_count + 1
    return blocks


def _claims(blocks: list[dict[str, Any]], *, max_claims: int) -> list[dict[str, Any]]:
    claims: list[dict[str, Any]] = []
    for block in blocks:
        summary = str(block.get("summary") or "")
        sentences = [m.group(0).strip() for m in _SENTENCE_RE.finditer(summary)]
        if not sentences:
            sentences = [summary]
        for sentence in sentences:
            if not _is_claim_like(sentence):
                continue
            claim_id = f"{block.get('id')}#c{len(claims) + 1:03d}"
            claims.append({
                "id": claim_id,
                "block_id": block.get("id", ""),
                "target_id": block.get("target_id", ""),
                "summary": clean_text(sentence, 220),
                "evidence_ids": extract_evidence_ids(sentence) or block.get("evidence_ids", []),
                "confidence": "medium",
            })
            if len(claims) >= max_claims:
                return claims
    return claims


def _is_claim_like(text: str) -> bool:
    clean = clean_text(text, 500)
    if len(clean) < 30:
        return False
    if extract_evidence_ids(clean):
        return True
    if re.search(r"\d|%|20\d{2}|19\d{2}", clean):
        return True
    lowered = clean.lower()
    return any(marker in lowered for marker in (
        "shows",
        "found",
        "reports",
        "because",
        "therefore",
        "should",
        "must",
        "risk",
        "trade-off",
    ))


def _hash(text: str) -> str:
    return hashlib.sha1(str(text or "").encode("utf-8")).hexdigest()[:16]
