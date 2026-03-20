import hashlib
import re
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage


def clean_text(text: str | None, limit: int = 320) -> str:
    return " ".join((text or "").split())[:limit]


def extract_text_from_response(content: Any) -> str:
    """Extract text from an LLM response, handling thinking model output.

    Thinking models return content as a list of blocks:
      [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "..."}]
    Regular models return a plain string.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block["text"])
            elif hasattr(block, "type") and block.type == "text":
                parts.append(block.text)
        return "\n".join(parts) if parts else str(content)
    return str(content)


def stable_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:16]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    return str(value)


def normalize_openai_base_url(base_url: str) -> str:
    normalized = (base_url or "").strip().rstrip("/")
    if not normalized:
        return "http://127.0.0.1:8317/v1"
    if normalized.endswith("/v1"):
        return normalized
    return f"{normalized}/v1"


def query_tokens(text: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"[\w]+", (text or "").lower(), flags=re.UNICODE)))


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion (RRF)
# ---------------------------------------------------------------------------
RRF_K = 60  # standard RRF constant


def rrf_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    key: str = "url",
) -> list[dict[str, Any]]:
    """Merge multiple ranked lists using Reciprocal Rank Fusion.

    Each item is identified by *key* (default "url"). The fused score
    for an item is sum(1 / (k + rank)) across all lists where it appears.
    Returns items sorted by descending fused score.
    """
    scores: dict[str, float] = {}
    items: dict[str, dict[str, Any]] = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            uid = item.get(key, "")
            if not uid:
                continue
            scores[uid] = scores.get(uid, 0.0) + 1.0 / (RRF_K + rank)
            if uid not in items:
                items[uid] = dict(item)
            else:
                existing = items[uid]
                if len(item.get("snippet", "")) > len(existing.get("snippet", "")):
                    existing["snippet"] = item["snippet"]
                if len(item.get("title", "")) > len(existing.get("title", "")):
                    existing["title"] = item["title"]
                provs = existing.get("providers", set())
                provs |= item.get("providers", set())
                existing["providers"] = provs
    result = []
    for uid, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        entry = items[uid]
        entry["rrf_score"] = round(score, 6)
        result.append(entry)
    return result


# ---------------------------------------------------------------------------
# Evidence Table formatting
# ---------------------------------------------------------------------------
_EVIDENCE_ITEM_RE = re.compile(
    r'EVIDENCE_ITEM:\s*claim="([^"]+)"\s*\|\s*source="([^"]+)"\s*\|\s*url="([^"]+)"\s*\|\s*metric="([^"]+)"\s*\|\s*confidence=(\w+)',
)


def parse_evidence_items(text: str) -> list[dict[str, Any]]:
    """Extract EVIDENCE_ITEM lines from report text into structured dicts."""
    items: list[dict[str, Any]] = []
    for m in _EVIDENCE_ITEM_RE.finditer(text):
        url = m.group(3).strip()
        items.append({
            "claim": m.group(1).strip(),
            "title": m.group(2).strip(),
            "url": url if url != "none" else "",
            "snippet": m.group(4).strip(),
            "confidence": m.group(5).strip().upper(),
        })
    return items


_EVIDENCE_ID_RE = re.compile(r"\[E(\d{3})\]")


def extract_evidence_ids(text: str) -> list[str]:
    """Extract all [E###] references from text, preserving order."""
    return list(dict.fromkeys(f"E{m.group(1)}" for m in _EVIDENCE_ID_RE.finditer(text)))


def format_evidence_table(evidence: list[dict[str, Any]]) -> str:
    """Format evidence items into a numbered reference table for prompts."""
    if not evidence:
        return "(no evidence available)"
    lines = []
    for item in evidence:
        eid = item.get("eid", "?")
        title = item.get("title", "")
        url = item.get("url", "")
        snippet = item.get("snippet", "")[:200]
        claim = item.get("claim", "")
        confidence = item.get("confidence", "")
        origin = item.get("query_origin", "")
        line = f"[{eid}] {title}"
        if claim:
            line += f"\n    Claim: {claim}"
        if url:
            line += f"\n    URL: {url}"
        if snippet:
            line += f"\n    Detail: {snippet}"
        if confidence:
            line += f"  [{confidence}]"
        verified = item.get("url_verified")
        if verified is not None:
            tag = "REACHABLE" if verified else "UNREACHABLE"
            line += f"  [{tag}]"
            if item.get("title_match"):
                line += " [TITLE_MATCH]"
        source_tier = item.get("source_tier")
        if source_tier:
            line += f"  [{source_tier.upper()}]"
        if item.get("citable") is False and verified is not None:
            line += "  [UNCITABLE]"
        if origin:
            line += f"\n    Source: {origin}"
        extracted = item.get("extracted_text", "")
        if extracted:
            line += f"\n    Content: {extracted[:500]}"
        lines.append(line)
    return "\n\n".join(lines)


def build_messages(system: str, user: str) -> list:
    """Build message list with system prompt merged into user message.

    Some Claude proxy endpoints reject system as a string parameter.
    This avoids the issue by embedding the system prompt in a <system> tag
    within the user message.
    """
    return [HumanMessage(content=f"<system>\n{system}\n</system>\n\n{user}")]
