import hashlib
import re
import sys
import asyncio
from datetime import datetime, timezone
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.messages import HumanMessage


def clean_text(text: str | None, limit: int = 320) -> str:
    return " ".join((text or "").split())[:limit]


def count_words(text: str) -> int:
    """CJK-aware word count: each CJK character = 1 word, plus English words."""
    cjk = sum(
        1 for c in text
        if '\u4e00' <= c <= '\u9fff'
        or '\u3040' <= c <= '\u30ff'
        or '\uac00' <= c <= '\ud7af'
    )
    ascii_words = len(re.findall(r'[a-zA-Z0-9]+', text))
    return cjk + ascii_words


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
    if isinstance(value, set):
        return [json_safe(v) for v in sorted(value, key=lambda item: str(item))]
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return str(value)


def normalize_openai_base_url(base_url: str) -> str:
    normalized = (base_url or "").strip().rstrip("/")
    if not normalized:
        raise ValueError(
            "OpenAI base_url is empty. Set the corresponding *_BASE_URL env var "
            "in .env (e.g. OPENAI_BASE_URL=https://your-proxy/v1)."
        )
    if normalized.endswith("/v1"):
        return normalized
    return f"{normalized}/v1"


def is_provider_fallback_error(exc: Exception) -> bool:
    """Return true when a provider failure should try another configured LLM.

    Some OpenAI-compatible distributors report unavailable models/channels as
    HTTP 503 InternalServerError. Retrying the same model does not help, but a
    stage-level fallback often can continue the run.
    """
    text = f"{type(exc).__name__}: {exc}".lower()
    status_code = getattr(exc, "status_code", None)
    if status_code in (408, 409, 429, 500, 502, 503, 504, 529):
        return True
    return any(
        marker in text
        for marker in (
            "apiconnectionerror",
            "api connection",
            "connection error",
            "internalservererror",
            "ratelimiterror",
            "timeout",
            "timed out",
            "temporarily unavailable",
            "service unavailable",
            "upstream",
            "model_not_found",
            "model not found",
            "no available channel",
            "no such model",
            "rate limit",
            "502",
            "503",
            "504",
            "529",
        )
    )


async def ainvoke_with_stage_fallbacks(
    *,
    primary: Callable[[], Awaitable[Any]],
    fallback_factory: Callable[[Any], Awaitable[Any]],
    registry: Any,
    stage: str,
    provider: str,
    attempts: int = 3,
    retry_base_seconds: int = 4,
    log_prefix: str | None = None,
) -> Any:
    """Retry a primary provider, then try capability-ranked stage fallbacks."""
    last_err: Exception | None = None
    for attempt in range(attempts):
        try:
            return await primary()
        except Exception as exc:
            if not is_provider_fallback_error(exc):
                raise
            last_err = exc
            if attempt < attempts - 1:
                wait = retry_base_seconds * (2 ** attempt)
                if log_prefix:
                    print(
                        f"[WARN] {log_prefix}: provider error, retrying in {wait}s...",
                        file=sys.stderr,
                        flush=True,
                    )
                await asyncio.sleep(wait)

    if log_prefix:
        print(
            f"[WARN] {log_prefix}: primary {provider} failed, trying fallbacks",
            file=sys.stderr,
            flush=True,
        )
    for fallback_name, fallback_llm in registry.get_fallback_chain(stage, exclude=provider):
        try:
            if log_prefix:
                print(
                    f"[INFO] {log_prefix}: trying {fallback_name}",
                    file=sys.stderr,
                    flush=True,
                )
            return await fallback_factory(fallback_llm)
        except Exception as exc:
            last_err = exc
            if not is_provider_fallback_error(exc):
                continue
            continue

    if last_err is not None:
        raise last_err
    raise RuntimeError(f"No fallback provider available for stage '{stage}'")


def _has_cjk(text: str) -> bool:
    return any('\u4e00' <= c <= '\u9fff' for c in text)


def query_tokens(text: str) -> list[str]:
    """Extract meaningful tokens from a query for relevance scoring.

    Uses jieba word segmentation for Chinese text, standard regex for English.
    Mixed text (Chinese + English) is handled by segmenting the whole string
    so cross-language terms stay intact.
    Single-char tokens are excluded — too common to be meaningful signals.
    """
    if not text:
        return []

    if _has_cjk(text):
        try:
            import jieba
            # cut_for_search mode adds bigrams on top of normal segmentation,
            # which improves recall for compound terms.
            words = list(jieba.cut_for_search(text.lower()))
            return list(dict.fromkeys(w for w in words if len(w) >= 2 and w.strip()))
        except ImportError:
            # jieba not available: fall back to bigram splitting
            raw = re.findall(r"[\w]+", text.lower(), flags=re.UNICODE)
            tokens: list[str] = []
            for tok in raw:
                if len(tok) >= 2:
                    tokens.append(tok)
                    if not tok.isascii():
                        for i in range(len(tok) - 1):
                            tokens.append(tok[i:i+2])
            return list(dict.fromkeys(tokens))

    # Pure ASCII / Latin text
    return list(dict.fromkeys(
        t for t in re.findall(r"[\w]+", text.lower())
        if len(t) >= 2
    ))


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion (RRF)
# ---------------------------------------------------------------------------
# Standard RRF damping constant. Higher K reduces the influence of high-ranked
# items, making fusion more uniform. 60 is the standard from Cormack et al.
RRF_K = 60


def _string_set(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        return {value}
    try:
        return {str(item) for item in value}
    except TypeError:
        return {str(value)}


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
                provs = _string_set(existing.get("providers"))
                provs.update(_string_set(item.get("providers")))
                existing["providers"] = provs
    result = []
    for uid, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        entry = items[uid]
        if "providers" in entry:
            entry["providers"] = sorted(_string_set(entry.get("providers")))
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


def _format_evidence_item_full(item: dict[str, Any]) -> str:
    """Format a single evidence item with all fields (for citation-critical nodes).

    extracted_text is only included when title_match=True (page content matches
    the claimed title). When title_match=False, extracted_text is typically from
    a wrong page (redirects, paywalls) and would mislead downstream LLMs.
    """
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
    # Only include extracted_text when title actually matches page content
    if item.get("title_match"):
        extracted = item.get("extracted_text", "")
        if extracted:
            line += f"\n    Content: {extracted[:150]}"
    return line


def _format_evidence_item_compact(item: dict[str, Any]) -> str:
    """Format a single evidence item compactly (eid + title + snippet prefix)."""
    eid = item.get("eid", "?")
    title = item.get("title", "")
    snippet = (item.get("snippet") or item.get("claim") or "")[:80]
    line = f"[{eid}] {title}"
    if snippet:
        line += f" — {snippet}"
    return line


def format_evidence_table(evidence: list[dict[str, Any]], max_items: int = 300) -> str:
    """Format evidence items into a numbered reference table for prompts.

    Args:
        evidence: List of evidence items
        max_items: Maximum items to format (default 300, prevents hang on huge tables)
    """
    if not evidence:
        return "(no evidence available)"
    if len(evidence) > max_items:
        import sys
        print(f"[WARN] format_evidence_table: truncating {len(evidence)} items to {max_items}", file=sys.stderr)
        evidence = evidence[:max_items]
    return "\n\n".join(_format_evidence_item_full(item) for item in evidence)


def format_evidence_compact(evidence: list[dict[str, Any]]) -> str:
    """Format evidence items compactly — eid + title + short snippet only.

    ~3-4x smaller than full format. Use for nodes that need awareness
    of available evidence but not detailed claim/URL/content fields.
    """
    if not evidence:
        return "(no evidence available)"
    return "\n".join(_format_evidence_item_compact(item) for item in evidence)


def format_evidence_split(
    evidence: list[dict[str, Any]],
    cited_eids: set[str],
) -> str:
    """Two-tier evidence formatting: full detail for cited, compact for uncited.

    This saves ~60% tokens compared to full-detail for all items, while still
    letting review nodes verify cited evidence in depth and spot uncited items
    that should have been referenced.
    """
    if not evidence:
        return "(no evidence available)"
    cited_lines: list[str] = []
    uncited_lines: list[str] = []
    for item in evidence:
        eid = item.get("eid", "")
        if eid in cited_eids:
            cited_lines.append(_format_evidence_item_full(item))
        else:
            uncited_lines.append(_format_evidence_item_compact(item))
    parts: list[str] = []
    if cited_lines:
        parts.append("### Cited Evidence (full detail)\n" + "\n\n".join(cited_lines))
    if uncited_lines:
        parts.append("### Uncited Evidence (available for coverage)\n" + "\n".join(uncited_lines))
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# JSON extraction from LLM responses (shared by finalizer + meta_planner)
# ---------------------------------------------------------------------------
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL)
_THINK_TAG_RE = re.compile(r"<think(?:ing)?>\s*.*?\s*</think(?:ing)?>", re.DOTALL)


def extract_json_from_response(text: str) -> str:
    """Extract JSON from LLM response, stripping code fences and <think> tags."""
    m = _JSON_FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    # Handle truncated code fence (opening ``` without closing)
    open_fence = re.search(r"```(?:json)?\s*\n?", text)
    if open_fence:
        text = text[open_fence.end():]
    text = _THINK_TAG_RE.sub("", text).strip()
    return text


# ---------------------------------------------------------------------------
# Report text helpers (shared by analyst, planner, reviewer)
# ---------------------------------------------------------------------------


def build_all_reports_text(state: dict[str, Any]) -> str:
    """Build combined report text from the reports list."""
    parts = []
    for r in state.get("reports", []):
        name = r.get("perspective", "Report")
        text = r.get("text", "")
        parts.append(f"## {name} Report\n{text}")
    return "\n\n".join(parts)


def extract_agent_text(messages: list, min_length: int = 200) -> str:
    """Extract the final substantial text from a ReAct agent's message history.

    Walks backwards through messages to find the last AI message
    longer than min_length characters.
    """
    for msg in reversed(messages):
        content = getattr(msg, "content", "")
        if isinstance(content, list):
            parts = [
                b.get("text", "") if isinstance(b, dict) else str(b)
                for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            ]
            content = "\n".join(parts)
        if isinstance(content, str) and len(content) > min_length:
            return content
    # Fallback: return last message's content regardless of length
    if messages:
        return extract_text_from_response(getattr(messages[-1], "content", ""))
    return ""


def build_messages(system: str, user: str) -> list:
    """Build message list with system prompt merged into a single HumanMessage.

    Why not use SystemMessage? Some third-party Claude proxy endpoints reject
    the `system` parameter when passed as a separate message. Embedding it
    in a <system> XML tag within the user message works universally.
    """
    return [HumanMessage(content=f"<system>\n{system}\n</system>\n\n{user}")]
