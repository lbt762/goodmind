"""Context budget management — prevent context overload degradation.

Key insight (Horthy 2026): LLM performance degrades significantly when
context utilization exceeds ~40%. This module provides tools to estimate
token usage, compress inputs, and keep prompts in the "smart zone".
"""

from __future__ import annotations

from typing import Any

# Rough token estimation for mixed CJK+English text.
# CJK ≈ 1-2 chars/token, English ≈ 4 chars/token; 3 is a safe average.
CHARS_PER_TOKEN = 3

# Fallback context window when provider is unknown.
DEFAULT_CONTEXT_WINDOW = 128_000

# Maximum context utilization before LLM quality degrades.
# Research pipelines need ~70% for evidence sets; coding agents use ~40%.
SMART_ZONE_RATIO = 0.70

# Global run logger (set by main.py)
_CURRENT_RUN_LOGGER = None


def set_current_run_logger(logger: Any) -> None:
    """Set the global run logger for the current execution."""
    global _CURRENT_RUN_LOGGER
    _CURRENT_RUN_LOGGER = logger


def get_current_run_logger() -> Any:
    """Get the global run logger (returns None if not set)."""
    return _CURRENT_RUN_LOGGER


def _get_context_window(provider_name: str) -> int | None:
    """Read context window from ProviderRegistry (providers.json source of truth).

    Returns None if not configured (user didn't fill context_window).
    """
    try:
        from src.agents.providers import get_registry
        window = get_registry().get_context_window(provider_name)
        # If window is the default fallback (128000) and user didn't configure it,
        # treat as unconfigured. Check if it's explicitly set in providers.json.
        return window if window != 128_000 or _is_explicitly_configured(provider_name) else None
    except Exception:
        return None


def _is_explicitly_configured(provider_name: str) -> bool:
    """Check if context_window is explicitly configured for this provider."""
    try:
        from src.agents.providers import get_registry
        registry = get_registry()
        # If the window is not the default, it's explicitly configured
        return registry._context_windows.get(provider_name, 128_000) != 128_000
    except Exception:
        return False


def estimate_tokens(text: str) -> int:
    """Rough token count estimate for mixed CJK+English text."""
    return max(1, len(text) // CHARS_PER_TOKEN)


def check_budget(
    prompt_text: str,
    provider_name: str = "gpt",
    target_ratio: float = SMART_ZONE_RATIO,
) -> dict[str, Any]:
    """Check if prompt fits within the smart zone of the provider's context window.

    If context_window is not configured, returns ok=True (skip budget check).

    Returns:
        {"ok": bool, "tokens": int, "limit": int, "ratio": float, "overflow": int}
    """
    window = _get_context_window(provider_name)
    if window is None:
        # User didn't configure context_window, skip budget check
        return {
            "ok": True,
            "tokens": 0,
            "limit": 0,
            "ratio": 0.0,
            "overflow": 0,
        }

    tokens = estimate_tokens(prompt_text)
    limit = int(window * target_ratio)
    ratio = tokens / window if window else 0
    return {
        "ok": tokens <= limit,
        "tokens": tokens,
        "limit": limit,
        "ratio": round(ratio, 3),
        "overflow": max(0, tokens - limit),
    }


def trim_evidence_table(
    evidence_text: str,
    max_tokens: int,
) -> str:
    """Trim evidence table to fit within token budget.

    Strategy: keep items from the start (highest relevance, lowest EID numbers)
    and truncate when budget is exceeded.
    """
    if estimate_tokens(evidence_text) <= max_tokens:
        return evidence_text

    lines = evidence_text.split("\n\n")
    kept: list[str] = []
    total = 0
    for block in lines:
        block_tokens = estimate_tokens(block)
        if total + block_tokens > max_tokens:
            break
        kept.append(block)
        total += block_tokens

    if kept:
        kept.append(f"\n... ({len(lines) - len(kept)} evidence items truncated for context budget)")
    return "\n\n".join(kept)


def compact_report(report_text: str, max_chars: int = 2000) -> str:
    """Compress a report to a target length by keeping headings + evidence sentences.

    Strategy: split into sentences, prioritize headings and evidence-cited
    sentences, fill remaining budget with opening sentences of paragraphs.
    This is fast and deterministic (no LLM needed).
    """
    if len(report_text) <= max_chars:
        return report_text

    import re
    # Split into sentences (handles Chinese 。 and English .)
    sentences = re.split(r"(?<=[。.!?！？\n])\s*", report_text)

    headings: list[str] = []
    evidence_sents: list[str] = []
    other_sents: list[str] = []

    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if s.startswith("#"):
            headings.append(s)
        elif "[E" in s and "]" in s:
            evidence_sents.append(s)
        elif s.startswith("EVIDENCE_ITEM:") or s.startswith("TUPLE:"):
            evidence_sents.append(s)
        else:
            other_sents.append(s)

    # Build output: headings first, then evidence, then fill with others
    kept: list[str] = list(headings)
    total = sum(len(s) for s in kept)

    for s in evidence_sents:
        if total + len(s) > max_chars:
            break
        kept.append(s)
        total += len(s)

    for s in other_sents:
        if total + len(s) > max_chars:
            break
        kept.append(s)
        total += len(s)

    return "\n".join(kept)


def compact_reports_for_downstream(
    reports: list[dict[str, Any]],
    max_chars_per_report: int = 2000,
) -> str:
    """Build compacted reports text for downstream nodes (deep_analysis, draft).

    Each report is compressed to max_chars_per_report, preserving headings
    and evidence-cited sentences.
    """
    parts: list[str] = []
    for r in reports:
        name = r.get("perspective", "Report")
        text = r.get("text", "")
        compacted = compact_report(text, max_chars_per_report)
        parts.append(f"## {name} Report (compacted)\n{compacted}")
    return "\n\n".join(parts)
