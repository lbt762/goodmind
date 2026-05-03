"""Draft quality gate — programmatic pre-check before self_refine.

Catches structural issues (word count, citation density, missing sections)
BEFORE spending tokens on LLM-based self_refine. Fails fast on junk drafts.
"""

from __future__ import annotations

import re
from typing import Any

from src.utils import count_words, extract_evidence_ids

# Thresholds
MIN_DRAFT_WORDS = 4000
MIN_DRAFT_EIDS = 10
MIN_DRAFT_SECTIONS = 4  # headings starting with ##

# Maximum retries before accepting whatever draft we have
MAX_DRAFT_RETRIES = 1


def _check_draft(draft: str) -> dict[str, Any]:
    """Run programmatic quality checks on draft text.

    Returns dict with check results and an overall pass/fail.
    """
    words = count_words(draft)
    eids = extract_evidence_ids(draft)
    sections = len(re.findall(r"^## ", draft, re.MULTILINE))

    checks = {
        "words": words,
        "words_ok": words >= MIN_DRAFT_WORDS,
        "eid_count": len(eids),
        "eids_ok": len(eids) >= MIN_DRAFT_EIDS,
        "sections": sections,
        "sections_ok": sections >= MIN_DRAFT_SECTIONS,
    }
    checks["passed"] = all(checks[k] for k in ("words_ok", "eids_ok", "sections_ok"))
    return checks


def draft_gate_node(state: dict[str, Any]) -> dict[str, Any]:
    """Programmatic quality gate after draft, before self_refine.

    If draft fails checks AND hasn't been retried yet, sets a flag
    that the router uses to send it back to the draft node.
    """
    draft = state.get("draft", "")
    checks = _check_draft(draft)
    retries = state.get("_draft_retries", 0)

    # Log check results into routing_signals for downstream visibility
    signals = dict(state.get("routing_signals") or {})
    signals["draft_checks"] = checks
    signals["draft_retry_count"] = retries

    # Build feedback message for draft node if checks failed
    feedback = ""
    if not checks["passed"]:
        issues = []
        if not checks["words_ok"]:
            issues.append(f"word count {checks['words']} below minimum {MIN_DRAFT_WORDS}")
        if not checks["eids_ok"]:
            issues.append(f"only {checks['eid_count']} evidence citations, need >= {MIN_DRAFT_EIDS}")
        if not checks["sections_ok"]:
            issues.append(f"only {checks['sections']} sections, need >= {MIN_DRAFT_SECTIONS}")
        feedback = "DRAFT REVISION REQUIRED: " + "; ".join(issues)

    return {
        "routing_signals": signals,
        # Only increment retries when actually failing — the router compares
        # this value against MAX_DRAFT_RETRIES to decide whether to retry.
        "_draft_retries": retries + 1 if not checks["passed"] else retries,
        # Clear feedback when checks pass so downstream nodes don't see stale data
        "_draft_feedback": feedback if not checks["passed"] else "",
    }


def draft_gate_router(state: dict[str, Any]) -> str:
    """Route: if draft failed checks and retries remain, go back to draft.
    Otherwise proceed to self_refine.
    """
    signals = state.get("routing_signals") or {}
    checks = signals.get("draft_checks", {})
    retries = state.get("_draft_retries", 0)

    if not checks.get("passed", True) and retries < MAX_DRAFT_RETRIES:
        return "draft_retry"
    return "self_refine"
