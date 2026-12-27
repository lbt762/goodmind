"""Shared run-outcome learning rules for experience adapters."""

from __future__ import annotations

import math
import time
from typing import Any

from src.constants import (
    EXPECTED_DAILY_PROVIDER_CALLS,
    MAX_RECENT_RUNS,
    MIN_REPORT_WORD_COUNT,
)

MIN_RUNS_FOR_RULES = 3
RECENT_WINDOW_SECS = 86400
MIN_PROVIDER_RELIABILITY = 0.1
THIN_REPORT_AVERAGE_DELTA = 0.5
LOW_EVIDENCE_RATIO = 0.7
EVIDENCE_PERCENTILE = 0.75


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_timestamp(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return parsed if math.isfinite(parsed) else default


def _dict_items(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, (list, tuple)):
        return [item for item in value if isinstance(item, dict)]
    return []


def build_run_entry(
    run_id: str,
    perspectives: list[dict],
    reports: list[dict],
    evidence_count: int,
    success: bool,
    error: str = "",
) -> dict[str, Any]:
    perspective_items = _dict_items(perspectives)
    report_items = _dict_items(reports)
    return {
        "run_id": str(run_id or ""),
        "timestamp": time.time(),
        "success": bool(success),
        "error": str(error or ""),
        "evidence_count": _safe_int(evidence_count),
        "perspective_count": len(perspective_items),
        "report_quality": [
            {
                "perspective": report.get("perspective", ""),
                "provider": next(
                    (
                        perspective.get("provider", "gpt")
                        for perspective in perspective_items
                        if perspective.get("name") == report.get("perspective")
                    ),
                    "gpt",
                ),
                "word_count": _safe_int(report.get("word_count", 0)),
                "eid_count": _safe_int(report.get("eid_count", 0)),
                "is_thin": bool(report.get("is_thin", False)),
            }
            for report in report_items
        ],
    }


def build_provider_failure_entry(provider: str, node: str, error_type: str) -> dict[str, Any]:
    return {
        "provider": str(provider or ""),
        "node": str(node or ""),
        "error_type": str(error_type or ""),
        "timestamp": time.time(),
    }


def build_thin_report_entry(
    perspective: str,
    provider: str,
    evidence_count: int,
) -> dict[str, Any]:
    return {
        "perspective": str(perspective or ""),
        "provider": str(provider or ""),
        "evidence_count": _safe_int(evidence_count),
        "timestamp": time.time(),
    }


def provider_reliability(
    failures: list[dict[str, Any]],
    *,
    provider: str | None = None,
    now: float | None = None,
) -> float:
    current = _safe_timestamp(now, time.time()) if now is not None else time.time()
    cutoff = current - RECENT_WINDOW_SECS
    failure_items = _dict_items(failures)
    recent = [
        failure
        for failure in failure_items
        if (provider is None or failure.get("provider") == provider)
        and _safe_timestamp(failure.get("timestamp", 0)) > cutoff
    ]
    if not recent:
        return 1.0
    return max(
        MIN_PROVIDER_RELIABILITY,
        1.0 - len(recent) / EXPECTED_DAILY_PROVIDER_CALLS,
    )


def min_evidence_for_quality(patterns: list[dict[str, Any]]) -> int:
    pattern_items = _dict_items(patterns)
    if len(pattern_items) < MIN_RUNS_FOR_RULES:
        return 0
    evidence_counts = sorted(
        _safe_int(pattern.get("evidence_count", 0))
        for pattern in pattern_items
    )
    index = int(len(evidence_counts) * EVIDENCE_PERCENTILE)
    return evidence_counts[index] if index < len(evidence_counts) else 0


def analyze_run(
    runs: list[dict[str, Any]],
    *,
    run_id: str,
    recent_provider_failures: list[dict[str, Any]] | None = None,
) -> list[str]:
    run_items = _dict_items(runs)
    # A resumed run can be recorded more than once.  File-backed experience
    # history is stored oldest-first while the PostgreSQL cache is newest-first,
    # so relying on list order can report the stale pre-resume error (for
    # example, an old GraphRecursionError) even after a controlled terminal
    # result was recorded.  Select the most recent matching record by its
    # timestamp and use the later item as a deterministic tie-breaker.
    target: dict[str, Any] | None = None
    target_timestamp = float("-inf")
    for item in run_items:
        if item.get("run_id") != run_id:
            continue
        timestamp = _safe_timestamp(item.get("timestamp", 0), float("-inf"))
        if target is None or timestamp >= target_timestamp:
            target = item
            target_timestamp = timestamp
    if target is None:
        return []
    prior = [
        run
        for run in run_items
        if run.get("run_id") != run_id and run.get("success")
    ][:MAX_RECENT_RUNS]
    if len(prior) < 2:
        return []

    suggestions: list[str] = []
    error = str(target.get("error") or "")
    if not target.get("success"):
        suggestions.append(
            failure_suggestion(
                target,
                recent_provider_failures=recent_provider_failures or [],
            )
        )

    prior_evidence = [_safe_int(run.get("evidence_count", 0)) for run in prior]
    target_evidence = _safe_int(target.get("evidence_count", 0))
    avg_evidence = sum(prior_evidence) / len(prior_evidence)
    if (
        not any(
            stop_reason in error
            for stop_reason in (
                "max_iterations",
                "missing_primary_source",
                "draft_revision_budget_exhausted",
            )
        )
        and avg_evidence > 0
        and target_evidence < avg_evidence * LOW_EVIDENCE_RATIO
    ):
        pct = int((1 - target_evidence / avg_evidence) * 100)
        suggestions.append(
            f"Evidence count ({target_evidence}) is {pct}% below "
            f"average ({avg_evidence:.0f}). Inspect admitted queries, search "
            "diagnostics, and rejected-source reasons before adding adapters."
        )

    report_quality = _dict_items(target.get("report_quality", []))
    thin_count = sum(1 for report in report_quality if report.get("is_thin"))
    if thin_count > 0:
        avg_thin = sum(
            sum(
                1
                for item in _dict_items(run.get("report_quality", []))
                if item.get("is_thin")
            )
            for run in prior
        ) / len(prior)
        if thin_count > avg_thin + THIN_REPORT_AVERAGE_DELTA:
            pct = thin_count / max(1, len(report_quality)) * 100
            suggestions.append(
                f"{thin_count}/{len(report_quality)} reports flagged thin ({pct:.0f}%). "
                "Topic may need more specific search queries."
            )

    for report in report_quality:
        word_count = _safe_int(report.get("word_count", 0))
        if report.get("is_thin") and word_count < MIN_REPORT_WORD_COUNT:
            suggestions.append(
                f"Provider '{report.get('provider')}' produced very short report for "
                f"'{report.get('perspective', '')}' ({word_count} words)."
            )

    return suggestions


def failure_suggestion(
    target: dict[str, Any],
    *,
    recent_provider_failures: list[dict[str, Any]],
) -> str:
    if not isinstance(target, dict):
        return "Run failed: unknown."
    error = str(target.get("error") or "unknown")
    # A degraded final-plan candidate is an intentional quality-gate outcome,
    # not a transport crash.  Keep it visible as requiring review, but avoid
    # reporting the run as an unexplained provider failure merely because the
    # same run also recorded ordinary fallback events.
    if error.startswith("unpublished_final_plan"):
        reason = error.split(":", 1)[1] if ":" in error else "quality_gate"
        return (
            "Run completed with an unpublished final-plan candidate ("
            f"{reason}). Resolve the remaining quality blockers in the run "
            "audit before promoting it to final_plan.md."
        )
    if "missing_primary_source" in error:
        return (
            "Run failed: the required primary source was not ingested. Import the "
            "target document with ingest.py --file, then start a fresh run."
        )
    if "draft_revision_budget_exhausted" in error:
        return (
            "Run failed: draft revision budget was exhausted. Inspect the final "
            "verification blockers and ingest any missing primary source before "
            "increasing execution budgets."
        )
    if looks_like_provider_error(error) or recent_provider_failures:
        return f"Run failed: {error}. Check provider reliability and API limits."
    if error in {"no final_plan", "no final_plan:max_iterations"}:
        if "max_iterations" in error:
            return (
                "Run failed: no final_plan because max_iterations was reached. "
                "Check controller finalization routing, verification/review loops, "
                "and convergence budget before changing search/provider settings."
            )
        return (
            "Run failed: no final_plan. Check workspace convergence logs, "
            "open quality blockers, and controller routing before changing "
            "provider/API settings."
        )
    return f"Run failed: {error}."


def recent_failures(failures: list[dict[str, Any]], now: float | None = None) -> list[dict[str, Any]]:
    current = _safe_timestamp(now, time.time()) if now is not None else time.time()
    cutoff = current - RECENT_WINDOW_SECS
    return [
        failure for failure in _dict_items(failures)
        if _safe_timestamp(failure.get("timestamp", 0)) > cutoff
    ]


def looks_like_provider_error(error: str) -> bool:
    lowered = str(error or "").lower()
    if "provider settings" in lowered:
        return False
    return any(
        marker in lowered
        for marker in (
            "api",
            "quota",
            "rate limit",
            "429",
            "timeout",
            "connection error",
            "overloaded",
            "provider",
        )
    )
