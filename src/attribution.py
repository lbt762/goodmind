"""Actor-observer attribution calibration for workspace issues.

This is a deterministic v1 inspired by dialectical alignment: preserve the
actor and observer views as public labels, then synthesize a routing hint. It
does not store private reasoning traces in the workspace.
"""

from __future__ import annotations

from typing import Any

from src.utils import clean_text
from src.workspace.state import WorkspaceState

_ACTION_FOR_ATTRIBUTION = {
    "evidence_gap": "search",
    "draft_reasoning_error": "draft",
    "configuration_gap": "revise_configuration",
    "coordination_conflict": "review",
    "report_gap": "write_reports",
    "mixed": "review",
    "no_fault": "none",
}


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_sequence(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


def build_attribution_audit(
    workspace: WorkspaceState,
    quality: dict[str, Any] | None = None,
    *,
    max_items: int = 12,
) -> dict[str, Any]:
    """Build a compact public attribution audit for active issues."""
    workspace = workspace if isinstance(workspace, dict) else {}  # type: ignore[assignment]
    max_items = max(0, _safe_int(max_items, 12))
    issues_raw = workspace.get("issues", {})
    issues = issues_raw if isinstance(issues_raw, dict) else {}
    quality = quality if isinstance(quality, dict) else workspace.get("quality", {})
    quality = quality if isinstance(quality, dict) else {}
    items: list[dict[str, Any]] = []
    for issue in issues.values():
        if not isinstance(issue, dict):
            continue
        if issue.get("status", "open") not in {"open", "assigned"}:
            continue
        item = _attribution_for_issue(workspace, quality, issue)
        if item:
            items.append(item)
        if len(items) >= max_items:
            break

    if not items:
        items.extend(_quality_attributions(workspace, quality, max_items=max_items))

    recommended_actions: list[str] = []
    for item in items:
        action = str((item.get("synthesis") or {}).get("recommended_action") or "")
        if action and action != "none" and action not in recommended_actions:
            recommended_actions.append(action)

    return {
        "schema_version": 1,
        "workspace_version": _safe_int(workspace.get("version", 0), 0),
        "item_count": len(items),
        "items": items,
        "recommended_actions": recommended_actions,
    }


def compact_attribution_audit(audit: dict[str, Any], *, max_items: int = 5) -> dict[str, Any]:
    """Return a controller-history-safe attribution summary."""
    if not isinstance(audit, dict):
        return {}
    max_items = max(0, _safe_int(max_items, 5))
    recommendations = audit.get("recommended_actions", [])
    recommendations = recommendations if isinstance(recommendations, (list, tuple)) else []
    raw_items = audit.get("items", [])
    raw_items = raw_items if isinstance(raw_items, (list, tuple)) else []
    def _synthesis(item: Any) -> dict[str, Any]:
        if not isinstance(item, dict):
            return {}
        value = item.get("synthesis")
        return value if isinstance(value, dict) else {}
    return {
        "schema_version": audit.get("schema_version", 1),
        "workspace_version": audit.get("workspace_version", 0),
        "item_count": audit.get("item_count", 0),
        "recommended_actions": list(recommendations)[:5],
        "items": [
            {
                "issue_id": item.get("issue_id", ""),
                "target_id": item.get("target_id", ""),
                "attribution": _synthesis(item).get("attribution", ""),
                "recommended_action": _synthesis(item).get("recommended_action", ""),
                "confidence": _synthesis(item).get("confidence", ""),
                "bias_warning": item.get("bias_warning", ""),
            }
            for item in raw_items[:max_items]
            if isinstance(item, dict)
        ],
    }


def preferred_action(
    audit: dict[str, Any],
    allowed: list[str],
) -> str:
    """Return the highest-priority audit recommendation allowed by controller."""
    allowed_set = set(allowed)
    raw_actions = audit.get("recommended_actions", []) if isinstance(audit, dict) else []
    raw_actions = raw_actions if isinstance(raw_actions, (list, tuple)) else []
    for action in raw_actions:
        action = str(action or "")
        if action in allowed_set:
            return action
    return ""


def _attribution_for_issue(
    workspace: WorkspaceState,
    quality: dict[str, Any],
    issue: dict[str, Any],
) -> dict[str, Any]:
    issue_type = str(issue.get("type") or "")
    metadata = issue.get("metadata") if isinstance(issue.get("metadata"), dict) else {}
    evidence_ids = _evidence_ids(issue, metadata)
    target_id = str(issue.get("target_id") or "")
    has_target_content = bool(_target_summary(workspace, target_id))

    actor_view = "external_context_missing"
    observer_view = "internal_reasoning_error"
    attribution = "mixed"
    confidence = "medium"
    rationale = "The issue needs one calibrated follow-up before convergence."

    if issue_type == "verification_unsupported_claim":
        actor_view = "evidence_mismatch"
        observer_view = "draft_overclaim"
        attribution = "draft_reasoning_error"
        rationale = "A checked claim is not supported by the cited evidence; revise or remove the claim."
        confidence = "high" if evidence_ids else "medium"
    elif issue_type == "verification_unverified_claim":
        actor_view = "missing_external_evidence"
        observer_view = "unsupported_draft_claim"
        attribution = "evidence_gap" if not evidence_ids else "mixed"
        rationale = "The claim lacks enough verified evidence; collect or verify support before rewriting."
        confidence = "high" if not evidence_ids else "medium"
    elif issue_type == "verification_partial_support":
        actor_view = "insufficient_source_detail"
        observer_view = "overbroad_claim"
        attribution = "draft_reasoning_error"
        rationale = (
            "Evidence only partially supports the claim; narrow or remove the "
            "claim before finalization, or add directly supporting evidence."
        )
    elif issue_type == "review_evidence_concern":
        actor_view = "evidence_context_unclear"
        observer_view = "citation_quality_problem"
        attribution = "evidence_gap" if not evidence_ids else "mixed"
        rationale = "Review raised an evidence concern; either strengthen sources or narrow the target text."
    elif issue_type == "review_completeness_gap":
        actor_view = "task_scope_gap"
        observer_view = "report_or_draft_omission"
        attribution = "report_gap"
        rationale = "Review found missing coverage; add report coverage before final synthesis."
    elif issue_type == "report_generation_failed":
        actor_view = "provider_empty_or_failed_response"
        observer_view = "report_artifact_not_created"
        attribution = "report_gap"
        rationale = "A required perspective report did not produce usable text; retry report generation with provider fallback."
        confidence = "high"
    elif issue_type == "merge_conflict":
        actor_view = "concurrent_workspace_change"
        observer_view = "stale_write_attempt"
        attribution = "coordination_conflict"
        rationale = "A write raced with a newer workspace revision; reread and reconcile the target."
        confidence = "high"
    elif issue_type == "missing_native_citation":
        actor_view = "citation_available_elsewhere"
        observer_view = "section_missing_body_citation"
        attribution = "draft_reasoning_error" if has_target_content else "mixed"
        rationale = "A section lacks body-native evidence citations; rewrite the section with explicit support."
    elif issue_type in {"review_risk", "final_plan_quality"}:
        actor_view = "requirement_ambiguity"
        observer_view = "quality_risk"
        attribution = "mixed"
        rationale = "The issue points to a quality risk; review and revise the target."

    return _item(
        issue=issue,
        actor_view=actor_view,
        observer_view=observer_view,
        attribution=attribution,
        confidence=confidence,
        rationale=rationale,
        evidence_ids=evidence_ids,
        target_summary=_target_summary(workspace, target_id),
        quality=quality,
    )


def _quality_attributions(
    workspace: WorkspaceState,
    quality: dict[str, Any],
    *,
    max_items: int,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    raw_blockers = quality.get("blockers", []) if isinstance(quality, dict) else []
    blockers = (
        {str(item) for item in raw_blockers if item is not None}
        if isinstance(raw_blockers, (list, tuple, set))
        else set()
    )
    if "thin_reports" in blockers:
        items.append(_quality_item(
            workspace,
            quality,
            attribution="report_gap",
            rationale="Reports are too thin for convergence; expand missing perspectives.",
            actor_view="source_context_limited",
            observer_view="insufficient_report_depth",
        ))
    if "low_relevance_citations" in blockers:
        items.append(_quality_item(
            workspace,
            quality,
            attribution="evidence_gap",
            rationale="Citation relevance is low; search or verify stronger support.",
            actor_view="weak_available_evidence",
            observer_view="poor_citation_selection",
        ))
    if "invalid_final_plan_citations" in blockers:
        items.append(_quality_item(
            workspace,
            quality,
            attribution="draft_reasoning_error",
            rationale=(
                "The final plan cites missing or non-citable evidence; remove or "
                "replace those claim-citation pairs before finalization."
            ),
            actor_view="citation_rejected_by_source_gate",
            observer_view="invalid_final_citation_selection",
        ))
    if _safe_int(quality.get("total_evidence", 0), 0) < 3:
        items.append(_quality_item(
            workspace,
            quality,
            attribution="evidence_gap",
            rationale="Evidence count is below the minimum for reliable synthesis.",
            actor_view="not_enough_sources",
            observer_view="insufficient_research",
        ))
    return items[:max_items]


def _item(
    *,
    issue: dict[str, Any],
    actor_view: str,
    observer_view: str,
    attribution: str,
    confidence: str,
    rationale: str,
    evidence_ids: list[str],
    target_summary: str,
    quality: dict[str, Any],
) -> dict[str, Any]:
    action = _ACTION_FOR_ATTRIBUTION.get(attribution, "review")
    return {
        "issue_id": issue.get("id", ""),
        "issue_type": issue.get("type", ""),
        "target_type": issue.get("target_type", ""),
        "target_id": issue.get("target_id", ""),
        "severity": issue.get("severity", ""),
        "actor_view": actor_view,
        "observer_view": observer_view,
        "bias_warning": (
            "actor_observer_disagreement"
            if actor_view != observer_view
            else ""
        ),
        "synthesis": {
            "attribution": attribution,
            "recommended_action": action,
            "confidence": confidence,
            "public_rationale": rationale,
            "evidence_ids": evidence_ids[:8],
            "target_summary": target_summary,
            "quality_blockers": _safe_sequence(quality.get("blockers", [])),
        },
    }


def _quality_item(
    workspace: WorkspaceState,
    quality: dict[str, Any],
    *,
    attribution: str,
    rationale: str,
    actor_view: str,
    observer_view: str,
) -> dict[str, Any]:
    action = _ACTION_FOR_ATTRIBUTION.get(attribution, "review")
    run = workspace.get("run", {}) if isinstance(workspace, dict) else {}
    run = run if isinstance(run, dict) else {}
    return {
        "issue_id": "",
        "issue_type": "quality_blocker",
        "target_type": "workspace",
        "target_id": str(run.get("run_id") or "workspace"),
        "severity": "warning",
        "actor_view": actor_view,
        "observer_view": observer_view,
        "bias_warning": "actor_observer_disagreement",
        "synthesis": {
            "attribution": attribution,
            "recommended_action": action,
            "confidence": "medium",
            "public_rationale": rationale,
            "evidence_ids": [],
            "target_summary": "",
            "quality_blockers": _safe_sequence(quality.get("blockers", [])),
        },
    }


def _evidence_ids(issue: dict[str, Any], metadata: dict[str, Any]) -> list[str]:
    raw = metadata.get("evidence_ids") or issue.get("evidence_ids") or []
    if isinstance(raw, str):
        return [raw] if raw else []
    if isinstance(raw, list):
        return [str(item) for item in raw if str(item)]
    return []


def _target_summary(workspace: WorkspaceState, target_id: str) -> str:
    workspace = workspace if isinstance(workspace, dict) else {}  # type: ignore[assignment]
    if not target_id:
        return ""
    for collection_name in ("sections", "artifacts"):
        collection = workspace.get(collection_name, {})
        item = collection.get(target_id) if isinstance(collection, dict) else None
        if isinstance(item, dict):
            content = item.get("summary") or item.get("content") or ""
            return clean_text(str(content), 220)
    issues = workspace.get("issues", {}) or {}
    item = issues.get(target_id) if isinstance(issues, dict) else None
    if isinstance(item, dict):
        return clean_text(str(item.get("rationale") or ""), 220)
    return ""
