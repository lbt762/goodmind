"""Workspace adapters and state synchronization helpers."""

from __future__ import annotations

import hashlib
from copy import deepcopy
from typing import Any

from src.workspace_state import (
    Artifact,
    EvidenceLink,
    Issue,
    Section,
    WorkspaceState,
    artifact_id,
    evidence_link_id,
    extract_evidence_ids,
    issue_id,
    section_id,
    work_item_id,
)


def legacy_state(workspace: WorkspaceState) -> dict[str, Any]:
    """Return a complete legacy node state from the workspace mirror."""
    legacy = deepcopy(workspace.get("legacy", {}))
    goal = workspace.get("goal", {})
    plan = workspace.get("plan", {})
    evidence = workspace.get("evidence", {})
    active_config = workspace.get("configuration", {}).get("active", {})
    legacy.setdefault("topic", goal.get("topic", ""))
    legacy.setdefault("constraints", goal.get("constraints", ""))
    legacy.setdefault("direction_context", goal.get("direction_context", ""))
    legacy["query_guidance"] = active_config.get("query_guidance", legacy.get("query_guidance", ""))
    legacy["controller_guidance"] = active_config.get("controller_guidance", "")
    legacy["prompt_overrides"] = active_config.get("prompt_overrides", {})
    legacy["workspace_search"] = active_config.get("search", {})
    legacy["model_policy"] = active_config.get("model_policy", {})
    legacy["perspectives"] = plan.get("perspectives", legacy.get("perspectives", []))
    legacy["review_angles"] = plan.get("review_angles", legacy.get("review_angles", []))
    legacy["interactions"] = plan.get("interactions", legacy.get("interactions", []))
    legacy["sources"] = evidence.get("sources", legacy.get("sources", []))
    legacy["evidence_table"] = evidence.get("table", legacy.get("evidence_table", []))
    legacy["search_diagnostics"] = evidence.get(
        "diagnostics", legacy.get("search_diagnostics", [])
    )
    return legacy


def merge_legacy_update(
    workspace: WorkspaceState,
    update: dict[str, Any],
    *,
    node: str,
) -> dict[str, Any]:
    """Merge a legacy node update into WorkspaceState.

    The returned dict is a LangGraph state update. It updates the legacy mirror,
    normalized workspace fields, and artifacts/quality derived from the changed
    values.
    """
    update = {
        k: v for k, v in (update or {}).items()
        if k != "_workspace_patches"
    }
    previous_legacy = legacy_state(workspace)
    previous_draft = str(previous_legacy.get("draft") or "")
    current_legacy = previous_legacy
    current_legacy.update(update)
    if (
        "draft" in update
        and "verification_state" not in update
        and not _explicit_downstream_state(update)
        and str(current_legacy.get("draft") or "") != previous_draft
    ):
        current_legacy["verification_state"] = {}
        current_legacy["verification_report"] = ""
        current_legacy["reviews"] = []
        current_legacy["critique_technical"] = ""
        current_legacy["critique_product"] = ""
        current_legacy["final_plan"] = None
        current_legacy["final_markdown"] = ""

    run = dict(workspace.get("run", {}))
    iteration = int(run.get("iteration", 0))

    plan = dict(workspace.get("plan", {}))
    if "perspectives" in current_legacy:
        plan["perspectives"] = current_legacy.get("perspectives", [])
    if "review_angles" in current_legacy:
        plan["review_angles"] = current_legacy.get("review_angles", [])
    if "interactions" in current_legacy:
        plan["interactions"] = current_legacy.get("interactions", [])

    evidence = dict(workspace.get("evidence", {}))
    evidence["sources"] = current_legacy.get("sources", [])
    evidence["table"] = current_legacy.get("evidence_table", [])
    evidence["diagnostics"] = current_legacy.get("search_diagnostics", [])

    artifacts = dict(workspace.get("artifacts", {}))
    sections = dict(workspace.get("sections", {}))
    evidence_links = dict(workspace.get("evidence_links", {}))
    issues = dict(workspace.get("issues", {}))
    _sync_artifacts(artifacts, current_legacy, node=node, iteration=iteration)
    _sync_sections_and_links(
        artifacts,
        sections,
        evidence_links,
        issues,
        current_legacy,
        node=node,
        iteration=iteration,
    )

    quality = compute_quality(
        current_legacy,
        workspace.get("quality", {}),
        issues=issues,
        sections=sections,
        evidence_links=evidence_links,
    )

    return {
        "legacy": current_legacy,
        "plan": plan,
        "evidence": evidence,
        "artifacts": artifacts,
        "sections": sections,
        "evidence_links": evidence_links,
        "issues": issues,
        "quality": quality,
    }


def compute_quality(
    legacy: dict[str, Any],
    previous: dict[str, Any] | None = None,
    *,
    issues: dict[str, Issue] | None = None,
    sections: dict[str, Section] | None = None,
    evidence_links: dict[str, EvidenceLink] | None = None,
) -> dict[str, Any]:
    """Compute a deterministic quality snapshot from current workspace data."""
    previous = previous or {}
    reports = legacy.get("reports", []) or []
    evidence_table = legacy.get("evidence_table", []) or []
    sources = legacy.get("sources", []) or []
    reviews = legacy.get("reviews", []) or []

    thin_reports: list[str] = []
    for r in reports:
        if not isinstance(r, dict):
            continue
        if r.get("is_thin"):
            thin_reports.append(r.get("perspective", "unknown"))

    coverage_pct = float(previous.get("coverage_pct", 0.0) or 0.0)
    citation_relevance = dict(previous.get("citation_relevance", {}) or {})
    final_plan_section_quality = dict(
        previous.get("final_plan_section_quality", {}) or {}
    )
    coverage_audit = legacy.get("coverage_audit") or previous.get("coverage_audit")
    if isinstance(coverage_audit, dict):
        coverage_pct = float(coverage_audit.get("utilization_pct", coverage_pct) or 0.0)
        citation_relevance = dict(
            coverage_audit.get("citation_relevance", citation_relevance) or {}
        )
        final_plan_section_quality = dict(
            coverage_audit.get(
                "final_plan_section_quality",
                final_plan_section_quality,
            ) or {}
        )

    perspectives = legacy.get("perspectives", []) or []
    report_names = {
        r.get("perspective") for r in reports if isinstance(r, dict)
    }
    missing = [
        p.get("name", "")
        for p in perspectives
        if isinstance(p, dict) and p.get("name") not in report_names
    ]

    blockers = []
    if thin_reports:
        blockers.append("thin_reports")
    if citation_relevance.get("low", 0):
        blockers.append("low_relevance_citations")
    if final_plan_section_quality.get("uncited_section_count", 0):
        blockers.append("uncited_final_plan_sections")
    if final_plan_section_quality.get("short_section_count", 0):
        blockers.append("short_final_plan_sections")
    if final_plan_section_quality.get("auto_only_section_count", 0):
        blockers.append("auto_only_final_plan_citations")
    verification_progress = _verification_progress(legacy)
    verification_stale = _verification_is_stale(legacy, verification_progress)
    verification_started = bool(verification_progress)
    verification_complete = bool(verification_progress.get("complete")) or (
        not verification_started and bool(legacy.get("verification_report"))
    )
    if verification_stale:
        verification_complete = False
    if verification_started and not verification_complete:
        blockers.append("stale_verification" if verification_stale else "incomplete_verification")
    issues = issues or {}
    sections = sections or {}
    evidence_links = evidence_links or {}
    min_review_count = max(2, len(legacy.get("review_angles", []) or []))
    verification_issues_contextualized = (
        verification_complete
        and len(reviews) >= min_review_count
    )
    open_blocker_count = sum(
        1 for issue in issues.values()
        if _issue_blocks_convergence(issue, verification_issues_contextualized)
    )
    if open_blocker_count:
        blockers.append("open_workspace_issues")
    native_section_count = 0
    body_section_count = 0
    for section in sections.values():
        if section.get("role", "body") != "body":
            continue
        body_section_count += 1
        sid = section.get("id", "")
        if any(
            link.get("target_type") == "section"
            and link.get("target_id") == sid
            and link.get("cited_in_body")
            for link in evidence_links.values()
        ):
            native_section_count += 1
    native_section_coverage_pct = (
        round(native_section_count / body_section_count * 100, 1)
        if body_section_count else 0.0
    )

    return {
        **previous,
        "total_evidence": len(evidence_table),
        "source_count": len(sources),
        "report_count": len(reports),
        "thin_reports": thin_reports,
        "has_deep_analysis": bool(legacy.get("deep_analysis")),
        "has_draft": bool(legacy.get("draft")),
        "has_verification": verification_complete,
        "verification_complete": verification_complete,
        "verification_progress": verification_progress,
        "verification_stale": verification_stale,
        "review_count": len(reviews),
        "has_final_plan": bool(legacy.get("final_plan")),
        "coverage_pct": coverage_pct,
        "citation_relevance": citation_relevance,
        "coverage_audit": coverage_audit if isinstance(coverage_audit, dict) else {},
        "final_plan_section_quality": final_plan_section_quality,
        "blockers": blockers,
        "missing_perspectives": missing,
        "open_blocker_count": open_blocker_count,
        "native_section_coverage_pct": native_section_coverage_pct,
        "section_count": len(sections),
        "evidence_link_count": len(evidence_links),
}


def _verification_progress(legacy: dict[str, Any]) -> dict[str, Any]:
    progress = legacy.get("verification_state")
    if not isinstance(progress, dict) or not progress:
        return {}
    if not progress.get("mode") and "complete" not in progress:
        return {}
    return {
        "mode": progress.get("mode", ""),
        "complete": bool(progress.get("complete")),
        "claim_count": int(progress.get("claim_count", 0) or 0),
        "verified_count": int(progress.get("verified_count", 0) or 0),
        "batch_size": int(progress.get("batch_size", 0) or 0),
        "next_batch_index": int(progress.get("next_batch_index", 0) or 0),
        "batch_total": int(progress.get("batch_total", 0) or 0),
        "draft_fingerprint": progress.get("draft_fingerprint", ""),
    }


def _explicit_downstream_state(update: dict[str, Any]) -> bool:
    return any(
        key in update
        for key in (
            "verification_report",
            "reviews",
            "critique_technical",
            "critique_product",
            "final_plan",
            "final_markdown",
        )
    )


def _issue_blocks_convergence(
    issue: Issue,
    verification_issues_contextualized: bool,
) -> bool:
    if issue.get("status", "open") not in {"open", "assigned"}:
        return False
    if issue.get("severity") != "blocker":
        return False
    if (
        verification_issues_contextualized
        and issue.get("type") in {
            "verification_unsupported_claim",
            "verification_unverified_claim",
        }
    ):
        return False
    return True


def _verification_is_stale(
    legacy: dict[str, Any],
    progress: dict[str, Any],
) -> bool:
    draft = str(legacy.get("draft") or "")
    if not draft or not progress:
        return False
    fingerprint = str(progress.get("draft_fingerprint") or "")
    return bool(fingerprint) and fingerprint != _draft_fingerprint(draft)


def _draft_fingerprint(draft: str) -> str:
    normalized = "\n".join(
        line.rstrip() for line in str(draft or "").splitlines()
    ).strip()
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:16]


def _sync_artifacts(
    artifacts: dict[str, Artifact],
    legacy: dict[str, Any],
    *,
    node: str,
    iteration: int,
) -> None:
    for r in legacy.get("reports", []) or []:
        if not isinstance(r, dict) or not r.get("text"):
            continue
        name = r.get("perspective", "report")
        aid = artifact_id("report", name, iteration)
        artifacts[aid] = {
            "id": aid,
            "type": "report",
            "title": name,
            "content": r["text"],
            "summary": r["text"][:500],
            "status": "active",
            "created_by": node,
            "iteration": iteration,
            "evidence_ids": extract_evidence_ids(r["text"]),
            "metadata": {k: v for k, v in r.items() if k != "text"},
            "section_ids": [],
            "revision": 0,
            "provenance": {"legacy_key": "reports", "node": node},
        }

    text_artifacts = {
        "deep_analysis": "analysis",
        "draft": "draft",
        "verification_report": "verification",
        "final_markdown": "markdown",
    }
    for legacy_key, kind in text_artifacts.items():
        content = legacy.get(legacy_key)
        if not content:
            continue
        aid = artifact_id(kind, legacy_key, iteration)
        artifacts[aid] = {
            "id": aid,
            "type": kind,
            "title": legacy_key,
            "content": content,
            "summary": str(content)[:500],
            "status": "active",
            "created_by": node,
            "iteration": iteration,
            "evidence_ids": extract_evidence_ids(str(content)),
            "metadata": {},
            "section_ids": [],
            "revision": 0,
            "provenance": {"legacy_key": legacy_key, "node": node},
        }

    if legacy.get("final_plan"):
        aid = artifact_id("final-plan", "final_plan", iteration)
        artifacts[aid] = {
            "id": aid,
            "type": "final_plan",
            "title": "final_plan",
            "content": "",
            "summary": "Structured final research plan",
            "status": "active",
            "created_by": node,
            "iteration": iteration,
            "evidence_ids": [],
            "metadata": {"plan": legacy["final_plan"]},
            "section_ids": [],
            "revision": 0,
            "provenance": {"legacy_key": "final_plan", "node": node},
        }


def _sync_sections_and_links(
    artifacts: dict[str, Artifact],
    sections: dict[str, Section],
    evidence_links: dict[str, EvidenceLink],
    issues: dict[str, Issue],
    legacy: dict[str, Any],
    *,
    node: str,
    iteration: int,
) -> None:
    for aid, artifact in list(artifacts.items()):
        if artifact.get("type") == "final_plan":
            plan = artifact.get("metadata", {}).get("plan")
            if isinstance(plan, dict):
                section_ids = _sync_final_plan_sections(
                    aid, plan, sections, evidence_links, issues,
                    node=node, iteration=iteration,
                )
                artifact["section_ids"] = section_ids
                artifact["revision"] = _artifact_revision(section_ids, sections)
            continue

        content = artifact.get("content", "")
        if not content:
            continue
        sid = section_id(aid, artifact.get("title", "body"), 1)
        if sid not in sections:
            sections[sid] = {
                "id": sid,
                "artifact_id": aid,
                "title": artifact.get("title", "Body"),
                "content": content,
                "role": "body",
                "status": "active",
                "evidence_ids": extract_evidence_ids(content),
                "issue_ids": [],
                "revision": 0,
                "created_by": node,
                "iteration": iteration,
                "metadata": {"legacy_projection": True},
            }
        artifact["section_ids"] = [sid]
        artifact["revision"] = _artifact_revision([sid], sections)
        _sync_body_evidence_links(sid, sections[sid], evidence_links, node)


def _sync_final_plan_sections(
    artifact_id_value: str,
    plan: dict[str, Any],
    sections: dict[str, Section],
    evidence_links: dict[str, EvidenceLink],
    issues: dict[str, Issue],
    *,
    node: str,
    iteration: int,
) -> list[str]:
    raw_sections = plan.get("sections", [])
    if not isinstance(raw_sections, list):
        return []
    final_ids: list[str] = []
    quality = _audit_final_plan_sections_safe(plan)
    metrics_by_index = {
        metric.get("index"): metric
        for metric in quality.get("sections", [])
        if isinstance(metric, dict)
    }
    for index, raw in enumerate(raw_sections, start=1):
        if not isinstance(raw, dict):
            continue
        title = str(raw.get("title") or f"Section {index}")
        content = str(raw.get("content") or "")
        sid = section_id(artifact_id_value, title, index)
        metric = metrics_by_index.get(index, {})
        eids = list(metric.get("native_content_evidence_ids") or extract_evidence_ids(content))
        status = "active" if eids else "needs_revision"
        previous_revision = int(sections.get(sid, {}).get("revision", 0))
        previous_content = sections.get(sid, {}).get("content")
        revision = previous_revision + 1 if previous_content not in (None, content) else previous_revision
        sections[sid] = {
            "id": sid,
            "artifact_id": artifact_id_value,
            "title": title,
            "content": content,
            "role": "body",
            "status": status,
            "evidence_ids": eids,
            "issue_ids": list(sections.get(sid, {}).get("issue_ids", [])),
            "revision": revision,
            "created_by": node,
            "iteration": iteration,
            "metadata": {
                "legacy_projection": True,
                "key_findings": raw.get("key_findings", []),
                "quality": metric,
            },
        }
        final_ids.append(sid)
        _sync_body_evidence_links(sid, sections[sid], evidence_links, node)
        _sync_section_quality_issue(sid, title, metric, issues, sections)
    return final_ids


def _sync_body_evidence_links(
    section_id_value: str,
    section: Section,
    evidence_links: dict[str, EvidenceLink],
    node: str,
) -> None:
    for link_id, link in list(evidence_links.items()):
        if link.get("target_type") == "section" and link.get("target_id") == section_id_value:
            evidence_links.pop(link_id, None)
    for eid in section.get("evidence_ids", []):
        lid = evidence_link_id(section_id_value, eid, "supports")
        evidence_links[lid] = {
            "id": lid,
            "evidence_id": eid,
            "target_type": "section",
            "target_id": section_id_value,
            "relation": "supports",
            "confidence": 1.0,
            "cited_in_body": True,
            "created_by": node,
            "metadata": {"projection": "native_content"},
        }


def _sync_section_quality_issue(
    section_id_value: str,
    title: str,
    metric: dict[str, Any],
    issues: dict[str, Issue],
    sections: dict[str, Section],
) -> None:
    iid = issue_id("missing_native_citation", section_id_value)
    has_native = int(metric.get("native_content_citation_count", 0) or 0) > 0
    if has_native:
        if iid in issues and issues[iid].get("status") != "resolved":
            issues[iid]["status"] = "resolved"
            issues[iid]["resolved_by"] = "coverage_projection"
        return
    if not metric:
        return
    issues[iid] = {
        "id": iid,
        "type": "missing_native_citation",
        "severity": "blocker",
        "target_type": "section",
        "target_id": section_id_value,
        "status": "open",
        "rationale": f"Final plan section '{title}' lacks body-native evidence citations.",
        "created_by": "coverage_projection",
        "metadata": {"quality": metric},
    }
    issue_ids = list(sections[section_id_value].get("issue_ids", []))
    if iid not in issue_ids:
        issue_ids.append(iid)
    sections[section_id_value]["issue_ids"] = issue_ids


def _audit_final_plan_sections_safe(plan: dict[str, Any]) -> dict[str, Any]:
    try:
        from src.nodes.coverage_audit import _audit_final_plan_sections
        return _audit_final_plan_sections(plan)
    except Exception:
        return {}


def _artifact_revision(section_ids: list[str], sections: dict[str, Section]) -> int:
    return sum(int(sections.get(sid, {}).get("revision", 0)) for sid in section_ids)


def complete_action(
    workspace: WorkspaceState,
    node: str,
    *,
    advance_iteration: bool = True,
) -> dict[str, Any]:
    """Mark an expert action as completed and increment controller iteration."""
    run = dict(workspace.get("run", {}))
    control = dict(workspace.get("control", {}))
    budget = dict(control.get("budget", {}))
    current_iteration = int(run.get("iteration", 0))
    if advance_iteration:
        run["iteration"] = current_iteration + 1
    run["status"] = "running"
    control["last_action"] = node
    control["next_action"] = "controller"
    if node == "search":
        budget["search_rounds"] = int(budget.get("search_rounds", 0)) + 1
    if node == "draft":
        budget["draft_rounds"] = int(budget.get("draft_rounds", 0)) + 1
    if node == "verify_draft":
        budget["verification_batches"] = int(budget.get("verification_batches", 0)) + 1
    control["budget"] = budget
    return {
        "run": run,
        "control": control,
        "messages": [{
            "role": "node",
            "node": node,
            "iteration": current_iteration,
            "content": f"{node} completed",
        }],
    }
