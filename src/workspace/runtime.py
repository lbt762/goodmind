"""Native workspace runtime helpers.

The blackboard is the source of truth. Some LLM nodes still accept a flat input
shape, so `node_input_state` builds that input from native workspace objects
without storing a mirror payload in WorkspaceState.
"""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

from src.content_index import build_content_index
from src.cot import scrub_private_cot
from src.evidence_highlight import scrub_highlight_tags
from src.utils import (
    evidence_is_admissible,
    sanitize_reader_facing_text,
    strip_internal_evidence_audit_sections,
)
from src.workspace.patches import (
    build_final_plan_patch,
    build_review_patch,
    build_verification_patch,
)
from src.workspace.research import evidence_fingerprint
from src.workspace.state import (
    Artifact,
    EvidenceLink,
    Issue,
    Section,
    WorkspacePatch,
    WorkspaceState,
    artifact_id,
    evidence_link_id,
    extract_evidence_ids,
    issue_id,
    query_id,
    section_id,
)


def _safe_list(value: Any) -> list[Any]:
    """Return only sequence-shaped values from persisted/model data."""
    if isinstance(value, (list, tuple)):
        return list(value)
    return []


def _safe_nonnegative_int(value: Any, default: int = 0) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return default


def _scrub_workspace_value(value: Any) -> tuple[Any, list[str]]:
    clean, warnings = scrub_private_cot(value)
    clean, highlight_warnings = scrub_highlight_tags(clean)
    return clean, [*warnings, *highlight_warnings]


def node_input_state(workspace: WorkspaceState) -> dict[str, Any]:
    """Build a flat node input from native workspace objects."""
    goal_raw = workspace.get("goal", {}) if isinstance(workspace, dict) else {}
    plan_raw = workspace.get("plan", {}) if isinstance(workspace, dict) else {}
    evidence_raw = workspace.get("evidence", {}) if isinstance(workspace, dict) else {}
    configuration_raw = workspace.get("configuration", {}) if isinstance(workspace, dict) else {}
    goal = dict(goal_raw) if isinstance(goal_raw, dict) else {}
    plan = dict(plan_raw) if isinstance(plan_raw, dict) else {}
    evidence = dict(evidence_raw) if isinstance(evidence_raw, dict) else {}
    active_raw = configuration_raw.get("active", {}) if isinstance(configuration_raw, dict) else {}
    active_config = dict(active_raw) if isinstance(active_raw, dict) else {}
    artifacts_raw = workspace.get("artifacts", {}) if isinstance(workspace, dict) else {}
    artifacts = artifacts_raw if isinstance(artifacts_raw, dict) else {}
    queries_raw = workspace.get("queries", {}) if isinstance(workspace, dict) else {}
    queries = (
        [item for item in queries_raw.values() if isinstance(item, dict)]
        if isinstance(queries_raw, dict) else []
    )
    output_policy = active_config.get("output_policy")
    output_policy = output_policy if isinstance(output_policy, dict) else {}

    reports_by_perspective: dict[str, dict[str, Any]] = {}
    reviews = []
    deep_analysis = ""
    draft = ""
    verification_report = ""
    final_markdown = ""
    final_plan = None
    for artifact in _active_artifacts_by_iteration(artifacts):
        atype = artifact.get("type")
        public_content, _filter_info = sanitize_reader_facing_text(
            artifact.get("content", "")
        )
        if (
            atype == "draft"
            and bool(output_policy.get("hide_internal_evidence_audit"))
        ):
            public_content, _audit_filter_info = strip_internal_evidence_audit_sections(
                public_content
            )
        if atype == "report":
            perspective = str(artifact.get("title", "report"))
            metadata = artifact.get("metadata")
            metadata = metadata if isinstance(metadata, dict) else {}
            reports_by_perspective[perspective] = {
                "perspective": artifact.get("title", "report"),
                "text": public_content,
                **metadata,
            }
        elif atype == "review":
            metadata = artifact.get("metadata")
            metadata = metadata if isinstance(metadata, dict) else {}
            reviews.append({
                "angle": artifact.get("title", "Review"),
                "text": public_content,
                **metadata,
            })
        elif atype == "analysis":
            deep_analysis = public_content
        elif atype == "draft":
            draft = public_content
        elif atype == "verification":
            verification_report = public_content
        elif atype == "markdown":
            final_markdown = public_content
        elif atype == "final_plan":
            metadata = artifact.get("metadata")
            if isinstance(metadata, dict):
                candidate = metadata.get("plan")
                if isinstance(candidate, dict):
                    final_plan = candidate

    reports = list(reports_by_perspective.values())
    reviews.sort(key=lambda r: str(r.get("angle", "")))
    return {
        "topic": str(goal.get("topic") or ""),
        "constraints": str(goal.get("constraints") or ""),
        "direction_context": str(goal.get("direction_context") or ""),
        "scope_policy": (
            dict(active_config.get("scope_policy"))
            if isinstance(active_config.get("scope_policy"), dict) else {}
        ),
        "query_guidance": str(active_config.get("query_guidance") or ""),
        "controller_guidance": str(active_config.get("controller_guidance") or ""),
        "prompt_overrides": (
            dict(active_config.get("prompt_overrides"))
            if isinstance(active_config.get("prompt_overrides"), dict) else {}
        ),
        "workspace_search": (
            dict(active_config.get("search"))
            if isinstance(active_config.get("search"), dict) else {}
        ),
        "source_policy": (
            dict(active_config.get("source_policy"))
            if isinstance(active_config.get("source_policy"), dict) else {}
        ),
        "output_policy": output_policy,
        "model_policy": (
            dict(active_config.get("model_policy"))
            if isinstance(active_config.get("model_policy"), dict) else {}
        ),
        "perspectives": [
            item for item in _safe_list(plan.get("perspectives", []))
            if isinstance(item, dict)
        ],
        "review_angles": [
            item for item in _safe_list(plan.get("review_angles", []))
            if isinstance(item, dict)
        ],
        "interactions": [
            item for item in _safe_list(plan.get("interactions", []))
            if isinstance(item, dict)
        ],
        "perspective_insights": [
            item for item in _safe_list(plan.get("perspective_insights", []))
            if isinstance(item, dict)
        ],
        "insight_ledger": [
            item for item in _safe_list(plan.get("insight_ledger", []))
            if isinstance(item, dict)
        ],
        "interaction_brief": [
            item for item in _safe_list(plan.get("interaction_brief", []))
            if isinstance(item, dict)
        ],
        "queries": queries,
        "sources": [
            item for item in _safe_list(evidence.get("sources", []))
            if isinstance(item, dict) and evidence_is_admissible(item)
        ],
        "evidence_table": [
            item for item in _safe_list(evidence.get("table", []))
            if isinstance(item, dict) and evidence_is_admissible(item)
        ],
        "search_diagnostics": [
            item for item in _safe_list(evidence.get("diagnostics", []))
            if isinstance(item, dict)
        ],
        "reports": reports,
        "research_results": [
            {"target": task.get("specification", {}).get("target"),
             "findings": str(artifacts[task["artifact_id"]].get("content") or "")[:1200],
             "evidence_ids": artifacts[task["artifact_id"]].get("evidence_ids", [])}
            for task in (plan.get("research_execution") or {}).get("tasks", {}).values()
            if task.get("status") == "completed" and task.get("artifact_id") in artifacts
        ],
        # ``augmented_reports`` is a list of perspective names (strings),
        # unlike the other plan collections which contain mappings.  Preserve
        # those names so a completed depth pass is not forgotten on the next
        # projection and routed back through augmentation indefinitely.
        "augmented_reports": [
            str(item).strip()
            for item in _safe_list(plan.get("augmented_reports", []))
            if isinstance(item, str) and str(item).strip()
        ],
        "routing_signals": (
            dict(plan.get("routing_signals"))
            if isinstance(plan.get("routing_signals"), dict) else {}
        ),
        "memory_hits": [
            item for item in _safe_list(plan.get("memory_hits", []))
            if isinstance(item, dict)
        ],
        "deep_analysis": deep_analysis,
        "draft": draft,
        "verification_report": verification_report,
        "verification_state": (
            dict(plan.get("verification_state"))
            if isinstance(plan.get("verification_state"), dict) else {}
        ),
        "reviews": reviews,
        "critique_technical": reviews[0]["text"] if len(reviews) >= 1 else "",
        "critique_product": reviews[1]["text"] if len(reviews) >= 2 else "",
        "chain_check_result": (
            dict(plan.get("chain_check_result"))
            if isinstance(plan.get("chain_check_result"), dict) else {}
        ),
        "_draft_retries": _safe_nonnegative_int(plan.get("_draft_retries", 0)),
        "_draft_feedback": str(plan.get("_draft_feedback") or ""),
        "final_plan": final_plan,
        "final_markdown": final_markdown,
    }


def project_node_update(
    workspace: WorkspaceState,
    update: dict[str, Any],
    *,
    node: str,
) -> dict[str, Any]:
    """Project a flat node update into native workspace fields."""
    # A failed/corrupt snapshot can reach this boundary before the normal
    # resume normalizer runs (for example, when a custom caller invokes a
    # node directly).  Treat a non-mapping workspace as an empty one so the
    # error is represented by a conservative update instead of another
    # ``AttributeError``.
    if not isinstance(workspace, dict):
        workspace = {}  # type: ignore[assignment]
    if not isinstance(update, dict):
        update = {}
    update = {
        k: v for k, v in (update or {}).items()
        if k != "_workspace_patches"
    }
    update, _warnings = _scrub_workspace_value(update)
    try:
        iteration = max(0, int(workspace.get("run", {}).get("iteration", 0) or 0))
    except (TypeError, ValueError, OverflowError):
        iteration = 0
    projected = _project_update_to_workspace(workspace, update, node=node, iteration=iteration)
    merged: WorkspaceState = {**workspace, **projected}  # type: ignore[assignment]
    quality = compute_quality(
        merged,
        workspace.get("quality", {}),
        issues=projected.get("issues", {}),
        sections=projected.get("sections", {}),
        evidence_links=projected.get("evidence_links", {}),
    )
    projected["quality"] = quality
    return projected


def _project_update_to_workspace(
    workspace: WorkspaceState,
    update: dict[str, Any],
    *,
    node: str,
    iteration: int,
) -> dict[str, Any]:
    if not isinstance(update, dict):
        update = {}
    plan = deepcopy(workspace.get("plan", {})) if isinstance(workspace.get("plan", {}), dict) else {}
    evidence = deepcopy(workspace.get("evidence", {})) if isinstance(workspace.get("evidence", {}), dict) else {}
    queries = deepcopy(workspace.get("queries", {})) if isinstance(workspace.get("queries", {}), dict) else {}
    artifacts = deepcopy(workspace.get("artifacts", {})) if isinstance(workspace.get("artifacts", {}), dict) else {}
    sections = deepcopy(workspace.get("sections", {})) if isinstance(workspace.get("sections", {}), dict) else {}
    evidence_links = deepcopy(workspace.get("evidence_links", {})) if isinstance(workspace.get("evidence_links", {}), dict) else {}
    issues = deepcopy(workspace.get("issues", {})) if isinstance(workspace.get("issues", {}), dict) else {}

    list_plan_keys = {
        "perspectives",
        "review_angles",
        "interactions",
        "perspective_insights",
        "insight_ledger",
        "interaction_brief",
        "memory_hits",
        "augmented_reports",
    }
    dict_plan_keys = {"routing_signals", "verification_state", "chain_check_result"}
    scalar_plan_keys = {"_draft_retries", "_draft_feedback"}
    for key in list_plan_keys | dict_plan_keys | scalar_plan_keys:
        if key in update:
            value = update[key]
            if key in list_plan_keys:
                if isinstance(value, (list, tuple)):
                    # Most plan collections contain mappings, while
                    # ``augmented_reports`` intentionally stores perspective
                    # names as strings.  Keep the declared shape for each
                    # field and discard malformed entries at the boundary.
                    if key == "augmented_reports":
                        plan[key] = [
                            str(item).strip()
                            for item in value
                            if isinstance(item, str) and str(item).strip()
                        ]
                    else:
                        plan[key] = [
                            item for item in value
                            if isinstance(item, dict)
                        ]
                else:
                    plan[key] = []
            elif key == "_draft_retries":
                try:
                    plan[key] = max(0, int(value or 0))
                except (TypeError, ValueError, OverflowError):
                    plan[key] = 0
            elif key == "_draft_feedback":
                plan[key] = str(value or "")
            else:
                plan[key] = dict(value) if isinstance(value, dict) else {}

    if "queries" in update:
        for idx, raw in enumerate(update.get("queries", []) or [], start=1):
            if not isinstance(raw, dict):
                continue
            perspective = str(raw.get("perspective") or raw.get("perspective_id") or "global")
            qid = raw.get("id") or query_id(perspective, idx, iteration)
            queries[qid] = {
                "id": qid,
                "perspective_id": perspective,
                "text": str(raw.get("text") or ""),
                "status": raw.get("status", "active"),
                "created_by": node,
                "iteration": iteration,
                "metadata": {k: v for k, v in raw.items() if k not in {"id", "text"}},
            }

    if "sources" in update:
        raw_sources = update.get("sources", [])
        evidence["sources"] = (
            [item for item in raw_sources if isinstance(item, dict)]
            if isinstance(raw_sources, (list, tuple))
            else []
        )
    if "evidence_table" in update:
        raw_table = update.get("evidence_table", [])
        evidence["table"] = (
            [item for item in raw_table if isinstance(item, dict)]
            if isinstance(raw_table, (list, tuple))
            else []
        )
    if "search_diagnostics" in update:
        raw_diagnostics = update.get("search_diagnostics", [])
        evidence["diagnostics"] = (
            [item for item in raw_diagnostics if isinstance(item, dict)]
            if isinstance(raw_diagnostics, (list, tuple))
            else []
        )
    if "coverage_audit" in update:
        plan["coverage_audit"] = (
            dict(update.get("coverage_audit"))
            if isinstance(update.get("coverage_audit"), dict) else {}
        )

    if "reports" in update:
        insights = list(plan.get("perspective_insights", []) or [])
        for report in _safe_list(update.get("reports", [])):
            if isinstance(report, dict) and report.get("text"):
                perspective = str(report.get("perspective") or "report")
                _supersede_prior_text_artifacts(
                    artifacts,
                    sections,
                    evidence_links,
                    kind="report",
                    title=perspective,
                )
                _upsert_text_artifact(
                    artifacts, sections, evidence_links,
                    kind="report",
                    title=perspective,
                    content=str(report.get("text") or ""),
                    node=node,
                    iteration=iteration,
                    metadata={k: v for k, v in report.items() if k != "text"},
                )
                _resolve_report_failure_issue(
                    issues,
                    perspective,
                    node=node,
                )
                insight = report.get("perspective_insight")
                if isinstance(insight, dict):
                    insights = _upsert_perspective_insight(insights, insight)
            elif isinstance(report, dict):
                _upsert_report_failure_issue(
                    issues,
                    report,
                    node=node,
                    iteration=iteration,
                )
        plan["perspective_insights"] = insights

    text_artifacts = {
        "deep_analysis": ("analysis", "deep_analysis"),
        "draft": ("draft", "draft"),
        "verification_report": ("verification", "verification_report"),
        "final_markdown": ("markdown", "final_markdown"),
    }
    for key, (kind, title) in text_artifacts.items():
        if update.get(key):
            if kind in {"analysis", "draft"}:
                _supersede_prior_text_artifacts(
                    artifacts,
                    sections,
                    evidence_links,
                    kind=kind,
                    title=title,
                )
            _upsert_text_artifact(
                artifacts, sections, evidence_links,
                kind=kind,
                title=title,
                content=str(update.get(key) or ""),
                node=node,
                iteration=iteration,
                metadata={},
            )

    if "reviews" in update:
        for idx, review in enumerate(_safe_list(update.get("reviews", [])), start=1):
            if isinstance(review, dict) and review.get("text"):
                title = str(review.get("angle") or review.get("name") or f"Review {idx}")
                _upsert_text_artifact(
                    artifacts, sections, evidence_links,
                    kind="review",
                    title=title,
                    content=str(review.get("text") or ""),
                    node=node,
                    iteration=iteration,
                    metadata={k: v for k, v in review.items() if k != "text"},
                )

    if isinstance(update.get("final_plan"), dict):
        _upsert_final_plan_artifact(
            artifacts,
            sections,
            evidence_links,
            issues,
            update["final_plan"],
            node=node,
            iteration=iteration,
        )

    return {
        "plan": plan,
        "queries": queries,
        "evidence": evidence,
        "artifacts": artifacts,
        "sections": sections,
        "evidence_links": evidence_links,
        "issues": issues,
    }


def _supersede_prior_text_artifacts(
    artifacts: dict[str, Artifact],
    sections: dict[str, Section],
    evidence_links: dict[str, EvidenceLink],
    *,
    kind: str,
    title: str,
) -> None:
    """Keep only the newest active revision of a mutable text artifact.

    Verification batches are intentionally append-only for auditability; this
    helper is used only for reports, analysis, and drafts whose previous
    revision is no longer valid input for a downstream model.
    """
    for aid, artifact in list(artifacts.items()):
        if not isinstance(artifact, dict):
            continue
        if artifact.get("type") != kind or str(artifact.get("title") or "") != str(title):
            continue
        if artifact.get("status") not in (None, "active", "draft"):
            continue
        artifact["status"] = "superseded"
        for sid, section in list(sections.items()):
            if not isinstance(section, dict) or str(section.get("artifact_id") or "") != str(aid):
                continue
            section["status"] = "superseded"
            for link_id, link in list(evidence_links.items()):
                if (
                    isinstance(link, dict)
                    and link.get("target_type") == "section"
                    and str(link.get("target_id") or "") == str(sid)
                ):
                    evidence_links.pop(link_id, None)


def compute_quality(
    workspace_or_flat: dict[str, Any],
    previous: dict[str, Any] | None = None,
    *,
    issues: dict[str, Issue] | None = None,
    sections: dict[str, Section] | None = None,
    evidence_links: dict[str, EvidenceLink] | None = None,
) -> dict[str, Any]:
    """Compute a deterministic quality snapshot from native workspace data."""
    previous = previous if isinstance(previous, dict) else {}
    workspace_or_flat = workspace_or_flat if isinstance(workspace_or_flat, dict) else {}
    flat = (
        node_input_state(workspace_or_flat) if "goal" in workspace_or_flat
        else workspace_or_flat
    )
    reports_raw = flat.get("reports", []) or []
    evidence_raw = flat.get("evidence_table", []) or []
    sources_raw = flat.get("sources", []) or []
    reviews_raw = flat.get("reviews", []) or []
    reports = [item for item in reports_raw if isinstance(item, dict)] if isinstance(reports_raw, (list, tuple)) else []
    evidence_table = [item for item in evidence_raw if isinstance(item, dict)] if isinstance(evidence_raw, (list, tuple)) else []
    sources = [item for item in sources_raw if isinstance(item, dict)] if isinstance(sources_raw, (list, tuple)) else []
    reviews = [item for item in reviews_raw if isinstance(item, dict)] if isinstance(reviews_raw, (list, tuple)) else []

    thin_reports = [
        r.get("perspective", "unknown")
        for r in reports
        if isinstance(r, dict) and r.get("is_thin")
    ]

    raw_workspace_plan = (
        workspace_or_flat.get("plan", {})
        if "goal" in workspace_or_flat else {}
    )
    workspace_coverage_audit = (
        raw_workspace_plan.get("coverage_audit")
        if isinstance(raw_workspace_plan, dict) else None
    )
    coverage_audit = (
        flat.get("coverage_audit")
        or workspace_coverage_audit
        or previous.get("coverage_audit")
    )
    try:
        coverage_pct = float(previous.get("coverage_pct", 0.0) or 0.0)
        if not math.isfinite(coverage_pct):
            coverage_pct = 0.0
    except (TypeError, ValueError, OverflowError):
        coverage_pct = 0.0
    raw_relevance = previous.get("citation_relevance", {})
    citation_relevance = dict(raw_relevance) if isinstance(raw_relevance, dict) else {}
    raw_section_quality = previous.get("final_plan_section_quality", {})
    final_plan_section_quality = (
        dict(raw_section_quality) if isinstance(raw_section_quality, dict) else {}
    )
    if isinstance(coverage_audit, dict):
        try:
            coverage_pct = float(
                coverage_audit.get("utilization_pct", coverage_pct) or 0.0
            )
            if not math.isfinite(coverage_pct):
                raise ValueError("non-finite coverage metric")
        except (TypeError, ValueError, OverflowError):
            # Keep the already-normalized previous value when an adapter writes
            # a malformed or non-finite utilization metric.
            pass
        raw_relevance = coverage_audit.get("citation_relevance", citation_relevance)
        citation_relevance = (
            dict(raw_relevance) if isinstance(raw_relevance, dict) else {}
        )
        raw_section_quality = coverage_audit.get(
            "final_plan_section_quality",
            final_plan_section_quality,
        )
        final_plan_section_quality = (
            dict(raw_section_quality) if isinstance(raw_section_quality, dict) else {}
        )

    perspectives_raw = flat.get("perspectives", []) or []
    perspectives = [item for item in perspectives_raw if isinstance(item, dict)] if isinstance(perspectives_raw, (list, tuple)) else []
    # Model payloads occasionally put a list/object in ``perspective``.  The
    # quality snapshot is diagnostic data, so coerce it to text before using
    # it as a set key; an unhashable field must not abort the controller pass.
    report_names = {
        str(r.get("perspective") or "")
        for r in reports
        if isinstance(r, dict)
    }
    missing = [
        str(p.get("name") or "")
        for p in perspectives
        if (
            isinstance(p, dict)
            and str(p.get("name") or "") not in report_names
        )
    ]

    blockers = []
    if thin_reports:
        blockers.append("thin_reports")
    if (
        citation_relevance.get("low", 0)
        and citation_relevance.get("method") != "keyword"
    ):
        blockers.append("low_relevance_citations")
    if final_plan_section_quality.get("uncited_section_count", 0):
        blockers.append("uncited_final_plan_sections")
    if final_plan_section_quality.get("short_section_count", 0):
        blockers.append("short_final_plan_sections")
    if final_plan_section_quality.get("auto_only_section_count", 0):
        blockers.append("auto_only_final_plan_citations")
    if final_plan_section_quality.get("invalid_citation_count", 0):
        blockers.append("invalid_final_plan_citations")

    verification_progress = _verification_progress(flat)
    verification_stale = _verification_is_stale(flat, verification_progress)
    verification_started = bool(verification_progress)
    verification_complete = bool(verification_progress.get("complete")) or (
        not verification_started and bool(flat.get("verification_report"))
    )
    if verification_stale:
        verification_complete = False
    if verification_started and not verification_complete:
        blockers.append("stale_verification" if verification_stale else "incomplete_verification")

    issues = issues if isinstance(issues, dict) else {}
    sections = sections if isinstance(sections, dict) else {}
    evidence_links = evidence_links if isinstance(evidence_links, dict) else {}
    open_blocker_count = sum(
        1 for issue in issues.values()
        if isinstance(issue, dict)
        if _issue_blocks_convergence(issue)
    )
    if open_blocker_count:
        blockers.append("open_workspace_issues")

    native_section_count = 0
    body_section_count = 0
    for section in sections.values():
        if not isinstance(section, dict):
            continue
        if section.get("role", "body") != "body":
            continue
        body_section_count += 1
        sid = section.get("id", "")
        if any(
            isinstance(link, dict)
            and link.get("target_type") == "section"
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
        "has_deep_analysis": bool(flat.get("deep_analysis")),
        "has_draft": bool(flat.get("draft")),
        "has_verification": verification_complete,
        "verification_complete": verification_complete,
        "verification_progress": verification_progress,
        "verification_stale": verification_stale,
        "review_count": len(reviews),
        "has_final_plan": bool(flat.get("final_plan")),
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


def build_workspace_patches_from_update(
    workspace: WorkspaceState,
    update: dict[str, Any],
    *,
    node: str,
) -> list[WorkspacePatch]:
    """Convert a flat node update into first-class patches for transactional store."""
    if not isinstance(workspace, dict):
        workspace = {}  # type: ignore[assignment]
    if not isinstance(update, dict):
        return []
    update, _warnings = _scrub_workspace_value(update or {})
    run = workspace.get("run", {}) if isinstance(workspace.get("run", {}), dict) else {}
    try:
        iteration = max(0, int(run.get("iteration", 0) or 0))
    except (TypeError, ValueError, OverflowError):
        iteration = 0
    patches: list[WorkspacePatch] = []
    ops: list[dict[str, Any]] = []
    if any(
        k in update
        for k in (
            "perspectives",
            "review_angles",
            "interactions",
            "perspective_insights",
            "insight_ledger",
            "interaction_brief",
        )
    ):
        value: dict[str, Any] = {}
        for key in (
            "perspectives",
            "review_angles",
            "interactions",
            "perspective_insights",
            "insight_ledger",
            "interaction_brief",
        ):
            if key not in update:
                continue
            raw_value = update[key]
            value[key] = (
                [item for item in raw_value if isinstance(item, dict)]
                if isinstance(raw_value, (list, tuple))
                else []
            )
        ops.append({"op": "update_plan", "value": value})
    raw_queries = update.get("queries", [])
    raw_queries = raw_queries if isinstance(raw_queries, (list, tuple)) else []
    for idx, raw in enumerate(raw_queries, start=1):
        if isinstance(raw, dict):
            perspective = str(raw.get("perspective") or "global")
            qid = raw.get("id") or query_id(perspective, idx, iteration)
            ops.append({
                "op": "create_query",
                "value": {
                    "id": qid,
                    "perspective_id": perspective,
                    "text": str(raw.get("text") or ""),
                    "status": "active",
                    "created_by": node,
                    "iteration": iteration,
                    "metadata": raw,
                },
            })
    if node == "url_verify" and "evidence_table" in update:
        table = [
            item for item in update.get("evidence_table", []) or []
            if isinstance(item, dict)
        ]
        sources = [
            source for source in update.get("sources", table) or []
            if isinstance(source, dict)
        ]
        ops.append({
            "op": "replace_evidence_set",
            "value": {"sources": sources, "table": table},
        })
    else:
        raw_sources = update.get("sources", [])
        raw_sources = raw_sources if isinstance(raw_sources, (list, tuple)) else []
        for source in raw_sources:
            if isinstance(source, dict):
                ops.append({"op": "upsert_evidence_source", "value": source})
        raw_table = update.get("evidence_table", [])
        raw_table = raw_table if isinstance(raw_table, (list, tuple)) else []
        for item in raw_table:
            if isinstance(item, dict):
                ops.append({"op": "upsert_evidence_item", "value": item})
    raw_diagnostics = update.get("search_diagnostics", [])
    raw_diagnostics = raw_diagnostics if isinstance(raw_diagnostics, (list, tuple)) else []
    for diagnostic in raw_diagnostics:
        if isinstance(diagnostic, dict):
            ops.append({"op": "append_evidence_diagnostic", "value": diagnostic})
    plan_updates: dict[str, Any] = {}
    for key in (
        "routing_signals",
        "memory_hits",
        "augmented_reports",
        "perspective_insights",
        "insight_ledger",
        "interaction_brief",
        "verification_state",
        "chain_check_result",
        "_draft_retries",
        "_draft_feedback",
        "coverage_audit",
    ):
        if key not in update:
            continue
        raw_value = update[key]
        if key in {"routing_signals", "verification_state", "chain_check_result", "coverage_audit"}:
            plan_updates[key] = dict(raw_value) if isinstance(raw_value, dict) else {}
        elif key in {"_draft_retries"}:
            try:
                plan_updates[key] = max(0, int(raw_value or 0))
            except (TypeError, ValueError, OverflowError):
                plan_updates[key] = 0
        elif key == "_draft_feedback":
            plan_updates[key] = str(raw_value or "")
        elif isinstance(raw_value, (list, tuple)):
            if key == "augmented_reports":
                plan_updates[key] = [
                    str(item).strip()
                    for item in raw_value
                    if isinstance(item, str) and str(item).strip()
                ]
            else:
                plan_updates[key] = [
                    item for item in raw_value
                    if isinstance(item, dict)
                ]
        else:
            plan_updates[key] = []
    if plan_updates:
        ops.append({"op": "update_plan", "value": plan_updates})
    if ops:
        patches.append({
            "patch_id": f"patch-{node}-{iteration}-state",
            "author": node,
            "base_revisions": {},
            "ops": ops,
            "rationale": f"Record {node} native workspace state update.",
        })
    raw_reports = update.get("reports", [])
    raw_reports = raw_reports if isinstance(raw_reports, (list, tuple)) else []
    for report in raw_reports:
        if isinstance(report, dict) and report.get("text"):
            perspective = str(report.get("perspective") or "report")
            patch = _text_artifact_patch(
                kind="report",
                title=perspective,
                content=str(report.get("text") or ""),
                node=node,
                iteration=iteration,
                metadata={k: v for k, v in report.items() if k != "text"},
            )
            _append_prior_text_supersede_ops(
                workspace,
                patch,
                kind="report",
                title=perspective,
            )
            _append_report_failure_resolution_op(
                workspace,
                patch,
                perspective=perspective,
                node=node,
            )
            patches.append(patch)
        elif isinstance(report, dict):
            patches.append(_report_failure_issue_patch(
                report,
                node=node,
                iteration=iteration,
            ))
    report_insights = [
        report.get("perspective_insight")
        for report in raw_reports
        if (
            isinstance(report, dict)
            and report.get("text")
            and isinstance(report.get("perspective_insight"), dict)
        )
    ]
    if report_insights:
        raw_current = (
            workspace.get("plan", {}).get("perspective_insights", [])
            if isinstance(workspace.get("plan", {}), dict) else []
        )
        current = [
            item for item in _safe_list(raw_current)
            if isinstance(item, dict)
        ]
        for insight in report_insights:
            current = _upsert_perspective_insight(current, insight)
        patches.append({
            "patch_id": f"patch-{node}-{iteration}-perspective-insights",
            "author": node,
            "lock_scope": "insights",
            "base_revisions": {},
            "ops": [{"op": "update_plan", "value": {"perspective_insights": current}}],
            "rationale": "Record structured perspective insights for cross-perspective synthesis.",
        })
    for key, kind in (
        ("deep_analysis", "analysis"),
        ("draft", "draft"),
        ("final_markdown", "markdown"),
    ):
        if update.get(key):
            patch = _text_artifact_patch(
                kind=kind,
                title=key,
                content=str(update.get(key) or ""),
                node=node,
                iteration=iteration,
                metadata={},
            )
            if key == "draft":
                _append_downstream_supersede_ops(workspace, patch)
            elif kind == "analysis":
                _append_prior_text_supersede_ops(
                    workspace,
                    patch,
                    kind=kind,
                    title=key,
                )
            patches.append(patch)
    if update.get("verification_report"):
        verification_state = update.get("verification_state")
        has_structured_verdicts = (
            isinstance(verification_state, dict)
            and verification_state.get("mode") == "batch_evidence"
        )
        patches.append(build_verification_patch(
            workspace,
            text=str(update.get("verification_report") or ""),
            iteration=iteration,
            metadata={},
            infer_issues_from_text=not has_structured_verdicts,
        ))
    raw_reviews = update.get("reviews", [])
    raw_reviews = raw_reviews if isinstance(raw_reviews, (list, tuple)) else []
    for idx, review in enumerate(raw_reviews, start=1):
        if isinstance(review, dict) and review.get("text"):
            angle = str(review.get("angle") or review.get("name") or f"Review {idx}")
            patches.append(build_review_patch(
                workspace,
                angle=angle,
                text=str(review.get("text") or ""),
                iteration=iteration,
            ))
    if isinstance(update.get("final_plan"), dict):
        patches.append(build_final_plan_patch(
            workspace,
            plan=update["final_plan"],
            iteration=iteration,
        ))
    return patches


def _text_artifact_patch(
    *,
    kind: str,
    title: str,
    content: str,
    node: str,
    iteration: int,
    metadata: dict[str, Any],
) -> WorkspacePatch:
    content, _warnings = scrub_highlight_tags(str(content or ""))
    aid = artifact_id(kind, title, iteration)
    sid = section_id(aid, title, 1)
    eids = extract_evidence_ids(content)
    return {
        "patch_id": f"patch-{node}-{aid}",
        "author": node,
        "lock_scope": default_lock_scope(node, kind=kind, title=title),
        "base_revisions": {},
        "ops": [
            {
                "op": "create_artifact",
                "value": {
                    "id": aid,
                    "type": kind,
                    "title": title,
                    "content": content,
                    "summary": content[:500],
                    "status": "active",
                    "created_by": node,
                    "iteration": iteration,
                    "evidence_ids": eids,
                    "metadata": metadata,
                    "section_ids": [sid],
                    "revision": 0,
                    "provenance": {"node": node},
                },
            },
            {
                "op": "create_section",
                "value": {
                    "id": sid,
                    "artifact_id": aid,
                    "title": title,
                    "content": content,
                    "role": "body",
                    "status": "active",
                    "evidence_ids": eids,
                    "issue_ids": [],
                    "revision": 0,
                    "created_by": node,
                    "iteration": iteration,
                    "metadata": {"projection": "native_patch"},
                },
            },
            {
                "op": "replace_section_evidence_links",
                "target_type": "section",
                "target_id": sid,
                "value": [
                    {
                        "id": evidence_link_id(sid, eid, "supports"),
                        "evidence_id": eid,
                        "target_type": "section",
                        "target_id": sid,
                        "relation": "supports",
                        "confidence": 1.0,
                        "cited_in_body": True,
                        "created_by": node,
                        "metadata": {"source": "native_patch"},
                    }
                    for eid in eids
                ],
            },
        ],
        "rationale": f"Record {kind} artifact.",
    }


def _append_prior_text_supersede_ops(
    workspace: WorkspaceState,
    patch: WorkspacePatch,
    *,
    kind: str,
    title: str,
) -> None:
    """Add reducer operations that retire older mutable text revisions."""
    if kind not in {"report", "analysis"}:
        return
    artifacts = workspace.get("artifacts", {}) if isinstance(workspace, dict) else {}
    if not isinstance(artifacts, dict):
        return
    new_id = ""
    for op in _safe_list(patch.get("ops", [])):
        if not isinstance(op, dict) or op.get("op") != "create_artifact":
            continue
        value = op.get("value")
        if isinstance(value, dict):
            new_id = str(value.get("id") or "")
            break
    if not new_id:
        return
    ops = [op for op in _safe_list(patch.get("ops", [])) if isinstance(op, dict)]
    existing_targets = {
        str(op.get("target_id") or "")
        for op in ops
        if op.get("op") == "supersede_artifact"
    }
    for aid, artifact in artifacts.items():
        if not isinstance(artifact, dict):
            continue
        if str(aid) == new_id:
            continue
        if artifact.get("type") != kind or str(artifact.get("title") or "") != str(title):
            continue
        if artifact.get("status") not in (None, "active", "draft"):
            continue
        target = str(aid)
        if target in existing_targets:
            continue
        ops.append({
            "op": "supersede_artifact",
            "target_type": "artifact",
            "target_id": target,
            "rationale": "Newer text artifact revision supersedes this artifact.",
        })
    patch["ops"] = ops


def _report_failure_issue_patch(
    report: dict[str, Any],
    *,
    node: str,
    iteration: int,
) -> WorkspacePatch:
    perspective = str(report.get("perspective") or "report")
    safe_perspective = _safe_id_fragment(perspective)
    failure = report.get("failure") if isinstance(report.get("failure"), dict) else {}
    provider = str(
        failure.get("provider")
        or report.get("provider")
        or report.get("selected_provider")
        or ""
    )
    failure_type = str(failure.get("type") or "empty_report")
    message = str(failure.get("message") or "Report generation produced no usable text.")
    iid = _report_failure_issue_id(perspective)
    issue = _report_failure_issue(
        iid=iid,
        perspective=perspective,
        provider=provider,
        failure_type=failure_type,
        message=message,
        node=node,
        iteration=iteration,
    )
    return {
        "patch_id": f"patch-{node}-{iteration}-report-failure-{safe_perspective or 'report'}",
        "author": node,
        "lock_scope": default_lock_scope(node, kind="report", title=perspective),
        "base_revisions": {},
        "ops": [{"op": "create_issue", "value": issue}],
        "rationale": "Record failed report generation instead of silently dropping an empty report.",
    }


def _append_report_failure_resolution_op(
    workspace: WorkspaceState,
    patch: WorkspacePatch,
    *,
    perspective: str,
    node: str,
) -> None:
    iid = _report_failure_issue_id(perspective)
    issue = (workspace.get("issues", {}) or {}).get(iid)
    if not isinstance(issue, dict) or issue.get("status", "open") == "resolved":
        return
    ops = _safe_list(patch.get("ops", []))
    ops = [op for op in ops if isinstance(op, dict)]
    ops.append({
        "op": "resolve_issue",
        "target_type": "issue",
        "target_id": iid,
        "rationale": "Report artifact was generated successfully for this perspective.",
    })
    patch["ops"] = ops
    patch["resolves_issue_ids"] = sorted(set([
        *(patch.get("resolves_issue_ids", []) or []),
        iid,
    ]))


def _resolve_report_failure_issue(
    issues: dict[str, Issue],
    perspective: str,
    *,
    node: str,
) -> None:
    iid = _report_failure_issue_id(perspective)
    issue = issues.get(iid)
    if not isinstance(issue, dict) or issue.get("status", "open") == "resolved":
        return
    issue["status"] = "resolved"
    issue["resolved_by"] = node
    issue["resolution_rationale"] = (
        "Report artifact was generated successfully for this perspective."
    )


def _upsert_report_failure_issue(
    issues: dict[str, Issue],
    report: dict[str, Any],
    *,
    node: str,
    iteration: int,
) -> None:
    perspective = str(report.get("perspective") or "report")
    failure = report.get("failure") if isinstance(report.get("failure"), dict) else {}
    provider = str(
        failure.get("provider")
        or report.get("provider")
        or report.get("selected_provider")
        or ""
    )
    failure_type = str(failure.get("type") or "empty_report")
    message = str(failure.get("message") or "Report generation produced no usable text.")
    iid = _report_failure_issue_id(perspective)
    issues[iid] = _report_failure_issue(
        iid=iid,
        perspective=perspective,
        provider=provider,
        failure_type=failure_type,
        message=message,
        node=node,
        iteration=iteration,
    )


def _report_failure_issue(
    *,
    iid: str,
    perspective: str,
    provider: str,
    failure_type: str,
    message: str,
    node: str,
    iteration: int,
) -> Issue:
    return {
        "id": iid,
        "type": "report_generation_failed",
        "severity": "blocker",
        "target_type": "perspective",
        "target_id": perspective,
        "status": "open",
        "rationale": (
            f"Report generation for perspective '{perspective}' failed with "
            f"{failure_type}; no artifact was created. Provider: {provider or 'unknown'}."
        ),
        "created_by": node,
        "metadata": {
            "perspective": perspective,
            "provider": provider,
            "failure_type": failure_type,
            "message": message[:500],
            "iteration": iteration,
        },
    }


def _safe_id_fragment(value: str) -> str:
    safe = "".join(ch.lower() if ch.isalnum() else "-" for ch in value).strip("-")
    return "-".join(part for part in safe.split("-") if part)


def _report_failure_issue_id(perspective: str) -> str:
    return issue_id("report_generation_failed", _safe_id_fragment(perspective) or "report")


def _append_downstream_supersede_ops(
    workspace: WorkspaceState,
    patch: WorkspacePatch,
) -> None:
    """Invalidate active artifacts that depend on the previous draft."""
    issue_rationale = "Draft changed; issue belongs to superseded downstream artifact."
    downstream_types = {
        # A new draft supersedes the previous draft revision as well as every
        # artifact derived from it.  Leaving old draft artifacts active makes
        # context builders carry multiple full drafts, inflates verification
        # manifests, and can make a resumed run appear perpetually stale.
        "draft",
        "verification",
        "verification_manifest",
        "verification_batch",
        "review",
        "final_plan",
        "markdown",
    }
    ops = [
        op for op in _safe_list(patch.get("ops", []))
        if isinstance(op, dict)
    ]
    # A retry within the same iteration reuses the deterministic artifact ID.
    # Do not supersede the artifact that this very patch is about to create.
    patch_artifact_ids = {
        str((op.get("value") or {}).get("id") or "")
        for op in ops
        if op.get("op") == "create_artifact"
        and isinstance(op.get("value"), dict)
    }
    review_final_artifact_ids: set[str] = set()
    for artifact in _active_artifacts_by_iteration(workspace.get("artifacts", {}) or {}):
        if artifact.get("type") not in downstream_types:
            continue
        aid = str(artifact.get("id") or "")
        if not aid:
            continue
        if aid in patch_artifact_ids:
            continue
        if artifact.get("type") in {"review", "final_plan"}:
            review_final_artifact_ids.add(aid)
        ops.append({
            "op": "supersede_artifact",
            "target_type": "artifact",
            "target_id": aid,
            "rationale": "Draft changed; downstream artifact must be regenerated.",
        })
    resolved_issue_ids: set[str] = set()
    raw_issues = workspace.get("issues", {})
    issue_values = raw_issues.values() if isinstance(raw_issues, dict) else []
    for issue in issue_values:
        if not isinstance(issue, dict):
            continue
        iid = str(issue.get("id") or "")
        if not iid or iid in resolved_issue_ids:
            continue
        if not _issue_belongs_to_superseded_downstream(
            issue,
            review_final_artifact_ids,
        ):
            continue
        resolved_issue_ids.add(iid)
        ops.append({
            "op": "resolve_issue",
            "target_type": "issue",
            "target_id": iid,
            "rationale": issue_rationale,
        })
    if len(ops) != len(patch.get("ops", []) or []):
        patch["ops"] = ops
        rationale = str(patch.get("rationale") or "")
        patch["rationale"] = (
            f"{rationale} Supersede stale downstream artifacts after draft rewrite."
        ).strip()


def _issue_belongs_to_superseded_downstream(
    issue: Issue,
    review_final_artifact_ids: set[str],
) -> bool:
    if issue.get("status", "open") not in {"open", "assigned"}:
        return False
    if issue.get("type") in {
        "verification_unsupported_claim",
        "verification_unverified_claim",
        "verification_partial_support",
    }:
        return True
    metadata = issue.get("metadata", {}) or {}
    if not isinstance(metadata, dict):
        return False
    for key in (
        "review_artifact_id",
        "final_plan_artifact_id",
        "artifact_id",
    ):
        if str(metadata.get(key) or "") in review_final_artifact_ids:
            return True
    return False


def default_lock_scope(
    node: str,
    *,
    kind: str | None = None,
    title: str | None = None,
    patch: WorkspacePatch | None = None,
) -> str:
    """Return the narrow write target that should be serialized for a patch."""
    if patch and patch.get("lock_scope"):
        return str(patch.get("lock_scope") or "")
    author = str((patch or {}).get("author") or node)
    patch_id_value = str((patch or {}).get("patch_id") or "")
    normalized_title = _scope_slug(title or "")
    if kind == "report" or author == "write_reports" or patch_id_value.startswith("patch-write_reports-"):
        title_from_patch = ""
        if patch:
            for op in patch.get("ops", []) or []:
                if isinstance(op, dict) and op.get("op") == "create_artifact":
                    value = op.get("value")
                    if isinstance(value, dict) and value.get("type") == "report":
                        title_from_patch = str(value.get("title") or "")
                        break
        return f"report:{normalized_title or _scope_slug(title_from_patch) or 'report'}"
    if kind == "review" or author.startswith("review:") or patch_id_value.startswith("patch-review-"):
        return f"review:{_scope_slug(author.removeprefix('review:')) or normalized_title or 'angle'}"
    if kind in {"verification", "verification_manifest", "verification_batch"} or author == "verify":
        return "verification:draft"
    if kind == "draft" or node == "draft":
        return "draft"
    if kind == "final_plan" or author == "finalize":
        return "final_plan"
    if (
        patch_id_value.endswith("-perspective-insights")
        or (
            patch
            and any(
                isinstance(op, dict)
                and op.get("op") == "update_plan"
                and isinstance(op.get("value"), dict)
                and any(k in op["value"] for k in ("perspective_insights", "insight_ledger", "interaction_brief"))
                for op in _safe_list(patch.get("ops", []))
            )
        )
    ):
        return "insights"
    if kind == "analysis" or node in {"deep_analysis", "analyze"}:
        return "analysis"
    if kind == "markdown" or author == "markdown":
        return "markdown"
    if node in {"generate_queries", "search", "url_verify", "verify_sources"}:
        return "evidence"
    return node


def _scope_slug(value: str) -> str:
    safe = "".join(ch.lower() if ch.isalnum() else "-" for ch in str(value or "")).strip("-")
    return "-".join(part for part in safe.split("-") if part)


def _upsert_perspective_insight(
    insights: list[dict[str, Any]],
    insight: dict[str, Any],
) -> list[dict[str, Any]]:
    perspective = str(insight.get("perspective") or "")
    if not perspective:
        return insights
    normalized = dict(insight)
    replaced = False
    next_items: list[dict[str, Any]] = []
    for item in insights:
        if isinstance(item, dict) and str(item.get("perspective") or "") == perspective:
            next_items.append(normalized)
            replaced = True
        elif isinstance(item, dict):
            next_items.append(item)
    if not replaced:
        next_items.append(normalized)
    return next_items


def _upsert_text_artifact(
    artifacts: dict[str, Artifact],
    sections: dict[str, Section],
    evidence_links: dict[str, EvidenceLink],
    *,
    kind: str,
    title: str,
    content: str,
    node: str,
    iteration: int,
    metadata: dict[str, Any],
) -> None:
    content, _warnings = scrub_highlight_tags(str(content or ""))
    aid = artifact_id(kind, title, iteration)
    sid = section_id(aid, title, 1)
    eids = extract_evidence_ids(content)
    artifact_metadata = dict(metadata or {})
    artifact_metadata["content_index"] = build_content_index(
        content,
        target_id=aid,
        target_type="artifact",
    )
    section_metadata = {
        "projection": "native_runtime",
        "content_index": build_content_index(
            content,
            target_id=sid,
            target_type="section",
        ),
    }
    artifacts[aid] = {
        "id": aid,
        "type": kind,
        "title": title,
        "content": content,
        "summary": content[:500],
        "status": "active",
        "created_by": node,
        "iteration": iteration,
        "evidence_ids": eids,
        "metadata": artifact_metadata,
        "section_ids": [sid],
        "revision": _safe_nonnegative_int(
            artifacts.get(aid, {}).get("revision", 0)
            if isinstance(artifacts.get(aid), dict) else 0
        ),
        "provenance": {"node": node},
    }
    sections[sid] = {
        "id": sid,
        "artifact_id": aid,
        "title": title,
        "content": content,
        "role": "body",
        "status": "active",
        "evidence_ids": eids,
        "issue_ids": [
            str(item) for item in _safe_list(
                sections.get(sid, {}).get("issue_ids", [])
                if isinstance(sections.get(sid), dict) else []
            )
        ],
        "revision": _safe_nonnegative_int(
            sections.get(sid, {}).get("revision", 0)
            if isinstance(sections.get(sid), dict) else 0
        ),
        "created_by": node,
        "iteration": iteration,
        "metadata": section_metadata,
    }
    _replace_section_links(sid, eids, evidence_links, node)


def _upsert_final_plan_artifact(
    artifacts: dict[str, Artifact],
    sections: dict[str, Section],
    evidence_links: dict[str, EvidenceLink],
    issues: dict[str, Issue],
    plan: dict[str, Any],
    *,
    node: str,
    iteration: int,
) -> None:
    patch_workspace = {
        "artifacts": artifacts,
        "sections": sections,
        "evidence_links": evidence_links,
        "issues": issues,
    }
    from src.workspace.reducer import apply_workspace_patch

    patch = build_final_plan_patch(patch_workspace, plan=plan, iteration=iteration)
    update = apply_workspace_patch(patch_workspace, patch)  # type: ignore[arg-type]
    artifacts.update(update.get("artifacts", {}))
    sections.update(update.get("sections", {}))
    evidence_links.update(update.get("evidence_links", {}))
    issues.update(update.get("issues", {}))


def _replace_section_links(
    sid: str,
    eids: list[str],
    evidence_links: dict[str, EvidenceLink],
    node: str,
) -> None:
    for link_id, link in list(evidence_links.items()):
        if not isinstance(link, dict):
            evidence_links.pop(link_id, None)
            continue
        if link.get("target_type") == "section" and link.get("target_id") == sid:
            evidence_links.pop(link_id, None)
    for eid in eids:
        evidence_links[evidence_link_id(sid, eid, "supports")] = {
            "id": evidence_link_id(sid, eid, "supports"),
            "evidence_id": eid,
            "target_type": "section",
            "target_id": sid,
            "relation": "supports",
            "confidence": 1.0,
            "cited_in_body": True,
            "created_by": node,
            "metadata": {"projection": "native_runtime"},
        }


def _active_artifacts_by_iteration(artifacts: dict[str, Artifact]) -> list[Artifact]:
    items = [
        artifact for artifact in artifacts.values()
        if isinstance(artifact, dict)
        and artifact.get("status") in (None, "active", "draft")
    ]
    def _iteration(item: dict[str, Any]) -> int:
        try:
            return int(item.get("iteration", 0) or 0)
        except (TypeError, ValueError, OverflowError):
            return 0
    items.sort(key=lambda a: (_iteration(a), str(a.get("id", ""))))
    return items


def verification_verdict_counts(verdicts: dict[str, Any]) -> dict[str, int]:
    labels = [str(item.get("verdict") or "UNVERIFIED").upper() for item in verdicts.values() if isinstance(item, dict)]
    unverified = sum(label in {"UNVERIFIED", "NEEDS_EXTERNAL_CHECK"} for label in labels)
    return {
        "processed_count": len(labels),
        "verified_count": len(labels) - unverified,
        "unverified_count": unverified,
    }


def _verification_progress(flat: dict[str, Any]) -> dict[str, Any]:
    progress = flat.get("verification_state")
    if not isinstance(progress, dict) or not progress:
        return {}
    if not progress.get("mode") and "complete" not in progress:
        return {}
    def _int(value: Any) -> int:
        try:
            return max(0, int(value or 0))
        except (TypeError, ValueError, OverflowError):
            return 0
    verdicts = progress.get("verdicts")
    counts = verification_verdict_counts(verdicts) if isinstance(verdicts, dict) else {
        "processed_count": _int(progress.get("processed_count", progress.get("verified_count", 0))),
        "verified_count": _int(progress.get("verified_count", 0)),
        "unverified_count": _int(progress.get("unverified_count", 0)),
    }
    return {
        "mode": progress.get("mode", ""),
        "complete": bool(progress.get("complete")),
        "claim_count": _int(progress.get("claim_count", 0)),
        **counts,
        "batch_size": _int(progress.get("batch_size", 0)),
        "next_batch_index": _int(progress.get("next_batch_index", 0)),
        "batch_total": _int(progress.get("batch_total", 0)),
        "draft_fingerprint": str(progress.get("draft_fingerprint", "") or ""),
        "evidence_fingerprint": str(progress.get("evidence_fingerprint", "") or ""),
    }


def _verification_is_stale(flat: dict[str, Any], progress: dict[str, Any]) -> bool:
    draft = str(flat.get("draft") or "")
    if not draft or not progress:
        return False
    fingerprint = str(progress.get("draft_fingerprint") or "")
    if fingerprint and fingerprint != _draft_fingerprint(draft):
        return True
    source_fingerprint = str(progress.get("evidence_fingerprint") or "")
    return bool(source_fingerprint) and source_fingerprint != evidence_fingerprint(flat.get("evidence_table", []))


def _draft_fingerprint(draft: str) -> str:
    import hashlib

    normalized = "\n".join(
        line.rstrip() for line in str(draft or "").splitlines()
    ).strip()
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:16]


def _issue_blocks_convergence(issue: Issue) -> bool:
    if issue.get("status", "open") not in {"open", "assigned"}:
        return False
    if issue.get("severity") != "blocker":
        return False
    return True


def complete_action(
    workspace: WorkspaceState,
    node: str,
    *,
    advance_iteration: bool = True,
) -> dict[str, Any]:
    """Mark an expert action as completed and increment controller iteration."""
    workspace = workspace if isinstance(workspace, dict) else {}
    raw_run = workspace.get("run", {})
    raw_control = workspace.get("control", {})
    run = dict(raw_run) if isinstance(raw_run, dict) else {}
    control = dict(raw_control) if isinstance(raw_control, dict) else {}
    raw_budget = control.get("budget", {})
    budget = dict(raw_budget) if isinstance(raw_budget, dict) else {}
    try:
        current_iteration = max(0, int(run.get("iteration", 0) or 0))
    except (TypeError, ValueError, OverflowError):
        current_iteration = 0
    try:
        max_iterations = max(1, int(control.get("max_iterations", 12) or 12))
    except (TypeError, ValueError, OverflowError):
        max_iterations = 12
    if advance_iteration:
        run["iteration"] = current_iteration + 1
    run["status"] = "running"
    control["last_action"] = node
    control["next_action"] = "controller"
    if node == "search":
        budget["search_rounds"] = _safe_counter(budget.get("search_rounds", 0)) + 1
    if node == "draft":
        budget["draft_rounds"] = _safe_counter(budget.get("draft_rounds", 0)) + 1
    if node == "verify_draft":
        raw_plan = workspace.get("plan", {})
        raw_verification = raw_plan.get("verification_state", {}) if isinstance(raw_plan, dict) else {}
        verification_state = raw_verification if isinstance(raw_verification, dict) else {}
        current_fingerprint = str(
            verification_state.get("draft_fingerprint")
            or ""
        )
        source_fingerprint = verification_state.get("evidence_fingerprint")
        if source_fingerprint:
            current_fingerprint = f"{current_fingerprint}:{source_fingerprint}"
        if current_fingerprint and current_fingerprint != str(
            budget.get("verification_fingerprint") or ""
        ):
            budget["verification_batches"] = 0
            budget["verification_fingerprint"] = current_fingerprint
        budget["verification_batches"] = _safe_counter(
            budget.get("verification_batches", 0)
        ) + 1
    if current_iteration >= max_iterations and node in {
        "verify_sources",
        "write_reports",
        "review",
        "finalize",
    }:
        raw_recovery = control.get("terminal_recovery_attempts", {})
        recovery = dict(raw_recovery) if isinstance(raw_recovery, dict) else {}
        action_key = str(node)
        recovery[action_key] = _safe_counter(recovery.get(action_key, 0)) + 1
        control["terminal_recovery_attempts"] = recovery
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


def _safe_counter(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError, OverflowError):
        return 0

