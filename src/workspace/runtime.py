"""Native workspace runtime helpers.

The blackboard is the source of truth. Some LLM nodes still accept a flat input
shape, so `node_input_state` builds that input from native workspace objects
without storing a mirror payload in WorkspaceState.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from src.content_index import build_content_index
from src.cot import scrub_private_cot
from src.evidence_highlight import scrub_highlight_tags
from src.workspace.patches import (
    build_final_plan_patch,
    build_review_patch,
    build_verification_patch,
)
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
    query_id,
    section_id,
)


def _scrub_workspace_value(value: Any) -> tuple[Any, list[str]]:
    clean, warnings = scrub_private_cot(value)
    clean, highlight_warnings = scrub_highlight_tags(clean)
    return clean, [*warnings, *highlight_warnings]


def node_input_state(workspace: WorkspaceState) -> dict[str, Any]:
    """Build a flat node input from native workspace objects."""
    goal = workspace.get("goal", {})
    plan = workspace.get("plan", {})
    evidence = workspace.get("evidence", {})
    active_config = workspace.get("configuration", {}).get("active", {})
    artifacts = workspace.get("artifacts", {}) or {}

    reports_by_perspective: dict[str, dict[str, Any]] = {}
    reviews = []
    deep_analysis = ""
    draft = ""
    verification_report = ""
    final_markdown = ""
    final_plan = None
    for artifact in _active_artifacts_by_iteration(artifacts):
        atype = artifact.get("type")
        if atype == "report":
            perspective = str(artifact.get("title", "report"))
            reports_by_perspective[perspective] = {
                "perspective": artifact.get("title", "report"),
                "text": artifact.get("content", ""),
                **(artifact.get("metadata", {}) or {}),
            }
        elif atype == "review":
            reviews.append({
                "angle": artifact.get("title", "Review"),
                "text": artifact.get("content", ""),
                **(artifact.get("metadata", {}) or {}),
            })
        elif atype == "analysis":
            deep_analysis = artifact.get("content", "")
        elif atype == "draft":
            draft = artifact.get("content", "")
        elif atype == "verification":
            verification_report = artifact.get("content", "")
        elif atype == "markdown":
            final_markdown = artifact.get("content", "")
        elif atype == "final_plan":
            final_plan = artifact.get("metadata", {}).get("plan")

    reports = list(reports_by_perspective.values())
    reviews.sort(key=lambda r: str(r.get("angle", "")))
    return {
        "topic": goal.get("topic", ""),
        "constraints": goal.get("constraints", ""),
        "direction_context": goal.get("direction_context", ""),
        "query_guidance": active_config.get("query_guidance", ""),
        "controller_guidance": active_config.get("controller_guidance", ""),
        "prompt_overrides": active_config.get("prompt_overrides", {}),
        "workspace_search": active_config.get("search", {}),
        "model_policy": active_config.get("model_policy", {}),
        "perspectives": plan.get("perspectives", []),
        "review_angles": plan.get("review_angles", []),
        "interactions": plan.get("interactions", []),
        "perspective_insights": plan.get("perspective_insights", []),
        "insight_ledger": plan.get("insight_ledger", []),
        "interaction_brief": plan.get("interaction_brief", []),
        "queries": list((workspace.get("queries", {}) or {}).values()),
        "sources": evidence.get("sources", []),
        "evidence_table": evidence.get("table", []),
        "search_diagnostics": evidence.get("diagnostics", []),
        "reports": reports,
        "augmented_reports": plan.get("augmented_reports", []),
        "routing_signals": plan.get("routing_signals", {}),
        "memory_hits": plan.get("memory_hits", []),
        "deep_analysis": deep_analysis,
        "draft": draft,
        "verification_report": verification_report,
        "verification_state": plan.get("verification_state", {}),
        "reviews": reviews,
        "critique_technical": reviews[0]["text"] if len(reviews) >= 1 else "",
        "critique_product": reviews[1]["text"] if len(reviews) >= 2 else "",
        "chain_check_result": plan.get("chain_check_result", {}),
        "_draft_retries": plan.get("_draft_retries", 0),
        "_draft_feedback": plan.get("_draft_feedback", ""),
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
    update = {
        k: v for k, v in (update or {}).items()
        if k != "_workspace_patches"
    }
    update, _warnings = _scrub_workspace_value(update)
    iteration = int(workspace.get("run", {}).get("iteration", 0))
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
    plan = deepcopy(workspace.get("plan", {}))
    evidence = deepcopy(workspace.get("evidence", {}))
    queries = deepcopy(workspace.get("queries", {}))
    artifacts = deepcopy(workspace.get("artifacts", {}))
    sections = deepcopy(workspace.get("sections", {}))
    evidence_links = deepcopy(workspace.get("evidence_links", {}))
    issues = deepcopy(workspace.get("issues", {}))

    for key in (
        "perspectives",
        "review_angles",
        "interactions",
        "perspective_insights",
        "insight_ledger",
        "interaction_brief",
        "routing_signals",
        "memory_hits",
        "augmented_reports",
        "verification_state",
        "chain_check_result",
        "_draft_retries",
        "_draft_feedback",
    ):
        if key in update:
            plan[key] = update[key]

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
        evidence["sources"] = update.get("sources", [])
    if "evidence_table" in update:
        evidence["table"] = update.get("evidence_table", [])
    if "search_diagnostics" in update:
        evidence["diagnostics"] = update.get("search_diagnostics", [])
    if "coverage_audit" in update:
        plan["coverage_audit"] = update.get("coverage_audit", {})

    if "reports" in update:
        insights = list(plan.get("perspective_insights", []) or [])
        for report in update.get("reports", []) or []:
            if isinstance(report, dict) and report.get("text"):
                _upsert_text_artifact(
                    artifacts, sections, evidence_links,
                    kind="report",
                    title=str(report.get("perspective") or "report"),
                    content=str(report.get("text") or ""),
                    node=node,
                    iteration=iteration,
                    metadata={k: v for k, v in report.items() if k != "text"},
                )
                insight = report.get("perspective_insight")
                if isinstance(insight, dict):
                    insights = _upsert_perspective_insight(insights, insight)
        plan["perspective_insights"] = insights

    text_artifacts = {
        "deep_analysis": ("analysis", "deep_analysis"),
        "draft": ("draft", "draft"),
        "verification_report": ("verification", "verification_report"),
        "final_markdown": ("markdown", "final_markdown"),
    }
    for key, (kind, title) in text_artifacts.items():
        if update.get(key):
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
        for idx, review in enumerate(update.get("reviews", []) or [], start=1):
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

    if update.get("final_plan"):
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


def compute_quality(
    workspace_or_flat: dict[str, Any],
    previous: dict[str, Any] | None = None,
    *,
    issues: dict[str, Issue] | None = None,
    sections: dict[str, Section] | None = None,
    evidence_links: dict[str, EvidenceLink] | None = None,
) -> dict[str, Any]:
    """Compute a deterministic quality snapshot from native workspace data."""
    previous = previous or {}
    flat = (
        node_input_state(workspace_or_flat) if "goal" in workspace_or_flat
        else workspace_or_flat
    )
    reports = flat.get("reports", []) or []
    evidence_table = flat.get("evidence_table", []) or []
    sources = flat.get("sources", []) or []
    reviews = flat.get("reviews", []) or []

    thin_reports = [
        r.get("perspective", "unknown")
        for r in reports
        if isinstance(r, dict) and r.get("is_thin")
    ]

    workspace_coverage_audit = (
        (workspace_or_flat.get("plan", {}) if "goal" in workspace_or_flat else {})
        .get("coverage_audit")
    )
    coverage_audit = (
        flat.get("coverage_audit")
        or workspace_coverage_audit
        or previous.get("coverage_audit")
    )
    coverage_pct = float(previous.get("coverage_pct", 0.0) or 0.0)
    citation_relevance = dict(previous.get("citation_relevance", {}) or {})
    final_plan_section_quality = dict(previous.get("final_plan_section_quality", {}) or {})
    if isinstance(coverage_audit, dict):
        coverage_pct = float(coverage_audit.get("utilization_pct", coverage_pct) or 0.0)
        citation_relevance = dict(
            coverage_audit.get("citation_relevance", citation_relevance) or {}
        )
        final_plan_section_quality = dict(
            coverage_audit.get("final_plan_section_quality", final_plan_section_quality) or {}
        )

    perspectives = flat.get("perspectives", []) or []
    report_names = {r.get("perspective") for r in reports if isinstance(r, dict)}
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

    issues = issues or {}
    sections = sections or {}
    evidence_links = evidence_links or {}
    min_review_count = max(2, len(flat.get("review_angles", []) or []))
    verification_issues_contextualized = (
        verification_complete and len(reviews) >= min_review_count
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
    update, _warnings = _scrub_workspace_value(update or {})
    iteration = int(workspace.get("run", {}).get("iteration", 0))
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
        value = {
            k: update[k]
            for k in (
                "perspectives",
                "review_angles",
                "interactions",
                "perspective_insights",
                "insight_ledger",
                "interaction_brief",
            )
            if k in update
        }
        ops.append({"op": "update_plan", "value": value})
    for idx, raw in enumerate(update.get("queries", []) or [], start=1):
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
        for source in update.get("sources", []) or []:
            if isinstance(source, dict):
                ops.append({"op": "upsert_evidence_source", "value": source})
        for item in update.get("evidence_table", []) or []:
            if isinstance(item, dict):
                ops.append({"op": "upsert_evidence_item", "value": item})
    for diagnostic in update.get("search_diagnostics", []) or []:
        if isinstance(diagnostic, dict):
            ops.append({"op": "append_evidence_diagnostic", "value": diagnostic})
    plan_updates = {
        k: update[k]
        for k in (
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
        )
        if k in update
    }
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
    for report in update.get("reports", []) or []:
        if isinstance(report, dict) and report.get("text"):
            patches.append(_text_artifact_patch(
                kind="report",
                title=str(report.get("perspective") or "report"),
                content=str(report.get("text") or ""),
                node=node,
                iteration=iteration,
                metadata={k: v for k, v in report.items() if k != "text"},
            ))
    report_insights = [
        report.get("perspective_insight")
        for report in update.get("reports", []) or []
        if isinstance(report, dict) and isinstance(report.get("perspective_insight"), dict)
    ]
    if report_insights:
        current = list(workspace.get("plan", {}).get("perspective_insights", []) or [])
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
            patches.append(patch)
    if update.get("verification_report"):
        patches.append(build_verification_patch(
            workspace,
            text=str(update.get("verification_report") or ""),
            iteration=iteration,
            metadata={},
        ))
    for idx, review in enumerate(update.get("reviews", []) or [], start=1):
        if isinstance(review, dict) and review.get("text"):
            angle = str(review.get("angle") or review.get("name") or f"Review {idx}")
            patches.append(build_review_patch(
                workspace,
                angle=angle,
                text=str(review.get("text") or ""),
                iteration=iteration,
            ))
    if update.get("final_plan"):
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


def _append_downstream_supersede_ops(
    workspace: WorkspaceState,
    patch: WorkspacePatch,
) -> None:
    """Invalidate active artifacts that depend on the previous draft."""
    downstream_types = {
        "verification",
        "verification_manifest",
        "verification_batch",
        "review",
        "final_plan",
        "markdown",
    }
    ops = list(patch.get("ops", []) or [])
    for artifact in _active_artifacts_by_iteration(workspace.get("artifacts", {}) or {}):
        if artifact.get("type") not in downstream_types:
            continue
        aid = str(artifact.get("id") or "")
        if not aid:
            continue
        ops.append({
            "op": "supersede_artifact",
            "target_type": "artifact",
            "target_id": aid,
            "rationale": "Draft changed; downstream artifact must be regenerated.",
        })
    if len(ops) != len(patch.get("ops", []) or []):
        patch["ops"] = ops
        rationale = str(patch.get("rationale") or "")
        patch["rationale"] = (
            f"{rationale} Supersede stale downstream artifacts after draft rewrite."
        ).strip()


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
                for op in patch.get("ops", []) or []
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
        "revision": int(artifacts.get(aid, {}).get("revision", 0)),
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
        "issue_ids": list(sections.get(sid, {}).get("issue_ids", [])),
        "revision": int(sections.get(sid, {}).get("revision", 0)),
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
        if artifact.get("status") in (None, "active", "draft")
    ]
    items.sort(key=lambda a: (int(a.get("iteration", 0)), str(a.get("id", ""))))
    return items


def _verification_progress(flat: dict[str, Any]) -> dict[str, Any]:
    progress = flat.get("verification_state")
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


def _verification_is_stale(flat: dict[str, Any], progress: dict[str, Any]) -> bool:
    draft = str(flat.get("draft") or "")
    if not draft or not progress:
        return False
    fingerprint = str(progress.get("draft_fingerprint") or "")
    return bool(fingerprint) and fingerprint != _draft_fingerprint(draft)


def _draft_fingerprint(draft: str) -> str:
    import hashlib

    normalized = "\n".join(
        line.rstrip() for line in str(draft or "").splitlines()
    ).strip()
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:16]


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

