"""Helpers that turn agent outputs into WorkspacePatch objects."""

from __future__ import annotations

import re
from typing import Any

from src.evidence_highlight import scrub_highlight_tags
from src.workspace.state import (
    WorkspacePatch,
    artifact_id,
    evidence_link_id,
    extract_evidence_ids,
    issue_id,
    section_id,
    work_item_id,
)


def build_review_patch(
    workspace: dict[str, Any],
    *,
    angle: str,
    text: str,
    iteration: int,
    degraded: bool = False,
    failure_reason: str = "",
) -> WorkspacePatch:
    text, _warnings = scrub_highlight_tags(str(text or ""))
    aid = artifact_id("review", angle, iteration)
    sid = section_id(aid, angle, 1)
    eids = extract_evidence_ids(text)
    issue_ops = []
    target_section_id = _latest_body_section_id(workspace)
    issue_type = _review_issue_type(text)
    if target_section_id and issue_type:
        iid = issue_id(issue_type, target_section_id)
        issue_ops.append({
            "op": "create_issue",
            "value": {
                "id": iid,
                "type": issue_type,
                "severity": "warning",
                "target_type": "section",
                "target_id": target_section_id,
                "status": "open",
                "rationale": text[:500],
                "created_by": f"review:{angle}",
                "metadata": {"review_artifact_id": aid},
            },
        })
        issue_ops.append({
            "op": "create_work_item",
            "value": {
                "id": work_item_id("resolve_review_issue", iid),
                "type": "rewrite",
                "target_type": "issue",
                "target_id": iid,
                "target": iid,
                "objective": f"Resolve review finding from {angle}.",
                "acceptance_criteria": [
                    "Target issue is resolved or waived with rationale."
                ],
                "status": "queued",
                "priority": 3,
                "rationale": text[:300],
                "depends_on": [],
            },
        })

    if degraded:
        # A deterministic review keeps the graph moving during a provider
        # outage, but it must remain visible as a blocker so an unpublished
        # candidate cannot be mistaken for a fully reviewed result.
        degraded_target = target_section_id or sid
        degraded_id = issue_id("review_generation_failed", str(degraded_target))
        issue_ops.append({
            "op": "create_issue",
            "value": {
                "id": degraded_id,
                "type": "review_generation_failed",
                "severity": "blocker",
                "target_type": "section",
                "target_id": degraded_target,
                "status": "open",
                "rationale": (
                    f"Review angle '{angle}' used a deterministic fallback because "
                    f"the configured provider was unavailable. {failure_reason[:400]}"
                )[:700],
                "created_by": f"review:{angle}",
                "metadata": {
                    "review_artifact_id": aid,
                    "angle": angle,
                    "failure_reason": failure_reason[:500],
                },
            },
        })

    return {
        "patch_id": f"patch-review-{aid}",
        "author": f"review:{angle}",
        "lock_scope": f"review:{_scope_slug(angle)}",
        "base_revisions": {},
        "ops": [
            {
                "op": "create_artifact",
                "value": {
                    "id": aid,
                    "type": "review",
                    "title": angle,
                    "content": text,
                    "summary": text[:500],
                    "status": "active",
                    "created_by": f"review:{angle}",
                    "iteration": iteration,
                    "evidence_ids": eids,
                    "metadata": {"angle": angle},
                    "section_ids": [sid],
                    "revision": 0,
                    "provenance": {"node": "review"},
                },
            },
            *_body_section_ops(
                artifact_id_value=aid,
                title=angle,
                content=text,
                section_id_value=sid,
                evidence_ids=eids,
                created_by=f"review:{angle}",
                iteration=iteration,
            ),
            *issue_ops,
        ],
        "rationale": "Record review output as a first-class artifact and issue patch.",
    }


def build_verification_patch(
    workspace: dict[str, Any],
    *,
    text: str,
    iteration: int,
    metadata: dict[str, Any] | None = None,
    infer_issues_from_text: bool = True,
) -> WorkspacePatch:
    text, _warnings = scrub_highlight_tags(str(text or ""))
    aid = artifact_id("verification", "verification_report", iteration)
    sid = section_id(aid, "verification_report", 1)
    eids = extract_evidence_ids(text)
    metadata = metadata or {}
    ops: list[dict[str, Any]] = [
        {
            "op": "create_artifact",
            "value": {
                "id": aid,
                "type": "verification",
                "title": "verification_report",
                "content": text,
                "summary": text[:500],
                "status": "active",
                "created_by": "verify",
                "iteration": iteration,
                "evidence_ids": eids,
                "metadata": metadata,
                "section_ids": [sid],
                "revision": 0,
                "provenance": {"node": "verify"},
            },
        },
        *_body_section_ops(
            artifact_id_value=aid,
            title="verification_report",
            content=text,
            section_id_value=sid,
            evidence_ids=eids,
            created_by="verify",
            iteration=iteration,
        ),
    ]
    target_section_id = _latest_draft_section_id(workspace)
    if target_section_id and infer_issues_from_text:
        for issue_type, severity in _verification_issue_types(text):
            iid = issue_id(issue_type, target_section_id)
            ops.append({
                "op": "create_issue",
                "value": {
                    "id": iid,
                    "type": issue_type,
                    "severity": severity,
                    "target_type": "section",
                    "target_id": target_section_id,
                    "status": "open",
                    "rationale": text[:500],
                    "created_by": "verify",
                    "metadata": {"verification_artifact_id": aid},
                },
            })
    return {
        "patch_id": f"patch-verify-{aid}",
        "author": "verify",
        "lock_scope": "verification:draft",
        "base_revisions": {},
        "ops": ops,
        "rationale": "Record verification report and any verification issues.",
    }


def build_verification_manifest_patch(
    workspace: dict[str, Any],
    *,
    claims: list[dict[str, Any]],
    draft_fingerprint: str,
    iteration: int,
    batch_size: int,
) -> WorkspacePatch:
    claims, _warnings = scrub_highlight_tags(claims)
    aid = artifact_id("verification", "manifest", iteration)
    sid = section_id(aid, "verification_manifest", 1)
    claim_count = len(claims)
    eids = sorted({
        eid
        for claim in claims
        for eid in claim.get("evidence_ids", [])
        if isinstance(eid, str)
    })
    content = _format_verification_manifest(claims)
    return {
        "patch_id": f"patch-verify-manifest-{aid}",
        "author": "verify",
        "lock_scope": f"verification:{draft_fingerprint}",
        "base_revisions": {},
        "ops": [
            {
                "op": "create_artifact",
                "value": {
                    "id": aid,
                    "type": "verification_manifest",
                    "title": "verification_manifest",
                    "content": content,
                    "summary": f"Verification manifest with {claim_count} claims.",
                    "status": "active",
                    "created_by": "verify",
                    "iteration": iteration,
                    "evidence_ids": eids,
                    "metadata": {
                        "draft_fingerprint": draft_fingerprint,
                        "claim_count": claim_count,
                        "batch_size": batch_size,
                        "claims": claims,
                    },
                    "section_ids": [sid],
                    "revision": 0,
                    "provenance": {"node": "verify"},
                },
            },
            *_body_section_ops(
                artifact_id_value=aid,
                title="verification_manifest",
                content=content,
                section_id_value=sid,
                evidence_ids=eids,
                created_by="verify",
                iteration=iteration,
            ),
        ],
        "rationale": "Record the draft claim manifest before batch verification.",
    }


def build_verification_batch_patch(
    workspace: dict[str, Any],
    *,
    verdicts: list[dict[str, Any]],
    batch_index: int,
    iteration: int,
    complete: bool,
) -> WorkspacePatch:
    verdicts, _warnings = scrub_highlight_tags(verdicts)
    aid = artifact_id("verification", f"batch-{batch_index:03d}", iteration)
    sid = section_id(aid, f"verification_batch_{batch_index:03d}", 1)
    content = _format_verification_batch(verdicts, complete=complete)
    eids = sorted({
        eid
        for verdict in verdicts
        for eid in verdict.get("evidence_ids", [])
        if isinstance(eid, str)
    })
    ops: list[dict[str, Any]] = [
        {
            "op": "create_artifact",
            "value": {
                "id": aid,
                "type": "verification_batch",
                "title": f"verification_batch_{batch_index:03d}",
                "content": content,
                "summary": content[:500],
                "status": "active",
                "created_by": "verify",
                "iteration": iteration,
                "evidence_ids": eids,
                "metadata": {
                    "batch_index": batch_index,
                    "complete": complete,
                    "claim_ids": [
                        verdict.get("claim_id", "") for verdict in verdicts
                    ],
                    "verdicts": verdicts,
                },
                "section_ids": [sid],
                "revision": 0,
                "provenance": {"node": "verify"},
            },
        },
        *_body_section_ops(
            artifact_id_value=aid,
            title=f"verification_batch_{batch_index:03d}",
            content=content,
            section_id_value=sid,
            evidence_ids=eids,
            created_by="verify",
            iteration=iteration,
        ),
    ]

    draft_section_id = _latest_draft_section_id(workspace)
    for verdict in verdicts:
        issue_type, severity = _structured_verification_issue(verdict)
        if not issue_type:
            continue
        claim_id = str(verdict.get("claim_id") or "claim")
        target_id = claim_id
        iid = issue_id(issue_type, target_id)
        metadata = {
            "verification_artifact_id": aid,
            "claim_id": claim_id,
            "claim": verdict.get("claim", ""),
            "section": verdict.get("section", ""),
            "evidence_ids": verdict.get("evidence_ids", []),
            "draft_section_id": draft_section_id,
            "verdict": verdict.get("verdict", ""),
        }
        ops.append({
            "op": "create_issue",
            "value": {
                "id": iid,
                "type": issue_type,
                "severity": severity,
                "target_type": "claim",
                "target_id": target_id,
                "status": "open",
                "rationale": str(verdict.get("reason") or "")[:500],
                "created_by": "verify",
                "metadata": metadata,
            },
        })
        if severity == "blocker":
            ops.append({
                "op": "create_work_item",
                "value": {
                    "id": work_item_id("resolve_verification_issue", iid),
                    "type": "rewrite",
                    "target_type": "issue",
                    "target_id": iid,
                    "target": iid,
                    "objective": "Resolve unsupported or unverified draft claim.",
                    "acceptance_criteria": [
                        "Claim is removed, narrowed, or backed by valid evidence.",
                        "The revised draft passes batch verification.",
                    ],
                    "status": "queued",
                    "priority": 1,
                    "rationale": str(verdict.get("reason") or "")[:300],
                    "depends_on": [],
                },
            })

    return {
        "patch_id": f"patch-verify-batch-{aid}",
        "author": "verify",
        "lock_scope": "verification:draft",
        "base_revisions": {},
        "ops": ops,
        "rationale": "Record one bounded verification batch and its claim issues.",
    }


def build_final_plan_patch(
    workspace: dict[str, Any],
    *,
    plan: dict[str, Any],
    iteration: int,
) -> WorkspacePatch:
    plan, _warnings = scrub_highlight_tags(plan)
    aid = artifact_id("final-plan", "final_plan", iteration)
    ops: list[dict[str, Any]] = [
        {
            "op": "create_artifact",
            "value": {
                "id": aid,
                "type": "final_plan",
                "title": "final_plan",
                "content": "",
                "summary": "Structured final research plan",
                "status": "active",
                "created_by": "finalize",
                "iteration": iteration,
                "evidence_ids": [],
                "metadata": {"plan": plan},
                "section_ids": [],
                "revision": 0,
                "provenance": {"node": "finalize"},
            },
        }
    ]
    section_ids: list[str] = []
    raw_sections = plan.get("sections", []) if isinstance(plan, dict) else []
    if not isinstance(raw_sections, list):
        raw_sections = []
    for index, raw in enumerate(raw_sections, start=1):
        if not isinstance(raw, dict):
            continue
        title = str(raw.get("title") or f"Section {index}")
        content, _warnings = scrub_highlight_tags(str(raw.get("content") or ""))
        sid = section_id(aid, title, index)
        eids = extract_evidence_ids(_strip_section_evidence_lines(content))
        section_ids.append(sid)
        issue_ids = [] if eids else [issue_id("missing_native_citation", sid)]
        ops.append({
            "op": "create_section",
            "value": {
                "id": sid,
                "artifact_id": aid,
                "title": title,
                "content": content,
                "role": "body",
                "status": "active" if eids else "needs_revision",
                "evidence_ids": eids,
                "issue_ids": issue_ids,
                "revision": 0,
                "created_by": "finalize",
                "iteration": iteration,
                "metadata": {
                    "key_findings": raw.get("key_findings", []),
                    "native_projection": True,
                },
            },
        })
        if eids:
            ops.append({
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
                        "created_by": "finalize",
                        "metadata": {"source": "final_plan.content"},
                    }
                    for eid in eids
                ],
            })
        else:
            iid = issue_id("missing_native_citation", sid)
            ops.append({
                "op": "create_issue",
                "value": {
                    "id": iid,
                    "type": "missing_native_citation",
                    "severity": "blocker",
                    "target_type": "section",
                    "target_id": sid,
                    "status": "open",
                    "rationale": (
                        f"Final plan section '{title}' lacks body-native "
                        "evidence citations."
                    ),
                    "created_by": "finalize",
                    "metadata": {"artifact_id": aid},
                },
            })
    ops.append({
        "op": "update_artifact",
        "target_type": "artifact",
        "target_id": aid,
        "value": {"section_ids": section_ids},
    })
    return {
        "patch_id": f"patch-finalize-{aid}",
        "author": "finalize",
        "lock_scope": "final_plan",
        "base_revisions": {},
        "ops": ops,
        "rationale": "Record final plan as artifact, sections, evidence links, and issues.",
    }


def _latest_body_section_id(workspace: dict[str, Any]) -> str:
    sections = workspace.get("sections", {}) or {}
    candidates = [
        section for section in sections.values()
        if section.get("role", "body") == "body"
    ]
    candidates.sort(
        key=lambda s: (int(s.get("iteration", 0)), str(s.get("id", ""))),
        reverse=True,
    )
    return str(candidates[0].get("id", "")) if candidates else ""


def _latest_draft_section_id(workspace: dict[str, Any]) -> str:
    artifacts = workspace.get("artifacts", {}) or {}
    sections = workspace.get("sections", {}) or {}
    draft_artifact_ids = {
        aid
        for aid, artifact in artifacts.items()
        if isinstance(artifact, dict) and artifact.get("type") == "draft"
    }
    candidates = [
        section for section in sections.values()
        if section.get("artifact_id") in draft_artifact_ids
        and section.get("role", "body") == "body"
    ]
    candidates.sort(
        key=lambda s: (int(s.get("iteration", 0)), str(s.get("id", ""))),
        reverse=True,
    )
    return str(candidates[0].get("id", "")) if candidates else _latest_body_section_id(workspace)


def _body_section_ops(
    *,
    artifact_id_value: str,
    title: str,
    content: str,
    section_id_value: str,
    evidence_ids: list[str],
    created_by: str,
    iteration: int,
) -> list[dict[str, Any]]:
    content, _warnings = scrub_highlight_tags(str(content or ""))
    ops: list[dict[str, Any]] = [
        {
            "op": "create_section",
            "value": {
                "id": section_id_value,
                "artifact_id": artifact_id_value,
                "title": title,
                "content": content,
                "role": "body",
                "status": "active",
                "evidence_ids": evidence_ids,
                "issue_ids": [],
                "revision": 0,
                "created_by": created_by,
                "iteration": iteration,
                "metadata": {"native_projection": True},
            },
        }
    ]
    if evidence_ids:
        ops.append({
            "op": "replace_section_evidence_links",
            "target_type": "section",
            "target_id": section_id_value,
            "value": [
                {
                    "id": evidence_link_id(section_id_value, eid, "supports"),
                    "evidence_id": eid,
                    "target_type": "section",
                    "target_id": section_id_value,
                    "relation": "supports",
                    "confidence": 1.0,
                    "cited_in_body": True,
                    "created_by": created_by,
                    "metadata": {"source": "artifact.content"},
                }
                for eid in evidence_ids
            ],
        })
    return ops


def _review_issue_type(text: str) -> str:
    lowered = text.lower()
    if (
        "citation" in lowered
        or "evidence" in lowered
        or "\u5f15\u7528" in text
        or "\u8bc1\u636e" in text
    ):
        return "review_evidence_concern"
    if (
        "missing" in lowered
        or "gap" in lowered
        or "\u7f3a\u5931" in text
        or "\u7a7a\u7f3a" in text
    ):
        return "review_completeness_gap"
    if "risk" in lowered or "\u98ce\u9669" in text:
        return "review_risk"
    return ""


def _verification_issue_types(text: str) -> list[tuple[str, str]]:
    lowered = text.lower()
    issues: list[tuple[str, str]] = []
    if (
        "fabricated" in lowered
        or "unsupported" in lowered
        or "\u4e0d\u652f\u6301" in text
    ):
        issues.append(("verification_unsupported_claim", "blocker"))
    if (
        "partial" in lowered
        or "weak" in lowered
        or "\u90e8\u5206" in text
        or "\u8584\u5f31" in text
    ):
        issues.append(("verification_partial_support", "blocker"))
    return issues


def _structured_verification_issue(verdict: dict[str, Any]) -> tuple[str, str]:
    label = str(verdict.get("verdict") or "").upper()
    if label in {"UNSUPPORTED", "FABRICATED"}:
        return "verification_unsupported_claim", "blocker"
    if label in {"UNVERIFIED", "NEEDS_EXTERNAL_CHECK"}:
        return "verification_unverified_claim", "blocker"
    if label == "PARTIAL":
        return "verification_partial_support", "blocker"
    return "", ""


def _format_verification_manifest(claims: list[dict[str, Any]]) -> str:
    if not claims:
        return "Verification manifest: no checkable draft claims extracted."
    lines = ["Verification manifest:"]
    for claim in claims:
        eids = claim.get("evidence_ids", []) or []
        suffix = f" {' '.join(f'[{eid}]' for eid in eids)}" if eids else ""
        lines.append(
            f"- {claim.get('claim_id', '')} "
            f"({claim.get('section', 'Draft')}): "
            f"{claim.get('text', '')}{suffix}"
        )
    return "\n".join(lines)


def _format_verification_batch(
    verdicts: list[dict[str, Any]],
    *,
    complete: bool,
) -> str:
    status = "complete" if complete else "partial"
    lines = [f"Verification batch status: {status}"]
    if not verdicts:
        lines.append("No claims were checked in this batch.")
        return "\n".join(lines)
    for verdict in verdicts:
        eids = verdict.get("evidence_ids", []) or []
        suffix = f" {' '.join(f'[{eid}]' for eid in eids)}" if eids else ""
        lines.append(
            f"- {verdict.get('claim_id', '')}: "
            f"{verdict.get('verdict', 'UNVERIFIED')} - "
            f"{verdict.get('reason', '')}{suffix}"
        )
    return "\n".join(lines)


_SECTION_EVIDENCE_LINE_RE = re.compile(
    r"(?im)^[ \t]*Section evidence:.*(?:\r?\n|$)"
)


def _strip_section_evidence_lines(content: str) -> str:
    return _SECTION_EVIDENCE_LINE_RE.sub("", str(content or "")).strip()


def _scope_slug(value: str) -> str:
    safe = "".join(ch.lower() if ch.isalnum() else "-" for ch in str(value or "")).strip("-")
    return "-".join(part for part in safe.split("-") if part) or "item"

